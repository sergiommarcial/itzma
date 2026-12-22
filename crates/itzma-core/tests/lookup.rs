//! `Namespace::lookup` and the lookup source of `search`: records
//! by an indexed key field, exactly, the newest version deciding.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use common::{Lcg, cas_backends};
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::predicate::TextCompare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, FilterOptions, IndexAttrsOptions,
    ItzmaError, LookupOptions, Metric, Namespace, Predicate, Schema, SearchRequest,
};
use object_store::ObjectStore;

const DIM: usize = 4;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("sku", AttrType::Text)
            .indexed_field("aliases", AttrType::TextSet)
            .field("note", AttrType::Text),
    )
}

fn item(id: &str, sku: &str, aliases: &[&str]) -> Document {
    Document {
        id: id.into(),
        vector: vec![1.0; DIM],
        attrs: Some(serde_json::json!({ "sku": sku, "aliases": aliases, "note": id })),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

fn fillers(n: usize, prefix: &str) -> Vec<Document> {
    (0..n)
        .map(|i| {
            item(
                &format!("{prefix}-{i:05}"),
                &format!("{prefix}-sku-{i}"),
                &[],
            )
        })
        .collect()
}

/// An attribute-indexed segment, a segment folded after `index_attrs`, a
/// version 2 segment and the tail, each with one key of its own.
async fn catalogue(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut v2 = fillers(20, "v2");
    v2.push(item("in-v2", "SKU-V2", &[]));
    ns.upsert(v2).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    common::set_segment_format(&*store, 3).await;
    let ns = {
        drop(ns);
        Namespace::open(store.clone(), "docs").await.unwrap()
    };
    let mut indexed = fillers(500, "ix");
    indexed.push(item("widget", "SKU-1", &["gizmo", "doohickey"]));
    indexed.push(item("widget-b", "SKU-2", &["gizmo"]));
    indexed.push(item("widget-a", "SKU-2", &[]));
    ns.upsert(indexed).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    let mut later = fillers(20, "later");
    later.push(item("in-later", "SKU-LATER", &[]));
    ns.upsert(later).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.upsert(vec![item("in-tail", "SKU-TAIL", &["fresh"])])
        .await
        .unwrap();
    ns
}

fn ids(got: &itzma_core::GetResult) -> Vec<&str> {
    got.records.iter().map(|r| r.id.as_str()).collect()
}

#[tokio::test]
async fn a_sku_finds_its_record() {
    for b in cas_backends() {
        let ns = catalogue(b.store.clone()).await;
        let got = ns
            .lookup("sku", &["SKU-1"], &LookupOptions::default())
            .await
            .unwrap();
        assert_eq!(ids(&got), ["widget"], "{}", b.name);
        assert!(got.missing.is_empty());
    }
}

#[tokio::test]
async fn an_alias_in_a_set_finds_its_record() {
    for b in cas_backends() {
        let ns = catalogue(b.store.clone()).await;
        let got = ns
            .lookup(
                "aliases",
                &["doohickey", "nothing"],
                &LookupOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(ids(&got), ["widget"], "{}", b.name);
        assert_eq!(got.missing, ["nothing"], "{}", b.name);
    }
}

#[tokio::test]
async fn records_sharing_a_key_all_come_back_by_value_then_id() {
    for b in cas_backends() {
        let ns = catalogue(b.store.clone()).await;
        let got = ns
            .lookup("sku", &["SKU-2", "SKU-1"], &LookupOptions::default())
            .await
            .unwrap();
        assert_eq!(ids(&got), ["widget-a", "widget-b", "widget"], "{}", b.name);
        let gizmo = ns
            .lookup("aliases", &["gizmo"], &LookupOptions::default())
            .await
            .unwrap();
        assert_eq!(ids(&gizmo), ["widget", "widget-b"], "{}", b.name);
    }
}

#[tokio::test]
async fn a_changed_key_finds_only_the_new_version() {
    for b in cas_backends() {
        let ns = catalogue(b.store.clone()).await;
        ns.upsert(vec![item("widget", "SKU-NEW", &[])])
            .await
            .unwrap();
        ns.compact(&ROOMY).await.unwrap();
        let old = ns
            .lookup("sku", &["SKU-1"], &LookupOptions::default())
            .await
            .unwrap();
        assert!(old.records.is_empty(), "{}: {:?}", b.name, ids(&old));
        let new = ns
            .lookup("sku", &["SKU-NEW"], &LookupOptions::default())
            .await
            .unwrap();
        assert_eq!(ids(&new), ["widget"], "{}", b.name);
    }
}

#[tokio::test]
async fn a_deleted_record_is_not_found() {
    for b in cas_backends() {
        let ns = catalogue(b.store.clone()).await;
        ns.delete(vec!["widget".into(), "in-v2".into()])
            .await
            .unwrap();
        let got = ns
            .lookup("sku", &["SKU-1", "SKU-V2"], &LookupOptions::default())
            .await
            .unwrap();
        assert!(got.records.is_empty(), "{}: {:?}", b.name, ids(&got));
        assert_eq!(got.missing, ["SKU-1", "SKU-V2"], "{}", b.name);
    }
}

#[tokio::test]
async fn lookup_covers_unindexed_sources() {
    for b in cas_backends() {
        let ns = catalogue(b.store.clone()).await;
        let got = ns
            .lookup(
                "sku",
                &["SKU-TAIL", "SKU-LATER", "SKU-V2"],
                &LookupOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(ids(&got), ["in-tail", "in-later", "in-v2"], "{}", b.name);
    }
}

#[tokio::test]
async fn lookup_needs_an_indexed_string_field() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let schema = Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("n", AttrType::Number)
            .field("plain", AttrType::Text),
    );
    let ns = Namespace::create(store, "docs", schema).await.unwrap();
    counting.reset();
    let options = LookupOptions::default();
    assert!(matches!(
        ns.lookup("nope", &["x"], &options).await,
        Err(ItzmaError::UnknownAttr { .. })
    ));
    for field in ["n", "plain"] {
        assert!(matches!(
            ns.lookup(field, &["x"], &options).await,
            Err(ItzmaError::InvalidQuery(_))
        ));
    }
    assert_eq!(counting.requests(), 0);
}

#[tokio::test]
async fn lookup_equals_a_filter_with_text_in() {
    for b in cas_backends() {
        let ns = catalogue(b.store.clone()).await;
        let mut rng = Lcg(5);
        for _ in 0..10 {
            let keys: Vec<String> = (0..3)
                .map(|_| format!("ix-sku-{}", rng.below(500)))
                .collect();
            let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
            let got = ns
                .lookup("sku", &keys, &LookupOptions::default())
                .await
                .unwrap();
            let page = ns
                .filter(
                    &Predicate::TextIn {
                        field: "sku".into(),
                        values: keys.iter().map(|k| (*k).to_owned()).collect(),
                    },
                    &FilterOptions::default().limit(100),
                )
                .await
                .unwrap();
            let mut from_lookup: Vec<&str> = ids(&got);
            from_lookup.sort_unstable();
            from_lookup.dedup();
            let from_filter: Vec<&str> = page.rows.iter().map(|r| r.id.as_str()).collect();
            assert_eq!(from_lookup, from_filter, "{}: {keys:?}", b.name);
        }
    }
}

#[tokio::test]
async fn a_lookup_reads_only_matching_rows() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut docs = fillers(10_000, "big");
    docs.push(item("needle", "SKU-NEEDLE", &[]));
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    let sizes = |part: &'static str| {
        let counting = counting.clone();
        async move {
            use futures::TryStreamExt;
            counting
                .list(Some(&object_store::path::Path::from("docs/segments")))
                .try_fold(0u64, |n, meta| async move {
                    Ok(if meta.location.as_ref().contains(part) {
                        n + meta.size
                    } else {
                        n
                    })
                })
                .await
                .unwrap()
        }
    };
    let index_size = sizes("attr-idx-").await;
    let data_size = sizes("data.bin").await;
    counting.reset();
    let got = ns
        .lookup("sku", &["SKU-NEEDLE"], &LookupOptions::default())
        .await
        .unwrap();
    assert_eq!(ids(&got), ["needle"]);
    // The attribute index, then a few blocks of the segment: far from its
    // 10,000 rows of ids and attributes.
    let read = counting.bytes().saturating_sub(index_size);
    assert!(
        read < data_size / 4,
        "{read} of {data_size}: {:?}",
        counting.paths()
    );
}

#[tokio::test]
async fn a_lookup_search_equals_lookup() {
    for b in cas_backends() {
        let ns = catalogue(b.store.clone()).await;
        let values = ["SKU-2", "SKU-TAIL"];
        let got = ns
            .lookup("sku", &values, &LookupOptions::default())
            .await
            .unwrap();
        for exhaustive in [false, true] {
            let request = SearchRequest::lookup("sku", &values, 10).exhaustive(exhaustive);
            let hits = ns.search(&request).await.unwrap().hits;
            let hit_ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
            assert_eq!(hit_ids, ids(&got), "{}: exhaustive {exhaustive}", b.name);
            assert!(hits.iter().all(|h| h.score.is_none()));
        }
        let only_b = Some(Predicate::Text {
            field: "note".into(),
            op: TextCompare::Eq,
            value: "widget-b".into(),
        });
        let filtered = ns
            .search(&SearchRequest::lookup("sku", &values, 10).filter(only_b))
            .await
            .unwrap();
        let filtered_ids: Vec<&str> = filtered.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(filtered_ids, ["widget-b"], "{}", b.name);
        let cut = ns
            .search(&SearchRequest::lookup("sku", &values, 2))
            .await
            .unwrap();
        let cut_ids: Vec<&str> = cut.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(cut_ids, ["widget-a", "widget-b"], "{}", b.name);
    }
}

#[tokio::test]
async fn lookup_reads_sparse_only_when_asked() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut docs = fillers(50, "v2");
    docs.push(item("needle", "SKU-N", &[]));
    for doc in &mut docs {
        doc.sparse = Some(vec![(1, 1.0)]);
    }
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let reads = |part: &str| counting.paths().iter().filter(|p| p.contains(part)).count();
    counting.reset();
    let got = ns
        .lookup("sku", &["SKU-N"], &LookupOptions::default())
        .await
        .unwrap();
    assert_eq!(ids(&got), ["needle"]);
    let data_reads = reads("data.bin");
    assert!(data_reads > 0);
    assert_eq!(reads("sparse.bin"), 0, "{:?}", counting.paths());
    counting.reset();
    let with_sparse = ns
        .lookup("sku", &["SKU-N"], &LookupOptions::default().sparse(true))
        .await
        .unwrap();
    assert_eq!(with_sparse.records[0].sparse, Some(vec![(1, 1.0)]));
    assert_eq!(reads("data.bin"), data_reads, "{:?}", counting.paths());
}

#[tokio::test]
async fn a_value_asked_twice_that_matched_is_not_missing() {
    let ns = catalogue(common::memory()).await;
    let got = ns
        .lookup(
            "sku",
            &["SKU-1", "nope", "SKU-1", "nope"],
            &LookupOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(ids(&got), ["widget"]);
    assert_eq!(got.missing, ["nope", "nope"]);
}

#[tokio::test]
async fn no_values_read_no_segment() {
    let counting = Arc::new(CountingStore::default());
    let ns = catalogue(counting.clone() as Arc<dyn ObjectStore>).await;
    counting.reset();
    let got = ns
        .lookup("sku", &[], &LookupOptions::default())
        .await
        .unwrap();
    assert!(got.records.is_empty() && got.missing.is_empty());
    let segment_reads = counting
        .paths()
        .iter()
        .filter(|p| p.contains("/segments/"))
        .count();
    assert_eq!(segment_reads, 0, "{:?}", counting.paths());
}
