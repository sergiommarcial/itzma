//! `Namespace::index_attrs`: publishing, reuse, rebuild, orphans, merge
//! pruning, and GC aging (this design). Mirrors `tests/sparse_index.rs`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::faulty::{Fault, FaultyStore};
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Compare, Document, FilterOptions, GcOptions,
    IndexAttrsOptions, Metric, Namespace, Predicate, Schema,
};
use object_store::ObjectStore;

fn typed_schema() -> Schema {
    Schema::new(2, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("price", AttrType::Number)
            .field("name", AttrType::Text),
    )
}

fn doc(id: &str, price: f64) -> Document {
    Document {
        id: id.into(),
        vector: vec![1.0, 1.0],
        attrs: Some(serde_json::json!({"price": price})),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

fn tagged_schema() -> Schema {
    Schema::new(2, Metric::L2)
        .with_attrs(AttrSchema::new().indexed_field("tags", AttrType::TextSet))
}

fn tagged_doc(id: &str, tags: &[&str]) -> Document {
    Document {
        id: id.into(),
        vector: vec![1.0, 1.0],
        attrs: Some(serde_json::json!({"tags": tags})),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

#[tokio::test]
async fn a_set_field_with_a_duplicate_element_still_builds_a_readable_index() {
    // "tags": ["a", "a"] is a legal write (set semantics ignore
    // duplicates) that pushes the same row twice for value "a" while
    // building the index; the built object must still decode and answer
    // correctly, not become an unreadable CorruptAttrIndex.
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", tagged_schema())
        .await
        .unwrap();
    ns.upsert(vec![
        tagged_doc("a", &["red", "red"]),
        tagged_doc("b", &["blue"]),
    ])
    .await
    .unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    let report = ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    assert_eq!(report.indexed, 1);

    let predicate = Predicate::Contains {
        field: "tags".into(),
        value: itzma_core::AttrValue::Text("red".into()),
    };
    let page = ns
        .filter(&predicate, &FilterOptions::default())
        .await
        .unwrap();
    assert_eq!(page.rows.len(), 1);
    assert_eq!(page.rows[0].id, "a");
}

#[tokio::test]
async fn a_namespace_with_no_indexed_field_is_skipped_without_any_storage_call() {
    let store = common::memory();
    let schema =
        Schema::new(2, Metric::L2).with_attrs(AttrSchema::new().field("price", AttrType::Number));
    let ns = Namespace::create(store.clone(), "docs", schema)
        .await
        .unwrap();
    ns.upsert(vec![doc("a", 1.0)]).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();

    let before = common::snapshot(&*store).await;
    let report = ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    assert_eq!(report.skipped_no_indexed_fields, 1);
    assert_eq!(report.indexed, 0);
    common::assert_untouched(&*store, &before).await;
}

#[tokio::test]
async fn index_attrs_publishes_and_a_rerun_reuses_it() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", typed_schema())
        .await
        .unwrap();
    ns.upsert(vec![doc("a", 1.0), doc("b", 2.0)]).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();

    let report = ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    assert_eq!(report.indexed, 1);

    let report = ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    assert_eq!(report.already_indexed, 1);
    assert_eq!(report.indexed, 0);
}

#[tokio::test]
async fn rebuild_publishes_a_new_generation() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", typed_schema())
        .await
        .unwrap();
    ns.upsert(vec![doc("a", 1.0)]).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();

    let report = ns
        .index_attrs(&IndexAttrsOptions::default().rebuild(true))
        .await
        .unwrap();
    assert_eq!(report.indexed, 1);
}

/// Issue #35: with every generation collected and the manifest lost, the
/// segment's high-water mark keeps a rebuild from reusing a number.
#[tokio::test]
async fn a_collected_generation_is_never_reused_after_recovery() {
    use object_store::ObjectStoreExt;
    use object_store::path::Path;

    for backend in common::cas_backends() {
        let store = backend.store.clone();
        let ns = Namespace::create(store.clone(), "docs", typed_schema())
            .await
            .unwrap();
        ns.upsert(vec![doc("a", 1.0)]).await.unwrap();
        ns.compact(&CompactionOptions::default()).await.unwrap();
        ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
        ns.index_attrs(&IndexAttrsOptions::default().rebuild(true))
            .await
            .unwrap();

        let id = itzma_core::segment::segment_id(1, 1);
        for generation in [1, 2] {
            store
                .delete(&Path::from(format!(
                    "docs/segments/{id}/attr-idx-{generation}.bin"
                )))
                .await
                .unwrap();
        }
        store
            .delete(&Path::from("docs/manifest/current.json"))
            .await
            .unwrap();
        let (recovered, _) = Namespace::recover(store.clone(), "docs").await.unwrap();

        recovered
            .index_attrs(&IndexAttrsOptions::default())
            .await
            .unwrap();
        let (m, _) = itzma_core::manifest::load(&*store, "docs").await.unwrap();
        assert_eq!(
            m.attr_indexes.get(&id).map(|e| e.generation),
            Some(3),
            "{}",
            backend.name
        );
    }
}

#[tokio::test]
async fn a_merge_prunes_the_manifests_attr_indexes_entries() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", typed_schema())
        .await
        .unwrap();
    ns.upsert(vec![doc("a", 1.0)]).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    ns.upsert(vec![doc("b", 2.0)]).await.unwrap();
    // Force a merge by asking for at most one segment.
    ns.compact(&CompactionOptions {
        max_segments: 1,
        max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
    })
    .await
    .unwrap();

    let (manifest, _) = itzma_core::manifest::load(&*store, "docs").await.unwrap();
    assert_eq!(manifest.live_segments.len(), 1);
    assert!(manifest.attr_indexes.is_empty());
}

#[tokio::test]
async fn gc_ages_a_stray_generation_of_a_live_segment() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", typed_schema())
        .await
        .unwrap();
    ns.upsert(vec![doc("a", 1.0)]).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    ns.index_attrs(&IndexAttrsOptions::default().rebuild(true))
        .await
        .unwrap();

    let report = ns
        .gc(&GcOptions {
            min_age: Duration::ZERO,
            ..GcOptions::default()
        })
        .await
        .unwrap();
    assert_eq!(report.attr_indexes_deleted, 1);
}

fn dynamic(store: &Arc<FaultyStore>) -> Arc<dyn ObjectStore> {
    store.clone()
}

async fn two_typed_segments(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store, "docs", typed_schema())
        .await
        .expect("create");
    for first in [0u32, 6] {
        let docs = (first..first + 6)
            .map(|i| doc(&format!("d{i:02}"), f64::from(i)))
            .collect();
        ns.upsert(docs).await.expect("upsert");
        ns.compact(&CompactionOptions::default())
            .await
            .expect("compact");
    }
    ns
}

async fn answer(ns: &Namespace) -> Vec<String> {
    ns.filter(
        &Predicate::number("price", Compare::Ge, 5.0),
        &FilterOptions::default(),
    )
    .await
    .expect("filter")
    .rows
    .into_iter()
    .map(|row| row.id)
    .collect()
}

/// Fault every operation of a run that indexes two segments, as a plain
/// error and as a lost ack (mirrors `tests/sparse_index.rs`'s
/// `a_stopped_index_sparse_run_is_finished_by_the_next_one`, adapted to
/// `index_attrs`/`filter`). Afterwards the namespace answers as before and
/// a rerun finishes what the first left.
#[tokio::test]
async fn a_stopped_index_attrs_run_is_finished_by_the_next_one() {
    for ix in 0..common::cas_backends().len() {
        let counted = FaultyStore::new(common::cas_backends().swap_remove(ix).store);
        let ns = two_typed_segments(dynamic(&counted)).await;
        counted.reset_ops();
        ns.index_attrs(&IndexAttrsOptions::default())
            .await
            .expect("index_attrs");
        let total = counted.ops();
        assert!(
            total >= 10,
            "two segments are ten or so operations, not {total}"
        );

        for fault in [Fault::Generic, Fault::LostAck] {
            for n in 0..total {
                eprintln!("backend {ix}: {fault:?} at operation {n} of {total}");
                let store = FaultyStore::new(common::cas_backends().swap_remove(ix).store);
                let ns = two_typed_segments(dynamic(&store)).await;
                let expected = answer(&ns).await;

                store.fail_nth_op(n, fault);
                let stopped = ns.index_attrs(&IndexAttrsOptions::default()).await;
                store.clear();
                assert!(stopped.is_err(), "a fault inside index_attrs must show");
                assert_eq!(
                    answer(&ns).await,
                    expected,
                    "the stopped run changed answers"
                );
                drop(ns);

                common::assert_consistent(dynamic(&store), 2, Metric::L2).await;
                let ns = Namespace::open(dynamic(&store), "docs")
                    .await
                    .expect("open");
                ns.index_attrs(&IndexAttrsOptions::default())
                    .await
                    .expect("rerun");
                assert_eq!(answer(&ns).await, expected, "the rerun changed answers");
            }
        }
    }
}

/// A pruned `filter` page reads a segment a block at a time, as an unpruned
/// one does: a small page over a big indexed segment pays for the attribute
/// index and the blocks it reaches, never the whole id column.
#[tokio::test]
async fn a_small_pruned_page_reads_no_more_of_the_segment_than_an_unpruned_one() {
    let docs: Vec<Document> = (0..8_000)
        .map(|i| {
            doc(
                &format!("doc-with-a-long-identifier-{i:08}"),
                f64::from(i % 100),
            )
        })
        .collect();
    let mut read = Vec::new();
    for indexed in [false, true] {
        let store = Arc::new(common::counting::CountingStore::default());
        let ns = Namespace::create(store.clone(), "docs", typed_schema())
            .await
            .unwrap();
        ns.upsert(docs.clone()).await.unwrap();
        ns.compact(&CompactionOptions::default()).await.unwrap();
        let mut index_bytes = 0;
        if indexed {
            ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
            use futures::TryStreamExt;
            let listed: Vec<object_store::ObjectMeta> =
                store.list(None).try_collect().await.unwrap();
            index_bytes = listed
                .iter()
                .filter(|m| m.location.as_ref().contains("attr-idx-"))
                .map(|m| m.size)
                .sum::<u64>();
            assert!(index_bytes > 0);
        }
        let ns = Namespace::open(store.clone(), "docs").await.unwrap();
        store.reset();
        let page = ns
            .filter(
                &Predicate::number("price", Compare::Eq, 5.0),
                &FilterOptions::default().limit(1),
            )
            .await
            .unwrap();
        assert_eq!(page.rows.len(), 1);
        read.push(store.bytes() - index_bytes);
    }
    let [unpruned, pruned] = read[..] else {
        unreachable!()
    };
    assert!(
        pruned <= unpruned + 16 * 1024,
        "the pruned page read {pruned} bytes of the segment, the unpruned one {unpruned}"
    );
}

fn seg_of(lo: u64) -> String {
    itzma_core::segment::segment_id(lo, lo)
}

/// An older, indexed segment holds x at price 5, a match; a newer, indexed
/// one updates x to 99. `query_with` and `query_sparse` prune each segment
/// with its index, and the newer copy must still shadow the stale match
/// (`filter`'s own case is in `tests/filter.rs`).
#[tokio::test]
async fn query_with_and_query_sparse_keep_shadowing_through_pruned_segments() {
    let x = |price: f64| Document {
        id: "x".into(),
        vector: vec![1.0, 0.0],
        attrs: Some(serde_json::json!({ "price": price })),
        sparse: Some(vec![(3, 1.0)]),
        payload: None,
        named: Default::default(),
    };
    for b in common::cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", typed_schema())
            .await
            .unwrap();
        for price in [5.0, 99.0] {
            ns.upsert(vec![x(price), doc(&format!("other-{price}"), 5.0)])
                .await
                .unwrap();
            ns.compact(&CompactionOptions::default()).await.unwrap();
            ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
        }
        let matches = Some(Predicate::number("price", Compare::Eq, 5.0));
        for exact in [false, true] {
            let options = itzma_core::QueryOptions::default()
                .exact(exact)
                .filter(matches.clone());
            let hits = ns.query_with(&[1.0, 0.0], 10, &options).await.unwrap();
            assert!(
                hits.iter().all(|h| h.id != "x"),
                "dense, exact {exact}: {hits:?}"
            );
            assert_eq!(hits.len(), 2, "both others still match");
        }
        let options = itzma_core::SparseQueryOptions::default().filter(matches);
        let hits = ns
            .query_sparse(&vec![(3, 1.0)], 10, &options)
            .await
            .unwrap();
        assert!(
            hits.is_empty(),
            "sparse: the stale copy of x answered: {hits:?}"
        );
    }
}

/// Bool and plain text indexed fields answer every predicate exactly as the
/// unindexed path does (set fields have their own case above).
#[tokio::test]
async fn bool_and_text_indexed_fields_answer_as_unindexed_ones_do() {
    let schema = Schema::new(2, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("open", AttrType::Bool)
            .indexed_field("city", AttrType::Text),
    );
    let cities = ["Oslo", "Lima", "", "Ōsaka", "lima"];
    let docs: Vec<Document> = (0..300)
        .map(|i| Document {
            id: format!("d{i:03}"),
            vector: vec![1.0, 1.0],
            attrs: match i % 7 {
                0 => None,
                1 => Some(serde_json::json!({ "open": null, "city": null })),
                _ => Some(serde_json::json!({
                    "open": i % 2 == 0,
                    "city": cities[i % cities.len()],
                })),
            },
            sparse: None,
            payload: None,
            named: Default::default(),
        })
        .collect();
    let predicates = [
        Predicate::IsTrue("open".into()),
        Predicate::IsFalse("open".into()),
        Predicate::text("city", itzma_core::TextCompare::Eq, "Lima"),
        Predicate::text("city", itzma_core::TextCompare::Eq, ""),
        Predicate::TextIn {
            field: "city".into(),
            values: vec!["Ōsaka".into(), "Oslo".into()],
        },
        Predicate::And(vec![
            Predicate::IsTrue("open".into()),
            Predicate::text("city", itzma_core::TextCompare::Eq, "Oslo"),
        ]),
        Predicate::Or(vec![
            Predicate::IsFalse("open".into()),
            Predicate::text("city", itzma_core::TextCompare::Eq, "lima"),
        ]),
        Predicate::Not(Box::new(Predicate::IsTrue("open".into()))),
        Predicate::IsNull("city".into()),
    ];
    let mut answers = Vec::new();
    for indexed in [false, true] {
        let ns = Namespace::create(common::memory(), "docs", schema.clone())
            .await
            .unwrap();
        ns.upsert(docs[..150].to_vec()).await.unwrap();
        ns.compact(&CompactionOptions::default()).await.unwrap();
        ns.upsert(docs[150..].to_vec()).await.unwrap();
        ns.compact(&CompactionOptions::default()).await.unwrap();
        if indexed {
            let report = ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
            assert_eq!(report.indexed, 2);
        }
        let mut per = Vec::new();
        for predicate in &predicates {
            let page = ns
                .filter(predicate, &FilterOptions::default().limit(1000))
                .await
                .unwrap();
            per.push(page.rows.into_iter().map(|r| r.id).collect::<Vec<_>>());
        }
        answers.push(per);
    }
    for (i, predicate) in predicates.iter().enumerate() {
        assert_eq!(answers[1][i], answers[0][i], "{predicate:?}");
    }
    assert!(
        answers[0].iter().all(|ids| !ids.is_empty()),
        "every case has a match"
    );
}

/// Real-clock aging of attribute indexes, the shape of
/// `tests/index.rs`'s `gc_waits_for_the_age_of_an_index_and_of_its_replacement`:
/// a young orphan stays, an old one goes, and a replaced generation stays
/// until its replacement is old too.
#[tokio::test]
async fn gc_waits_for_the_age_of_an_attribute_index_and_of_its_replacement() {
    let runs = common::cas_backends().into_iter().map(|b| async move {
        let keys = |store: Arc<dyn ObjectStore>| async move {
            use futures::TryStreamExt;
            let listed: Vec<object_store::ObjectMeta> =
                store.list(None).try_collect().await.unwrap();
            let mut keys: Vec<String> = listed
                .into_iter()
                .map(|m| m.location.to_string())
                .filter(|k| k.contains("attr-idx-"))
                .collect();
            keys.sort();
            keys
        };
        let faulty = FaultyStore::new(b.store.clone());
        let ns = two_typed_segments(dynamic(&faulty)).await;
        let aged = GcOptions {
            min_age: Duration::from_secs(2),
            ..GcOptions::default()
        };

        // Orphans: every build is written, the publish fails.
        faulty.fail_puts(
            "manifest/current.json",
            common::faulty::PutKind::Update,
            Fault::Generic,
            Some(1),
        );
        assert!(ns.index_attrs(&IndexAttrsOptions::default()).await.is_err());
        faulty.clear();
        let young = ns.gc(&aged).await.unwrap();
        assert_eq!(young.attr_indexes_deleted, 0);
        assert!(young.attr_indexes_too_young > 0);
        let orphans = keys(b.store.clone()).await;
        assert!(!orphans.is_empty());

        tokio::time::sleep(Duration::from_secs(3)).await;
        let old = ns.gc(&aged).await.unwrap();
        assert_eq!(old.attr_indexes_deleted, orphans.len());
        assert!(keys(b.store.clone()).await.is_empty());

        ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
        tokio::time::sleep(Duration::from_secs(3)).await;
        ns.index_attrs(&IndexAttrsOptions::default().rebuild(true))
            .await
            .unwrap();
        let replaced = ns.gc(&aged).await.unwrap();
        assert_eq!(replaced.attr_indexes_deleted, 0, "the replacement is young");
        tokio::time::sleep(Duration::from_secs(3)).await;
        let done = ns.gc(&aged).await.unwrap();
        assert_eq!(done.attr_indexes_deleted, 2);
        assert_eq!(
            keys(b.store.clone()).await.len(),
            2,
            "one named per segment"
        );
        assert_eq!(
            answer(&ns).await,
            ["d05", "d06", "d07", "d08", "d09", "d10", "d11"]
        );
        drop(b);
    });
    futures::future::join_all(runs).await;
}

/// Two `index_attrs` rebuilds of the same segments at once,
/// staged with a read hook the way `tests/index.rs` stages its own: the
/// other run publishes first, this one finds its entries, and the
/// namespace answers as before with one generation per segment.
#[tokio::test]
async fn two_index_attrs_rebuilds_at_once_publish_one_generation() {
    for b in common::cas_backends() {
        eprintln!("backend: {}", b.name);
        let faulty = FaultyStore::new(b.store.clone());
        let ns = two_typed_segments(dynamic(&faulty)).await;
        ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
        let expected = answer(&ns).await;
        let other = Namespace::open(b.store.clone(), "docs").await.unwrap();
        faulty.before_get(&seg_of(1), async move {
            other
                .index_attrs(&IndexAttrsOptions::default().rebuild(true))
                .await
                .unwrap();
        });
        let outcome = ns
            .index_attrs(&IndexAttrsOptions::default().rebuild(true))
            .await
            .unwrap();
        assert_eq!(
            (outcome.indexed, outcome.already_indexed),
            (0, 2),
            "the other run's entries were in place: {outcome:?}"
        );
        let (m, _) = itzma_core::manifest::load(&*b.store, "docs").await.unwrap();
        assert_eq!(m.attr_indexes.len(), 2);
        assert!(
            m.attr_indexes.values().all(|e| e.generation == 2),
            "{:?}",
            m.attr_indexes
        );
        assert_eq!(answer(&ns).await, expected);
        common::assert_consistent(b.store.clone(), 2, Metric::L2).await;
    }
}
