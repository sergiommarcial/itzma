//! `Namespace::get`: records by id, the newest source deciding,
//! read as of one snapshot.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use common::{Lcg, cas_backends};
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, DecodedCache, DecodedCacheOptions, Document,
    GetOptions, IndexOptions, ItzmaError, Metric, Namespace, Schema,
};
use object_store::ObjectStore;

const DIM: usize = 4;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().field("v", AttrType::Text))
}

fn doc(id: &str, version: &str, x: f32) -> Document {
    Document {
        id: id.into(),
        vector: vec![x; DIM],
        attrs: Some(serde_json::json!({ "v": version })),
        sparse: Some(vec![(1, x)]),
        payload: Some(format!("text {version}").into_bytes().into()),
        named: Default::default(),
    }
}

fn fillers(rng: &mut Lcg, prefix: &str, n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| Document {
            id: format!("{prefix}-{i:04}"),
            vector: rng.vector(DIM),
            attrs: Some(serde_json::json!({ "v": "filler" })),
            sparse: None,
            payload: None,
            named: Default::default(),
        })
        .collect()
}

/// `a` in a version 2 segment, `b` in an indexed version 3 one, `c` in an
/// unindexed version 3 one, `d` in the tail; `a` rewritten in the tail too.
async fn layered(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut rng = Lcg(1);
    let mut v2 = fillers(&mut rng, "v2", 20);
    v2.push(doc("a", "a1", 1.0));
    ns.upsert(v2).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    common::set_segment_format(&*store, 3).await;
    let ns = {
        drop(ns);
        Namespace::open(store.clone(), "docs").await.unwrap()
    };
    let mut indexed = fillers(&mut rng, "ix", 300);
    indexed.push(doc("b", "b1", 2.0));
    ns.upsert(indexed).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(100))
        .await
        .unwrap();
    let mut plain = fillers(&mut rng, "pl", 20);
    plain.push(doc("c", "c1", 3.0));
    ns.upsert(plain).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.upsert(vec![doc("d", "d1", 4.0), doc("a", "a2", 5.0)])
        .await
        .unwrap();
    ns
}

fn version(record: &itzma_core::Record) -> &str {
    record.attrs.as_ref().unwrap()["v"].as_str().unwrap()
}

#[tokio::test]
async fn get_returns_what_the_newest_source_holds() {
    for b in cas_backends() {
        let ns = layered(b.store.clone()).await;
        let options = GetOptions::default().vectors(true).sparse(true);
        let got = ns.get(&["a", "b", "c", "d"], &options).await.unwrap();
        assert!(got.missing.is_empty(), "{}: {:?}", b.name, got.missing);
        let versions: Vec<&str> = got.records.iter().map(version).collect();
        assert_eq!(versions, ["a2", "b1", "c1", "d1"], "{}", b.name);
        for (record, x) in got.records.iter().zip([5.0, 2.0, 3.0, 4.0]) {
            assert_eq!(record.vector.as_deref(), Some(&[x; DIM][..]), "{}", b.name);
            assert_eq!(record.sparse, Some(vec![(1, x)]), "{}", b.name);
        }
        let plain = ns.get(&["b"], &GetOptions::default()).await.unwrap();
        assert_eq!(plain.records[0].vector, None);
        assert_eq!(plain.records[0].sparse, None);
    }
}

#[tokio::test]
async fn a_tombstone_in_a_newer_source_hides_an_older_document() {
    for b in cas_backends() {
        let ns = layered(b.store.clone()).await;
        ns.delete(vec!["b".into(), "c".into()]).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.delete(vec!["a".into()]).await.unwrap();
        let got = ns
            .get(&["a", "b", "c", "d"], &GetOptions::default())
            .await
            .unwrap();
        assert_eq!(got.missing, ["a", "b", "c"], "{}", b.name);
        assert_eq!(got.records.len(), 1, "{}", b.name);
        assert_eq!(got.records[0].id, "d");
    }
}

#[tokio::test]
async fn ids_come_back_in_the_order_asked() {
    for b in cas_backends() {
        let ns = layered(b.store.clone()).await;
        let got = ns
            .get(&["c", "nope", "a", "c"], &GetOptions::default())
            .await
            .unwrap();
        let ids: Vec<&str> = got.records.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["c", "a", "c"], "{}", b.name);
        assert_eq!(got.missing, ["nope"], "{}", b.name);
    }
}

#[tokio::test]
async fn get_is_checked_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let ns = layered(counting.clone() as Arc<dyn ObjectStore>).await;
    counting.reset();
    let too_many: Vec<String> = (0..1_001).map(|i| format!("id-{i}")).collect();
    let too_many: Vec<&str> = too_many.iter().map(String::as_str).collect();
    let long = "x".repeat(513);
    for (ids, what) in [
        (too_many, "too many"),
        (vec![""], "empty"),
        (vec![long.as_str()], "too long"),
    ] {
        let err = ns.get(&ids, &GetOptions::default()).await.unwrap_err();
        assert!(
            matches!(err, ItzmaError::InvalidQuery(_) | ItzmaError::InvalidId(_)),
            "{what}: {err:?}"
        );
    }
    assert_eq!(counting.requests(), 0);
}

#[tokio::test]
async fn a_missing_id_costs_one_bloom_check_per_segment() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(2);
    for prefix in ["s1", "s2", "s3", "s4"] {
        ns.upsert(fillers(&mut rng, prefix, 300)).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    let cached = ns.with_decoded_cache(DecodedCache::new(DecodedCacheOptions::default()));
    counting.reset();
    let got = cached.get(&["nope"], &GetOptions::default()).await.unwrap();
    assert_eq!(got.missing, ["nope"]);
    let segment_reads =
        |paths: Vec<String>| paths.iter().filter(|p| p.contains("/segments/")).count();
    let first = segment_reads(counting.paths());
    // Open (header and suffix) and the Bloom filter, per segment.
    assert!(first <= 4 * 3, "{first}: {:?}", counting.paths());
    counting.reset();
    cached.get(&["nope"], &GetOptions::default()).await.unwrap();
    assert_eq!(segment_reads(counting.paths()), 0, "{:?}", counting.paths());
}

#[tokio::test]
async fn a_get_of_many_ids_reads_their_blocks_together() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(4);
    ns.upsert(fillers(&mut rng, "big", 20_000)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    // 100 ids spread over most of the segment's 79 id blocks.
    let wanted: Vec<String> = (0..100).map(|i| format!("big-{:04}", i * 199)).collect();
    let wanted: Vec<&str> = wanted.iter().map(String::as_str).collect();
    counting.reset();
    let got = ns.get(&wanted, &GetOptions::default()).await.unwrap();
    assert_eq!(got.records.len(), 100);
    // The manifest, the tail listing, the segment's open, its Bloom filter,
    // the id blocks and the attribute blocks, each planned together.
    assert!(
        counting.requests() <= 16,
        "{} requests: {:?}",
        counting.requests(),
        counting.paths()
    );
}

#[tokio::test]
async fn a_get_opens_the_segments_together() {
    use std::time::{Duration, Instant};
    let inner = common::memory();
    let ns = Namespace::create(inner.clone(), "docs", schema())
        .await
        .unwrap();
    let mut rng = Lcg(6);
    for prefix in ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"] {
        ns.upsert(fillers(&mut rng, prefix, 300)).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    drop(ns);
    let slow = common::latency::Latency::new(inner, Duration::from_millis(40));
    let ns = Namespace::open(slow as Arc<dyn ObjectStore>, "docs")
        .await
        .unwrap();
    let started = Instant::now();
    let got = ns.get(&["nope"], &GetOptions::default()).await.unwrap();
    let took = started.elapsed();
    assert_eq!(got.missing, ["nope"]);
    // One at a time, eight segments' open and Bloom filter are at least 16
    // round trips (640 ms) on top of the manifest and the tail.
    assert!(took < Duration::from_millis(500), "{took:?}");
}

#[tokio::test]
async fn a_projection_is_checked_before_any_read() {
    use itzma_core::{LookupOptions, scan::AttrColumns};
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let schema = Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("v", AttrType::Text)
            .indexed_field("sku", AttrType::Text),
    );
    let ns = Namespace::create(store, "docs", schema).await.unwrap();
    counting.reset();
    let typo = GetOptions::default().attrs(AttrColumns::Fields(vec!["typo".into()]));
    assert!(matches!(
        ns.get(&["a"], &typo).await,
        Err(ItzmaError::UnknownAttr { field }) if field == "typo"
    ));
    let typo: LookupOptions = typo;
    assert!(matches!(
        ns.lookup("sku", &["x"], &typo).await,
        Err(ItzmaError::UnknownAttr { field }) if field == "typo"
    ));
    assert_eq!(counting.requests(), 0);
}

fn payload_of(record: &itzma_core::Record) -> Option<&str> {
    record
        .payload
        .as_deref()
        .map(|bytes| std::str::from_utf8(bytes).unwrap())
}

/// The payload is read only when asked, from every kind of source: a
/// version 1 segment read whole, a ranged version 2 one (indexed or not) and
/// the WAL tail.
#[tokio::test]
async fn get_returns_the_payload_only_when_asked() {
    for b in cas_backends() {
        let ns = layered(b.store.clone()).await;
        let plain = ns
            .get(&["a", "b", "c", "d"], &GetOptions::default())
            .await
            .unwrap();
        assert!(
            plain.records.iter().all(|r| r.payload.is_none()),
            "{}",
            b.name
        );
        let off = GetOptions::default().payload(false);
        let still_plain = ns.get(&["b"], &off).await.unwrap();
        assert_eq!(still_plain.records[0].payload, None);

        let options = GetOptions::default().payload(true);
        let got = ns.get(&["a", "b", "c", "d"], &options).await.unwrap();
        let payloads: Vec<Option<&str>> = got.records.iter().map(payload_of).collect();
        assert_eq!(
            payloads,
            [
                Some("text a2"),
                Some("text b1"),
                Some("text c1"),
                Some("text d1")
            ],
            "{}",
            b.name
        );
    }
}

/// The newest source decides the payload too: an update without one hides
/// the older one, in the tail and after a fold, and a delete hides it.
#[tokio::test]
async fn get_payload_comes_from_the_newest_source() {
    for b in cas_backends() {
        let ns = layered(b.store.clone()).await;
        let mut bare = doc("b", "b2", 9.0);
        bare.payload = None;
        ns.upsert(vec![bare]).await.unwrap();
        let options = GetOptions::default().payload(true);
        for stage in ["tail", "folded"] {
            let got = ns.get(&["b", "c"], &options).await.unwrap();
            assert_eq!(version(&got.records[0]), "b2", "{stage}");
            assert_eq!(got.records[0].payload, None, "{} {stage}", b.name);
            assert_eq!(payload_of(&got.records[1]), Some("text c1"), "{stage}");
            ns.compact(&ROOMY).await.unwrap();
        }
        ns.delete(vec!["c".into()]).await.unwrap();
        let got = ns.get(&["c"], &options).await.unwrap();
        assert_eq!(got.missing, ["c"]);
    }
}
