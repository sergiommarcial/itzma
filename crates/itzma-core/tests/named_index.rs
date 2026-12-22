//! Indexes over named vector fields: `vindex-<field>-<gen>.bin`,
//! the manifest's `named_indexes`, and the generation mark every kind of
//! index of a segment shares.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use common::faulty::FaultyStore;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::manifest;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, GcOptions, IndexKind, IndexOptions,
    ItzmaError, Metric, Namespace, Schema, VectorField,
};
use object_store::{ObjectStore, ObjectStoreExt};

const MANY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
const NOW: GcOptions = GcOptions {
    min_age: Duration::ZERO,
    dry_run: false,
    fence_wal: false,
};

fn schema() -> Schema {
    Schema::new(2, Metric::L2)
        .with_attrs(AttrSchema::new().field("tag", AttrType::Text))
        .with_vector_field("title", VectorField::new(3, Metric::Cosine))
        .with_vector_field("body", VectorField::new(2, Metric::L2))
}

fn full(n: usize) -> Document {
    let x = n as f32 + 1.0;
    let mut named = BTreeMap::new();
    named.insert("title".to_owned(), vec![x, 1.0, 0.5]);
    if !n.is_multiple_of(3) {
        named.insert("body".to_owned(), vec![x, -x]);
    }
    Document {
        id: format!("d{n:04}"),
        vector: vec![x, 0.0],
        attrs: None,
        sparse: None,
        payload: None,
        named,
    }
}

fn batch(from: usize, to: usize) -> Vec<Document> {
    (from..to).map(full).collect()
}

fn every(field: &str) -> IndexOptions {
    IndexOptions::default()
        .min_rows(0)
        .field(Some(field.to_owned()))
}

async fn built(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    ns.upsert(batch(0, 40)).await.unwrap();
    ns.compact(&MANY).await.unwrap();
    ns
}

async fn keys(store: &dyn ObjectStore) -> Vec<String> {
    use futures::TryStreamExt;
    store
        .list(None)
        .map_ok(|m| m.location.to_string())
        .try_collect()
        .await
        .unwrap()
}

async fn mark(store: &dyn ObjectStore, id: &str) -> u32 {
    let path = format!("docs/segments/{id}/generation");
    let bytes = store
        .get(&path.as_str().into())
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    std::str::from_utf8(&bytes).unwrap().parse().unwrap()
}

#[tokio::test]
async fn an_index_over_a_field_is_published_under_that_field() {
    for b in common::cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = built(b.store.clone()).await;
        let report = ns.index(&every("title")).await.unwrap();
        assert_eq!(report.indexed, 1);
        let (m, _) = manifest::load(&*b.store, "docs").await.unwrap();
        let id = &m.live_segments[0];
        let entry = &m.named_indexes["title"][id];
        assert_eq!((entry.generation, entry.kind.as_str()), (1, "hnsw"));
        assert!(m.indexes.is_empty(), "the default vector is not indexed");
        assert!(!m.named_indexes.contains_key("body"));
        let all = keys(&*b.store).await;
        assert!(
            all.iter().any(|k| k.ends_with("/vindex-title-1.bin")),
            "{all:?}"
        );
        // A second run leaves it alone, and a rebuild makes the next generation.
        assert_eq!(ns.index(&every("title")).await.unwrap().already_indexed, 1);
        let rebuilt = ns.index(&every("title").rebuild(true)).await.unwrap();
        assert_eq!(rebuilt.indexed, 1);
        let (m, _) = manifest::load(&*b.store, "docs").await.unwrap();
        assert_eq!(m.named_indexes["title"][id].generation, 2);
        let inspected = itzma_core::inspect::report(&*b.store, "docs")
            .await
            .unwrap();
        assert!(inspected.problems.is_empty(), "{:?}", inspected.problems);
    }
}

#[tokio::test]
async fn two_fields_indexed_back_to_back_never_reuse_a_generation() {
    let store = common::memory();
    let ns = built(store.clone()).await;
    ns.index(&every("title")).await.unwrap();
    ns.index(&every("body")).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(0))
        .await
        .unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    let id = m.live_segments[0].clone();
    let gens = [
        m.named_indexes["title"][&id].generation,
        m.named_indexes["body"][&id].generation,
        m.indexes[&id].generation,
    ];
    assert_eq!(gens, [1, 2, 3]);
    assert_eq!(mark(&*store, &id).await, 3);
    ns.index(&every("title").rebuild(true)).await.unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    assert_eq!(m.named_indexes["title"][&id].generation, 4);
    assert_eq!(mark(&*store, &id).await, 4);
}

#[tokio::test]
async fn the_mark_is_never_lowered_when_gc_collects_the_highest_object() {
    let store = common::memory();
    let ns = built(store.clone()).await;
    ns.index(&every("title")).await.unwrap();
    ns.index(&every("title").rebuild(true)).await.unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    let id = m.live_segments[0].clone();
    assert_eq!(mark(&*store, &id).await, 2);
    // Another field's build must start above the mark, whatever gc removed.
    ns.gc(&NOW).await.unwrap();
    ns.index(&every("body")).await.unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    assert_eq!(m.named_indexes["body"][&id].generation, 3);
}

#[tokio::test]
async fn an_unknown_field_is_invalid_before_any_storage_call() {
    let faulty = FaultyStore::new(common::memory());
    let store: Arc<dyn ObjectStore> = faulty.clone();
    let ns = built(store).await;
    faulty.reset_ops();
    let err = ns.index(&every("nope")).await.unwrap_err();
    assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
    assert_eq!(faulty.ops(), 0);
}

#[tokio::test]
async fn a_segment_with_no_vector_for_the_field_builds_nothing() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut docs = batch(0, 10);
    docs.iter_mut().for_each(|d| {
        d.named.remove("body");
    });
    ns.upsert(docs).await.unwrap();
    ns.compact(&MANY).await.unwrap();
    let report = ns.index(&every("body")).await.unwrap();
    assert_eq!((report.indexed, report.skipped_small), (0, 1));
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    assert!(m.named_indexes.is_empty());
    assert!(!keys(&*store).await.iter().any(|k| k.contains("vindex-")));
}

#[tokio::test]
async fn hnsw_builds_over_the_present_rows_of_a_sparse_field() {
    let store = common::memory();
    let ns = built(store.clone()).await;
    let report = ns
        .index(&every("body").kind(IndexKind::Hnsw))
        .await
        .unwrap();
    assert_eq!(report.indexed, 1);
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    assert_eq!(
        m.named_indexes["body"].values().next().unwrap().kind,
        "hnsw"
    );
}

#[tokio::test]
async fn a_merge_prunes_the_named_indexes_of_the_segments_it_retires() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    for (from, to) in [(0, 20), (20, 40)] {
        ns.upsert(batch(from, to)).await.unwrap();
        ns.compact(&MANY).await.unwrap();
    }
    ns.index(&every("title")).await.unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    assert_eq!(m.named_indexes["title"].len(), 2);
    ns.compact(&TIGHT).await.unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    assert!(m.named_indexes.is_empty(), "{:?}", m.named_indexes);
}

#[tokio::test]
async fn gc_collects_a_stale_named_index_and_keeps_the_live_one_and_inspect_agrees() {
    let store = common::memory();
    let ns = built(store.clone()).await;
    ns.index(&every("title")).await.unwrap();
    ns.index(&every("title").rebuild(true)).await.unwrap();
    let before = itzma_core::inspect::report(&*store, "docs").await.unwrap();
    assert!(before.problems.is_empty(), "{:?}", before.problems);
    assert_eq!(
        before.segments[0].stray_named_indexes,
        [("title".to_owned(), 1)]
    );
    assert_eq!(before.segments[0].named_indexes[0].generation, 2);
    let report = ns.gc(&NOW).await.unwrap();
    assert_eq!(report.indexes_deleted, 1);
    let all = keys(&*store).await;
    assert!(
        !all.iter().any(|k| k.ends_with("/vindex-title-1.bin")),
        "{all:?}"
    );
    assert!(all.iter().any(|k| k.ends_with("/vindex-title-2.bin")));
    let after = itzma_core::inspect::report(&*store, "docs").await.unwrap();
    assert!(after.segments[0].stray_named_indexes.is_empty());
}

#[tokio::test]
async fn inspect_reports_a_named_index_the_store_lost() {
    let store = common::memory();
    let ns = built(store.clone()).await;
    ns.index(&every("title")).await.unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    let path = format!("docs/segments/{}/vindex-title-1.bin", m.live_segments[0]);
    store.delete(&path.as_str().into()).await.unwrap();
    let report = itzma_core::inspect::report(&*store, "docs").await.unwrap();
    assert!(
        report.problems.iter().any(|p| p.contains("title")),
        "{:?}",
        report.problems
    );
}

/// A sidecar the manifest's digests name but the store lost is damage, not
/// "no vectors here": an index build refuses instead of skipping the segment.
#[tokio::test]
async fn indexing_a_field_whose_recorded_sidecar_is_gone_is_corrupt_segment() {
    let store = common::memory();
    let ns = built(store.clone()).await;
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    let path = format!("docs/segments/{}/vec-title.bin", m.live_segments[0]);
    store.delete(&path.as_str().into()).await.unwrap();
    let err = ns.index(&every("title")).await.unwrap_err();
    assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err:?}");
}

/// `open` checks the field rules again: a manifest from another writer with a
/// field name the rules refuse, or too many fields, is not taken on trust.
#[tokio::test]
async fn open_refuses_a_stored_schema_whose_vector_fields_break_the_rules() {
    for bad in [
        Schema::new(2, Metric::L2)
            .with_attrs(AttrSchema::new().field("tag", AttrType::Text))
            .with_vector_field("a/b", VectorField::new(2, Metric::L2)),
        Schema::new(2, Metric::L2)
            .with_attrs(AttrSchema::new().field("tag", AttrType::Text))
            .with_vector_field("dash-ed", VectorField::new(2, Metric::L2)),
        Schema::new(2, Metric::L2)
            .with_attrs(AttrSchema::new().field("tag", AttrType::Text))
            .with_vector_field("zero", VectorField::new(0, Metric::L2)),
    ] {
        let store = common::memory();
        manifest::create(&*store, "docs", &manifest::Manifest::new(bad))
            .await
            .unwrap();
        let err = Namespace::open(store, "docs").await.err().unwrap();
        assert!(matches!(err, ItzmaError::CorruptManifest(_)), "{err:?}");
    }
}
