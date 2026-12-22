//! One snapshot through retrieval and hydration: a write,
//! or a merge and a collection, landing between candidate retrieval and the
//! attribute fetch is either wholly in the answer or wholly out.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use common::cas_backends;
use common::faulty::FaultyStore;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::search::distance;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, GcOptions, IndexOptions, IndexSparseOptions,
    Metric, Namespace, Schema, SearchRequest, TraceLevel,
};
use object_store::ObjectStore;

const DIM: usize = 8;
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().field("v", AttrType::Text))
}

fn version(tag: &str, x: f32) -> Document {
    Document {
        id: "sku-7".into(),
        vector: vec![x; DIM],
        attrs: Some(serde_json::json!({ "v": tag })),
        sparse: Some(vec![(1, if tag == "a" { 2.0 } else { 3.0 })]),
        payload: None,
        named: Default::default(),
    }
}

fn va() -> Document {
    version("a", 0.01)
}

fn vb() -> Document {
    version("b", 0.02)
}

fn fillers() -> Vec<Document> {
    (0..300)
        .map(|i| Document {
            id: format!("f-{i:04}"),
            vector: vec![0.5 + i as f32 * 0.001; DIM],
            attrs: Some(serde_json::json!({ "v": "f" })),
            sparse: Some(vec![(2, 1.0), (1, 0.01)]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}

/// A namespace whose one segment holds version A of "sku-7", indexed dense and
/// sparse, opened over a `FaultyStore` so a test can act mid-query.
async fn setup(store: Arc<dyn ObjectStore>) -> (Namespace, Arc<FaultyStore>) {
    let writer = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut all = fillers();
    all.push(va());
    writer.upsert(all).await.unwrap();
    writer.compact(&TIGHT).await.unwrap();
    writer
        .index(&IndexOptions::default().min_rows(0))
        .await
        .unwrap();
    writer
        .index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    let faulty = FaultyStore::new(store);
    let ns = Namespace::open(faulty.clone() as Arc<dyn ObjectStore>, "docs")
        .await
        .unwrap();
    (ns, faulty)
}

/// What another process does under the query: write version B, and with
/// `merge` also fold it into a merged segment and collect the old one.
async fn act(store: Arc<dyn ObjectStore>, merge: bool, fired: Arc<AtomicBool>) {
    fired.store(true, Ordering::SeqCst);
    let other = Namespace::open(store, "docs").await.unwrap();
    other.upsert(vec![vb()]).await.unwrap();
    if merge {
        other.compact(&TIGHT).await.unwrap();
        other
            .gc(&GcOptions {
                min_age: std::time::Duration::ZERO,
                ..GcOptions::default()
            })
            .await
            .unwrap();
    }
}

/// The hit for "sku-7" is one version through and through: its distance and
/// its attributes agree, and version B only shows if the snapshot includes it.
fn assert_one_version(
    response: &itzma_core::SearchResponse,
    query: &[f32],
    dense: bool,
    what: &str,
) {
    let hit = response
        .hits
        .iter()
        .find(|h| h.id == "sku-7")
        .expect("sku-7 ranked");
    let tag = hit.attrs.as_ref().unwrap()["v"]
        .as_str()
        .unwrap()
        .to_string();
    let doc = if tag == "a" { va() } else { vb() };
    let expected = if dense {
        distance(Metric::L2, query, &doc.vector)
    } else {
        -doc.sparse.unwrap()[0].1
    };
    assert_eq!(
        (-hit.score.unwrap()).to_bits(),
        expected.to_bits(),
        "{what}: version {tag}"
    );
    if tag == "b" {
        assert!(
            response.snapshot.seq >= 2,
            "{what}: B ranked but not in the snapshot"
        );
    }
}

fn requests() -> Vec<(SearchRequest, bool, &'static str)> {
    let query = vec![0.0; DIM];
    vec![
        (SearchRequest::dense(query, 3), true, "index-"),
        (
            SearchRequest::sparse(vec![(1, 1.0)], 3),
            false,
            "sparse-idx-",
        ),
    ]
}

#[tokio::test]
async fn a_write_between_retrieval_and_hydration_is_not_mixed_in() {
    for (request, dense, needle) in requests() {
        for backend in cas_backends() {
            let (ns, faulty) = setup(backend.store.clone()).await;
            let fired = Arc::new(AtomicBool::new(false));
            faulty.before_get(needle, act(backend.store.clone(), false, fired.clone()));
            let response = ns.search(&request).await.unwrap();
            assert!(
                fired.load(Ordering::SeqCst),
                "{}: the hook never ran",
                backend.name
            );
            assert_one_version(&response, &[0.0; DIM], dense, backend.name);
        }
    }
}

#[tokio::test]
async fn a_merge_and_gc_between_retrieval_and_hydration_replan_the_whole_request() {
    for (request, dense, needle) in requests() {
        for backend in cas_backends() {
            let (ns, faulty) = setup(backend.store.clone()).await;
            let fired = Arc::new(AtomicBool::new(false));
            faulty.before_get(needle, act(backend.store.clone(), true, fired.clone()));
            let response = ns
                .search(&request.clone().trace(TraceLevel::Counts))
                .await
                .unwrap();
            assert!(
                fired.load(Ordering::SeqCst),
                "{}: the hook never ran",
                backend.name
            );
            assert_one_version(&response, &[0.0; DIM], dense, backend.name);
            let trace = response.trace.as_ref().expect("a trace when asked");
            assert_eq!(trace.attempts, 2, "{}: one replan", backend.name);
            assert_eq!(trace.snapshot, response.snapshot, "{}", backend.name);
            let sku = response.hits.iter().find(|h| h.id == "sku-7").unwrap();
            assert_eq!(
                sku.attrs,
                vb().attrs,
                "{}: the replan ranks version B",
                backend.name
            );
            let fresh = ns.search(&request).await.unwrap();
            assert_eq!(
                response.hits, fresh.hits,
                "{}: the replanned answer",
                backend.name
            );
        }
    }
}

/// A search for no hits still names its state; when the tail it reads for
/// that is folded and fenced under it, it replans like any search, instead of
/// failing on the fence.
#[tokio::test]
async fn a_search_for_no_hits_replans_over_a_fenced_tail() {
    for backend in cas_backends() {
        let (ns, faulty) = setup(backend.store.clone()).await;
        ns.upsert(vec![vb()]).await.unwrap();
        let store = backend.store.clone();
        faulty.before_get("wal/00000000000000000002", async move {
            let other = Namespace::open(store, "docs").await.unwrap();
            other.compact(&TIGHT).await.unwrap();
            other
                .gc(&GcOptions {
                    min_age: std::time::Duration::ZERO,
                    fence_wal: true,
                    ..GcOptions::default()
                })
                .await
                .unwrap();
        });
        let response = ns
            .search(&SearchRequest::dense(vec![0.0; DIM], 0))
            .await
            .unwrap_or_else(|e| panic!("{}: {e}", backend.name));
        assert!(response.hits.is_empty());
        assert_eq!(
            response.snapshot.seq, 2,
            "{}: the replanned state",
            backend.name
        );
    }
}
