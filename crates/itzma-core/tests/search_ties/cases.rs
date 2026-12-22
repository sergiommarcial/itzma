//! The tie cases both tie-test binaries run, each under its own pool sizes
//! (`configure_cpu` is once per process).

use std::sync::Arc;

use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::{
    CompactionOptions, DenseSource, Document, IndexKind, IndexOptions, IndexSparseOptions, Metric,
    Namespace, Schema, SearchHit, SearchRequest, SourceSpec,
};
use object_store::ObjectStore;

use crate::common::{self, Lcg};

pub const DIM: usize = 16;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
/// Segments with fewer rows stay unindexed.
const MIN_ROWS: usize = 100;

fn tied(id: &str) -> Document {
    Document {
        id: id.into(),
        vector: vec![1.0; DIM],
        attrs: None,
        sparse: Some(vec![(7, 1.0)]),
        payload: None,
        named: Default::default(),
    }
}

fn fillers(rng: &mut Lcg, prefix: &str, n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| Document {
            id: format!("{prefix}-{i:04}"),
            vector: (0..DIM).map(|_| 3.0 + rng.next_f32()).collect(),
            attrs: None,
            sparse: Some(vec![(7, 0.25 + rng.next_f32().abs() * 0.5), (9, 1.0)]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}

fn batch(rng: &mut Lcg, prefix: &str, n: usize, ties: &[&str]) -> Vec<Document> {
    let mut docs = fillers(rng, prefix, n);
    docs.extend(ties.iter().map(|id| tied(id)));
    docs
}

/// The eight tied ids spread over every kind of source: a version 2
/// segment, an unindexed version 3 one, SQ8 with one and with four
/// partitions, HNSW, sparse indexed and not, and the tail. Inserted out of
/// id order.
pub async fn every_source(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store.clone(), "docs", Schema::new(DIM, Metric::L2))
        .await
        .unwrap();
    let mut rng = Lcg(42);
    ns.upsert(batch(&mut rng, "v2", 20, &["t5"])).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    common::set_segment_format(&*store, 3).await;
    let ns = reopened(ns, &store).await;
    ns.upsert(batch(&mut rng, "flat", 20, &["t3"]))
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.upsert(batch(&mut rng, "one", 200, &["t0"]))
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(
        &IndexOptions::default()
            .min_rows(MIN_ROWS)
            .kind(IndexKind::Sq8)
            .nlist(Some(1)),
    )
    .await
    .unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    ns.upsert(batch(&mut rng, "four", 200, &["t6"]))
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(
        &IndexOptions::default()
            .min_rows(MIN_ROWS)
            .kind(IndexKind::Sq8)
            .nlist(Some(4)),
    )
    .await
    .unwrap();
    ns.upsert(batch(&mut rng, "hnsw", 200, &["t2"]))
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(
        &IndexOptions::default()
            .min_rows(MIN_ROWS)
            .kind(IndexKind::Hnsw),
    )
    .await
    .unwrap();
    ns.upsert(batch(&mut rng, "tail", 10, &["t7", "t1", "t4"]))
        .await
        .unwrap();
    assert_eq!(
        common::live_segment_versions(&*store).await,
        vec![2, 3, 3, 3, 3]
    );
    ns
}

async fn reopened(ns: Namespace, store: &Arc<dyn ObjectStore>) -> Namespace {
    drop(ns);
    Namespace::open(store.clone(), "docs").await.unwrap()
}

fn ids(hits: &[SearchHit]) -> Vec<&str> {
    hits.iter().map(|h| h.id.as_str()).collect()
}

const TIES: [&str; 8] = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"];

/// Every path, dense and sparse, at three depths: the tied hits come first,
/// in id order.
pub async fn ties_come_back_in_id_order_on_every_path() {
    for backend in common::cas_backends() {
        let ns = every_source(backend.store.clone()).await;
        for top_k in [3, 8, 20] {
            let dense = SearchRequest::dense(vec![1.0; DIM], top_k);
            let with = |source: DenseSource| {
                let mut request = dense.clone();
                request.sources[0] = SourceSpec::Dense(source);
                request
            };
            let every_row = with(DenseSource::new(vec![1.0; DIM]).rerank(None));
            let exact = with(DenseSource::new(vec![1.0; DIM]).exact(true));
            let sparse = SearchRequest::sparse(vec![(7, 1.0)], top_k);

            let paths = [
                ("dense", dense.clone()),
                ("dense, every row proposed", every_row),
                ("dense exact", exact),
                ("dense exhaustive", dense.exhaustive(true)),
                ("sparse", sparse.clone()),
                ("sparse exhaustive", sparse.exhaustive(true)),
            ];
            for (path, request) in paths {
                let hits = ns
                    .search(&request)
                    .await
                    .unwrap_or_else(|e| panic!("{}: {path}, top_k {top_k}: {e}", backend.name))
                    .hits;
                let want = &TIES[..top_k.min(TIES.len())];
                assert_eq!(
                    &ids(&hits)[..want.len()],
                    want,
                    "{}: {path}, top_k {top_k}",
                    backend.name
                );
                assert_eq!(hits.len(), top_k, "{}: {path}, top_k {top_k}", backend.name);
            }
        }
    }
}

/// Ties split between an indexed segment and the tail are cut by id at the
/// page edge, not by source.
pub async fn a_tie_at_the_page_edge_cuts_by_id_across_sources() {
    for backend in common::cas_backends() {
        let ns = Namespace::create(backend.store.clone(), "docs", Schema::new(DIM, Metric::L2))
            .await
            .unwrap();
        let mut rng = Lcg(43);
        ns.upsert(batch(&mut rng, "seg", 200, &["t6", "t0", "t4"]))
            .await
            .unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index(&IndexOptions::default().min_rows(MIN_ROWS))
            .await
            .unwrap();
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();
        ns.upsert(batch(&mut rng, "tail", 10, &["t3", "t2", "t1"]))
            .await
            .unwrap();
        for request in [
            SearchRequest::dense(vec![1.0; DIM], 3),
            SearchRequest::sparse(vec![(7, 1.0)], 3),
        ] {
            for exhaustive in [false, true] {
                let hits = ns
                    .search(&request.clone().exhaustive(exhaustive))
                    .await
                    .unwrap()
                    .hits;
                assert_eq!(
                    ids(&hits),
                    ["t0", "t1", "t2"],
                    "{}: {request:?}",
                    backend.name
                );
            }
        }
    }
}

/// Pages of three over seven tied records, across a segment with
/// an index and the tail, give the ties in id order with none repeated or
/// skipped at a page edge.
pub async fn a_tie_at_a_cursor_edge_pages_by_id_across_sources() {
    for backend in common::cas_backends() {
        let ns = Namespace::create(backend.store.clone(), "docs", Schema::new(DIM, Metric::L2))
            .await
            .unwrap();
        let mut rng = Lcg(43);
        ns.upsert(batch(&mut rng, "seg", 200, &["t6", "t0", "t4"]))
            .await
            .unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index(&IndexOptions::default().min_rows(MIN_ROWS))
            .await
            .unwrap();
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();
        ns.upsert(batch(&mut rng, "tail", 10, &["t3", "t2", "t1", "t5"]))
            .await
            .unwrap();
        for request in [
            SearchRequest::dense(vec![1.0; DIM], 3),
            SearchRequest::sparse(vec![(7, 1.0)], 3),
        ] {
            for exhaustive in [false, true] {
                let request = request.clone().exhaustive(exhaustive);
                let mut at = request.clone();
                let mut got: Vec<String> = Vec::new();
                for _ in 0..3 {
                    let response = ns.search(&at).await.unwrap();
                    got.extend(response.hits.iter().map(|h| h.id.clone()));
                    at = request.clone().cursor(response.next);
                }
                assert_eq!(
                    &got[..7],
                    ["t0", "t1", "t2", "t3", "t4", "t5", "t6"],
                    "{}: {request:?}",
                    backend.name
                );
            }
        }
    }
}
