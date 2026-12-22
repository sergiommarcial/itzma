//! `Namespace::search`: the same answers as `query_with` and
//! `query_sparse`, a snapshot on every response.

mod common;

use common::{Lcg, backends, cas_backends};
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::manifest;
use itzma_core::predicate::TextCompare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, IndexKind, IndexOptions, IndexSparseOptions,
    ItzmaError, Metric, Namespace, Predicate, QueryOptions, Schema, SearchRequest, Snapshot,
    SparseQueryOptions,
};
use object_store::{ObjectStore, ObjectStoreExt};
use std::sync::Arc;

const DIM: usize = 8;

/// A search's hits as the engines' [`Hit`](itzma_core::Hit)s: the distance is
/// the negated score.
fn engine_hits(hits: Vec<itzma_core::SearchHit>) -> Vec<itzma_core::Hit> {
    hits.into_iter()
        .map(|h| itzma_core::Hit {
            id: h.id,
            distance: -h.score.unwrap(),
            attrs: h.attrs,
        })
        .collect()
}

const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().field("tag", AttrType::Text))
}

/// `n` documents with ids `<prefix>-<i>`, a sparse vector each and a tag
/// that is "even" or "odd".
fn docs(rng: &mut Lcg, prefix: &str, n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| Document {
            id: format!("{prefix}-{i:04}"),
            vector: (0..DIM).map(|_| rng.next_f32()).collect(),
            attrs: Some(serde_json::json!({ "tag": if i % 2 == 0 { "even" } else { "odd" } })),
            sparse: Some(vec![((i % 7) as u32, 1.0), (7 + (i % 5) as u32, 0.5)]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}

fn even() -> Option<Predicate> {
    Some(Predicate::Text {
        field: "tag".into(),
        op: TextCompare::Eq,
        value: "even".into(),
    })
}

/// Every answer `search` gives equals the old call's, dense and sparse,
/// filtered or not.
async fn assert_search_agrees(ns: &Namespace, rng: &mut Lcg, stage: &str) {
    for filter in [None, even()] {
        let query: Vec<f32> = (0..DIM).map(|_| rng.next_f32()).collect();
        let old = ns
            .query_with(&query, 10, &QueryOptions::default().filter(filter.clone()))
            .await
            .unwrap();
        let new = ns
            .search(&SearchRequest::dense(query, 10).filter(filter.clone()))
            .await
            .unwrap();
        let new: Vec<itzma_core::Hit> = engine_hits(new.hits);
        assert_eq!(new, old, "{stage}: dense, filter {filter:?}");

        let sparse = vec![(3, 1.0), (8, 2.0), (3, 3.0)];
        let old = ns
            .query_sparse(
                &sparse,
                10,
                &SparseQueryOptions::default().filter(filter.clone()),
            )
            .await
            .unwrap();
        let new = ns
            .search(&SearchRequest::sparse(sparse, 10).filter(filter.clone()))
            .await
            .unwrap();
        let new: Vec<itzma_core::Hit> = engine_hits(new.hits);
        assert_eq!(new, old, "{stage}: sparse, filter {filter:?}");
    }
}

#[tokio::test]
async fn search_answers_what_query_with_answers() {
    for backend in cas_backends() {
        let ns = Namespace::create(backend.store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut rng = Lcg(7);
        ns.upsert(docs(&mut rng, "a", 300)).await.unwrap();
        assert_search_agrees(&ns, &mut rng, "tail only").await;
        ns.compact(&TIGHT).await.unwrap();
        assert_search_agrees(&ns, &mut rng, "one fold").await;
        ns.upsert(docs(&mut rng, "b", 300)).await.unwrap();
        ns.compact(&CompactionOptions {
            max_segments: 64,
            ..TIGHT
        })
        .await
        .unwrap();
        ns.upsert(docs(&mut rng, "a", 50)).await.unwrap();
        assert_search_agrees(&ns, &mut rng, "two segments and a tail").await;
        ns.compact(&TIGHT).await.unwrap();
        assert_search_agrees(&ns, &mut rng, "merged").await;
        ns.index(&IndexOptions::default().min_rows(0))
            .await
            .unwrap();
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();
        assert_search_agrees(&ns, &mut rng, "sq8 and sparse indexes").await;
        ns.index(
            &IndexOptions::default()
                .min_rows(0)
                .kind(IndexKind::Hnsw)
                .rebuild(true),
        )
        .await
        .unwrap();
        ns.upsert(docs(&mut rng, "b", 40)).await.unwrap();
        assert_search_agrees(&ns, &mut rng, "hnsw and a tail").await;
    }
}

#[tokio::test]
async fn the_snapshot_names_what_was_read() {
    for backend in cas_backends() {
        let store = backend.store.clone();
        let ns = Namespace::create(store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut rng = Lcg(1);
        for prefix in ["a", "b", "c"] {
            ns.upsert(docs(&mut rng, prefix, 5)).await.unwrap();
        }
        ns.compact(&TIGHT).await.unwrap();
        let generation = manifest::load(&*store, "docs").await.unwrap().0.generation;
        let query = vec![0.0; DIM];
        let first = ns
            .search(&SearchRequest::dense(query.clone(), 3))
            .await
            .unwrap();
        assert_eq!(
            first.snapshot,
            Snapshot { generation, seq: 3 },
            "{}",
            backend.name
        );
        ns.upsert(docs(&mut rng, "d", 5)).await.unwrap();
        let second = ns.search(&SearchRequest::dense(query, 3)).await.unwrap();
        assert_eq!(
            second.snapshot,
            Snapshot { generation, seq: 4 },
            "{}",
            backend.name
        );
    }
}

#[tokio::test]
async fn an_empty_namespace_answers_with_a_snapshot() {
    for backend in backends() {
        let ns = Namespace::create(backend.store.clone(), "docs", schema())
            .await
            .unwrap();
        for exhaustive in [false, true] {
            let request = SearchRequest::dense(vec![0.0; DIM], 10).exhaustive(exhaustive);
            let empty = ns.search(&request).await.unwrap();
            assert!(empty.hits.is_empty(), "{}", backend.name);
            assert_eq!(
                empty.snapshot,
                Snapshot {
                    generation: 1,
                    seq: 0
                },
                "{}",
                backend.name
            );
        }

        let mut rng = Lcg(3);
        ns.upsert(docs(&mut rng, "a", 20)).await.unwrap();
        let ten = ns
            .search(&SearchRequest::dense(vec![0.0; DIM], 10))
            .await
            .unwrap();
        for exhaustive in [false, true] {
            let request = SearchRequest::dense(vec![0.0; DIM], 0).exhaustive(exhaustive);
            let none = ns.search(&request).await.unwrap();
            assert!(none.hits.is_empty(), "{}", backend.name);
            assert_eq!(
                none.snapshot, ten.snapshot,
                "{}: exhaustive {exhaustive}",
                backend.name
            );
        }
    }
}

#[tokio::test]
async fn search_futures_are_send() {
    let store: Arc<dyn ObjectStore> = common::memory();
    let ns = Arc::new(Namespace::create(store, "docs", schema()).await.unwrap());
    let mut rng = Lcg(6);
    ns.upsert(docs(&mut rng, "a", 20)).await.unwrap();
    let request = SearchRequest::dense(vec![0.0; DIM], 3);
    let spawned = tokio::spawn({
        let ns = Arc::clone(&ns);
        async move { ns.search(&request).await }
    });
    assert_eq!(spawned.await.unwrap().unwrap().hits.len(), 3);
}

/// The exhaustive answer equals the exact path's (dense, bit for bit) and
/// the sparse engine's (same ids, same distances within float noise, since an
/// indexed sparse source sums in posting order).
async fn assert_exhaustive_agrees(ns: &Namespace, rng: &mut Lcg, stage: &str) {
    for filter in [None, even()] {
        let query: Vec<f32> = (0..DIM).map(|_| rng.next_f32()).collect();
        let exact = ns
            .query_with(
                &query,
                10,
                &QueryOptions::default().exact(true).filter(filter.clone()),
            )
            .await
            .unwrap();
        let oracle = ns
            .search(
                &SearchRequest::dense(query, 10)
                    .filter(filter.clone())
                    .exhaustive(true),
            )
            .await
            .unwrap();
        let ids = |hits: &[itzma_core::Hit]| hits.iter().map(|h| h.id.clone()).collect::<Vec<_>>();
        let oracle_hits: Vec<itzma_core::Hit> = engine_hits(oracle.hits);
        assert_eq!(
            ids(&oracle_hits),
            ids(&exact),
            "{stage}: dense ids, filter {filter:?}"
        );
        for (a, b) in oracle_hits.iter().zip(&exact) {
            assert_eq!(
                a.distance.to_bits(),
                b.distance.to_bits(),
                "{stage}: {}",
                a.id
            );
            assert_eq!(a.attrs, b.attrs, "{stage}: {}", a.id);
        }

        let sparse = vec![(3, 1.0), (8, 2.0), (3, 3.0)];
        let engine = ns
            .query_sparse(
                &sparse,
                10,
                &SparseQueryOptions::default().filter(filter.clone()),
            )
            .await
            .unwrap();
        let oracle = ns
            .search(
                &SearchRequest::sparse(sparse, 10)
                    .filter(filter.clone())
                    .exhaustive(true),
            )
            .await
            .unwrap();
        let oracle_hits: Vec<itzma_core::Hit> = engine_hits(oracle.hits);
        assert_eq!(
            ids(&oracle_hits),
            ids(&engine),
            "{stage}: sparse ids, filter {filter:?}"
        );
        for (a, b) in oracle_hits.iter().zip(&engine) {
            assert!((a.distance - b.distance).abs() <= 1e-5, "{stage}: {}", a.id);
            assert_eq!(a.attrs, b.attrs, "{stage}: {}", a.id);
        }
    }
}

#[tokio::test]
async fn exhaustive_agrees_with_exact_at_every_stage() {
    for backend in cas_backends() {
        let ns = Namespace::create(backend.store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut rng = Lcg(11);
        ns.upsert(docs(&mut rng, "a", 300)).await.unwrap();
        assert_exhaustive_agrees(&ns, &mut rng, "tail only").await;
        ns.compact(&TIGHT).await.unwrap();
        ns.upsert(docs(&mut rng, "b", 300)).await.unwrap();
        ns.compact(&CompactionOptions {
            max_segments: 64,
            ..TIGHT
        })
        .await
        .unwrap();
        ns.upsert(docs(&mut rng, "a", 50)).await.unwrap();
        ns.delete(vec!["b-0001".into(), "a-0002".into()])
            .await
            .unwrap();
        assert_exhaustive_agrees(&ns, &mut rng, "two segments, a tail and deletes").await;
        ns.index(&IndexOptions::default().min_rows(0))
            .await
            .unwrap();
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();
        assert_exhaustive_agrees(&ns, &mut rng, "indexed").await;
        ns.compact(&TIGHT).await.unwrap();
        assert_exhaustive_agrees(&ns, &mut rng, "merged").await;
    }
}

/// A namespace of one indexed segment, and the path of its index object.
async fn indexed(store: Arc<dyn ObjectStore>) -> (Namespace, object_store::path::Path) {
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut rng = Lcg(12);
    ns.upsert(docs(&mut rng, "a", 300)).await.unwrap();
    ns.compact(&TIGHT).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(0))
        .await
        .unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    let (id, entry) = m.indexes.iter().next().unwrap();
    let path = object_store::path::Path::from(format!(
        "docs/segments/{id}/index-{}.bin",
        entry.generation
    ));
    (ns, path)
}

#[tokio::test]
async fn exhaustive_ignores_a_damaged_index() {
    for backend in cas_backends() {
        let (ns, index) = indexed(backend.store.clone()).await;
        let request = SearchRequest::dense(vec![0.1; DIM], 5);
        let before = ns.search(&request).await.unwrap();
        backend
            .store
            .put(&index, bytes::Bytes::from_static(b"not an index").into())
            .await
            .unwrap();
        let normal = ns.search(&request).await;
        assert!(
            matches!(normal, Err(ItzmaError::CorruptIndex { .. })),
            "{normal:?}"
        );
        let oracle = ns.search(&request.clone().exhaustive(true)).await.unwrap();
        assert_eq!(oracle.hits, before.hits, "{}", backend.name);
    }
}

#[tokio::test]
async fn exhaustive_reads_no_index_object() {
    let counting = Arc::new(common::counting::CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let (ns, _) = indexed(store).await;
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    counting.reset();
    ns.search(
        &SearchRequest::dense(vec![0.1; DIM], 5)
            .filter(even())
            .exhaustive(true),
    )
    .await
    .unwrap();
    ns.search(&SearchRequest::sparse(vec![(3, 1.0)], 5).exhaustive(true))
        .await
        .unwrap();
    let paths = counting.paths();
    assert!(!paths.is_empty());
    for path in paths {
        for index in ["index-", "ivf-", "sparse-idx-", "attr-idx-"] {
            assert!(!path.contains(index), "exhaustive read {path}");
        }
    }
}

#[tokio::test]
async fn exhaustive_is_refused_over_the_read_budget() {
    // Several 1,024-row slices, and a budget each slice fits in but the
    // whole namespace does not. A scan renews its budget per slice and would
    // read it all; the exhaustive search keeps one budget and is refused.
    for backend in cas_backends() {
        let store = backend.store.clone();
        let ns = Namespace::create(store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut rng = Lcg(15);
        ns.upsert(docs(&mut rng, "a", 4_000)).await.unwrap();
        ns.compact(&TIGHT).await.unwrap();
        let prefix = object_store::path::Path::from("docs/segments");
        let stored: u64 = {
            use futures::TryStreamExt;
            store
                .list(Some(&prefix))
                .try_fold(0, |n, meta| async move { Ok(n + meta.size) })
                .await
                .unwrap()
        };
        let request = SearchRequest::dense(vec![0.1; DIM], 5).exhaustive(true);
        let tight = ns.with_read_budget(stored * 3 / 4);
        let refused = tight.search(&request).await;
        assert!(
            matches!(refused, Err(ItzmaError::ReadBudgetExceeded { .. })),
            "{}: {refused:?}",
            backend.name
        );
        let roomy = tight.with_read_budget(stored * 4);
        assert_eq!(roomy.search(&request).await.unwrap().hits.len(), 5);
    }
}

#[tokio::test]
async fn exhaustive_reads_the_same_snapshot() {
    for backend in cas_backends() {
        let (ns, _) = indexed(backend.store.clone()).await;
        let mut rng = Lcg(13);
        ns.upsert(docs(&mut rng, "b", 10)).await.unwrap();
        let request = SearchRequest::dense(vec![0.1; DIM], 5);
        let normal = ns.search(&request).await.unwrap();
        let oracle = ns.search(&request.clone().exhaustive(true)).await.unwrap();
        assert_eq!(oracle.snapshot, normal.snapshot, "{}", backend.name);
    }
}

#[tokio::test]
async fn exhaustive_takes_any_top_k() {
    let ns = Namespace::create(common::memory(), "docs", schema())
        .await
        .unwrap();
    let mut rng = Lcg(14);
    ns.upsert(docs(&mut rng, "a", 30)).await.unwrap();
    for top_k in [usize::MAX, 1 << 40] {
        let request = SearchRequest::dense(vec![0.0; DIM], top_k).exhaustive(true);
        assert_eq!(ns.search(&request).await.unwrap().hits.len(), 30);
    }
}
