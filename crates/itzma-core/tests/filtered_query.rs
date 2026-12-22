//! Filtering vector queries: the answer equals a naive
//! filter-then-rank over the replayed writes, at every stage a namespace goes
//! through.

mod common;

use common::counting::CountingStore;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::faulty::{Fault, FaultyStore};
use common::{Lcg, cas_backends, doc, naive_top_k};
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Compare, Document, IndexOptions, IndexSparseOptions,
    ItzmaError, Metric, Namespace, Predicate, QueryOptions, Schema, SparseQueryOptions,
    SparseVector,
};
use object_store::{ObjectStore, ObjectStoreExt};
use serde_json::json;

const DIM: usize = 4;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 8,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};

fn typed() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("price", AttrType::Number)
            .field("active", AttrType::Bool),
    )
}

async fn create(store: Arc<dyn ObjectStore>) -> Namespace {
    Namespace::create(store, "docs", typed()).await.unwrap()
}

/// A document whose price is `price` and whose vector comes from `rng`.
fn item(id: &str, price: f64, rng: &mut Lcg) -> Document {
    let mut d = doc(id, &rng.vector(DIM));
    d.attrs = Some(json!({"price": price, "active": price < 5.0}));
    d
}

fn cheap() -> Predicate {
    Predicate::number("price", Compare::Lt, 3.0)
}

fn is_cheap(d: &Document) -> bool {
    d.attrs
        .as_ref()
        .and_then(|a| a["price"].as_f64())
        .is_some_and(|p| p < 3.0)
}

/// Fold writes as `upsert` does: the last write for an id wins.
fn state_of(batches: &[Vec<Document>]) -> BTreeMap<String, Document> {
    let mut state = BTreeMap::new();
    for d in batches.iter().flatten() {
        state.insert(d.id.clone(), d.clone());
    }
    state
}

fn ids(hits: &[itzma_core::Hit]) -> Vec<String> {
    hits.iter().map(|h| h.id.clone()).collect()
}

/// `ns` answers every query like a naive filter-then-rank of `state`, on the
/// flat path, through the indexes and with every row proposed.
async fn assert_matches_naive(
    ns: &Namespace,
    state: &BTreeMap<String, Document>,
    keep: fn(&Document) -> bool,
    filter: &Predicate,
) {
    let matching: Vec<Document> = state.values().filter(|d| keep(d)).cloned().collect();
    let variants = [
        QueryOptions::default(),
        QueryOptions::default().rerank(None),
        QueryOptions::default().exact(true),
    ];
    for options in variants {
        let options = options.filter(Some(filter.clone()));
        for seed in [1, 2, 3, 40] {
            for k in [1, 5, state.len() + 10] {
                let query = Lcg(seed).vector(DIM);
                let got = ids(&ns.query_with(&query, k, &options).await.unwrap());
                let want = naive_top_k(Metric::L2, &query, &matching, k);
                assert_eq!(got, want, "seed {seed}, k {k}, {options:?}");
            }
        }
    }
}

#[tokio::test]
async fn a_filtered_flat_query_returns_only_matching_documents() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut rng = Lcg(7);
        let batch: Vec<Document> = (0..40)
            .map(|i| item(&format!("d{i:03}"), f64::from(i % 10), &mut rng))
            .collect();
        ns.upsert(batch.clone()).await.unwrap();
        let state = state_of(&[batch]);
        assert_matches_naive(&ns, &state, is_cheap, &cheap()).await;
    }
}

#[tokio::test]
async fn a_predicate_that_does_not_fit_the_schema_is_refused_before_storage() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let q = [0.0; DIM];
        let unknown = Predicate::number("missing", Compare::Lt, 1.0);
        let wrong_type = Predicate::is_true("price");
        for bad in [unknown, wrong_type] {
            let options = QueryOptions::default().filter(Some(bad));
            let err = ns.query_with(&q, 3, &options).await.unwrap_err();
            assert!(
                matches!(
                    err,
                    ItzmaError::UnknownAttr { .. } | ItzmaError::AttrTypeMismatch { .. }
                ),
                "{err:?}"
            );
        }
    }
}

#[test]
fn the_filter_option_survives_a_serde_round_trip() {
    let options = QueryOptions::default().filter(Some(cheap()));
    let json = serde_json::to_string(&options).unwrap();
    let back: QueryOptions = serde_json::from_str(&json).unwrap();
    assert_eq!(back, options);
    assert_eq!(QueryOptions::default().filter, None);
}

/// Index every segment, however small.
fn every() -> IndexOptions {
    IndexOptions::default().min_rows(0)
}

/// With `raise_to_3`, the namespace moves to segment format 3
/// after its first fold, so version 2 and 3 segments are searched together.
async fn filtered_stages(raise_to_3: bool) {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut rng = Lcg(11);
        let first: Vec<Document> = (0..60)
            .map(|i| item(&format!("d{i:03}"), f64::from(i % 10), &mut rng))
            .collect();
        let mut batches = vec![first.clone()];
        ns.upsert(first).await.unwrap();

        assert_matches_naive(&ns, &state_of(&batches), is_cheap, &cheap()).await;

        ns.compact(&ROOMY).await.unwrap();
        if raise_to_3 {
            ns.upgrade_segment_format(3).await.unwrap();
        }
        assert_matches_naive(&ns, &state_of(&batches), is_cheap, &cheap()).await;

        ns.index(&every()).await.unwrap();
        assert_matches_naive(&ns, &state_of(&batches), is_cheap, &cheap()).await;

        // Overwrites move documents across the predicate in both directions:
        // d005 (price 5) becomes cheap, d001 (price 1) stops being cheap. d002
        // is deleted. All three live in the indexed segment, so the tail and the
        // shadow check decide them.
        let second = vec![
            item("d005", 1.0, &mut rng),
            item("d001", 9.0, &mut rng),
            item("n000", 0.0, &mut rng),
        ];
        ns.upsert(second.clone()).await.unwrap();
        ns.delete(vec!["d002".into()]).await.unwrap();
        batches.push(second);
        let mut state = state_of(&batches);
        state.remove("d002");
        assert_matches_naive(&ns, &state, is_cheap, &cheap()).await;

        // An unindexed segment above an indexed one, then two indexed segments
        // with a delete from the tail above them.
        ns.compact(&ROOMY).await.unwrap();
        assert_matches_naive(&ns, &state, is_cheap, &cheap()).await;
        ns.index(&every()).await.unwrap();
        assert_matches_naive(&ns, &state, is_cheap, &cheap()).await;
        ns.delete(vec!["d003".into(), "n000".into()]).await.unwrap();
        state.remove("d003");
        state.remove("n000");
        assert_matches_naive(&ns, &state, is_cheap, &cheap()).await;

        ns.compact(&TIGHT).await.unwrap();
        assert_matches_naive(&ns, &state, is_cheap, &cheap()).await;

        ns.index(&every()).await.unwrap();
        assert_matches_naive(&ns, &state, is_cheap, &cheap()).await;
        if raise_to_3 {
            let versions = common::live_segment_versions(&*backend.store).await;
            assert!(versions.contains(&3), "{versions:?}");
        }
    }
}

#[tokio::test]
async fn a_filtered_query_equals_filter_then_rank_at_every_stage() {
    filtered_stages(false).await;
}

#[tokio::test]
async fn a_filtered_query_equals_filter_then_rank_across_versions_2_and_3() {
    filtered_stages(true).await;
}

#[tokio::test]
async fn an_old_version_that_matches_does_not_resurface_when_the_new_one_does_not() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut rng = Lcg(5);
        let query = rng.vector(DIM);
        let mut near = doc("near", &query);
        near.attrs = Some(json!({"price": 1.0}));
        let mut far = doc("far", &[9.0, 9.0, 9.0, 9.0]);
        far.attrs = Some(json!({"price": 1.0}));
        ns.upsert(vec![near, far]).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index(&every()).await.unwrap();

        // The newest `near` costs 8, so it no longer matches. The indexed copy
        // that does match must stay hidden.
        let mut newer = doc("near", &query);
        newer.attrs = Some(json!({"price": 8.0}));
        ns.upsert(vec![newer]).await.unwrap();

        let options = QueryOptions::default().filter(Some(cheap()));
        let got = ids(&ns.query_with(&query, 5, &options).await.unwrap());
        assert_eq!(got, ["far"], "{}", backend.name);
    }
}

#[tokio::test]
async fn a_filter_matching_fewer_than_top_k_returns_exactly_those() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut rng = Lcg(3);
        let batch: Vec<Document> = (0..300)
            .map(|i| {
                let price = if i % 100 == 7 { 0.0 } else { 100.0 };
                item(&format!("d{i:04}"), price, &mut rng)
            })
            .collect();
        ns.upsert(batch.clone()).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index(&every()).await.unwrap();

        let query = Lcg(9).vector(DIM);
        let options = QueryOptions::default().filter(Some(cheap()));
        let got = ids(&ns.query_with(&query, 10, &options).await.unwrap());
        let matching: Vec<Document> = batch.into_iter().filter(is_cheap).collect();
        assert_eq!(got, naive_top_k(Metric::L2, &query, &matching, 10));
        assert_eq!(got.len(), 3, "{}", backend.name);
    }
}

#[tokio::test]
async fn a_filter_that_matches_nothing_gives_an_empty_answer() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut rng = Lcg(2);
        let batch = (0..50)
            .map(|i| item(&format!("d{i:02}"), 100.0, &mut rng))
            .collect();
        ns.upsert(batch).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index(&every()).await.unwrap();
        let options = QueryOptions::default().filter(Some(cheap()));
        let hits = ns.query_with(&[0.0; DIM], 5, &options).await.unwrap();
        assert!(hits.is_empty(), "{}", backend.name);
    }
}

#[tokio::test]
async fn hits_of_a_filtered_indexed_query_carry_their_attributes() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut rng = Lcg(4);
        let batch = (0..30)
            .map(|i| item(&format!("d{i:02}"), f64::from(i % 10), &mut rng))
            .collect();
        ns.upsert(batch).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index(&every()).await.unwrap();
        let options = QueryOptions::default().filter(Some(cheap()));
        let hits = ns.query_with(&[0.5; DIM], 5, &options).await.unwrap();
        assert!(!hits.is_empty());
        for hit in hits {
            let price = hit.attrs.as_ref().and_then(|a| a["price"].as_f64());
            assert!(price.is_some_and(|p| p < 3.0), "{hit:?}");
        }
    }
}

fn sdoc(id: &str, price: f64, terms: &[(u32, f32)]) -> Document {
    Document {
        id: id.into(),
        vector: vec![1.0; DIM],
        attrs: Some(json!({"price": price, "active": price < 5.0})),
        sparse: Some(terms.to_vec()),
        payload: None,
        named: Default::default(),
    }
}

/// The naive answer: every matching document sharing a term, best score
/// first, ties by id.
fn naive_sparse(state: &BTreeMap<String, Document>, query: &SparseVector, k: usize) -> Vec<String> {
    let mut scored: Vec<(f32, &str)> = state
        .values()
        .filter(|d| is_cheap(d))
        .filter_map(|d| {
            let terms = d.sparse.as_ref()?;
            let mut shared = false;
            let mut score = 0.0;
            for (qt, qw) in query {
                for (t, w) in terms {
                    if t == qt {
                        shared = true;
                        score += qw * w;
                    }
                }
            }
            shared.then_some((-score, d.id.as_str()))
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(k)
        .map(|(_, id)| id.to_string())
        .collect()
}

async fn assert_sparse_matches_naive(ns: &Namespace, state: &BTreeMap<String, Document>) {
    let options = SparseQueryOptions::default().filter(Some(cheap()));
    for query in [vec![(1, 1.0)], vec![(1, 1.0), (2, 0.5), (10, 2.0)]] {
        for k in [1, 4, state.len() + 5] {
            let got: Vec<String> = ns
                .query_sparse(&query, k, &options)
                .await
                .unwrap()
                .into_iter()
                .map(|h| h.id)
                .collect();
            assert_eq!(got, naive_sparse(state, &query, k), "k {k} {query:?}");
        }
    }
}

async fn sparse_stages(raise_to_3: bool) {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let first: Vec<Document> = (0..40u32)
            .map(|i| {
                sdoc(
                    &format!("d{i:03}"),
                    f64::from(i % 10),
                    &[(1 + i % 3, 1.0 + (i % 5) as f32), (10, 0.5)],
                )
            })
            .collect();
        let mut batches = vec![first.clone()];
        ns.upsert(first).await.unwrap();
        assert_sparse_matches_naive(&ns, &state_of(&batches)).await;

        ns.compact(&ROOMY).await.unwrap();
        if raise_to_3 {
            ns.upgrade_segment_format(3).await.unwrap();
        }
        assert_sparse_matches_naive(&ns, &state_of(&batches)).await;

        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();
        assert_sparse_matches_naive(&ns, &state_of(&batches)).await;

        let second = vec![
            sdoc("d005", 1.0, &[(1, 9.0)]),
            sdoc("d001", 9.0, &[(1, 9.0)]),
        ];
        ns.upsert(second.clone()).await.unwrap();
        ns.delete(vec!["d002".into()]).await.unwrap();
        batches.push(second);
        let mut state = state_of(&batches);
        state.remove("d002");
        assert_sparse_matches_naive(&ns, &state).await;

        // An unindexed segment above an indexed one, then two indexed segments
        // with a delete from the tail above them.
        ns.compact(&ROOMY).await.unwrap();
        assert_sparse_matches_naive(&ns, &state).await;
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();
        assert_sparse_matches_naive(&ns, &state).await;
        ns.delete(vec!["d003".into()]).await.unwrap();
        state.remove("d003");
        assert_sparse_matches_naive(&ns, &state).await;

        ns.compact(&TIGHT).await.unwrap();
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();
        assert_sparse_matches_naive(&ns, &state).await;
        if raise_to_3 {
            let versions = common::live_segment_versions(&*backend.store).await;
            assert!(versions.contains(&3), "{versions:?}");
        }
    }
}

#[tokio::test]
async fn a_filtered_sparse_query_equals_filter_then_rank_at_every_stage() {
    sparse_stages(false).await;
}

#[tokio::test]
async fn a_filtered_sparse_query_equals_filter_then_rank_across_versions_2_and_3() {
    sparse_stages(true).await;
}

#[tokio::test]
async fn a_sparse_filter_matching_few_documents_returns_exactly_those() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let batch: Vec<Document> = (0..300u32)
            .map(|i| {
                let price = if i % 100 == 7 { 0.0 } else { 100.0 };
                sdoc(&format!("d{i:04}"), price, &[(1, 1.0 + (i % 7) as f32)])
            })
            .collect();
        ns.upsert(batch).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();

        let options = SparseQueryOptions::default().filter(Some(cheap()));
        let hits = ns
            .query_sparse(&vec![(1, 1.0)], 10, &options)
            .await
            .unwrap();
        assert_eq!(hits.len(), 3, "{}", backend.name);
        for hit in hits {
            let price = hit.attrs.as_ref().and_then(|a| a["price"].as_f64());
            assert_eq!(price, Some(0.0), "{hit:?}");
        }
    }
}

#[tokio::test]
async fn a_bad_sparse_filter_is_refused_before_storage() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let options = SparseQueryOptions::default().filter(Some(Predicate::is_true("price")));
        let err = ns
            .query_sparse(&vec![(1, 1.0)], 3, &options)
            .await
            .unwrap_err();
        assert!(
            matches!(err, ItzmaError::AttrTypeMismatch { .. }),
            "{err:?}"
        );
    }
}

/// A namespace of indexed segments, dense and sparse, behind a faulty store.
async fn indexed_namespace(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = create(store).await;
    let batch: Vec<Document> = (0..200u32)
        .map(|i| {
            let mut d = sdoc(
                &format!("d{i:04}"),
                f64::from(i % 10),
                &[(1 + i % 3, 1.0 + (i % 5) as f32), (10, 0.5)],
            );
            d.vector = Lcg(u64::from(i) + 1).vector(DIM);
            d
        })
        .collect();
    ns.upsert(batch).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(&every()).await.unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    ns
}

#[tokio::test]
async fn a_fault_at_every_operation_of_a_filtered_query_is_an_error_never_a_wrong_answer() {
    let store = FaultyStore::new(common::memory());
    let ns = indexed_namespace(store.clone() as Arc<dyn ObjectStore>).await;
    let dense = QueryOptions::default().rerank(None).filter(Some(cheap()));
    let sparse = SparseQueryOptions::default().filter(Some(cheap()));
    let query = Lcg(1).vector(DIM);
    let terms: SparseVector = vec![(1, 1.0), (2, 0.5)];

    store.reset_ops();
    let want_dense = ids(&ns.query_with(&query, 5, &dense).await.unwrap());
    let dense_ops = store.ops();
    store.reset_ops();
    let want_sparse = ids(&ns.query_sparse(&terms, 5, &sparse).await.unwrap());
    let sparse_ops = store.ops();
    assert!(dense_ops > 0 && sparse_ops > 0);

    // A query never writes, so one store and namespace serve every fault.
    for fault in [Fault::Generic, Fault::LostAck] {
        for n in 0..dense_ops {
            store.fail_nth_op(n, fault);
            let outcome = ns.query_with(&query, 5, &dense).await;
            assert!(outcome.is_err(), "dense {fault:?} at op {n} of {dense_ops}");
        }
        for n in 0..sparse_ops {
            store.fail_nth_op(n, fault);
            let outcome = ns.query_sparse(&terms, 5, &sparse).await;
            assert!(
                outcome.is_err(),
                "sparse {fault:?} at op {n} of {sparse_ops}"
            );
        }
    }
    store.clear();
    assert_eq!(
        ids(&ns.query_with(&query, 5, &dense).await.unwrap()),
        want_dense
    );
    let again = ns.query_sparse(&terms, 5, &sparse).await.unwrap();
    assert_eq!(ids(&again), want_sparse);
}

#[tokio::test]
async fn a_selective_filter_over_a_small_budget_is_refused_and_a_big_one_answers() {
    let store = common::memory();
    let ns = indexed_namespace(store.clone()).await;
    let dense = QueryOptions::default()
        .rerank(None)
        .filter(Some(Predicate::number("price", Compare::Eq, 7.0)));
    let query = Lcg(1).vector(DIM);
    let want = ids(&ns.query_with(&query, 500, &dense).await.unwrap());
    assert_eq!(want.len(), 20);

    // Below some budget the scan cannot afford the ids and attributes it must
    // read. Above it the answer is the same as unbudgeted.
    let mut budget = 64;
    let mut refused = 0;
    loop {
        let small = Namespace::open(store.clone(), "docs")
            .await
            .unwrap()
            .with_read_budget(budget);
        match small.query_with(&query, 500, &dense).await {
            Err(ItzmaError::ReadBudgetExceeded { .. }) => refused += 1,
            Err(other) => panic!("budget {budget}: {other:?}"),
            Ok(hits) => {
                assert_eq!(ids(&hits), want, "budget {budget}");
                break;
            }
        }
        budget *= 2;
        assert!(budget < 1 << 30, "never fit");
    }
    assert!(refused > 0, "the first budget was already enough");
}

#[tokio::test]
async fn a_refused_filter_costs_no_storage_call() {
    let faulty = FaultyStore::new(common::memory());
    let as_store: Arc<dyn ObjectStore> = faulty.clone();
    let ns = create(as_store.clone()).await;

    let unknown = Predicate::number("missing", Compare::Lt, 1.0);
    let wrong_type = Predicate::is_true("price");
    faulty.reset_ops();
    for bad in [unknown, wrong_type] {
        let dense = QueryOptions::default().filter(Some(bad.clone()));
        assert!(ns.query_with(&[0.0; DIM], 3, &dense).await.is_err());
        let sparse = SparseQueryOptions::default().filter(Some(bad));
        assert!(ns.query_sparse(&vec![(1, 1.0)], 3, &sparse).await.is_err());
    }
    assert_eq!(faulty.ops(), 0, "no storage call for a refused filter");
}

#[tokio::test]
async fn filtered_query_futures_can_be_spawned() {
    let ns = Arc::new(indexed_namespace(common::memory()).await);
    let dense = QueryOptions::default().filter(Some(cheap()));
    let sparse = SparseQueryOptions::default().filter(Some(cheap()));

    let handle = ns.clone();
    let dense_hits = tokio::spawn(async move {
        handle
            .query_with(&Lcg(1).vector(DIM), 5, &dense)
            .await
            .unwrap()
    })
    .await
    .unwrap();
    let handle = ns.clone();
    let sparse_hits = tokio::spawn(async move {
        handle
            .query_sparse(&vec![(1, 1.0)], 5, &sparse)
            .await
            .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(dense_hits.len(), 5);
    assert_eq!(sparse_hits.len(), 5);
}

#[tokio::test]
async fn a_selective_filter_on_a_partially_probed_clustered_index_still_finds_every_match() {
    // Most matches sit in partitions the first probe never reads, so stopping at
    // "the index gave less than I asked for" would return a short answer.
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut rng = Lcg(21);
        let batch: Vec<Document> = (0..400)
            .map(|i| item(&format!("d{i:04}"), f64::from(i % 20), &mut rng))
            .collect();
        ns.upsert(batch.clone()).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index(&IndexOptions::default().min_rows(0).nlist(Some(16)))
            .await
            .unwrap();

        let only_seven = Predicate::number("price", Compare::Eq, 7.0);
        let matching: Vec<Document> = batch
            .iter()
            .filter(|d| d.attrs.as_ref().is_some_and(|a| a["price"] == 7.0))
            .cloned()
            .collect();
        assert_eq!(matching.len(), 20);
        let options = QueryOptions::default()
            .nprobe(Some(1))
            .filter(Some(only_seven));
        for seed in [1, 2, 3, 4] {
            let query = Lcg(seed).vector(DIM);
            let got = ids(&ns.query_with(&query, 15, &options).await.unwrap());
            let want = naive_top_k(Metric::L2, &query, &matching, 15);
            assert_eq!(got, want, "seed {seed}, {}", backend.name);
        }
    }
}

fn indexed_typed() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("price", AttrType::Number)
            .field("active", AttrType::Bool)
            .field("filler", AttrType::Text),
    )
}

/// Like `item`, but with a large non-indexed `filler` field, so a row's
/// attributes are heavy enough that fetching every candidate's (instead of
/// only the matching ones') makes a measurable difference in bytes read.
fn padded_item(id: &str, price: f64, rng: &mut Lcg) -> Document {
    let mut d = doc(id, &rng.vector(DIM));
    d.attrs = Some(json!({
        "price": price,
        "active": price < 5.0,
        "filler": "x".repeat(1000),
    }));
    d
}

/// `padded_item` with filler that does not compress away.
fn random_padded_item(id: &str, price: f64, rng: &mut Lcg) -> Document {
    let mut d = padded_item(id, price, rng);
    let filler: String = (0..250)
        .map(|_| format!("{:04x}", rng.below(65536)))
        .collect();
    if let Some(attrs) = d.attrs.as_mut() {
        attrs["filler"] = json!(filler);
    }
    d
}

/// Builds and compacts the same 2000-document, heavy-attrs namespace over a
/// fresh `CountingStore`, so a test can measure exactly one call's bytes. With
/// `v3` its segment is version 3, with `sparse` every document
/// carries two terms and the segment gets a sparse index.
async fn heavy_namespace(
    store: Arc<CountingStore>,
    pad: fn(&str, f64, &mut Lcg) -> Document,
    v3: bool,
    sparse: bool,
) -> Namespace {
    let ns = Namespace::create(
        store.clone() as Arc<dyn ObjectStore>,
        "docs",
        indexed_typed(),
    )
    .await
    .unwrap()
    .with_fetch_policy(itzma_core::FetchPolicy::local());
    if v3 {
        ns.upgrade_segment_format(3).await.unwrap();
    }
    let mut rng = Lcg(9);
    let docs: Vec<Document> = (0..2000u32)
        .map(|i| {
            let mut d = pad(&format!("d{i:04}"), f64::from(i % 10), &mut rng);
            if sparse {
                d.sparse = Some(vec![(1 + i % 3, 1.0 + (i % 5) as f32), (10, 0.5)]);
            }
            d
        })
        .collect();
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    // SQ8, whose partitions a filter that rules every row out never reads:
    // the default, HNSW, walks its graph whatever the filter says.
    ns.index(
        &IndexOptions::default()
            .min_rows(0)
            .kind(itzma_core::IndexKind::Sq8),
    )
    .await
    .unwrap();
    if sparse {
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .unwrap();
    }
    ns
}

/// Prices run 0 to 9, so no block of the segment can hold a price above 100:
/// the zone maps say so, and a version 3 segment must answer without reading
/// any attribute block.
#[tokio::test]
async fn a_filter_the_zone_maps_rule_out_reads_no_attribute_block() {
    let options =
        QueryOptions::default().filter(Some(Predicate::number("price", Compare::Gt, 100.0)));
    let query = Lcg(1).vector(DIM);
    let mut bytes = Vec::new();
    for v3 in [false, true] {
        let store = Arc::new(CountingStore::default());
        let ns = heavy_namespace(store.clone(), random_padded_item, v3, false).await;
        store.reset();
        assert!(ns.query_with(&query, 5, &options).await.unwrap().is_empty());
        bytes.push(store.bytes());
    }
    // 2,000 rows of about 1 KB of filler each.
    assert!(
        bytes[1] * 10 < bytes[0],
        "version 2: {} bytes, version 3: {} bytes",
        bytes[0],
        bytes[1]
    );
}

#[tokio::test]
async fn a_sparse_filter_the_zone_maps_rule_out_reads_no_attribute_block() {
    let options =
        SparseQueryOptions::default().filter(Some(Predicate::number("price", Compare::Gt, 100.0)));
    let mut bytes = Vec::new();
    for v3 in [false, true] {
        let store = Arc::new(CountingStore::default());
        let ns = heavy_namespace(store.clone(), random_padded_item, v3, true).await;
        store.reset();
        let hits = ns
            .query_sparse(&vec![(1, 1.0), (10, 1.0)], 5, &options)
            .await;
        assert!(hits.unwrap().is_empty());
        bytes.push(store.bytes());
    }
    assert!(
        bytes[1] * 10 < bytes[0],
        "version 2: {} bytes, version 3: {} bytes",
        bytes[0],
        bytes[1]
    );
}

/// An indexed segment, then an unindexed version 2 segment whose attribute
/// JSON is damaged on one row: a filtered query reads that row's attributes
/// and must fail with `CorruptSegment`, never answer.
#[tokio::test]
async fn a_filtered_query_over_damaged_attribute_json_is_corrupt_segment() {
    let store = common::memory();
    let ns = create(store.clone()).await;
    let mut rng = Lcg(3);
    let older: Vec<Document> = (0..20)
        .map(|i| item(&format!("a{i:03}"), f64::from(i % 10), &mut rng))
        .collect();
    ns.upsert(older).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(0))
        .await
        .unwrap();
    let newer: Vec<Document> = (0..5)
        .map(|i| item(&format!("b{i:03}"), 1.0, &mut rng))
        .collect();
    ns.upsert(newer).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();

    let manifest = itzma_core::manifest::load(&*store, "docs").await.unwrap().0;
    assert_eq!(manifest.indexes.len(), 1);
    let newest = manifest.live_segments.last().unwrap();
    let path = itzma_core::segment::segment_path("docs", newest);
    let mut bytes = store
        .get(&path)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap()
        .to_vec();
    let at = bytes.windows(8).position(|w| w == b"\"active\"").unwrap();
    bytes[at] = b'{';
    store.put(&path, bytes.into()).await.unwrap();

    let options = QueryOptions::default().filter(Some(cheap()));
    let err = ns.query_with(&[0.0; DIM], 3, &options).await.unwrap_err();
    assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err:?}");
}

/// Attributes are parsed for the final hits only. An unindexed segment's
/// closest row has damaged attribute JSON, but the tail holds a closer
/// document: the unfiltered top 1 is the tail's, and the damaged row, never a
/// hit, must not fail the query.
#[tokio::test]
async fn damaged_attribute_json_on_a_row_that_is_not_a_hit_does_not_fail_the_query() {
    let store = common::memory();
    let ns = create(store.clone()).await;
    let point = |x: f32| [x, 0.0, 0.0, 0.0];
    let mut damaged = doc("near", &point(1.0));
    damaged.attrs = Some(json!({"price": 7.25, "active": false}));
    let mut far = doc("far", &point(9.0));
    far.attrs = Some(json!({"price": 1.0, "active": true}));
    ns.upsert(vec![damaged, far]).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();

    let manifest = itzma_core::manifest::load(&*store, "docs").await.unwrap().0;
    let path = itzma_core::segment::segment_path("docs", &manifest.live_segments[0]);
    let mut bytes = store
        .get(&path)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap()
        .to_vec();
    let at = bytes.windows(4).position(|w| w == b"7.25").unwrap();
    bytes[at] = b'{';
    store.put(&path, bytes.into()).await.unwrap();

    let mut best = doc("best", &point(0.0));
    best.attrs = Some(json!({"price": 2.0, "active": true}));
    ns.upsert(vec![best]).await.unwrap();

    for exact in [false, true] {
        let options = QueryOptions::default().exact(exact);
        let hits = ns.query_with(&point(0.0), 1, &options).await.unwrap();
        assert_eq!(ids(&hits), ["best"], "exact {exact}");
        assert_eq!(hits[0].attrs, Some(json!({"price": 2.0, "active": true})));
    }
    // A query whose hits include the damaged row still fails.
    let err = ns.query(&point(0.0), 2).await.unwrap_err();
    assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err:?}");
}

/// `exact` with a filter on a namespace whose every segment is indexed reads
/// no index object and answers like a naive filter-then-rank.
#[tokio::test]
async fn exact_with_a_filter_reads_no_index_object() {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let ns = create(store.clone()).await;
    let mut rng = Lcg(11);
    let mut batches = Vec::new();
    for prefix in ["a", "b"] {
        let batch: Vec<Document> = (0..40)
            .map(|i| item(&format!("{prefix}{i:03}"), f64::from(i % 10), &mut rng))
            .collect();
        ns.upsert(batch.clone()).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        batches.push(batch);
    }
    ns.index(&IndexOptions::default().min_rows(0))
        .await
        .unwrap();
    let manifest = itzma_core::manifest::load(&*store, "docs").await.unwrap().0;
    assert_eq!(manifest.indexes.len(), manifest.live_segments.len());

    let state = state_of(&batches);
    let matching: Vec<Document> = state.values().filter(|d| is_cheap(d)).cloned().collect();
    let options = QueryOptions::default().exact(true).filter(Some(cheap()));
    for seed in [1, 2, 3] {
        let query = Lcg(seed).vector(DIM);
        counting.reset();
        let got = ids(&ns.query_with(&query, 7, &options).await.unwrap());
        assert_eq!(
            got,
            naive_top_k(Metric::L2, &query, &matching, 7),
            "seed {seed}"
        );
        let paths = counting.paths();
        assert!(
            paths
                .iter()
                .all(|p| !p.contains("index-") && !p.contains("ivf-")),
            "{paths:?}"
        );
    }
}

#[tokio::test]
async fn a_filtered_query_through_an_attribute_index_matches_the_naive_answer() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", indexed_typed())
        .await
        .unwrap();
    let mut rng = Lcg(9);
    let docs: Vec<Document> = (0..300)
        .map(|i| item(&format!("d{i:04}"), f64::from(i % 10), &mut rng))
        .collect();
    ns.upsert(docs.clone()).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(0))
        .await
        .unwrap();
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();

    let predicate = Predicate::number("price", Compare::Eq, 7.0);
    let matching: Vec<Document> = docs
        .iter()
        .filter(|d| d.attrs.as_ref().is_some_and(|a| a["price"] == 7.0))
        .cloned()
        .collect();
    let options = QueryOptions::default().filter(Some(predicate));
    for seed in [1, 2, 3] {
        let query = Lcg(seed).vector(DIM);
        let got = ids(&ns.query_with(&query, 5, &options).await.unwrap());
        let want = naive_top_k(Metric::L2, &query, &matching, 5);
        assert_eq!(got, want, "seed {seed}");
    }
}

/// The same 2000-document, heavy-attrs namespace over a fresh
/// `CountingStore`, so a test can measure exactly one call's bytes.
async fn heavy_attr_indexed_namespace(store: Arc<CountingStore>) -> Namespace {
    let ns = Namespace::create(
        store.clone() as Arc<dyn ObjectStore>,
        "docs",
        indexed_typed(),
    )
    .await
    .unwrap()
    .with_fetch_policy(itzma_core::FetchPolicy::local());
    // Version 2: on version 3 the zone maps do part of the index's work.
    common::set_segment_format(&*store, 2).await;
    let mut rng = Lcg(9);
    let docs: Vec<Document> = (0..2000u32)
        .map(|i| padded_item(&format!("d{i:04}"), f64::from(i % 10), &mut rng))
        .collect();
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(0))
        .await
        .unwrap();
    ns
}

#[tokio::test]
async fn a_filtered_query_through_an_attribute_index_reads_fewer_bytes_than_without_it() {
    let predicate = Predicate::number("price", Compare::Eq, 7.0);
    let options = QueryOptions::default().filter(Some(predicate));
    let query = Lcg(1).vector(DIM);

    let without_index = Arc::new(CountingStore::default());
    let ns = heavy_attr_indexed_namespace(without_index.clone()).await;
    without_index.reset();
    let hits = ns.query_with(&query, 5, &options).await.unwrap();
    assert_eq!(hits.len(), 5);
    let bytes_without = without_index.bytes();

    let with_index = Arc::new(CountingStore::default());
    let ns = heavy_attr_indexed_namespace(with_index.clone()).await;
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();
    with_index.reset();
    let hits = ns.query_with(&query, 5, &options).await.unwrap();
    assert_eq!(hits.len(), 5);
    for hit in &hits {
        assert_eq!(hit.attrs.as_ref().unwrap()["price"], 7.0);
    }
    let bytes_with = with_index.bytes();

    // Only the attribute fetch shrinks, from every candidate row to the tenth
    // that match, so the saving is real but modest.
    assert!(
        bytes_with < bytes_without * 9 / 10,
        "with an attribute index: {bytes_with} bytes; without: {bytes_without} bytes"
    );
}
