//! Diversity: caps per group, content fingerprints and MMR over a
//! search's ranked window, applied after pins and never undoing eligibility.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use itzma_core::{
    AttrSchema, AttrType, Boost, CompactionOptions, DenseSource, Diversity, Document, DropReason,
    Fingerprint, GroupBy, Metric, Mmr, Namespace, Pin, Predicate, Schema, SearchRequest,
    SourceSpec, SparseSource, Stage, TraceLevel,
};
use object_store::ObjectStore;
use serde_json::json;

fn schema() -> Schema {
    Schema::new(2, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("supplier", AttrType::Text)
            .field("hash", AttrType::Text)
            .field("stock", AttrType::Bool),
    )
}

fn doc(id: &str, vector: [f32; 2], supplier: &str, hash: &str, stock: bool) -> Document {
    Document {
        id: id.to_owned(),
        vector: vector.to_vec(),
        attrs: Some(json!({ "supplier": supplier, "hash": hash, "stock": stock })),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

async fn on(store: Arc<dyn ObjectStore>, docs: Vec<Document>) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    ns.upsert(docs).await.unwrap();
    ns
}

async fn with(docs: Vec<Document>) -> Namespace {
    on(common::memory(), docs).await
}

/// A request from the origin whose source goes `depth` deep.
fn from_origin(top_k: usize, depth: usize) -> SearchRequest {
    let mut request = SearchRequest::dense(vec![0.0, 0.0], top_k);
    request.sources[0] = SourceSpec::Dense(DenseSource::new(vec![0.0, 0.0]).depth(Some(depth)));
    request
}

fn capped(cap: usize) -> Diversity {
    Diversity::new().group_by(GroupBy::new("supplier", cap))
}

/// Supplier A has 30 branches next to the origin; B to K one each further out.
fn suppliers() -> Vec<Document> {
    let mut docs: Vec<Document> = (0..30)
        .map(|i| {
            doc(
                &format!("a{i:02}"),
                [0.01 * i as f32, 0.0],
                "A",
                &format!("ha{i}"),
                true,
            )
        })
        .collect();
    docs.extend(('B'..='K').enumerate().map(|(j, letter)| {
        doc(
            &letter.to_string().to_lowercase(),
            [1.0 + 0.1 * j as f32, 0.0],
            &letter.to_string(),
            &format!("h{letter}"),
            true,
        )
    }));
    docs
}

fn ids(hits: &[itzma_core::SearchHit]) -> Vec<&str> {
    hits.iter().map(|hit| hit.id.as_str()).collect()
}

#[tokio::test]
async fn cap_one_per_supplier_returns_one_branch_each() {
    let ns = with(suppliers()).await;
    let request = from_origin(10, 60).diversity(Some(capped(1)));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(
        ids(&response.hits),
        ["a00", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    );
    assert_eq!(response.rounds, 0);
    assert_eq!(response.truncated, None);
}

#[tokio::test]
async fn hits_carry_their_group_and_the_counts_are_window_counts() {
    let ns = with(suppliers()).await;
    let request = from_origin(3, 60).diversity(Some(capped(1)));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response.hits), ["a00", "b", "c"]);
    let groups: Vec<_> = response.hits.iter().map(|h| h.group.clone()).collect();
    assert_eq!(
        groups,
        [Some(json!("A")), Some(json!("B")), Some(json!("C"))]
    );
    let counts: Vec<_> = response
        .group_counts
        .iter()
        .map(|c| (c.group.clone(), c.candidates))
        .collect();
    assert_eq!(counts, [(json!("A"), 30), (json!("B"), 1), (json!("C"), 1)]);
}

#[tokio::test]
async fn a_duplicate_fingerprint_field_returns_once() {
    let ns = with(vec![
        doc("first", [1.0, 0.0], "A", "same", true),
        doc("second", [2.0, 0.0], "B", "same", true),
        doc("third", [3.0, 0.0], "C", "other", true),
    ])
    .await;
    let diversity = Diversity::new().fingerprint(Fingerprint::Field("hash".to_owned()));
    let response = ns
        .search(&from_origin(10, 10).diversity(Some(diversity)))
        .await
        .unwrap();
    assert_eq!(ids(&response.hits), ["first", "third"]);
}

#[tokio::test]
async fn a_near_duplicate_vector_returns_once() {
    let ns = with(vec![
        doc("first", [1.0, 0.0], "A", "x", true),
        doc("twin", [1.0, 0.001], "B", "y", true),
        doc("far", [5.0, 0.0], "C", "z", true),
    ])
    .await;
    let diversity = Diversity::new().fingerprint(Fingerprint::NearDuplicate { max_distance: 0.01 });
    let response = ns
        .search(&from_origin(10, 10).diversity(Some(diversity)))
        .await
        .unwrap();
    assert_eq!(ids(&response.hits), ["first", "far"]);
}

#[tokio::test]
async fn a_candidate_duplicating_a_pin_is_dropped() {
    let ns = with(vec![
        doc("best", [1.0, 0.0], "A", "same", true),
        doc("pinned", [9.0, 0.0], "B", "same", true),
        doc("other", [2.0, 0.0], "C", "other", true),
    ])
    .await;
    let diversity = Diversity::new().fingerprint(Fingerprint::Field("hash".to_owned()));
    let request = from_origin(10, 10)
        .pin(Pin::Ids(vec!["pinned".to_owned()]))
        .diversity(Some(diversity));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response.hits), ["pinned", "other"]);
}

fn mmr_docs() -> Vec<Document> {
    vec![
        doc("m1", [1.0, 0.0], "s1", "a", true),
        doc("m2", [1.0, 0.02], "s1", "b", true),
        doc("m3", [0.0, 3.0], "s3", "c", true),
    ]
}

#[tokio::test]
async fn mmr_changes_the_order_and_keeps_the_cap() {
    let ns = with(mmr_docs()).await;
    let plain = ns.search(&from_origin(3, 10)).await.unwrap();
    assert_eq!(ids(&plain.hits), ["m1", "m2", "m3"]);
    let mmr = Diversity::new().mmr(Mmr::new().lambda(Some(0.1)));
    let response = ns
        .search(&from_origin(3, 10).diversity(Some(mmr.clone())))
        .await
        .unwrap();
    assert_eq!(ids(&response.hits), ["m1", "m3", "m2"]);
    let both = mmr.group_by(GroupBy::new("supplier", 1));
    let response = ns
        .search(&from_origin(3, 10).diversity(Some(both)))
        .await
        .unwrap();
    assert_eq!(ids(&response.hits), ["m1", "m3"]);
}

#[tokio::test]
async fn a_diverse_request_still_respects_the_filter() {
    let ns = with(vec![
        doc("on1", [1.0, 0.0], "A", "a", true),
        doc("off", [0.5, 0.0], "B", "b", false),
        doc("on2", [2.0, 0.0], "C", "c", true),
    ])
    .await;
    let request = from_origin(10, 10)
        .filter(Some(Predicate::is_true("stock")))
        .pin(Pin::Ids(vec!["off".to_owned()]))
        .diversity(Some(capped(1)));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response.hits), ["on1", "on2"]);
}

#[tokio::test]
async fn diversity_composes_with_boosts() {
    let ns = with(vec![
        doc("near", [1.0, 0.0], "A", "a", false),
        doc("far", [3.0, 0.0], "A", "b", true),
        doc("other", [2.0, 0.0], "B", "c", false),
    ])
    .await;
    let boost = Boost::Match {
        predicate: Predicate::is_true("stock"),
        weight: 10.0,
        label: None,
    };
    let request = from_origin(10, 10).boost(boost).diversity(Some(capped(1)));
    let response = ns.search(&request).await.unwrap();
    // The boost lifts "far" over "near", so it takes supplier A's one slot.
    assert_eq!(ids(&response.hits), ["far", "other"]);
}

#[tokio::test]
async fn a_diverse_exhaustive_request_matches_the_default_path() {
    let ns = with(suppliers()).await;
    let request = from_origin(10, 60).diversity(Some(capped(2)));
    let normal = ns.search(&request).await.unwrap();
    let mut exhaustive = request.clone();
    exhaustive.exhaustive = true;
    let exact = ns.search(&exhaustive).await.unwrap();
    assert_eq!(ids(&normal.hits), ids(&exact.hits));
    assert_eq!(normal.group_counts, exact.group_counts);
}

#[tokio::test]
async fn mmr_on_a_sparse_source_orders_by_the_fetched_vectors() {
    let mut docs = vec![
        doc("v1", [1.0, 0.0], "A", "a", true),
        doc("v2", [1.0, 0.01], "B", "b", true),
        doc("v3", [0.0, 1.0], "C", "c", true),
    ];
    for (document, weight) in docs.iter_mut().zip([3.0, 2.0, 1.0]) {
        document.sparse = Some(vec![(1, weight)]);
    }
    let ns = with(docs).await;
    let request = SearchRequest::sparse(vec![(1, 1.0)], 3);
    let mut request = request;
    request.sources[0] = SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)]).depth(Some(10)));
    let plain = ns.search(&request).await.unwrap();
    assert_eq!(ids(&plain.hits), ["v1", "v2", "v3"]);
    // Lambda 0 ranks only by dissimilarity to what is picked: v1 first (all
    // tie, the smaller id), then the vector furthest from it.
    let diversity = Diversity::new().mmr(Mmr::new().lambda(Some(0.0)));
    let response = ns
        .search(&request.diversity(Some(diversity)))
        .await
        .unwrap();
    assert_eq!(ids(&response.hits), ["v1", "v3", "v2"]);
}

#[tokio::test]
async fn no_vectors_are_read_without_mmr_or_near_duplicate() {
    let counting = Arc::new(CountingStore::default());
    let ns = on(counting.clone() as Arc<dyn ObjectStore>, suppliers()).await;
    // In a segment, so a vector read shows as a request.
    ns.compact(&CompactionOptions::default()).await.unwrap();
    let ranked = from_origin(10, 60).explain(true);
    // Warm the handle's tail so every measured run starts alike.
    ns.search(&ranked).await.unwrap();
    counting.reset();
    ns.search(&ranked).await.unwrap();
    let baseline = counting.requests();
    counting.reset();
    ns.search(&from_origin(10, 60).diversity(Some(capped(1))))
        .await
        .unwrap();
    assert_eq!(counting.requests(), baseline);
    counting.reset();
    let mmr = Diversity::new().mmr(Mmr::new());
    ns.search(&from_origin(10, 60).diversity(Some(mmr)))
        .await
        .unwrap();
    assert!(counting.requests() > baseline, "MMR reads the vectors once");
}

fn stage(trace: &itzma_core::Trace, stage: Stage) -> Option<&itzma_core::StageTrace> {
    trace.stages.iter().find(|s| s.stage == stage)
}

#[tokio::test]
async fn a_diverse_trace_has_a_diversity_stage_with_group_full_drops() {
    let ns = with(suppliers()).await;
    let request = from_origin(10, 60)
        .diversity(Some(capped(1)))
        .trace(TraceLevel::ids());
    let trace = ns.search(&request).await.unwrap().trace.unwrap();
    let diversity = stage(&trace, Stage::Diversity).expect("a diversity stage");
    assert_eq!(diversity.input, 40);
    assert_eq!(diversity.dropped.get(&DropReason::GroupFull), Some(&29));
    assert_eq!(diversity.output, 11);
    let listed = diversity.ids.as_ref().expect("ids at TraceLevel::ids");
    assert!(
        listed
            .ids
            .iter()
            .any(|row| row.id == "a01" && row.reason == Some(DropReason::GroupFull))
    );
    let page = stage(&trace, Stage::Page).unwrap();
    assert_eq!((page.input, page.output), (11, 10));
    assert!(stage(&trace, Stage::Expand).is_none());
}

#[tokio::test]
async fn a_duplicate_is_traced_as_a_duplicate() {
    let ns = with(vec![
        doc("first", [1.0, 0.0], "A", "same", true),
        doc("second", [2.0, 0.0], "B", "same", true),
    ])
    .await;
    let diversity = Diversity::new().fingerprint(Fingerprint::Field("hash".to_owned()));
    let request = from_origin(10, 10)
        .diversity(Some(diversity))
        .trace(TraceLevel::Counts);
    let trace = ns.search(&request).await.unwrap().trace.unwrap();
    let diversity = stage(&trace, Stage::Diversity).unwrap();
    assert_eq!(diversity.dropped.get(&DropReason::Duplicate), Some(&1));
}

#[tokio::test]
async fn a_plain_trace_has_no_diversity_or_expand_stage() {
    let ns = with(suppliers()).await;
    let request = from_origin(10, 60).explain(true).trace(TraceLevel::Counts);
    let trace = ns.search(&request).await.unwrap().trace.unwrap();
    assert!(stage(&trace, Stage::Diversity).is_none());
    assert!(stage(&trace, Stage::Expand).is_none());
}

#[tokio::test]
async fn near_duplicate_is_refused_on_a_dot_namespace() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let schema = Schema::new(2, Metric::Dot).with_attrs(AttrSchema::new());
    let ns = Namespace::create(store, "dot", schema).await.unwrap();
    let before = counting.requests();
    let diversity = Diversity::new().fingerprint(Fingerprint::NearDuplicate { max_distance: 0.0 });
    let err = ns
        .search(&SearchRequest::dense(vec![1.0, 0.0], 3).diversity(Some(diversity)))
        .await
        .unwrap_err();
    assert!(
        matches!(err, itzma_core::ItzmaError::InvalidQuery(_)),
        "{err:?}"
    );
    assert_eq!(counting.requests(), before);
}
