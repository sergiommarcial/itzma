//! The shape of a `search` request and its hits: several sources
//! and a fusion are checked before any read, and a single source's hit says
//! where it came from.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use itzma_core::geo::GeoPoint;
use itzma_core::{
    AttrSchema, AttrType, BaseScore, Boost, Budget, ContextAssembly, ContextHydrate, DEFAULT_RRF_K,
    Decay, DenseSource, DepthPolicy, Diversity, Document, Expansion, Fingerprint, Fusion, GroupBy,
    ItzmaError, LookupSource, MAX_BOOSTS, MAX_CONTEXT_WINDOW, MAX_SOURCES, Metric, MissingGroup,
    Mmr, Namespace, ParentSource, Pin, Predicate, Schema, SearchRequest, SourceMatch, SourceSpec,
    SparseSource,
};
use object_store::ObjectStore;

const DIM: usize = 4;

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("tag", AttrType::Text)
            .field("listed", AttrType::Number)
            .field("stock", AttrType::Bool)
            .field("labels", AttrType::TextSet)
            .field("place", AttrType::GeoPoint)
            .indexed_field("sku", AttrType::Text),
    )
}

fn docs() -> Vec<Document> {
    (0..6)
        .map(|i| Document {
            id: format!("d{i}"),
            vector: vec![i as f32, 0.0, 0.0, 0.0],
            attrs: Some(serde_json::json!({ "tag": "x", "sku": format!("S{i}") })),
            sparse: Some(vec![(1, (i + 1) as f32)]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}

async fn namespace(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    ns.upsert(docs()).await.unwrap();
    ns
}

fn dense() -> SourceSpec {
    SourceSpec::Dense(DenseSource::new(vec![0.0; DIM]))
}

fn sparse() -> SourceSpec {
    SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)]))
}

fn two() -> SearchRequest {
    SearchRequest::dense(vec![0.0; DIM], 3).source(sparse())
}

#[tokio::test]
async fn a_bad_request_is_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let ns = namespace(counting.clone() as Arc<dyn ObjectStore>).await;
    let mut many = SearchRequest::dense(vec![0.0; DIM], 3);
    for _ in 0..MAX_SOURCES {
        many = many.source(dense());
    }
    let weights = |w: Vec<f64>| Fusion::Rrf {
        k: DEFAULT_RRF_K,
        weights: Some(w),
    };
    let bad_fusion = |fusion| two().fusion(Some(fusion));
    let cases: Vec<(&str, SearchRequest)> = vec![
        ("too many sources", many),
        ("single over two sources", bad_fusion(Fusion::Single)),
        ("one weight for two sources", bad_fusion(weights(vec![1.0]))),
        ("a zero weight", bad_fusion(weights(vec![1.0, 0.0]))),
        ("a NaN weight", bad_fusion(weights(vec![1.0, f64::NAN]))),
        (
            "an infinite weight",
            bad_fusion(weights(vec![1.0, f64::INFINITY])),
        ),
        ("a negative weight", bad_fusion(weights(vec![1.0, -1.0]))),
        (
            "k of 0",
            bad_fusion(Fusion::Rrf {
                k: 0,
                weights: None,
            }),
        ),
        (
            "depth 0 on dense",
            SearchRequest::dense(vec![0.0; DIM], 3).source(SourceSpec::Dense(
                DenseSource::new(vec![0.0; DIM]).depth(Some(0)),
            )),
        ),
        (
            "depth 0 on sparse",
            SearchRequest::dense(vec![0.0; DIM], 3).source(SourceSpec::Sparse(
                SparseSource::new(vec![(1, 1.0)]).depth(Some(0)),
            )),
        ),
        (
            "depth 0 on lookup",
            SearchRequest::dense(vec![0.0; DIM], 3).source(SourceSpec::Lookup(
                LookupSource::new("sku", &["S1"]).depth(Some(0)),
            )),
        ),
        (
            "a sparse source with top_k 0",
            SearchRequest::dense(vec![0.0; DIM], 0).source(sparse()),
        ),
        (
            "an undeclared filter field",
            two().filter(Some(Predicate::is_true("nope"))),
        ),
    ];
    counting.reset();
    for (what, request) in cases {
        let err = ns.search(&request).await.unwrap_err();
        assert!(
            matches!(
                err,
                ItzmaError::InvalidQuery(_) | ItzmaError::UnknownAttr { .. }
            ),
            "{what}: {err:?}"
        );
    }
    assert_eq!(counting.requests(), 0);
}

#[tokio::test]
async fn a_single_source_hit_has_its_score_and_one_match() {
    let ns = namespace(common::memory()).await;
    let dense = ns
        .search(&SearchRequest::dense(vec![0.0; DIM], 3))
        .await
        .unwrap();
    let want = ns
        .query_with(&[0.0; DIM], 3, &itzma_core::QueryOptions::default())
        .await
        .unwrap();
    for (n, (hit, expected)) in dense.hits.iter().zip(&want).enumerate() {
        assert_eq!(hit.id, expected.id);
        assert_eq!(hit.score.unwrap().to_bits(), (-expected.distance).to_bits());
        assert_eq!(
            hit.sources,
            vec![SourceMatch {
                source: 0,
                raw: Some(expected.distance),
                rank: n as u32 + 1,
                label: None,
            }]
        );
    }
    let sparse = ns
        .search(&SearchRequest::sparse(vec![(1, 1.0)], 3))
        .await
        .unwrap();
    assert_eq!(sparse.hits[0].id, "d5");
    assert_eq!(sparse.hits[0].score, Some(6.0));
    assert_eq!(
        sparse.hits[0].sources,
        vec![SourceMatch {
            source: 0,
            raw: Some(6.0),
            rank: 1,
            label: None,
        }]
    );
    let lookup = ns
        .search(&SearchRequest::lookup("sku", &["S3", "S1"], 5))
        .await
        .unwrap();
    let ranks: Vec<(String, Option<f32>, u32)> = lookup
        .hits
        .iter()
        .map(|h| (h.id.clone(), h.score, h.sources[0].rank))
        .collect();
    assert_eq!(ranks, vec![("d3".into(), None, 1), ("d1".into(), None, 2)]);
    assert!(lookup.hits.iter().all(|h| h.sources[0].raw.is_none()));
}

fn here() -> GeoPoint {
    GeoPoint::new(10.0, 10.0).unwrap()
}

fn proximity(field: &str) -> Boost {
    Boost::Proximity {
        field: field.to_owned(),
        origin: here(),
        scale_m: 10_000.0,
        decay: Decay::Exponential,
        weight: 0.1,
        label: None,
    }
}

fn freshness(field: &str) -> Boost {
    Boost::Freshness {
        field: field.to_owned(),
        origin: None,
        half_life_secs: 86_400.0,
        weight: 0.1,
        label: None,
    }
}

fn one() -> SearchRequest {
    SearchRequest::dense(vec![0.0; DIM], 3)
}

#[tokio::test]
async fn a_bad_ranking_request_is_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let ns = namespace(counting.clone() as Arc<dyn ObjectStore>).await;
    let mut many = one();
    for _ in 0..=MAX_BOOSTS {
        many = many.boost(proximity("place"));
    }
    let weighted = |weight: f32| {
        one().boost(Boost::Match {
            predicate: Predicate::is_true("stock"),
            weight,
            label: None,
        })
    };
    let prox = |scale_m: f64, weight: f32, origin: GeoPoint| {
        one().boost(Boost::Proximity {
            field: "place".to_owned(),
            origin,
            scale_m,
            decay: Decay::Linear,
            weight,
            label: None,
        })
    };
    let fresh = |half_life_secs: f64| {
        one().boost(Boost::Freshness {
            field: "listed".to_owned(),
            origin: None,
            half_life_secs,
            weight: 0.1,
            label: None,
        })
    };
    let bad_origin = GeoPoint {
        lat: 91.0,
        lon: 0.0,
    };
    let cases: Vec<(&str, SearchRequest)> = vec![
        ("17 boosts", many),
        ("a NaN weight", weighted(f32::NAN)),
        ("an infinite weight", weighted(f32::INFINITY)),
        ("a NaN scale", prox(f64::NAN, 0.1, here())),
        ("a zero scale", prox(0.0, 0.1, here())),
        ("a negative scale", prox(-1.0, 0.1, here())),
        (
            "an infinite proximity weight",
            prox(1.0, f32::INFINITY, here()),
        ),
        ("an origin at latitude 91", prox(1.0, 0.1, bad_origin)),
        ("a zero half life", fresh(0.0)),
        ("a NaN half life", fresh(f64::NAN)),
        ("freshness on a text field", one().boost(freshness("tag"))),
        (
            "freshness on an undeclared field",
            one().boost(freshness("nope")),
        ),
        (
            "proximity on a number field",
            one().boost(proximity("listed")),
        ),
        (
            "a match on an undeclared field",
            one().boost(Boost::Match {
                predicate: Predicate::is_true("nope"),
                weight: 1.0,
                label: None,
            }),
        ),
        ("similarity on L2", one().base(Some(BaseScore::Similarity))),
        (
            "rrf base with one source and no fusion",
            one().base(Some(BaseScore::Rrf)),
        ),
        ("a NaN min_base", one().min_base(Some(f32::NAN))),
        (
            "an infinite min_final",
            one().min_final(Some(f32::INFINITY)),
        ),
        (
            "a NaN max_distance",
            SearchRequest::dense(vec![0.0; DIM], 3).source(SourceSpec::Dense(
                DenseSource::new(vec![0.0; DIM]).max_distance(Some(f32::NAN)),
            )),
        ),
        (
            "a NaN min_score",
            SearchRequest::sparse(vec![(1, 1.0)], 3).source(SourceSpec::Sparse(
                SparseSource::new(vec![(1, 1.0)]).min_score(Some(f32::NAN)),
            )),
        ),
        ("an empty pin id", one().pin(Pin::Ids(vec![String::new()]))),
        (
            "1001 pinned ids",
            one().pin(Pin::Ids((0..1001).map(|i| format!("p{i}")).collect())),
        ),
        (
            "a pin lookup on an unindexed field",
            one().pin(Pin::Lookup {
                field: "tag".to_owned(),
                values: vec!["x".to_owned()],
            }),
        ),
    ];
    counting.reset();
    for (what, request) in cases {
        let err = ns.search(&request).await.unwrap_err();
        assert!(
            matches!(
                err,
                ItzmaError::InvalidQuery(_)
                    | ItzmaError::UnknownAttr { .. }
                    | ItzmaError::AttrTypeMismatch { .. }
                    | ItzmaError::InvalidAttrs(..)
                    | ItzmaError::InvalidId(..)
            ),
            "{what}: {err:?}"
        );
    }
    assert_eq!(counting.requests(), 0);
}

#[test]
fn a_request_with_no_ranking_serializes_as_before() {
    let json = serde_json::to_value(one()).unwrap();
    let keys: Vec<&str> = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    for key in [
        "boosts",
        "pins",
        "base",
        "min_base",
        "min_final",
        "explain",
        "now",
    ] {
        assert!(!keys.contains(&key), "{key} leaked into a plain request");
    }
    let old = serde_json::json!({
        "top_k": 3,
        "sources": [{ "dense": { "vector": [0.0, 0.0, 0.0, 0.0] } }],
    });
    let request: SearchRequest = serde_json::from_value(old).unwrap();
    assert!(request.boosts.is_empty() && request.pins.is_empty() && !request.explain);
    assert_eq!(request.now, None);
}

#[tokio::test]
async fn rrf_weights_whose_sum_overflows_are_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let ns = namespace(counting.clone() as Arc<dyn ObjectStore>).await;
    counting.reset();
    let huge = Fusion::Rrf {
        k: DEFAULT_RRF_K,
        weights: Some(vec![1e308, 1e308]),
    };
    let err = ns.search(&two().fusion(Some(huge))).await.unwrap_err();
    assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
    assert_eq!(counting.requests(), 0);
}

#[test]
fn the_default_depth_policy_is_twice_top_k_and_at_least_twenty() {
    let policy = DepthPolicy::default();
    assert_eq!((policy.factor, policy.min), (2, 20));
    assert_eq!(policy.depth(3), 20);
    assert_eq!(policy.depth(10), 20);
    assert_eq!(policy.depth(50), 100);
    assert_eq!(itzma_core::source_depth(10, None), 20);
    assert_eq!(itzma_core::source_depth(10, Some(7)), 7);
}

#[tokio::test]
async fn a_depth_policy_sets_the_depth_of_every_source_that_names_none() {
    use itzma_core::{Stage, TraceLevel};
    let ns = namespace(Arc::new(object_store::memory::InMemory::new())).await;
    // The fuse stage's input is the lists' total length: what the sources
    // returned. Six documents, each in both lists.
    let listed = |request: SearchRequest| async {
        let response = ns.search(&request.trace(TraceLevel::Counts)).await.unwrap();
        let trace = response.trace.unwrap();
        let fuse = trace
            .stages
            .iter()
            .find(|s| s.stage == Stage::Fuse)
            .unwrap();
        fuse.input
    };
    let base = || SearchRequest::dense(vec![0.0; DIM], 1).source(sparse());
    assert_eq!(
        listed(base()).await,
        12,
        "the default depth of 20 reaches all six"
    );
    let tight = base().depth_policy(Some(DepthPolicy::new(1, 2)));
    assert_eq!(listed(tight).await, 4, "two per source");
    // A source's own depth still wins.
    let own = SearchRequest::dense(vec![0.0; DIM], 1)
        .source(SourceSpec::Sparse(
            SparseSource::new(vec![(1, 1.0)]).depth(Some(6)),
        ))
        .depth_policy(Some(DepthPolicy::new(1, 2)));
    assert_eq!(
        listed(own).await,
        8,
        "two from the dense source, six from its own"
    );
}

#[tokio::test]
async fn a_bad_depth_policy_is_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let ns = namespace(counting.clone() as Arc<dyn ObjectStore>).await;
    counting.reset();
    for (factor, min) in [(0, 20), (2, 0)] {
        let request = two().depth_policy(Some(DepthPolicy::new(factor, min)));
        let err = ns.search(&request).await.unwrap_err();
        assert!(
            matches!(err, ItzmaError::InvalidQuery(_)),
            "{factor} {min}: {err:?}"
        );
    }
    assert_eq!(counting.requests(), 0);
}

#[test]
fn a_request_without_a_depth_policy_serializes_as_before() {
    let json = serde_json::to_value(two()).unwrap();
    assert!(json.get("depth_policy").is_none());
    let with = serde_json::to_value(two().depth_policy(Some(DepthPolicy::new(3, 40)))).unwrap();
    assert_eq!(
        with["depth_policy"],
        serde_json::json!({ "factor": 3, "min": 40 })
    );
}

fn capped(field: &str, cap: usize) -> Diversity {
    Diversity::new().group_by(GroupBy::new(field, cap))
}

#[test]
fn diversity_round_trips_through_json_and_defaults() {
    let empty = Diversity::new();
    assert_eq!(empty.expansion, Expansion::new(3, 1000));
    let full = Diversity::new()
        .group_by(GroupBy::new("tag", 2).missing(MissingGroup::Shared))
        .fingerprint(Fingerprint::NearDuplicate { max_distance: 0.5 })
        .mmr(Mmr::new().lambda(Some(0.4)))
        .expansion(Expansion::new(1, 50));
    let json = serde_json::to_value(&full).unwrap();
    assert_eq!(serde_json::from_value::<Diversity>(json).unwrap(), full);
    let sparse_json = serde_json::json!({ "group_by": { "field": "tag", "cap": 1 } });
    let parsed: Diversity = serde_json::from_value(sparse_json).unwrap();
    assert_eq!(parsed.group_by.unwrap().missing, MissingGroup::Own);
    assert_eq!(parsed.expansion, Expansion::new(3, 1000));
}

#[tokio::test]
async fn a_bad_diversity_request_is_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let ns = namespace(counting.clone() as Arc<dyn ObjectStore>).await;
    let with = |diversity: Diversity| one().diversity(Some(diversity));
    let cases: Vec<(&str, SearchRequest)> = vec![
        ("a set typed group field", with(capped("labels", 1))),
        ("an unknown group field", with(capped("nope", 1))),
        ("a geo point group field", with(capped("place", 1))),
        ("a cap of zero", with(capped("tag", 0))),
        (
            "a fingerprint on a number",
            with(Diversity::new().fingerprint(Fingerprint::Field("listed".to_owned()))),
        ),
        (
            "a fingerprint on an unknown field",
            with(Diversity::new().fingerprint(Fingerprint::Field("nope".to_owned()))),
        ),
        (
            "a lambda above one",
            with(Diversity::new().mmr(Mmr::new().lambda(Some(1.5)))),
        ),
        (
            "a negative lambda",
            with(Diversity::new().mmr(Mmr::new().lambda(Some(-0.1)))),
        ),
        (
            "a NaN lambda",
            with(Diversity::new().mmr(Mmr::new().lambda(Some(f32::NAN)))),
        ),
        (
            "a NaN near-duplicate distance",
            with(Diversity::new().fingerprint(Fingerprint::NearDuplicate {
                max_distance: f32::NAN,
            })),
        ),
        (
            "a negative near-duplicate distance",
            with(Diversity::new().fingerprint(Fingerprint::NearDuplicate { max_distance: -1.0 })),
        ),
        (
            "max_candidates below top_k",
            with(Diversity::new().expansion(Expansion::new(3, 2))),
        ),
    ];
    for (what, request) in cases {
        let before = counting.requests();
        let err = ns.search(&request).await.unwrap_err();
        assert!(
            matches!(
                err,
                ItzmaError::InvalidQuery(_)
                    | ItzmaError::UnknownAttr { .. }
                    | ItzmaError::AttrTypeMismatch { .. }
            ),
            "{what}: {err:?}"
        );
        assert_eq!(counting.requests(), before, "{what} cost a request");
    }
}

#[test]
fn a_request_without_diversity_serializes_as_before() {
    let json = serde_json::to_value(one()).unwrap();
    assert!(json.get("diversity").is_none());
}

#[test]
fn a_context_round_trips_through_json_and_defaults() {
    let full = ContextAssembly::new(2)
        .parents(ParentSource::SameNamespace)
        .budget(Budget::new().max_bytes(4_000).max_units("listed", 512))
        .hydrate(ContextHydrate::default());
    let json = serde_json::to_value(&full).unwrap();
    assert_eq!(
        serde_json::from_value::<ContextAssembly>(json).unwrap(),
        full
    );
    // Only the window is required; the rest default.
    let parsed: ContextAssembly =
        serde_json::from_value(serde_json::json!({ "window": 1 })).unwrap();
    assert_eq!(parsed, ContextAssembly::new(1));
    assert_eq!(parsed.parents, ParentSource::None);
    assert!(parsed.budget.is_none());
    assert!(parsed.hydrate.payload && !parsed.hydrate.vectors);
    // A whole request keeps it.
    let request = one().assembly(Some(full));
    let back: SearchRequest =
        serde_json::from_str(&serde_json::to_string(&request).unwrap()).unwrap();
    assert_eq!(back, request);
}

#[test]
fn a_request_without_a_context_serializes_as_before() {
    let json = serde_json::to_value(one()).unwrap();
    assert!(json.get("assembly").is_none());
}

#[tokio::test]
async fn a_bad_context_request_is_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let ns = namespace(counting.clone() as Arc<dyn ObjectStore>).await;
    let with = |assembly: ContextAssembly| one().assembly(Some(assembly));
    let cases: Vec<(&str, SearchRequest)> = vec![
        (
            "a window over the limit",
            with(ContextAssembly::new(MAX_CONTEXT_WINDOW + 1)),
        ),
        (
            "a unit budget on a text field",
            with(ContextAssembly::new(1).budget(Budget::new().max_units("tag", 10))),
        ),
        (
            "a unit budget on an unknown field",
            with(ContextAssembly::new(1).budget(Budget::new().max_units("nope", 10))),
        ),
        (
            "a projection of an unknown field",
            with(
                ContextAssembly::new(1).hydrate(
                    serde_json::from_value(serde_json::json!({
                        "attrs": { "Fields": ["nope"] }
                    }))
                    .unwrap(),
                ),
            ),
        ),
        (
            "parents from another namespace with no handle",
            with(
                serde_json::from_value(serde_json::json!({ "window": 1, "parents": "namespace" }))
                    .unwrap(),
            ),
        ),
    ];
    for (what, request) in cases {
        let before = counting.requests();
        let err = ns.search(&request).await.unwrap_err();
        assert!(
            matches!(
                err,
                ItzmaError::InvalidQuery(_)
                    | ItzmaError::UnknownAttr { .. }
                    | ItzmaError::AttrTypeMismatch { .. }
            ),
            "{what}: {err:?}"
        );
        assert_eq!(counting.requests(), before, "{what} cost a request");
    }
}

/// Parents from another namespace are checked against that namespace's
/// schema: a filter on a field it does not declare is refused up front.
#[tokio::test]
async fn parents_in_another_namespace_must_understand_the_filter() {
    let store = common::memory();
    let ns = namespace(store.clone()).await;
    let parents = Arc::new(
        Namespace::create(
            store,
            "parents",
            Schema::new(DIM, Metric::L2)
                .with_attrs(AttrSchema::new().field("title", AttrType::Text)),
        )
        .await
        .unwrap(),
    );
    let request = one()
        .filter(Some(Predicate::is_true("stock")))
        .assembly(Some(ContextAssembly::new(1).parents_in(parents)));
    let err = ns.search(&request).await.unwrap_err();
    assert!(matches!(err, ItzmaError::UnknownAttr { .. }), "{err:?}");
}
