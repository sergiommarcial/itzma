//! Thresholds, boosts and floors: the ranking stages that follow
//! fusion, on the ADR's fixture. A boost never returns a record the filter
//! excluded, and every score decomposes into named terms.

#[path = "search_rank/world.rs"]
mod world;

use itzma_core::{
    BaseScore, Boost, CompactionOptions, ContributionInput, DenseSource, Predicate, SearchRequest,
    SourceSpec, SparseSource,
};
use world::{here, ids, near, query, score, world};

#[tokio::test]
async fn a_radius_excludes_the_strong_far_match_and_a_boost_does_not_bring_it_back() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 5)
        .filter(Some(Predicate::geo_radius("place", here(), 25_000.0)))
        .boost(near(0.1));
    let response = ns.search(&request).await.unwrap();
    assert!(!ids(&response).contains(&"s"), "{:?}", ids(&response));
    assert!(ids(&response).contains(&"w"));
}

#[tokio::test]
async fn a_modest_proximity_boost_keeps_the_strong_match_first_and_explains_the_distance() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 4)
        .boost(near(0.1))
        .explain(true);
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response)[..2], ["s", "nowhere"]);
    assert!((score(&response, "s") - (0.9 + 0.1 * libm::exp(-3.0))).abs() < 1e-4);
    assert!((score(&response, "w") - (0.6 + 0.1 * libm::exp(-0.1))).abs() < 1e-4);
    let s = response.hits.iter().find(|h| h.id == "s").unwrap();
    let explained = s.explanation.as_ref().unwrap();
    assert_eq!(explained.base.kind, Some(BaseScore::Similarity));
    assert!((f64::from(explained.base.value.unwrap()) - 0.9).abs() < 1e-5);
    let [line] = explained.contributions.as_slice() else {
        panic!("{:?}", explained.contributions);
    };
    let ContributionInput::DistanceM(metres) = line.input else {
        panic!("{line:?}");
    };
    assert!((metres - 30_000.0).abs() < 1.0);
    assert_eq!(explained.final_score, s.score);
}

#[tokio::test]
async fn a_large_weight_lets_the_near_weak_match_win() {
    let ns = world().await;
    let response = ns
        .search(&SearchRequest::dense(query(), 3).boost(near(2.0)))
        .await
        .unwrap();
    assert_eq!(ids(&response)[0], "w");
}

#[tokio::test]
async fn a_record_with_no_location_adds_nothing_and_says_missing() {
    let ns = world().await;
    let response = ns
        .search(
            &SearchRequest::dense(query(), 4)
                .boost(near(0.5))
                .explain(true),
        )
        .await
        .unwrap();
    let hit = response.hits.iter().find(|h| h.id == "nowhere").unwrap();
    let explained = hit.explanation.as_ref().unwrap();
    assert_eq!(explained.contributions[0].input, ContributionInput::Missing);
    assert_eq!(explained.contributions[0].value, 0.0);
    assert_eq!(
        hit.score, explained.base.value,
        "no boost, so base is the score"
    );
}

fn two_sources(top_k: usize, max_distance: Option<f32>, min_score: Option<f32>) -> SearchRequest {
    SearchRequest::dense(query(), top_k)
        .source(SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)])))
        .max_distance_of(0, max_distance)
        .min_score_of(1, min_score)
}

/// Test-only sugar: set a threshold on source `at`.
trait Thresholds {
    fn max_distance_of(self, at: usize, value: Option<f32>) -> Self;
    fn min_score_of(self, at: usize, value: Option<f32>) -> Self;
}

impl Thresholds for SearchRequest {
    fn max_distance_of(mut self, at: usize, value: Option<f32>) -> Self {
        if let SourceSpec::Dense(dense) = &mut self.sources[at] {
            dense.max_distance = value;
        }
        self
    }

    fn min_score_of(mut self, at: usize, value: Option<f32>) -> Self {
        if let SourceSpec::Sparse(sparse) = &mut self.sources[at] {
            sparse.min_score = value;
        }
        self
    }
}

#[tokio::test]
async fn a_source_threshold_removes_a_record_only_that_source_returned() {
    let ns = world().await;
    let plain = ns.search(&two_sources(30, None, None)).await.unwrap();
    assert!(
        ids(&plain).contains(&"far"),
        "far is a dense match at distance 2"
    );
    let cut = ns.search(&two_sources(30, Some(0.9), None)).await.unwrap();
    assert!(
        !ids(&cut).contains(&"far"),
        "dense only, so it leaves the request"
    );
    let w = cut.hits.iter().find(|h| h.id == "w").unwrap();
    assert_eq!(w.sources.len(), 2, "w stays in both: dense 0.8 passes 0.9");
    let strict = ns.search(&two_sources(30, Some(0.5), None)).await.unwrap();
    let w = strict.hits.iter().find(|h| h.id == "w").unwrap();
    assert_eq!(
        w.sources.len(),
        1,
        "the dense match is gone, the sparse one stays"
    );
    assert_eq!(w.sources[0].source, 1);
    assert_eq!(
        w.sources[0].rank, 1,
        "ranks are counted on the list that remains"
    );
    let sparse_floor = ns.search(&two_sources(30, None, Some(1.5))).await.unwrap();
    let f00 = sparse_floor.hits.iter().find(|h| h.id == "f00").unwrap();
    assert!(
        f00.sources.iter().all(|m| m.source != 1),
        "dot 1.0 is below 1.5"
    );
}

#[tokio::test]
async fn a_threshold_that_removes_everything_is_an_empty_page_and_not_an_error() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 5).source(SourceSpec::Dense(
        DenseSource::new(query()).max_distance(Some(-1.0)),
    ));
    let mut request = request;
    request.sources.remove(0);
    let response = ns.search(&request).await.unwrap();
    assert!(response.hits.is_empty());
    assert!(response.snapshot.seq >= 1);
    let zero = ns
        .search(&SearchRequest::dense(query(), 0).boost(near(0.1)))
        .await
        .unwrap();
    assert!(zero.hits.is_empty());
}

#[tokio::test]
async fn the_base_floor_drops_a_weak_match_whatever_its_boost() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 5)
        .boost(near(2.0))
        .min_base(Some(0.65));
    let response = ns.search(&request).await.unwrap();
    assert!(!ids(&response).contains(&"w"), "base 0.6 is below 0.65");
    assert!(ids(&response).contains(&"s"));
}

#[tokio::test]
async fn the_final_floor_drops_by_the_whole_score() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 10)
        .boost(near(0.1))
        .min_final(Some(0.8));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response), ["s", "nowhere"]);
}

#[tokio::test]
async fn a_boost_does_not_reach_a_record_outside_every_depth() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 5)
        .source(SourceSpec::Dense(DenseSource::new(query()).depth(Some(1))))
        .fusion(Some(itzma_core::Fusion::Single));
    // One source only: rebuild so the depth applies to the lone source.
    let mut request = request;
    request.sources.remove(0);
    let request = request.boost(near(2.0));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response), ["s"], "w is outside depth 1");
}

#[tokio::test]
async fn an_explicit_origin_replays_and_the_recorded_now_replays_the_default() {
    let ns = world().await;
    let fresh = |origin| Boost::Freshness {
        field: "listed".to_owned(),
        origin,
        half_life_secs: 86_400.0,
        weight: 0.5,
        label: None,
    };
    let explicit = SearchRequest::dense(query(), 5).boost(fresh(Some(1_000_000)));
    let first = ns.search(&explicit).await.unwrap();
    assert_eq!(first.now, None, "no default origin was used");
    assert_eq!(first.hits, ns.search(&explicit).await.unwrap().hits);

    let default = SearchRequest::dense(query(), 5).boost(fresh(None));
    let first = ns.search(&default).await.unwrap();
    let now = first.now.expect("the default origin is echoed");
    let again = ns.search(&default.clone().now(Some(now))).await.unwrap();
    assert_eq!(first.hits, again.hits);
    assert_eq!(again.now, Some(now));
}

#[tokio::test]
async fn a_request_with_only_a_threshold_keeps_the_plain_score() {
    let ns = world().await;
    let plain = ns.search(&SearchRequest::dense(query(), 6)).await.unwrap();
    let mut with = SearchRequest::dense(query(), 6);
    if let SourceSpec::Dense(dense) = &mut with.sources[0] {
        dense.max_distance = Some(10.0);
    }
    let cut = ns.search(&with).await.unwrap();
    assert_eq!(plain.hits, cut.hits);
    assert!(plain.hits[0].score.unwrap() < 0.0, "-distance, not a base");
}

#[tokio::test]
async fn a_ranked_search_equals_the_exhaustive_reference() {
    let ns = world().await;
    ns.compact(&CompactionOptions::default()).await.unwrap();
    let request = SearchRequest::dense(query(), 6)
        .source(SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)])))
        .boost(near(0.3))
        .min_base(Some(0.01))
        .explain(true);
    let normal = ns.search(&request).await.unwrap();
    let exhaustive = ns.search(&request.clone().exhaustive(true)).await.unwrap();
    assert_eq!(normal.hits, exhaustive.hits);
}

#[tokio::test]
async fn a_scored_lone_lookup_ranks_by_its_order_and_a_match_boost() {
    let ns = world().await;
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();
    let request =
        SearchRequest::lookup("sku", &["sku-w", "sku-s", "sku-far"], 3).boost(Boost::Match {
            predicate: Predicate::is_false("stock"),
            weight: 5.0,
            label: Some("out of stock".to_owned()),
        });
    let response = ns.search(&request).await.unwrap();
    assert_eq!(
        ids(&response),
        ["far", "w", "s"],
        "the boost lifts far over lookup order"
    );
}

#[tokio::test]
async fn a_similarity_base_over_fused_scores_is_refused() {
    use itzma_core::{Fusion, ItzmaError};
    let ns = world().await;
    let request = SearchRequest::dense(query(), 5)
        .fusion(Some(Fusion::rrf()))
        .base(Some(BaseScore::Similarity))
        .boost(near(0.1));
    let err = ns.search(&request).await.unwrap_err();
    assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
}
