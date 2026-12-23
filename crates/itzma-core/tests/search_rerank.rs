//! The rerank stage: a model scores the top of the boosted order,
//! and pins, diversity and the page run on what it returned. Every test uses
//! a stub model; the engine owns eligibility, ordering and failure.

#[path = "search_rank/world.rs"]
mod world;

use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use itzma_core::{
    Boost, Feature, FeatureMatrix, GeoDistance, GroupBy, ItzmaError, LinearReranker, MissingRule,
    OnError, Pin, Predicate, RerankBatch, RerankSpec, Reranker, Result, SearchRequest,
};
use world::{doc, here, ids, query, world};

type Answer = Box<dyn Fn(&RerankBatch) -> Result<Vec<f32>> + Send + Sync>;

/// A model that answers with a closure and remembers every batch it saw.
struct Stub {
    features: Vec<Feature>,
    answer: Answer,
    name: &'static str,
    seen: Mutex<Vec<RerankBatch>>,
}

impl Stub {
    fn new(features: Vec<Feature>, answer: Answer) -> Arc<Self> {
        Arc::new(Self {
            features,
            answer,
            name: "stub-1",
            seen: Mutex::new(Vec::new()),
        })
    }

    /// Returns each candidate's base relevance, which is the order the
    /// request already had.
    fn identity() -> Arc<Self> {
        Self::new(
            vec![Feature::BaseRelevance],
            Box::new(|batch| {
                Ok((0..batch.ids.len())
                    .map(|row| batch.features.get(row, 0).unwrap_or(0.0))
                    .collect())
            }),
        )
    }

    /// Scores the window in reverse: the last candidate first.
    fn reversing() -> Arc<Self> {
        Self::new(
            Vec::new(),
            Box::new(|batch| Ok((0..batch.ids.len()).map(|row| row as f32).collect())),
        )
    }

    fn batches(&self) -> Vec<RerankBatch> {
        self.seen.lock().unwrap().clone()
    }
}

impl Reranker for Stub {
    fn rerank<'a>(&'a self, batch: &'a RerankBatch) -> BoxFuture<'a, Result<Vec<f32>>> {
        self.seen.lock().unwrap().push(batch.clone());
        let answer = (self.answer)(batch);
        Box::pin(async move { answer })
    }

    fn features(&self) -> &[Feature] {
        &self.features
    }

    fn name(&self) -> &str {
        self.name
    }
}

fn reranked(top_k: usize, model: Arc<Stub>) -> SearchRequest {
    SearchRequest::dense(query(), top_k).rerank_with(RerankSpec::with_model(model).window(5))
}

fn plain_ids(response: &itzma_core::SearchResponse) -> Vec<String> {
    ids(response).into_iter().map(str::to_owned).collect()
}

#[tokio::test]
async fn a_model_that_returns_the_boosted_score_changes_nothing() {
    let ns = world().await;
    let plain = ns.search(&SearchRequest::dense(query(), 5)).await.unwrap();
    let response = ns.search(&reranked(5, Stub::identity())).await.unwrap();
    assert_eq!(plain_ids(&response), plain_ids(&plain));
    let report = response.rerank.expect("a report");
    assert_eq!((report.name.as_str(), report.window), ("stub-1", 5));
    assert_eq!((report.scored, report.fell_back), (5, false));
    assert!(plain.rerank.is_none());
}

#[tokio::test]
async fn a_reversing_model_reverses_the_window_and_leaves_the_rest() {
    let ns = world().await;
    let plain = plain_ids(&ns.search(&SearchRequest::dense(query(), 8)).await.unwrap());
    // Window 5 holds the plain top five; the page is the first three of them
    // reversed, and a page the window does not fill continues with the rest.
    let page = ns.search(&reranked(3, Stub::reversing())).await.unwrap();
    let want: Vec<String> = plain[..5].iter().rev().take(3).cloned().collect();
    assert_eq!(plain_ids(&page), want);
    let request = SearchRequest::dense(query(), 8)
        .rerank_with(RerankSpec::with_model(Stub::reversing()).window(8));
    let all = plain_ids(&ns.search(&request).await.unwrap());
    let mut reversed = plain.clone();
    reversed.reverse();
    assert_eq!(all, reversed);
}

#[tokio::test]
async fn a_window_smaller_than_the_page_is_refused() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 5)
        .rerank_with(RerankSpec::with_model(Stub::identity()).window(3));
    let err = ns.search(&request).await.unwrap_err();
    assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
}

#[tokio::test]
async fn a_pin_stays_first_after_a_model_that_puts_it_last() {
    let ns = world().await;
    let plain = plain_ids(&ns.search(&SearchRequest::dense(query(), 5)).await.unwrap());
    let best = plain[0].clone();
    let request = reranked(5, Stub::reversing()).pin(Pin::Ids(vec![best.clone()]));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(plain_ids(&response)[0], best);
    assert_eq!(plain_ids(&response).len(), 5);
}

#[tokio::test]
async fn a_group_cap_still_holds_after_a_model_that_stacks_one_group() {
    let ns = world().await;
    let request = reranked(4, Stub::reversing()).diversity(Some(
        itzma_core::Diversity::new().group_by(GroupBy::new("tag", 2)),
    ));
    let response = ns.search(&request).await.unwrap();
    // Every record has the one tag, so the cap leaves two.
    assert_eq!(response.hits.len(), 2, "{:?}", ids(&response));
}

#[tokio::test]
async fn a_model_with_a_bad_answer_fails_the_request_with_no_hits() {
    let ns = world().await;
    let bad: Vec<Answer> = vec![
        Box::new(|b| Ok(vec![0.0; b.ids.len() + 1])),
        Box::new(|b| Ok(vec![0.0; b.ids.len() - 1])),
        Box::new(|b| Ok(vec![f32::NAN; b.ids.len()])),
        Box::new(|b| Ok(vec![f32::INFINITY; b.ids.len()])),
        Box::new(|_| Err(ItzmaError::InvalidQuery("model down"))),
    ];
    for answer in bad {
        let model = Stub::new(Vec::new(), answer);
        let err = ns.search(&reranked(5, model)).await.unwrap_err();
        assert!(matches!(err, ItzmaError::RerankFailed(_)), "{err:?}");
    }
}

#[tokio::test]
async fn fallback_keeps_the_boosted_order_and_says_so() {
    let ns = world().await;
    let plain = plain_ids(&ns.search(&SearchRequest::dense(query(), 5)).await.unwrap());
    let model = Stub::new(Vec::new(), Box::new(|_| Ok(vec![f32::NAN])));
    let request = SearchRequest::dense(query(), 5).rerank_with(
        RerankSpec::with_model(model)
            .window(5)
            .on_error(OnError::Fallback),
    );
    let response = ns.search(&request).await.unwrap();
    assert_eq!(plain_ids(&response), plain);
    let report = response.rerank.expect("a report");
    assert!(report.fell_back);
    assert_eq!(report.scored, 0);
}

#[tokio::test]
async fn a_record_outside_the_radius_is_never_in_a_batch() {
    let ns = world().await;
    let model = Stub::identity();
    let request = SearchRequest::dense(query(), 5)
        .filter(Some(Predicate::geo_radius("place", here(), 25_000.0)))
        .rerank_with(RerankSpec::with_model(model.clone()).window(10));
    ns.search(&request).await.unwrap();
    let batches = model.batches();
    assert_eq!(batches.len(), 1);
    for id in &batches[0].ids {
        assert!(
            ["w", "far"].contains(&id.as_str()),
            "{id} reached the model"
        );
    }
}

#[tokio::test]
async fn a_missing_location_and_a_zero_distance_reach_the_model_apart() {
    let ns = world().await;
    ns.upsert(vec![doc("origin", [0.9, 0.1, 0.0, 0.0], Some(0.0), None)])
        .await
        .unwrap();
    let model = Stub::new(
        vec![Feature::GeoDistance],
        Box::new(|b| Ok(vec![0.0; b.ids.len()])),
    );
    let request = SearchRequest::dense(query(), 6)
        .geo_distance(Some(GeoDistance::new("place", here())))
        .rerank_with(RerankSpec::with_model(model.clone()).window(6));
    ns.search(&request).await.unwrap();
    let batch = model.batches().remove(0);
    let value = |id: &str| {
        let row = batch.ids.iter().position(|i| i == id).unwrap();
        FeatureMatrix::get(&batch.features, row, 0)
    };
    assert_eq!(value("origin"), Some(0.0));
    assert_eq!(value("nowhere"), None);
}

#[tokio::test]
async fn the_trace_has_a_rerank_stage_and_a_fallback_says_why_only_there() {
    let ns = world().await;
    let model = Stub::new(Vec::new(), Box::new(|_| Ok(vec![f32::NAN])));
    let request = SearchRequest::dense(query(), 5)
        .trace(itzma_core::TraceLevel::Counts)
        .rerank_with(
            RerankSpec::with_model(model)
                .window(5)
                .on_error(OnError::Fallback),
        );
    let response = ns.search(&request).await.unwrap();
    let trace = response.trace.as_ref().expect("a trace");
    let stage = trace
        .stages
        .iter()
        .find(|s| s.stage == itzma_core::Stage::Rerank)
        .expect("a rerank stage");
    assert_eq!(stage.output, 0);
    let why = trace.rerank_failure.as_deref().expect("the failure text");
    assert!(why.contains("stub-1"), "{why}");
    let json = serde_json::to_string(&response.rerank).unwrap();
    assert!(!json.contains("not finite"), "{json}");

    let good = SearchRequest::dense(query(), 5)
        .trace(itzma_core::TraceLevel::Counts)
        .rerank_with(RerankSpec::with_model(Stub::identity()).window(5));
    let trace = ns.search(&good).await.unwrap().trace.unwrap();
    let stage = trace
        .stages
        .iter()
        .find(|s| s.stage == itzma_core::Stage::Rerank)
        .unwrap();
    assert_eq!((stage.input, stage.output), (20, 5));
    assert!(trace.rerank_failure.is_none());
}

#[tokio::test]
async fn projected_attributes_and_payloads_reach_the_model_for_the_window_only() {
    let ns = world().await;
    let mut with = doc("loaded", [0.99, 0.1, 0.0, 0.0], Some(1.0), None);
    with.payload = Some("hello".into());
    ns.upsert(vec![with]).await.unwrap();
    let model = Stub::new(Vec::new(), Box::new(|b| Ok(vec![0.0; b.ids.len()])));
    let spec = RerankSpec::with_model(model.clone())
        .window(3)
        .attrs(vec!["tag".to_owned(), "listed".to_owned()])
        .payloads(true);
    ns.search(&SearchRequest::dense(query(), 3).rerank_with(spec))
        .await
        .unwrap();
    let batch = model.batches().remove(0);
    assert_eq!(batch.ids.len(), 3);
    let attrs = batch.attrs.expect("attrs");
    let first = attrs[0]
        .as_ref()
        .and_then(|a| a.as_object())
        .expect("an object");
    assert_eq!(first["tag"], "x");
    assert!(first.contains_key("listed"));
    assert_eq!(first.len(), 2, "only the named fields: {first:?}");
    let payloads = batch.payloads.expect("payloads");
    assert_eq!(payloads.len(), 3);
    let at = batch.ids.iter().position(|i| i == "loaded").unwrap();
    assert_eq!(payloads[at].as_deref(), Some(&b"hello"[..]));
    assert!(
        payloads
            .iter()
            .enumerate()
            .all(|(i, p)| i == at || p.is_none())
    );
}

/// A model whose score depends on the id alone, so the same candidates give
/// the same order whatever the depth that found them.
fn by_id() -> Arc<Stub> {
    Stub::new(
        Vec::new(),
        Box::new(|batch| {
            Ok(batch
                .ids
                .iter()
                .map(|id| {
                    id.bytes()
                        .fold(7u32, |h, b| h.wrapping_mul(31) ^ u32::from(b))
                        as f32
                })
                .collect())
        }),
    )
}

#[tokio::test]
async fn an_expanding_diversity_page_equals_the_request_at_the_final_depth() {
    let ns = world().await;
    let diverse = |top_k: usize| {
        SearchRequest::dense(query(), top_k)
            .rerank_with(RerankSpec::with_model(by_id()).window(24))
            .diversity(Some(
                itzma_core::Diversity::new().group_by(GroupBy::new("stock", 1)),
            ))
    };
    let got = ns.search(&diverse(2)).await.unwrap();
    // Naive: every candidate scored by the model, then one per stock value.
    let everything =
        SearchRequest::dense(query(), 24).rerank_with(RerankSpec::with_model(by_id()).window(24));
    let all = ns.search(&everything).await.unwrap();
    let mut want: Vec<String> = Vec::new();
    let mut seen = Vec::new();
    for hit in &all.hits {
        let stock = hit.attrs.as_ref().and_then(|a| a["stock"].as_bool());
        if !seen.contains(&stock) && want.len() < 2 {
            seen.push(stock);
            want.push(hit.id.clone());
        }
    }
    assert_eq!(plain_ids(&got), want);
}

/// A deterministic model: the id's hash, so any window orders the same way.
fn named(name: &'static str) -> Arc<Stub> {
    Arc::new(Stub {
        features: Vec::new(),
        answer: Box::new(|batch| {
            Ok(batch
                .ids
                .iter()
                .map(|id| {
                    id.bytes()
                        .fold(7u32, |h, b| h.wrapping_mul(31) ^ u32::from(b))
                        as f32
                })
                .collect())
        }),
        name,
        seen: Mutex::new(Vec::new()),
    })
}

fn paged(top_k: usize, model: Arc<Stub>, window: usize) -> SearchRequest {
    SearchRequest::dense(query(), top_k).rerank_with(RerankSpec::with_model(model).window(window))
}

#[tokio::test]
async fn a_walk_of_reranked_pages_equals_one_request() {
    let ns = world().await;
    let all = plain_ids(&ns.search(&paged(12, named("m-1"), 12)).await.unwrap());
    let request = paged(4, named("m-1"), 12);
    let mut got = Vec::new();
    let mut at = request.clone();
    loop {
        let page = ns.search(&at).await.unwrap();
        got.extend(plain_ids(&page));
        match page.next {
            Some(next) if got.len() < 12 => at = request.clone().cursor(Some(next)),
            _ => break,
        }
    }
    assert_eq!(got, all);
}

#[tokio::test]
async fn a_cursor_is_refused_for_another_model_or_window() {
    let ns = world().await;
    let first = ns.search(&paged(3, named("m-1"), 12)).await.unwrap();
    let next = first.next.expect("a next page");
    for other in [paged(3, named("m-2"), 12), paged(3, named("m-1"), 11)] {
        let err = ns
            .search(&other.cursor(Some(next.clone())))
            .await
            .unwrap_err();
        assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
    }
    ns.search(&paged(3, named("m-1"), 12).cursor(Some(next)))
        .await
        .unwrap();
}

#[tokio::test]
async fn a_window_that_a_later_page_outgrows_is_refused() {
    let ns = world().await;
    let request = paged(3, named("m-1"), 5);
    let first = ns.search(&request).await.unwrap();
    let second = ns
        .search(&request.clone().cursor(first.next))
        .await
        .unwrap_err();
    assert!(matches!(second, ItzmaError::InvalidQuery(_)), "{second:?}");
}

#[tokio::test]
async fn batch_members_each_rerank_with_their_own_model_on_one_snapshot() {
    let ns = world().await;
    let (a, b) = (Stub::identity(), Stub::reversing());
    let members = [reranked(5, a.clone()), reranked(5, b.clone()), {
        SearchRequest::dense(query(), 5)
    }];
    let answers: Vec<_> = ns
        .search_batch(&members)
        .await
        .unwrap()
        .into_iter()
        .map(|answer| answer.unwrap())
        .collect();
    assert_eq!(answers.len(), 3);
    let plain = plain_ids(&answers[2]);
    assert_eq!(plain_ids(&answers[0]), plain);
    let mut reversed = plain.clone();
    reversed.reverse();
    assert_eq!(plain_ids(&answers[1]), reversed);
    assert_eq!((a.batches().len(), b.batches().len()), (1, 1));
    assert!(answers[2].rerank.is_none());
    assert!(
        answers
            .iter()
            .all(|answer| answer.snapshot == answers[0].snapshot)
    );
}

fn linear(
    features: Vec<Feature>,
    weights: Vec<(Feature, f64)>,
    missing: Vec<(Feature, MissingRule)>,
) -> Arc<LinearReranker> {
    Arc::new(
        LinearReranker::new(
            "linear-1",
            0.0,
            features,
            weights.into_iter().collect(),
            missing.into_iter().collect(),
        )
        .unwrap(),
    )
}

fn labelled(boost: Boost, name: &str) -> Boost {
    match boost {
        Boost::Proximity {
            field,
            origin,
            scale_m,
            decay,
            weight,
            ..
        } => Boost::Proximity {
            field,
            origin,
            scale_m,
            decay,
            weight,
            label: Some(name.to_owned()),
        },
        other => other,
    }
}

#[tokio::test]
async fn a_linear_model_with_the_boost_weights_reproduces_the_boosted_order() {
    let ns = world().await;
    let near = labelled(world::near(0.5), "near");
    let boosted = SearchRequest::dense(query(), 10).boost(near);
    let plain = ns.search(&boosted).await.unwrap();
    let model = linear(
        vec![
            Feature::BaseRelevance,
            Feature::BoostContribution("near".into()),
        ],
        vec![
            (Feature::BaseRelevance, 1.0),
            (Feature::BoostContribution("near".into()), 1.0),
        ],
        Vec::new(),
    );
    let response = ns
        .search(
            &boosted
                .clone()
                .rerank_with(RerankSpec::with_model(model).window(30)),
        )
        .await
        .unwrap();
    assert_eq!(plain_ids(&response), plain_ids(&plain));
    // The columns are f32 and the engine sums its own f64 parts, so a score
    // can differ in the last bit; the order does not.
    for (got, want) in response.hits.iter().zip(&plain.hits) {
        let (got, want) = (got.score.unwrap(), want.score.unwrap());
        assert!(
            (got - want).abs() <= f32::EPSILON * want.abs(),
            "{got} {want}"
        );
    }
}

#[tokio::test]
async fn the_missing_indicator_ranks_no_location_below_the_origin() {
    let ns = world().await;
    ns.upsert(vec![doc("origin", [0.6, 0.8, 0.0, 0.0], Some(0.0), None)])
        .await
        .unwrap();
    let model = linear(
        vec![Feature::GeoDistance],
        vec![(Feature::GeoDistance, -0.000_001)],
        vec![(
            Feature::GeoDistance,
            MissingRule {
                default: 0.0,
                indicator: -10.0,
            },
        )],
    );
    let request = SearchRequest::dense(query(), 30)
        .geo_distance(Some(GeoDistance::new("place", here())))
        .rerank_with(RerankSpec::with_model(model).window(30));
    let response = ns.search(&request).await.unwrap();
    let position = |id: &str| response.hits.iter().position(|hit| hit.id == id).unwrap();
    let score = |id: &str| response.hits[position(id)].score.unwrap();
    assert_eq!(score("origin"), 0.0);
    assert!(score("nowhere") < score("origin"));
    assert!(position("origin") < position("nowhere"));
}

#[tokio::test]
async fn an_exhaustive_reranked_search_equals_the_normal_one() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 6)
        .rerank_with(RerankSpec::with_model(Stub::reversing()).window(8));
    let normal = ns.search(&request).await.unwrap();
    let exhaustive = ns.search(&request.clone().exhaustive(true)).await.unwrap();
    assert_eq!(normal.hits, exhaustive.hits);
    assert_eq!(
        normal.rerank.as_ref().map(|r| (r.window, r.scored)),
        exhaustive.rerank.as_ref().map(|r| (r.window, r.scored))
    );
    assert!(exhaustive.rerank.is_some());
}

#[tokio::test]
async fn a_pin_a_floor_held_back_is_placed_but_never_scored() {
    let ns = world().await;
    let all = plain_ids(
        &ns.search(&SearchRequest::dense(query(), 100))
            .await
            .unwrap(),
    );
    let last = all.last().cloned().unwrap();
    let model = Stub::identity();
    let request = SearchRequest::dense(query(), 4)
        .min_base(Some(0.5))
        .pin(Pin::Ids(vec![last.clone()]))
        .rerank_with(RerankSpec::with_model(model.clone()).window(8));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response)[0], last);
    let batches = model.batches();
    assert_eq!(batches.len(), 1);
    assert!(!batches[0].ids.contains(&last), "{:?}", batches[0].ids);
}
