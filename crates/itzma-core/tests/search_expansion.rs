//! Bounded expansion: a page the diversity stage leaves short is
//! filled by asking the sources for twice as many candidates, and the result
//! is exactly what the same request returns at the final depth.

mod common;

use std::sync::Arc;

use common::Lcg;
use common::counting::CountingStore;
use common::latency::Latency;
use itzma_core::geo::GeoPoint;
use itzma_core::{
    AttrSchema, AttrType, Bound, CompactionOptions, DenseSource, Diversity, Document, Expansion,
    GroupBy, ItzmaError, Metric, Mmr, Namespace, Predicate, Schema, SearchRequest, SourceSpec,
    Stage, Trace, TraceLevel,
};
use object_store::ObjectStore;
use serde_json::json;

fn schema() -> Schema {
    Schema::new(2, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("supplier", AttrType::Text)
            .field("stock", AttrType::Bool)
            .field("place", AttrType::GeoPoint),
    )
}

fn doc(id: &str, x: f32, supplier: &str, lat: f64, stock: bool) -> Document {
    Document {
        id: id.to_owned(),
        vector: vec![x, 0.0],
        attrs: Some(json!({
            "supplier": supplier,
            "stock": stock,
            "place": { "lat": lat, "lon": 0.0 },
        })),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

async fn with(docs: Vec<Document>) -> Namespace {
    let ns = Namespace::create(common::memory(), "docs", schema())
        .await
        .unwrap();
    if !docs.is_empty() {
        ns.upsert(docs).await.unwrap();
    }
    ns
}

fn request(top_k: usize) -> SearchRequest {
    SearchRequest::dense(vec![0.0, 0.0], top_k)
}

fn at_depth(top_k: usize, depth: usize) -> SearchRequest {
    let mut request = request(top_k);
    request.sources[0] = SourceSpec::Dense(DenseSource::new(vec![0.0, 0.0]).depth(Some(depth)));
    request
}

fn capped(cap: usize) -> Diversity {
    Diversity::new().group_by(GroupBy::new("supplier", cap))
}

fn ids(response: &itzma_core::SearchResponse) -> Vec<&str> {
    response.hits.iter().map(|hit| hit.id.as_str()).collect()
}

/// `count` records of supplier A next to the origin, then one record of each
/// supplier in `others`, further out.
fn crowded(count: usize, others: &[&str]) -> Vec<Document> {
    let mut docs: Vec<Document> = (0..count)
        .map(|i| doc(&format!("a{i:03}"), 0.001 * i as f32, "A", 0.0, true))
        .collect();
    docs.extend(
        others
            .iter()
            .enumerate()
            .map(|(j, s)| doc(&s.to_lowercase(), 5.0 + j as f32, s, 0.0, true)),
    );
    docs
}

#[tokio::test]
async fn the_adr_fixture_expands_and_finds_ten_suppliers() {
    // Supplier A: 30 branches within 5 km, each semantically close. B to K
    // sit between 5 and 25 km, a little further; Z is at 40 km.
    let mut docs: Vec<Document> = (0..30)
        .map(|i| {
            doc(
                &format!("a{i:02}"),
                0.01 * i as f32,
                "A",
                0.001 * i as f64,
                true,
            )
        })
        .collect();
    docs.extend(('B'..='K').enumerate().map(|(j, letter)| {
        doc(
            &letter.to_string().to_lowercase(),
            1.0 + 0.1 * j as f32,
            &letter.to_string(),
            0.06 + 0.015 * j as f64,
            true,
        )
    }));
    docs.push(doc("z", 1.0, "Z", 0.36, true));
    let ns = with(docs).await;
    let radius = Predicate::geo_radius("place", GeoPoint::new(0.0, 0.0).unwrap(), 25_000.0);
    let response = ns
        .search(&request(10).filter(Some(radius)).diversity(Some(capped(1))))
        .await
        .unwrap();
    assert_eq!(
        ids(&response),
        ["a00", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    );
    assert!(response.rounds >= 1, "the default depth of 20 is all of A");
    assert_eq!(response.truncated, None);
}

#[tokio::test]
async fn expansion_equals_the_same_request_at_the_final_depth() {
    let mut rng = Lcg(11);
    let mut expanded_once = 0;
    for round in 0..60 {
        let n = 40 + rng.below(80) as usize;
        let docs: Vec<Document> = (0..n)
            .map(|i| {
                let supplier = if rng.below(3) == 0 {
                    format!("S{}", 1 + rng.below(6))
                } else {
                    "S0".to_owned()
                };
                doc(
                    &format!("d{i:03}"),
                    rng.next_f32().abs() * 10.0,
                    &supplier,
                    0.0,
                    true,
                )
            })
            .collect();
        let ns = with(docs).await;
        let top_k = 2 + rng.below(10) as usize;
        let cap = 1 + rng.below(3) as usize;
        // Every other case also orders by MMR, which reads the vectors.
        let diversity = if round % 2 == 0 {
            capped(cap)
        } else {
            capped(cap).mmr(Mmr::new())
        };
        let expanding = request(top_k).diversity(Some(diversity.clone()));
        let expanded = ns.search(&expanding).await.unwrap();
        let depth = (2 * top_k).max(20) << expanded.rounds;
        let fixed =
            at_depth(top_k, depth).diversity(Some(diversity.expansion(Expansion::new(0, 1000))));
        let direct = ns.search(&fixed).await.unwrap();
        assert_eq!(ids(&expanded), ids(&direct), "round {round}");
        let scores = |r: &itzma_core::SearchResponse| -> Vec<Option<f32>> {
            r.hits.iter().map(|h| h.score).collect()
        };
        assert_eq!(scores(&expanded), scores(&direct), "round {round}");
        expanded_once += usize::from(expanded.rounds > 0);
    }
    assert!(expanded_once > 5, "only {expanded_once} cases expanded");
}

#[tokio::test]
async fn a_short_page_with_every_source_exhausted_returns_what_exists() {
    let ns = with(crowded(30, &["B", "C"])).await;
    let response = ns
        .search(&request(10).diversity(Some(capped(1))))
        .await
        .unwrap();
    assert_eq!(ids(&response), ["a000", "b", "c"]);
    assert_eq!(response.truncated, None);
    assert_eq!(response.rounds, 1, "20 -> 40 reaches all 32 records");
}

#[tokio::test]
async fn max_rounds_stops_expansion_and_says_so() {
    let ns = with(crowded(200, &["B", "C", "D"])).await;
    let bound = |rounds| capped(1).expansion(Expansion::new(rounds, 1000));
    let response = ns
        .search(&request(10).diversity(Some(bound(1))))
        .await
        .unwrap();
    assert_eq!(ids(&response), ["a000"]);
    assert_eq!(response.rounds, 1);
    assert_eq!(response.truncated, Some(Bound::Rounds));
    let more = ns
        .search(&request(10).diversity(Some(bound(5))))
        .await
        .unwrap();
    assert_eq!(ids(&more), ["a000", "b", "c", "d"]);
    assert_eq!(more.rounds, 4, "20, 40, 80, 160, 320");
    assert_eq!(more.truncated, None);
}

#[tokio::test]
async fn max_candidates_stops_expansion_and_says_so() {
    let ns = with(crowded(200, &["B"])).await;
    let diversity = capped(1).expansion(Expansion::new(10, 50));
    let response = ns
        .search(&request(10).diversity(Some(diversity)))
        .await
        .unwrap();
    assert_eq!(ids(&response), ["a000"]);
    assert_eq!(response.rounds, 2, "20, 40, 50");
    assert_eq!(response.truncated, Some(Bound::Candidates));
}

#[tokio::test]
async fn a_full_first_page_runs_no_round() {
    let ns = with(crowded(5, &["B", "C", "D"])).await;
    let response = ns
        .search(&request(3).diversity(Some(capped(1))))
        .await
        .unwrap();
    assert_eq!(ids(&response), ["a000", "b", "c"]);
    assert_eq!(response.rounds, 0);
}

#[tokio::test]
async fn an_empty_namespace_and_top_k_zero_run_no_round() {
    let empty = with(Vec::new()).await;
    let response = empty
        .search(&request(10).diversity(Some(capped(1))))
        .await
        .unwrap();
    assert!(response.hits.is_empty());
    assert_eq!((response.rounds, response.truncated), (0, None));
    let ns = with(crowded(30, &["B"])).await;
    let zero = ns
        .search(&request(0).diversity(Some(capped(1))))
        .await
        .unwrap();
    assert!(zero.hits.is_empty());
    assert_eq!(zero.rounds, 0);
}

#[tokio::test]
async fn expansion_applies_the_same_filter() {
    let mut docs = crowded(30, &["B", "C"]);
    docs.push(doc("hidden", 6.5, "H", 0.0, false));
    let ns = with(docs).await;
    let response = ns
        .search(
            &request(10)
                .filter(Some(Predicate::is_true("stock")))
                .diversity(Some(capped(1))),
        )
        .await
        .unwrap();
    assert_eq!(ids(&response), ["a000", "b", "c"]);
}

#[tokio::test]
async fn expansion_shares_one_read_budget() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    ns.upsert(crowded(300, &["B", "C"])).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    let ns = Namespace::open(store, "docs").await.unwrap();
    let request = request(10).diversity(Some(capped(1)));
    counting.reset();
    let free = ns.search(&request).await.unwrap();
    assert!(free.rounds > 0);
    let spent = counting.bytes();
    let tight = ns.with_read_budget(spent / 2);
    assert!(matches!(
        tight.search(&request).await,
        Err(ItzmaError::ReadBudgetExceeded { .. })
    ));
}

#[tokio::test]
async fn each_expansion_round_is_one_expand_stage_with_depth_in_and_out() {
    let ns = with(crowded(200, &["B", "C", "D"])).await;
    let request = request(10)
        .diversity(Some(capped(1).expansion(Expansion::new(3, 1000))))
        .trace(TraceLevel::Counts);
    let response = ns.search(&request).await.unwrap();
    assert_eq!(response.rounds, 3);
    let trace = response.trace.unwrap();
    let rounds: Vec<(u64, u64)> = trace
        .stages
        .iter()
        .filter(|s| s.stage == Stage::Expand)
        .map(|s| (s.input, s.output))
        .collect();
    assert_eq!(rounds, [(20, 40), (40, 80), (80, 160)]);
}

#[tokio::test]
async fn an_expanding_trace_is_the_same_on_every_run() {
    let base = common::memory();
    let ns = Namespace::create(base.clone(), "docs", schema())
        .await
        .unwrap();
    ns.upsert(crowded(60, &["B", "C", "D", "E"])).await.unwrap();
    let jittered = Latency::jittered(base, std::time::Duration::from_millis(3), 5);
    let ns = Arc::new(
        Namespace::open(jittered as Arc<dyn ObjectStore>, "docs")
            .await
            .unwrap(),
    );
    let request = request(5)
        .diversity(Some(capped(1)))
        .trace(TraceLevel::ids());
    let mut first: Option<Trace> = None;
    for concurrent in 1..=4 {
        let runs = (0..concurrent).map(|_| {
            let (ns, request) = (Arc::clone(&ns), request.clone());
            tokio::spawn(async move { ns.search(&request).await.unwrap() })
        });
        for run in futures::future::join_all(runs).await {
            let response = run.unwrap();
            assert!(response.rounds > 0);
            let mut trace = response.trace.unwrap();
            for source in &mut trace.sources {
                source.requests = 0;
                source.bytes = 0;
            }
            match &first {
                None => first = Some(trace),
                Some(first) => assert_eq!(&trace, first),
            }
        }
    }
}

#[tokio::test]
async fn an_exhaustive_diverse_request_expands_like_the_normal_one() {
    let ns = with(crowded(30, &["B", "C"])).await;
    let request = request(10).diversity(Some(capped(1)));
    let normal = ns.search(&request).await.unwrap();
    let mut exhaustive = request.clone();
    exhaustive.exhaustive = true;
    let exact = ns.search(&exhaustive).await.unwrap();
    assert_eq!(ids(&exact), ["a000", "b", "c"]);
    assert_eq!(ids(&exact), ids(&normal));
    assert_eq!(exact.rounds, normal.rounds);
    assert_eq!(exact.truncated, None);
}

#[tokio::test]
async fn a_source_capped_by_max_candidates_ends_at_that_depth() {
    let ns = with(crowded(200, &["B"])).await;
    let bound = Expansion::new(10, 50);
    let response = ns
        .search(&request(10).diversity(Some(capped(1).expansion(bound))))
        .await
        .unwrap();
    assert_eq!(response.rounds, 2);
    // The final depth is 50, not 20 << 2: the request at 50 is the same.
    let direct = ns
        .search(&at_depth(10, 50).diversity(Some(capped(1).expansion(Expansion::new(0, 50)))))
        .await
        .unwrap();
    assert_eq!(ids(&response), ids(&direct));
    assert_eq!(response.hits[0].score, direct.hits[0].score);
}

#[tokio::test]
async fn a_shortfall_a_threshold_causes_is_not_a_truncation() {
    // Five records near the query and thirty far ones, all one supplier, and
    // a distance threshold only the near ones pass: no deeper row can.
    let mut docs: Vec<Document> = (0..5)
        .map(|i| doc(&format!("n{i}"), 0.01 * i as f32, "A", 0.0, true))
        .collect();
    docs.extend((0..30).map(|i| doc(&format!("f{i:02}"), 5.0 + i as f32, "A", 0.0, true)));
    let ns = with(docs).await;
    let mut request = request(10).diversity(Some(capped(1)));
    request.sources[0] =
        SourceSpec::Dense(DenseSource::new(vec![0.0, 0.0]).max_distance(Some(1.0)));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response), ["n0"]);
    assert_eq!(response.rounds, 0, "nothing deeper can pass the threshold");
    assert_eq!(response.truncated, None);
}
