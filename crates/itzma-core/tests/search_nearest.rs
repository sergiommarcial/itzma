//! The nearest-first geo source: the eligible records closest to an
//! origin, exactly, whatever the segment kind, the ids' order or the pruning.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use common::counting::CountingStore;
use common::latency::Latency;
use common::{Lcg, set_segment_format};
use itzma_core::geo::{GeoPoint, distance_m};
use itzma_core::predicate::Compare;
use itzma_core::{
    AttrSchema, AttrType, Boost, CompactionOptions, Decay, DenseSource, Document, Fusion,
    GeoNearestSource, ItzmaError, Metric, Namespace, Predicate, Schema, SearchRequest,
    SearchResponse, SourceSpec, SourceStop, TraceLevel,
};
use object_store::ObjectStore;
use serde_json::{Value, json};

const DIM: usize = 2;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("loc", AttrType::GeoPoint)
            .field("k", AttrType::Number),
    )
}

fn at(id: &str, point: Option<(f64, f64)>, k: u64) -> Document {
    let loc = point.map_or(Value::Null, |(lat, lon)| json!({ "lat": lat, "lon": lon }));
    Document {
        id: id.into(),
        vector: vec![k as f32, 0.0],
        attrs: Some(json!({ "loc": loc, "k": k })),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

/// What the namespace should hold: the point and `k` of every live record.
type Model = BTreeMap<String, (Option<(f64, f64)>, u64)>;

fn put(model: &mut Model, id: &str, point: Option<(f64, f64)>, k: u64) -> Document {
    model.insert(id.to_owned(), (point, k));
    at(id, point, k)
}

fn point(lat: f64, lon: f64) -> GeoPoint {
    GeoPoint::new(lat, lon).unwrap()
}

/// The exhaustive reference: every live eligible record with a point, by
/// distance then id.
fn reference(
    model: &Model,
    origin: GeoPoint,
    keep: impl Fn(u64) -> bool,
    n: usize,
) -> Vec<(String, f64)> {
    let mut all: Vec<(String, f64)> = model
        .iter()
        .filter(|(_, (_, k))| keep(*k))
        .filter_map(|(id, (p, _))| {
            let (lat, lon) = (*p)?;
            Some((id.clone(), distance_m(origin, point(lat, lon))))
        })
        .collect();
    all.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    all.truncate(n);
    all
}

fn names(want: &[(String, f64)]) -> Vec<String> {
    want.iter().map(|w| w.0.clone()).collect()
}

fn ids(response: &SearchResponse) -> Vec<String> {
    response.hits.iter().map(|hit| hit.id.clone()).collect()
}

fn nearest(origin: GeoPoint, top_k: usize) -> SearchRequest {
    SearchRequest::geo_nearest("loc", origin, top_k)
}

/// Seeded places on the globe, `n` of them, away from the poles.
fn places(seed: u64, n: usize) -> Vec<(f64, f64)> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| {
            let lat = rng.below(120_000) as f64 / 1_000.0 - 60.0;
            let lon = rng.below(340_000) as f64 / 1_000.0 - 170.0;
            (lat, lon)
        })
        .collect()
}

/// The segments the writes below fold into.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// Nothing folded: the WAL tail only.
    Tail,
    /// Segments of version 2: no zone statistics.
    V2,
    /// Segments of version 3.
    V3,
    /// A version 2 segment, then version 3 ones, then a tail.
    Mixed,
}

async fn reopen(store: &Arc<dyn ObjectStore>, level: u32) -> Namespace {
    set_segment_format(&**store, level).await;
    Namespace::open(store.clone(), "docs").await.unwrap()
}

/// 900 records, then moves and deletes folded into a second segment, then a
/// tail with more of both; the model says what is live.
async fn written(store: Arc<dyn ObjectStore>, kind: Kind) -> (Namespace, Model) {
    let mut ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut model = Model::new();
    let spots = places(11, 900);
    let base: Vec<Document> = spots
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let has = i % 13 != 0;
            put(
                &mut model,
                &format!("d-{i:04}"),
                has.then_some(*p),
                i as u64 % 10,
            )
        })
        .collect();
    ns.upsert(base).await.unwrap();
    let level = |first: bool| match kind {
        Kind::Tail => None,
        Kind::V2 => Some(2),
        Kind::V3 => Some(3),
        Kind::Mixed => Some(if first { 2 } else { 3 }),
    };
    if let Some(level) = level(true) {
        ns = reopen(&store, level).await;
        ns.compact(&ROOMY).await.unwrap();
    }
    let far = places(12, 300);
    let moved: Vec<Document> = (0..900)
        .step_by(7)
        .zip(far.iter())
        .map(|(i, p)| put(&mut model, &format!("d-{i:04}"), Some(*p), 3))
        .collect();
    ns.upsert(moved).await.unwrap();
    let gone: Vec<String> = (0..900).step_by(11).map(|i| format!("d-{i:04}")).collect();
    ns.delete(gone.clone()).await.unwrap();
    gone.iter().for_each(|id| {
        model.remove(id);
    });
    if let Some(level) = level(false) {
        ns = reopen(&store, level).await;
        ns.compact(&ROOMY).await.unwrap();
    }
    let tail = vec![
        put(&mut model, "d-0001", Some((10.0, 10.0)), 9),
        put(&mut model, "t-new", Some((10.0, 10.5)), 2),
        put(&mut model, "t-none", None, 2),
    ];
    ns.upsert(tail).await.unwrap();
    ns.delete(vec!["d-0002".into()]).await.unwrap();
    model.remove("d-0002");
    (ns, model)
}

const ORIGINS: [(f64, f64); 6] = [
    (10.0, 10.0),
    (-33.9, 151.2),
    (0.0, 179.9),
    (0.0, -180.0),
    (90.0, 0.0),
    (-90.0, 123.0),
];

#[tokio::test]
async fn nearest_equals_the_exhaustive_reference_sorted_by_distance_then_id() {
    {
        for kind in [Kind::Tail, Kind::V2, Kind::V3, Kind::Mixed] {
            let (ns, model) = written(common::memory(), kind).await;
            for (lat, lon) in ORIGINS {
                let origin = point(lat, lon);
                for top_k in [1, 5, 40] {
                    let got = ns.search(&nearest(origin, top_k)).await.unwrap();
                    let want = reference(&model, origin, |_| true, top_k);
                    assert_eq!(ids(&got), names(&want), "{kind:?} {lat},{lon} top {top_k}");
                    for (hit, (_, metres)) in got.hits.iter().zip(&want) {
                        assert_eq!(hit.sources[0].raw, Some(*metres as f32));
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn nearest_with_a_filter_equals_the_filtered_reference() {
    for kind in [Kind::Tail, Kind::V3, Kind::Mixed] {
        let (ns, model) = written(common::memory(), kind).await;
        let origin = point(10.0, 10.0);
        let request = nearest(origin, 25).filter(Some(Predicate::number("k", Compare::Lt, 4.0)));
        let got = ns.search(&request).await.unwrap();
        let want = reference(&model, origin, |k| k < 4, 25);
        assert_eq!(ids(&got), names(&want), "{kind:?}");
        // A filter that matches nothing leaves the source empty.
        let none = nearest(origin, 5).filter(Some(Predicate::number("k", Compare::Gt, 99.0)));
        assert!(ns.search(&none).await.unwrap().hits.is_empty());
    }
}

#[tokio::test]
async fn a_newer_record_that_moved_away_hides_its_older_nearer_version() {
    for kind in [Kind::Tail, Kind::V2, Kind::V3, Kind::Mixed] {
        let store = common::memory();
        let mut ns = Namespace::create(store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut model = Model::new();
        let docs: Vec<Document> = (0..600)
            .map(|i| {
                let p = (i as f64 / 10.0 - 30.0, i as f64 / 7.0 - 40.0);
                put(&mut model, &format!("m-{i:04}"), Some(p), 1)
            })
            .collect();
        ns.upsert(docs).await.unwrap();
        if !matches!(kind, Kind::Tail) {
            ns = reopen(&store, if matches!(kind, Kind::V2) { 2 } else { 3 }).await;
            ns.compact(&ROOMY).await.unwrap();
        }
        // The nearest ten move to the other side of the world, and the next
        // five are deleted; both in a newer source than the old versions.
        let origin = point(0.0, 0.0);
        let near = reference(&model, origin, |_| true, 15);
        let moved: Vec<Document> = near[..10]
            .iter()
            .map(|(id, _)| put(&mut model, id, Some((-1.0, 179.0)), 1))
            .collect();
        ns.upsert(moved).await.unwrap();
        let deleted: Vec<String> = near[10..].iter().map(|w| w.0.clone()).collect();
        ns.delete(deleted.clone()).await.unwrap();
        deleted.iter().for_each(|id| {
            model.remove(id);
        });
        if matches!(kind, Kind::Mixed) {
            ns = reopen(&store, 3).await;
            ns.compact(&ROOMY).await.unwrap();
        }
        let got = ns.search(&nearest(origin, 20)).await.unwrap();
        let want = reference(&model, origin, |_| true, 20);
        assert_eq!(ids(&got), names(&want), "{kind:?}");
        for (id, _) in &near {
            assert!(
                !ids(&got).contains(id),
                "{kind:?}: {id} is still shown at its old place"
            );
        }
    }
}

#[tokio::test]
async fn a_newer_record_that_moved_nearer_beats_its_older_far_version() {
    for kind in [Kind::V2, Kind::V3] {
        let store = common::memory();
        let mut ns = Namespace::create(store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut model = Model::new();
        let docs: Vec<Document> = places(21, 500)
            .iter()
            .enumerate()
            .map(|(i, p)| put(&mut model, &format!("n-{i:04}"), Some(*p), 1))
            .collect();
        ns.upsert(docs).await.unwrap();
        ns = reopen(&store, if matches!(kind, Kind::V2) { 2 } else { 3 }).await;
        ns.compact(&ROOMY).await.unwrap();
        let moved = vec![put(&mut model, "n-0007", Some((0.0, 0.0)), 1)];
        ns.upsert(moved).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        let origin = point(0.0, 0.0);
        let got = ns.search(&nearest(origin, 3)).await.unwrap();
        assert_eq!(got.hits[0].id, "n-0007", "{kind:?}");
        let want = reference(&model, origin, |_| true, 3);
        assert_eq!(ids(&got), names(&want), "{kind:?}");
    }
}

#[tokio::test]
async fn ties_at_equal_distance_go_by_id() {
    for kind in [Kind::Tail, Kind::V3] {
        let store = common::memory();
        let mut ns = Namespace::create(store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut model = Model::new();
        let mut docs: Vec<Document> = (0..300)
            .map(|i| {
                put(
                    &mut model,
                    &format!("t-{:04}", 299 - i),
                    Some((5.0, 5.0)),
                    1,
                )
            })
            .collect();
        docs.extend(
            places(5, 200)
                .iter()
                .enumerate()
                .map(|(i, p)| put(&mut model, &format!("z-{i:04}"), Some(*p), 1)),
        );
        ns.upsert(docs).await.unwrap();
        if matches!(kind, Kind::V3) {
            ns = reopen(&store, 3).await;
            ns.compact(&ROOMY).await.unwrap();
        }
        let origin = point(5.0, 5.0);
        let got = ns.search(&nearest(origin, 7)).await.unwrap();
        let expected: Vec<String> = (0..7).map(|i| format!("t-{i:04}")).collect();
        assert_eq!(ids(&got), expected, "{kind:?}");
    }
}

#[tokio::test]
async fn a_record_without_the_point_is_never_a_candidate() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut model = Model::new();
    let docs = vec![
        put(&mut model, "a", None, 1),
        put(&mut model, "b", Some((1.0, 1.0)), 1),
        put(&mut model, "c", None, 1),
    ];
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let got = ns.search(&nearest(point(1.0, 1.0), 10)).await.unwrap();
    assert_eq!(ids(&got), ["b"]);
}

/// 20,000 records: ids in place order (`sorted`) or in an order unrelated to
/// place.
async fn grid(sorted: bool) -> (Arc<CountingStore>, Namespace, Model) {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut spots = places(31, 20_000);
    if sorted {
        spots.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    }
    let mut model = Model::new();
    let docs: Vec<Document> = spots
        .iter()
        .enumerate()
        .map(|(i, p)| put(&mut model, &format!("g-{i:06}"), Some(*p), 1))
        .collect();
    ns.upsert(docs).await.unwrap();
    set_segment_format(&*store, 3).await;
    let ns = Namespace::open(store.clone(), "docs").await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    (store, ns, model)
}

#[tokio::test]
async fn with_ids_sorted_by_place_it_reads_a_small_fraction_of_the_blocks() {
    let (sorted_store, sorted, model) = grid(true).await;
    let (random_store, random, _) = grid(false).await;
    let origin = point(10.0, 10.0);
    sorted_store.reset();
    let got = sorted.search(&nearest(origin, 10)).await.unwrap();
    let want = reference(&model, origin, |_| true, 10);
    assert_eq!(ids(&got), names(&want));
    let sorted_bytes = sorted_store.bytes();
    random_store.reset();
    random.search(&nearest(origin, 10)).await.unwrap();
    let random_bytes = random_store.bytes();
    assert!(
        sorted_bytes * 3 < random_bytes,
        "sorted ids read {sorted_bytes} bytes, random ids {random_bytes}"
    );
}

#[tokio::test]
async fn with_random_ids_the_answer_is_still_exact() {
    let (store, ns, model) = grid(false).await;
    let origin = point(-20.0, 100.0);
    store.reset();
    let got = ns.search(&nearest(origin, 10)).await.unwrap();
    let want = reference(&model, origin, |_| true, 10);
    assert_eq!(ids(&got), names(&want));
    assert!(store.requests() > 0);
}

#[tokio::test]
async fn the_answer_is_the_same_under_jitter_and_on_repeat() {
    let inner = common::memory();
    let (_, model) = written(inner.clone(), Kind::Mixed).await;
    let origin = point(10.0, 10.0);
    let want = names(&reference(&model, origin, |_| true, 30));
    let mut first: Option<String> = None;
    for seed in 1..=4u64 {
        let jittered: Arc<dyn ObjectStore> =
            Latency::jittered(inner.clone(), Duration::from_millis(3), seed);
        let ns = Namespace::open(jittered, "docs").await.unwrap();
        let got = ns.search(&nearest(origin, 30)).await.unwrap();
        assert_eq!(ids(&got), want, "seed {seed}");
        let bytes = serde_json::to_string(&got.hits).unwrap();
        assert_eq!(first.get_or_insert(bytes.clone()), &bytes);
    }
}

#[tokio::test]
async fn a_read_budget_too_small_is_read_budget_exceeded() {
    let store = common::memory();
    written(store.clone(), Kind::V3).await;
    let small = Namespace::open(store, "docs")
        .await
        .unwrap()
        .with_read_budget(256);
    let result = small.search(&nearest(point(10.0, 10.0), 5)).await;
    assert!(matches!(result, Err(ItzmaError::ReadBudgetExceeded { .. })));
}

#[tokio::test]
async fn an_origin_at_a_pole_or_on_the_antimeridian_works() {
    let store = common::memory();
    let mut ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut model = Model::new();
    let mut docs = Vec::new();
    for (i, (lat, lon)) in [
        (90.0, 0.0),
        (90.0, 90.0),
        (89.9, -170.0),
        (-90.0, 45.0),
        (0.0, 180.0),
        (0.0, -180.0),
        (0.0, 179.99),
        (0.0, -179.99),
        (10.0, 10.0),
    ]
    .into_iter()
    .enumerate()
    {
        docs.push(put(&mut model, &format!("e-{i}"), Some((lat, lon)), 1));
    }
    docs.extend(
        places(41, 400)
            .iter()
            .enumerate()
            .map(|(i, p)| put(&mut model, &format!("f-{i:04}"), Some(*p), 1)),
    );
    ns.upsert(docs).await.unwrap();
    ns = reopen(&store, 3).await;
    ns.compact(&ROOMY).await.unwrap();
    for (lat, lon) in [
        (90.0, 0.0),
        (-90.0, 0.0),
        (0.0, 180.0),
        (0.0, -180.0),
        (0.0, 179.995),
    ] {
        let origin = point(lat, lon);
        let got = ns.search(&nearest(origin, 6)).await.unwrap();
        let want = reference(&model, origin, |_| true, 6);
        assert_eq!(ids(&got), names(&want), "{lat},{lon}");
    }
}

#[tokio::test]
async fn the_nearest_branch_outside_the_semantic_shortlist_is_found() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut model = Model::new();
    let spots = places(51, 10_000);
    let mut docs: Vec<Document> = spots
        .iter()
        .enumerate()
        .map(|(i, p)| {
            // Ordinary branches sit near the query vector.
            let mut doc = put(&mut model, &format!("b-{i:05}"), Some(*p), 1);
            doc.vector = vec![(i % 50) as f32 * 0.01, 0.0];
            doc
        })
        .collect();
    // The branch next to the customer has the worst semantic score.
    let mut closest = put(&mut model, "closest", Some((10.0001, 10.0001)), 1);
    closest.vector = vec![1_000.0, 0.0];
    docs.push(closest);
    ns.upsert(docs).await.unwrap();
    set_segment_format(&*store, 3).await;
    let ns = Namespace::open(store, "docs").await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let origin = point(10.0, 10.0);

    let dense = SearchRequest::dense(vec![0.0, 0.0], 100);
    let semantic = ns.search(&dense).await.unwrap();
    assert!(!ids(&semantic).contains(&"closest".to_owned()));

    let geo = ns.search(&nearest(origin, 5)).await.unwrap();
    assert_eq!(geo.hits[0].id, "closest");
    let want = reference(&model, origin, |_| true, 5);
    assert_eq!(ids(&geo), names(&want));

    let mut fused = SearchRequest::dense(vec![0.0, 0.0], 20);
    fused.sources = vec![
        SourceSpec::Dense(DenseSource::new(vec![0.0, 0.0])),
        nearest(origin, 1).sources.remove(0),
    ];
    fused.fusion = Some(Fusion::rrf());
    let page = ns.search(&fused).await.unwrap();
    assert!(ids(&page).contains(&"closest".to_owned()));
}

#[tokio::test]
async fn a_trace_names_the_source_and_why_it_stopped() {
    let (ns, _) = written(common::memory(), Kind::V3).await;
    let mut request = nearest(point(10.0, 10.0), 3);
    request.trace = TraceLevel::Counts;
    let response = ns.search(&request).await.unwrap();
    let trace = response.trace.unwrap();
    let source = &trace.sources[0];
    assert!(matches!(
        source.source,
        itzma_core::SourceLabel::Nearest { ref field } if field == "loc"
    ));
    assert!(matches!(
        source.stop,
        SourceStop::Bound | SourceStop::Exhausted
    ));
}

#[tokio::test]
async fn a_bad_source_is_refused_before_any_storage_call() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    store.reset();
    let origin = point(0.0, 0.0);
    for field in ["k", "nope"] {
        assert!(
            ns.search(&SearchRequest::geo_nearest(field, origin, 3))
                .await
                .is_err()
        );
    }
    let mut bad = SearchRequest::geo_nearest("loc", origin, 3);
    if let SourceSpec::GeoNearest(source) = &mut bad.sources[0] {
        source.origin = GeoPoint {
            lat: 91.0,
            lon: 0.0,
        };
    }
    assert!(ns.search(&bad).await.is_err());
    assert_eq!(store.requests(), 0);
}

/// The ids of `model` by the L2 distance of `[k, 0]` to the origin, then id.
fn dense_reference(model: &Model, n: usize) -> Vec<String> {
    let mut all: Vec<(u64, &String)> = model.iter().map(|(id, (_, k))| (k * k, id)).collect();
    all.sort();
    all.into_iter().take(n).map(|(_, id)| id.clone()).collect()
}

#[tokio::test]
async fn a_geo_only_request_is_answerable_with_geo_nearest_alone() {
    let (ns, model) = written(common::memory(), Kind::V3).await;
    let origin = point(20.0, -30.0);
    let response = ns.search(&nearest(origin, 6)).await.unwrap();
    let want = reference(&model, origin, |_| true, 6);
    assert_eq!(ids(&response), names(&want));
    for (rank, hit) in response.hits.iter().enumerate() {
        assert_eq!(hit.sources.len(), 1);
        assert_eq!(hit.sources[0].rank as usize, rank + 1);
        assert!(hit.sources[0].raw.is_some());
    }
    assert!(
        ns.search(&nearest(origin, 0))
            .await
            .unwrap()
            .hits
            .is_empty()
    );
}

#[tokio::test]
async fn fused_with_dense_by_rrf_equals_a_naive_fusion_of_the_two_reference_lists() {
    for kind in [Kind::Tail, Kind::V3, Kind::Mixed] {
        let (ns, model) = written(common::memory(), kind).await;
        for (lat, lon) in [(10.0, 10.0), (-40.0, 100.0)] {
            let origin = point(lat, lon);
            let top_k = 12;
            let depth = 2 * top_k;
            let request = SearchRequest::dense(vec![0.0, 0.0], top_k)
                .source(nearest(origin, top_k).sources.remove(0))
                .fusion(Some(Fusion::rrf()));
            let got = ns.search(&request).await.unwrap();

            let mut score: BTreeMap<String, f64> = BTreeMap::new();
            for (at, id) in dense_reference(&model, depth).into_iter().enumerate() {
                *score.entry(id).or_default() += 1.0 / (60.0 + at as f64 + 1.0);
            }
            for (at, id) in names(&reference(&model, origin, |_| true, depth))
                .into_iter()
                .enumerate()
            {
                *score.entry(id).or_default() += 1.0 / (60.0 + at as f64 + 1.0);
            }
            let mut want: Vec<(String, f64)> = score.into_iter().collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let want: Vec<String> = want.into_iter().take(top_k).map(|w| w.0).collect();
            assert_eq!(ids(&got), want, "{kind:?} {lat},{lon}");
            assert!(got.hits.iter().any(|h| h.sources.len() == 2));
        }
    }
}

#[tokio::test]
async fn a_proximity_boost_and_nearest_first_cover_ranking_and_completeness() {
    let (ns, model) = written(common::memory(), Kind::V3).await;
    let origin = point(10.0, 10.0);
    let boost = Boost::Proximity {
        field: "loc".into(),
        origin,
        scale_m: 2_000_000.0,
        decay: Decay::Linear,
        weight: 1.0,
        label: None,
    };
    let request = nearest(origin, 10).boost(boost);
    let got = ns.search(&request).await.unwrap();
    // The source supplies the candidates (the whole of the nearest ten) and
    // the boost, monotone in distance from the same origin, keeps their order.
    assert_eq!(ids(&got), names(&reference(&model, origin, |_| true, 10)));
    let scores: Vec<f32> = got.hits.iter().map(|h| h.score.unwrap()).collect();
    assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
}

#[tokio::test]
async fn an_exhaustive_geo_nearest_request_equals_the_ranked_one() {
    for kind in [Kind::Tail, Kind::V3, Kind::Mixed] {
        let (ns, _) = written(common::memory(), kind).await;
        for (lat, lon) in ORIGINS {
            let origin = point(lat, lon);
            let ranked = nearest(origin, 15).filter(Some(Predicate::number("k", Compare::Lt, 6.0)));
            let exact = ranked.clone().exhaustive(true);
            let (a, b) = (
                ns.search(&ranked).await.unwrap(),
                ns.search(&exact).await.unwrap(),
            );
            assert_eq!(ids(&a), ids(&b), "{kind:?} {lat},{lon}");
            for (x, y) in a.hits.iter().zip(&b.hits) {
                assert_eq!(x.sources[0].raw, y.sources[0].raw);
            }
        }
        // Fused with a dense source, the one exhaustive pass scores both.
        let origin = point(10.0, 10.0);
        let fused = SearchRequest::dense(vec![0.0, 0.0], 10)
            .source(nearest(origin, 10).sources.remove(0))
            .fusion(Some(Fusion::rrf()));
        let a = ns.search(&fused).await.unwrap();
        let b = ns.search(&fused.clone().exhaustive(true)).await.unwrap();
        assert_eq!(ids(&a), ids(&b), "{kind:?} fused");
    }
}

#[tokio::test]
async fn a_geo_nearest_source_with_a_cursor_pages_without_repeats() {
    let (ns, model) = written(common::memory(), Kind::Mixed).await;
    let origin = point(10.0, 10.0);
    let mut request = nearest(origin, 7);
    request.sources[0] =
        SourceSpec::GeoNearest(GeoNearestSource::new("loc", origin).depth(Some(60)));
    let mut got: Vec<String> = Vec::new();
    let mut at = request.clone();
    for _ in 0..200 {
        let page = ns.search(&at).await.unwrap();
        got.extend(ids(&page));
        match page.next {
            Some(next) => at = request.clone().cursor(Some(next)),
            None => break,
        }
    }
    let mut unique = got.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), got.len(), "a repeat");
    let all = reference(&model, origin, |_| true, usize::MAX);
    assert!(got.len() > 100);
    assert_eq!(got, names(&all));
}
