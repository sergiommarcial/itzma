//! Hybrid search: several sources on one snapshot, one budget and
//! one filter, fused by reciprocal rank fusion, every hit saying where it
//! came from.

#[path = "search_hybrid/cases.rs"]
mod cases;
mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cases::{DEPTH, DIM, ROOMY, TERMS, WithFirst, filters, hybrid, sparse_source, world};
use common::counting::CountingStore;
use common::faulty::FaultyStore;
use common::{Lcg, cas_backends};
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::geo::GeoPoint;
use itzma_core::predicate::TextCompare;
use itzma_core::quant::Sq8Codec;
use itzma_core::search::distance;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, DenseSource, Document, GcOptions, IndexOptions,
    IndexSparseOptions, ItzmaError, LookupSource, Metric, Namespace, Predicate, Schema, SearchHit,
    SearchRequest, SourceMatch, SourceSpec, SparseSource, TraceLevel,
};
use object_store::{ObjectStore, ObjectStoreExt};

/// What reciprocal rank fusion at `k` 60 gives the lists, by hand: ids,
/// scores and each list's raw value and rank.
fn by_hand(lists: &[Vec<SearchHit>], top_k: usize) -> Vec<(String, u32, Vec<SourceMatch>)> {
    let mut fused: std::collections::BTreeMap<String, (f64, Vec<SourceMatch>)> = Default::default();
    for (source, hits) in lists.iter().enumerate() {
        for (at, hit) in hits.iter().enumerate() {
            let rank = at as u32 + 1;
            let entry = fused.entry(hit.id.clone()).or_default();
            entry.0 += 1.0 / (60.0 + f64::from(rank));
            entry.1.push(SourceMatch {
                source,
                raw: hit.sources[0].raw,
                rank,
                label: None,
            });
        }
    }
    let mut out: Vec<(String, u32, Vec<SourceMatch>)> = fused
        .into_iter()
        .map(|(id, (score, matches))| (id, (score as f32).to_bits(), matches))
        .collect();
    out.sort_by(|a, b| {
        f32::from_bits(b.1)
            .total_cmp(&f32::from_bits(a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    out.truncate(top_k);
    out
}

fn shape(hits: &[SearchHit]) -> Vec<(String, u32, Vec<SourceMatch>)> {
    hits.iter()
        .map(|h| (h.id.clone(), h.score.unwrap().to_bits(), h.sources.clone()))
        .collect()
}

#[tokio::test]
async fn hybrid_equals_the_exhaustive_reference_when_probed_in_full() {
    for b in cas_backends() {
        let ns = world(b.store.clone()).await;
        let mut rng = Lcg(77);
        for filter in filters() {
            let query = rng.vector(DIM);
            let dense = ns
                .search(
                    &SearchRequest::dense(query.clone(), DEPTH)
                        .filter(filter.clone())
                        .exhaustive(true),
                )
                .await
                .unwrap()
                .hits;
            let sparse = ns
                .search(
                    &SearchRequest::sparse(TERMS.to_vec(), DEPTH)
                        .filter(filter.clone())
                        .exhaustive(true),
                )
                .await
                .unwrap()
                .hits;
            assert!(!dense.is_empty() && !sparse.is_empty(), "{}", b.name);
            let got = ns
                .search(&hybrid(&query, 10).filter(filter.clone()))
                .await
                .unwrap();
            assert_eq!(
                shape(&got.hits),
                by_hand(&[dense, sparse], 10),
                "{}: {filter:?}",
                b.name
            );
        }
    }
}

#[tokio::test]
async fn a_dense_hit_that_is_also_a_lookup_hit_is_one_hit() {
    let ns = world(common::memory()).await;
    // The nearest dense hit to a record's own vector is that record.
    let target = ns
        .get(
            &["v2-0003"],
            &itzma_core::GetOptions::default().vectors(true),
        )
        .await
        .unwrap();
    let query = target.records[0].vector.clone().unwrap();
    let request = SearchRequest::dense(query, 5)
        .source(SourceSpec::Lookup(LookupSource::new("sku", &["v2-sku-3"])));
    let hits = ns.search(&request).await.unwrap().hits;
    assert_eq!(hits[0].id, "v2-0003");
    assert_eq!(hits.iter().filter(|h| h.id == "v2-0003").count(), 1);
    let sources: Vec<(usize, u32)> = hits[0].sources.iter().map(|m| (m.source, m.rank)).collect();
    assert_eq!(sources, vec![(0, 1), (1, 1)]);
    assert_eq!(hits[0].sources[1].raw, None, "a lookup has no raw score");
    assert_eq!(hits[0].score, Some((2.0 / 61.0) as f32));
}

#[tokio::test]
async fn an_empty_source_leaves_the_other_ranks() {
    let ns = world(common::memory()).await;
    let query = Lcg(9).vector(DIM);
    let nobody = SourceSpec::Sparse(SparseSource::new(vec![(900, 1.0)]));
    let both = SearchRequest::dense(query.clone(), 5).source(nobody);
    let got = ns.search(&both).await.unwrap().hits;
    let alone = ns
        .search(&SearchRequest::dense(query, 5))
        .await
        .unwrap()
        .hits;
    let ids = |hits: &[SearchHit]| hits.iter().map(|h| h.id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&got), ids(&alone));
    for (at, hit) in got.iter().enumerate() {
        assert_eq!(hit.score, Some((1.0 / (60.0 + at as f64 + 1.0)) as f32));
        assert_eq!(hit.sources.len(), 1);
    }
}

/// Two records whose SQ8 distances order one way and whose exact distances
/// the other: the dense source ranks by the exact distance.
#[tokio::test]
async fn an_sq8_rank_inversion_does_not_reach_fusion() {
    let schema = Schema::new(1, Metric::L2);
    let ns = Namespace::create(common::memory(), "docs", schema)
        .await
        .unwrap();
    let doc = |id: &str, x: f32| Document {
        id: id.into(),
        vector: vec![x],
        attrs: None,
        sparse: None,
        payload: None,
        named: Default::default(),
    };
    // 0 and 255 make the codec's step exactly 1.
    let rows = [("a", 10.45), ("b", 10.8), ("lo", 0.0), ("hi", 255.0)];
    ns.upsert(rows.iter().map(|(id, x)| doc(id, *x)).collect())
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(0).nlist(Some(1)))
        .await
        .unwrap();
    let query = [10.6_f32];
    let matrix: Vec<f32> = rows.iter().map(|(_, x)| *x).collect();
    let codec = Sq8Codec::fit(&matrix, 1).unwrap();
    let approx = |x: f32| {
        codec
            .prepare(Metric::L2, &query)
            .distance(&codec.encode(&[x]))
    };
    let exact = |x: f32| distance(Metric::L2, &query, &[x]);
    assert!(approx(10.8) < approx(10.45), "SQ8 puts b first");
    assert!(exact(10.45) < exact(10.8), "exactly, a is first");

    let request = SearchRequest::dense(query.to_vec(), 2)
        .source(SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)])));
    let hits = ns.search(&request).await.unwrap().hits;
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, ["a", "b"]);
    assert_eq!(
        hits[0].sources[0].raw.unwrap().to_bits(),
        exact(10.45).to_bits(),
        "the source's raw value is the exact distance"
    );
}

#[tokio::test]
async fn a_sparse_only_match_is_eligible_inside_the_radius_and_not_outside() {
    let schema =
        Schema::new(4, Metric::L2).with_attrs(AttrSchema::new().field("loc", AttrType::GeoPoint));
    let ns = Namespace::create(common::memory(), "docs", schema)
        .await
        .unwrap();
    // Only the strong record has a sparse vector, so fillers cannot ride
    // both lists past it.
    let at = |id: &str, lat: f64, x: f32, weight: Option<f32>| Document {
        id: id.into(),
        vector: vec![x; 4],
        attrs: Some(serde_json::json!({ "loc": { "lat": lat, "lon": -3.0 } })),
        sparse: weight.map(|w| vec![(7, w)]),
        payload: None,
        named: Default::default(),
    };
    let here = GeoPoint::new(40.0, -3.0).unwrap();
    let mut docs = vec![at("near", 40.0, 9.0, None)];
    for i in 0..60 {
        docs.push(at(&format!("filler-{i:02}"), 40.01, 0.01 * i as f32, None));
    }
    docs.push(at("strong-in", 40.1, 8.0, Some(50.0)));
    ns.upsert(docs).await.unwrap();
    let request = |lat_filter: f64| {
        SearchRequest::dense(vec![0.0; 4], 5)
            .source(SourceSpec::Sparse(SparseSource::new(vec![(7, 1.0)])))
            .filter(Some(Predicate::geo_radius(
                "loc",
                GeoPoint::new(lat_filter, -3.0).unwrap(),
                25_000.0,
            )))
    };
    let inside = ns.search(&request(here.lat)).await.unwrap().hits;
    assert!(inside.iter().any(|h| h.id == "strong-in"), "{inside:?}");
    // The same record, moved outside the radius.
    ns.upsert(vec![at("strong-in", 45.0, 8.0, Some(50.0))])
        .await
        .unwrap();
    let outside = ns.search(&request(here.lat)).await.unwrap().hits;
    assert!(outside.iter().all(|h| h.id != "strong-in"), "{outside:?}");
    // Dropped inside the sparse source as ineligible, not after fusion.
    let traced = ns
        .search(&request(here.lat).trace(TraceLevel::Counts))
        .await
        .unwrap();
    let trace = traced.trace.unwrap();
    let ineligible = |dropped: &std::collections::BTreeMap<itzma_core::DropReason, u64>| {
        dropped
            .get(&itzma_core::DropReason::Ineligible)
            .copied()
            .unwrap_or(0)
    };
    let in_sparse: u64 = trace
        .sources
        .iter()
        .filter(|s| s.request_source == 1)
        .map(|s| ineligible(&s.dropped))
        .sum();
    assert!(in_sparse >= 1, "{trace:?}");
    assert!(trace.stages.iter().all(|s| ineligible(&s.dropped) == 0));
}

#[tokio::test]
async fn asking_for_a_trace_changes_no_hybrid_answer() {
    for b in cas_backends() {
        let ns = world(b.store.clone()).await;
        let query = Lcg(61).vector(DIM);
        for filter in filters() {
            let request = hybrid(&query, 10).filter(filter);
            let plain = ns.search(&request).await.unwrap();
            for level in [TraceLevel::Counts, TraceLevel::ids()] {
                let traced = ns.search(&request.clone().trace(level)).await.unwrap();
                assert_eq!(traced.hits, plain.hits, "{}", b.name);
                assert_eq!(traced.snapshot, plain.snapshot);
                assert!(traced.trace.is_some());
            }
        }
    }
}

/// What another process does under the search: write version B of `sku-7`,
/// and with `merge` also fold it into a merged segment and collect the old one.
async fn act(store: Arc<dyn ObjectStore>, merge: bool, fired: Arc<AtomicBool>) {
    fired.store(true, Ordering::SeqCst);
    let other = Namespace::open(store, "docs").await.unwrap();
    other.upsert(vec![version("b", 0.02)]).await.unwrap();
    if merge {
        other
            .compact(&CompactionOptions {
                max_segments: 1,
                max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
            })
            .await
            .unwrap();
        other
            .gc(&GcOptions {
                min_age: std::time::Duration::ZERO,
                ..GcOptions::default()
            })
            .await
            .unwrap();
    }
}

fn version(tag: &str, x: f32) -> Document {
    Document {
        id: "sku-7".into(),
        vector: vec![x; DIM],
        attrs: Some(serde_json::json!({ "tag": tag })),
        sparse: Some(vec![(1, if tag == "a" { 2.0 } else { 3.0 })]),
        payload: None,
        named: Default::default(),
    }
}

async fn staged(store: Arc<dyn ObjectStore>) -> (Namespace, Arc<FaultyStore>) {
    let schema =
        Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().field("tag", AttrType::Text));
    let writer = Namespace::create(store.clone(), "docs", schema)
        .await
        .unwrap();
    let mut all: Vec<Document> = (0..300)
        .map(|i| Document {
            id: format!("f-{i:04}"),
            vector: vec![0.5 + i as f32 * 0.001; DIM],
            attrs: Some(serde_json::json!({ "tag": "f" })),
            sparse: Some(vec![(2, 1.0), (1, 0.01)]),
            payload: None,
            named: Default::default(),
        })
        .collect();
    all.push(version("a", 0.01));
    writer.upsert(all).await.unwrap();
    writer
        .compact(&CompactionOptions {
            max_segments: 1,
            max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
        })
        .await
        .unwrap();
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

fn consistent(response: &itzma_core::SearchResponse, what: &str) {
    let hit = response
        .hits
        .iter()
        .find(|h| h.id == "sku-7")
        .expect("ranked");
    let tag = hit.attrs.as_ref().unwrap()["tag"].as_str().unwrap();
    let (x, dot) = if tag == "a" { (0.01, 2.0) } else { (0.02, 3.0) };
    assert_eq!(hit.sources.len(), 2, "{what}");
    assert_eq!(
        hit.sources[0].raw.unwrap().to_bits(),
        distance(Metric::L2, &[0.0; DIM], &[x; DIM]).to_bits(),
        "{what}: the dense source read version {tag}"
    );
    assert_eq!(
        hit.sources[1].raw,
        Some(dot),
        "{what}: the sparse source read version {tag}"
    );
    if tag == "b" {
        assert!(
            response.snapshot.seq >= 2,
            "{what}: B ranked but not in the snapshot"
        );
    }
}

fn two_sources() -> SearchRequest {
    SearchRequest::dense(vec![0.0; DIM], 3)
        .source(SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)])))
}

#[tokio::test]
async fn a_write_between_the_sources_reads_is_not_mixed_in() {
    for needle in ["index-", "sparse-idx-"] {
        for b in cas_backends() {
            let (ns, faulty) = staged(b.store.clone()).await;
            let fired = Arc::new(AtomicBool::new(false));
            faulty.before_get(needle, act(b.store.clone(), false, fired.clone()));
            let response = ns.search(&two_sources()).await.unwrap();
            assert!(
                fired.load(Ordering::SeqCst),
                "{}: the hook never ran",
                b.name
            );
            consistent(&response, &format!("{} {needle}", b.name));
        }
    }
}

#[tokio::test]
async fn a_merge_and_collection_under_the_search_replan_every_source() {
    for needle in ["index-", "sparse-idx-"] {
        for b in cas_backends() {
            let (ns, faulty) = staged(b.store.clone()).await;
            let fired = Arc::new(AtomicBool::new(false));
            faulty.before_get(needle, act(b.store.clone(), true, fired.clone()));
            let response = ns
                .search(&two_sources().trace(TraceLevel::Counts))
                .await
                .unwrap();
            assert!(
                fired.load(Ordering::SeqCst),
                "{}: the hook never ran",
                b.name
            );
            consistent(&response, &format!("{} {needle}", b.name));
            let trace = response.trace.as_ref().expect("a trace when asked");
            assert_eq!(trace.attempts, 2, "{}: one replan", b.name);
            assert_eq!(trace.snapshot, response.snapshot, "{}", b.name);
            let fresh = ns.search(&two_sources()).await.unwrap();
            assert_eq!(
                response.hits, fresh.hits,
                "{}: the replanned answer",
                b.name
            );
            assert_eq!(
                response
                    .hits
                    .iter()
                    .find(|h| h.id == "sku-7")
                    .unwrap()
                    .attrs,
                version("b", 0.02).attrs,
                "{}: the replan reads version B in both sources",
                b.name
            );
        }
    }
}

#[tokio::test]
async fn a_diverse_search_replans_every_source_and_every_round() {
    use itzma_core::{Diversity, GroupBy};
    // Two tags among the records and a cap of one per tag: the page stays
    // short, so every attempt also runs expansion rounds.
    let diverse = || {
        two_sources()
            .diversity(Some(Diversity::new().group_by(GroupBy::new("tag", 1))))
            .trace(TraceLevel::Counts)
    };
    for needle in ["index-", "sparse-idx-"] {
        for b in cas_backends() {
            let (ns, faulty) = staged(b.store.clone()).await;
            let fired = Arc::new(AtomicBool::new(false));
            faulty.before_get(needle, act(b.store.clone(), true, fired.clone()));
            let response = ns.search(&diverse()).await.unwrap();
            assert!(fired.load(Ordering::SeqCst), "{}: no hook", b.name);
            let trace = response.trace.as_ref().expect("a trace when asked");
            assert_eq!(trace.attempts, 2, "{}: one replan", b.name);
            assert_eq!(trace.snapshot, response.snapshot, "{}", b.name);
            assert!(response.rounds > 0, "{}: the page was short", b.name);
            let fresh = ns.search(&diverse()).await.unwrap();
            assert_eq!(response.hits, fresh.hits, "{}: the replanned page", b.name);
            assert_eq!(response.rounds, fresh.rounds, "{}", b.name);
        }
    }
}

#[tokio::test]
async fn a_ranked_search_replans_every_source_and_its_boosts() {
    use itzma_core::predicate::TextCompare;
    let boosted = || {
        two_sources().boost(itzma_core::Boost::Match {
            predicate: Predicate::text("tag", TextCompare::Eq, "b"),
            weight: 0.5,
            label: Some("is b".to_owned()),
        })
    };
    for needle in ["index-", "sparse-idx-"] {
        for b in cas_backends() {
            let (ns, faulty) = staged(b.store.clone()).await;
            let fired = Arc::new(AtomicBool::new(false));
            faulty.before_get(needle, act(b.store.clone(), true, fired.clone()));
            let response = ns
                .search(&boosted().explain(true).trace(TraceLevel::Counts))
                .await
                .unwrap();
            assert!(fired.load(Ordering::SeqCst), "{}: no hook", b.name);
            assert_eq!(response.trace.as_ref().unwrap().attempts, 2, "{}", b.name);
            consistent(&response, &format!("{} {needle}", b.name));
            let hit = response.hits.iter().find(|h| h.id == "sku-7").unwrap();
            let line = &hit.explanation.as_ref().unwrap().contributions[0];
            assert_eq!(
                line.input,
                itzma_core::ContributionInput::Matched(true),
                "{}: the boost read version B",
                b.name
            );
            let fresh = ns.search(&boosted().explain(true)).await.unwrap();
            assert_eq!(
                response.hits, fresh.hits,
                "{}: the replanned answer",
                b.name
            );
        }
    }
}

#[tokio::test]
async fn a_pin_reads_the_state_every_source_read() {
    for b in cas_backends() {
        let (ns, faulty) = staged(b.store.clone()).await;
        let fired = Arc::new(AtomicBool::new(false));
        faulty.before_get("index-", act(b.store.clone(), true, fired.clone()));
        let request = two_sources().pin(itzma_core::Pin::Ids(vec!["sku-7".to_owned()]));
        let response = ns.search(&request).await.unwrap();
        assert!(fired.load(Ordering::SeqCst), "{}: no hook", b.name);
        assert_eq!(response.hits[0].id, "sku-7", "{}", b.name);
        assert_eq!(
            response.hits[0].attrs,
            version("b", 0.02).attrs,
            "{}: the pin read the replanned state",
            b.name
        );
        assert_eq!(
            response.hits.iter().filter(|h| h.id == "sku-7").count(),
            1,
            "{}",
            b.name
        );
    }
}

#[tokio::test]
async fn a_depth_below_top_k_gives_a_shorter_page_and_no_error() {
    let ns = world(common::memory()).await;
    let query = Lcg(3).vector(DIM);
    let request = SearchRequest::dense(query, 10)
        .with_first(SourceSpec::Dense(
            DenseSource::new(Lcg(3).vector(DIM)).depth(Some(3)),
        ))
        .source(SourceSpec::Sparse(
            SparseSource::new(TERMS.to_vec()).depth(Some(3)),
        ));
    let hits = ns.search(&request).await.unwrap().hits;
    assert!((3..=6).contains(&hits.len()), "{}", hits.len());
}

#[tokio::test]
async fn a_top_k_of_zero_reads_the_snapshot_and_returns_nothing() {
    let ns = world(common::memory()).await;
    let lookup = SourceSpec::Lookup(LookupSource::new("sku", &["v1-sku-1"]));
    let response = ns
        .search(&SearchRequest::dense(vec![0.0; DIM], 0).source(lookup))
        .await
        .unwrap();
    assert!(response.hits.is_empty());
    assert!(response.snapshot.seq > 0);
    let with_sparse = SearchRequest::dense(vec![0.0; DIM], 0).source(sparse_source());
    assert!(matches!(
        ns.search(&with_sparse).await,
        Err(ItzmaError::InvalidQuery(_))
    ));
}

#[tokio::test]
async fn the_read_budget_is_shared_by_the_sources() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let writer = Namespace::create(store.clone(), "docs", Schema::new(DIM, Metric::L2))
        .await
        .unwrap();
    let mut rng = Lcg(2);
    writer
        .upsert(
            (0..400)
                .map(|i| Document {
                    id: format!("d-{i:04}"),
                    vector: rng.vector(DIM),
                    attrs: None,
                    sparse: None,
                    payload: None,
                    named: Default::default(),
                })
                .collect(),
        )
        .await
        .unwrap();
    writer.compact(&ROOMY).await.unwrap();
    let exact = |seed: u64| SourceSpec::Dense(DenseSource::new(Lcg(seed).vector(DIM)).exact(true));
    let one = SearchRequest::dense(vec![0.0; DIM], 3).with_first(exact(1));
    let ns = Namespace::open(store, "docs").await.unwrap();
    counting.reset();
    ns.search(&one).await.unwrap();
    let one_source = counting.bytes();
    assert!(one_source > 0);
    let tight = ns.with_read_budget(one_source + one_source / 2);
    tight.search(&one).await.expect("one source fits");
    let two = one.clone().source(exact(2));
    assert!(matches!(
        tight.search(&two).await,
        Err(ItzmaError::ReadBudgetExceeded { .. })
    ));
}

fn tag_even() -> Option<Predicate> {
    Some(Predicate::Text {
        field: "tag".into(),
        op: TextCompare::Eq,
        value: "even".into(),
    })
}

#[tokio::test]
async fn exhaustive_hybrid_equals_the_default_path() {
    for b in cas_backends() {
        let ns = world(b.store.clone()).await;
        let mut rng = Lcg(31);
        for filter in filters() {
            let query = rng.vector(DIM);
            let request = hybrid(&query, 10).filter(filter.clone());
            let default = ns.search(&request).await.unwrap();
            let reference = ns.search(&request.clone().exhaustive(true)).await.unwrap();
            assert_eq!(default.hits, reference.hits, "{}: {filter:?}", b.name);
            assert_eq!(default.snapshot, reference.snapshot);
        }
    }
}

#[tokio::test]
async fn an_exhaustive_hybrid_with_a_lookup_source_is_one_snapshot_too() {
    let ns = world(common::memory()).await;
    let query = Lcg(8).vector(DIM);
    let request = hybrid(&query, 10)
        .source(SourceSpec::Lookup(LookupSource::new(
            "sku",
            &["tail-sku-1", "v2-sku-2"],
        )))
        .fusion(Some(itzma_core::Fusion::Rrf {
            k: 60,
            weights: Some(vec![1.0, 1.0, 5.0]),
        }))
        .filter(tag_even());
    let default = ns.search(&request).await.unwrap();
    let reference = ns.search(&request.exhaustive(true)).await.unwrap();
    assert_eq!(default.hits, reference.hits);
    assert!(
        reference
            .hits
            .iter()
            .any(|h| h.sources.iter().any(|m| m.source == 2)),
        "a lookup hit is in the answer"
    );
}

#[tokio::test]
async fn an_exhaustive_hybrid_reads_the_namespace_once() {
    let counting = Arc::new(CountingStore::default());
    let store = counting.clone() as Arc<dyn ObjectStore>;
    let writer = Namespace::create(store.clone(), "docs", cases::schema())
        .await
        .unwrap();
    writer
        .upsert(cases::docs(&mut Lcg(12), "flat", 600))
        .await
        .unwrap();
    writer.compact(&ROOMY).await.unwrap();
    let ns = Namespace::open(store, "docs").await.unwrap();
    let query = Lcg(13).vector(DIM);
    let data_reads = |paths: Vec<String>| paths.iter().filter(|p| p.contains("data.bin")).count();
    counting.reset();
    ns.search(&SearchRequest::dense(query.clone(), 10).exhaustive(true))
        .await
        .unwrap();
    let one_source = data_reads(counting.paths());
    counting.reset();
    ns.search(&hybrid(&query, 10).exhaustive(true))
        .await
        .unwrap();
    assert!(one_source > 0);
    assert_eq!(
        data_reads(counting.paths()),
        one_source,
        "two sources, one pass: {:?}",
        counting.paths()
    );
}

#[tokio::test]
async fn an_exhaustive_hybrid_ignores_a_damaged_index() {
    use futures::TryStreamExt;
    use object_store::path::Path;
    for b in cas_backends() {
        let ns = world(b.store.clone()).await;
        let query = Lcg(21).vector(DIM);
        let request = hybrid(&query, 10);
        let before = ns.search(&request).await.unwrap();
        let objects: Vec<Path> = b
            .store
            .list(Some(&Path::from("docs/segments")))
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap();
        let mut damaged = 0;
        for path in objects {
            let name = path.as_ref();
            if name.contains("/index-") || name.contains("/sparse-idx-") {
                b.store
                    .put(&path, bytes::Bytes::from_static(b"not an index").into())
                    .await
                    .unwrap();
                damaged += 1;
            }
        }
        assert!(damaged >= 2, "{}: an index of each kind", b.name);
        let normal = ns.search(&request).await;
        assert!(
            matches!(
                normal,
                Err(ItzmaError::CorruptIndex { .. } | ItzmaError::CorruptSparseIndex { .. })
            ),
            "{}: {normal:?}",
            b.name
        );
        let reference = ns.search(&request.exhaustive(true)).await.unwrap();
        assert_eq!(reference.hits, before.hits, "{}", b.name);
    }
}

/// The WAL tail is read alongside the segments, as a one-source search reads
/// it, not before them: a hook holds up the tail's first object, and the first
/// read of a segment must not wait for it to finish.
#[tokio::test]
async fn the_sources_do_not_wait_for_the_tail() {
    let (_, faulty_store) = {
        let store = common::memory();
        let (ns, faulty) = staged(store.clone()).await;
        // A write the handle has not seen: its tail is not empty.
        let other = Namespace::open(store.clone(), "docs").await.unwrap();
        other.upsert(vec![version("c", 0.03)]).await.unwrap();
        drop(ns);
        (store, faulty)
    };
    let ns = Namespace::open(faulty_store.clone() as Arc<dyn ObjectStore>, "docs")
        .await
        .unwrap();
    let tail_done = Arc::new(AtomicBool::new(false));
    let tail_was_read = Arc::new(AtomicBool::new(false));
    let segment_waited = Arc::new(AtomicBool::new(false));
    let (done, read) = (tail_done.clone(), tail_was_read.clone());
    faulty_store.before_get("/wal/", async move {
        read.store(true, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        done.store(true, Ordering::SeqCst);
    });
    let (done, waited) = (tail_done.clone(), segment_waited.clone());
    faulty_store.before_get("data.bin", async move {
        waited.store(done.load(Ordering::SeqCst), Ordering::SeqCst);
    });
    let response = ns.search(&two_sources()).await.unwrap();
    assert!(!response.hits.is_empty());
    assert!(
        tail_was_read.load(Ordering::SeqCst),
        "the tail hook never ran"
    );
    assert!(
        !segment_waited.load(Ordering::SeqCst),
        "the segments were not read until the tail was"
    );
}

/// Two phrasings of one question: labels name the sources on every match, and
/// best rank scores a record by the better of its two ranks.
#[tokio::test]
async fn labelled_sources_and_best_rank_name_where_a_hit_came_from() {
    let ns = world(common::memory()).await;
    let query = Lcg(5).vector(DIM);
    let other = Lcg(6).vector(DIM);
    let mut request = SearchRequest::dense(query.clone(), 5)
        .source(SourceSpec::Dense(
            itzma_core::DenseSource::new(other.clone()).label("hyde"),
        ))
        .fusion(Some(itzma_core::Fusion::BestRank));
    request.sources[0] = SourceSpec::Dense(itzma_core::DenseSource::new(query).label("question"));
    let response = ns.search(&request).await.unwrap();
    assert!(!response.hits.is_empty());
    for hit in &response.hits {
        for found in &hit.sources {
            let want = ["question", "hyde"][found.source];
            assert_eq!(found.label.as_deref(), Some(want));
        }
        let best = hit.sources.iter().map(|m| m.rank).min().unwrap();
        assert_eq!(hit.score, Some((1.0 / f64::from(best)) as f32));
    }
    assert!(response.truncated_sources.is_empty());
    // The same request without labels answers the same ids in the same order.
    let mut bare = request.clone();
    for source in &mut bare.sources {
        if let SourceSpec::Dense(dense) = source {
            dense.label = None;
        }
    }
    let plain = ns.search(&bare).await.unwrap();
    let ids = |r: &itzma_core::SearchResponse| -> Vec<String> {
        r.hits.iter().map(|h| h.id.clone()).collect()
    };
    assert_eq!(ids(&plain), ids(&response));
    assert!(
        plain
            .hits
            .iter()
            .all(|h| h.sources.iter().all(|m| m.label.is_none()))
    );
}

/// Best rank breaks a tie by the number of sources that returned a record,
/// and a request that is scored (a floor, here) keeps that rule.
#[tokio::test]
async fn best_rank_keeps_its_source_count_tie_rule_when_the_request_is_scored() {
    use itzma_core::{DenseSource, Fusion, Metric, SearchRequest, SourceSpec};
    let ns = Namespace::create(common::memory(), "docs", Schema::new(1, Metric::L2))
        .await
        .unwrap();
    let doc = |id: &str, x: f32| Document {
        id: id.into(),
        vector: vec![x],
        attrs: None,
        sparse: None,
        payload: None,
        named: Default::default(),
    };
    ns.upsert(vec![doc("p", 0.0), doc("q", 1.0)]).await.unwrap();
    // p is first in the first source; q is first in the second (depth 1) and
    // second in the first: both best rank 1, q in two sources, p in one.
    let request = |floor: Option<f32>| {
        let mut request = SearchRequest::dense(vec![0.0], 2)
            .fusion(Some(Fusion::BestRank))
            .min_base(floor);
        request.sources[0] = SourceSpec::Dense(DenseSource::new(vec![0.0]).depth(Some(2)));
        request.source(SourceSpec::Dense(
            DenseSource::new(vec![1.0]).depth(Some(1)),
        ))
    };
    let ids = |response: itzma_core::SearchResponse| -> Vec<String> {
        response.hits.into_iter().map(|h| h.id).collect()
    };
    assert_eq!(ids(ns.search(&request(None)).await.unwrap()), ["q", "p"]);
    assert_eq!(
        ids(ns.search(&request(Some(0.0))).await.unwrap()),
        ["q", "p"]
    );
}
