//! Search tracing: every proposed candidate accounted for, the same
//! trace on every run, and no answer changed by asking for one.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use common::latency::Latency;
use common::{Lcg, cas_backends};
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::predicate::TextCompare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, DropReason, IndexAttrsOptions, IndexOptions,
    IndexSparseOptions, Metric, Namespace, Predicate, Schema, SearchRequest, SearchResponse,
    SourceLabel, Stage, Trace, TraceLevel,
};
use object_store::ObjectStore;

const DIM: usize = 8;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().indexed_field("tag", AttrType::Text))
}

fn docs(rng: &mut Lcg, prefix: &str, n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| Document {
            id: format!("{prefix}-{i:04}"),
            vector: rng.vector(DIM),
            attrs: Some(serde_json::json!({ "tag": if i % 10 == 0 { "rare" } else { "common" } })),
            sparse: Some(vec![((i % 7) as u32, 1.0), (7 + (i % 5) as u32, 0.5)]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}

fn rare() -> Option<Predicate> {
    Some(Predicate::Text {
        field: "tag".into(),
        op: TextCompare::Eq,
        value: "rare".into(),
    })
}

/// Four indexed segments, an unindexed one, 50 overwrites of the first
/// segment's ids in the tail, and an attribute index on `tag`.
async fn populated(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(21);
    for prefix in ["a", "b", "c", "d"] {
        ns.upsert(docs(&mut rng, prefix, 300)).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    ns.index(&IndexOptions::default().min_rows(0).nlist(Some(4)))
        .await
        .unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    ns.upsert(docs(&mut rng, "e", 40)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.upsert(docs(&mut rng, "a", 50)).await.unwrap();
    ns
}

fn requests() -> Vec<SearchRequest> {
    let query = vec![0.1; DIM];
    let sparse = vec![(3, 1.0), (8, 2.0)];
    vec![
        SearchRequest::dense(query.clone(), 10),
        SearchRequest::dense(query, 10).filter(rare()),
        SearchRequest::sparse(sparse.clone(), 10),
        SearchRequest::sparse(sparse, 10).filter(rare()),
    ]
}

async fn traced(
    ns: &Namespace,
    request: &SearchRequest,
    level: TraceLevel,
) -> (SearchResponse, Trace) {
    let response = ns.search(&request.clone().trace(level)).await.unwrap();
    let trace = response.trace.clone().expect("a trace when asked");
    (response, trace)
}

fn dropped(map: &std::collections::BTreeMap<DropReason, u64>, reason: DropReason) -> u64 {
    map.get(&reason).copied().unwrap_or(0)
}

#[tokio::test]
async fn trace_off_returns_none() {
    let ns = populated(common::memory()).await;
    for request in requests() {
        assert!(ns.search(&request).await.unwrap().trace.is_none());
    }
}

#[tokio::test]
async fn every_proposed_row_is_kept_or_dropped() {
    for backend in cas_backends() {
        let ns = populated(backend.store.clone()).await;
        for request in requests() {
            for exhaustive in [false, true] {
                let request = request.clone().exhaustive(exhaustive);
                let (_, trace) = traced(&ns, &request, TraceLevel::Counts).await;
                for source in &trace.sources {
                    let accounted = source.kept
                        + dropped(&source.dropped, DropReason::Shadowed)
                        + dropped(&source.dropped, DropReason::Ineligible)
                        + dropped(&source.dropped, DropReason::Pruned);
                    assert_eq!(source.proposed, accounted, "{}: {source:?}", backend.name);
                }
            }
        }
    }
}

#[tokio::test]
async fn shadowing_is_traced() {
    let ns = populated(common::memory()).await;
    let (_, trace) = traced(
        &ns,
        &SearchRequest::dense(vec![0.1; DIM], 300),
        TraceLevel::ids(),
    )
    .await;
    let shadowed: Vec<&str> = trace
        .sources
        .iter()
        .flat_map(|s| s.ids.iter().flat_map(|ids| ids.ids.iter()))
        .filter(|id| id.reason == Some(DropReason::Shadowed))
        .map(|id| id.id.as_str())
        .collect();
    assert!(!shadowed.is_empty());
    for id in shadowed {
        let n: usize = id
            .strip_prefix("a-")
            .expect("only a- ids are overwritten")
            .parse()
            .unwrap();
        assert!(n < 50, "{id} was not overwritten");
    }
}

#[tokio::test]
async fn a_filter_is_traced_as_ineligible() {
    let ns = populated(common::memory()).await;
    let request = SearchRequest::dense(vec![0.1; DIM], 10).filter(rare());
    let (response, trace) = traced(&ns, &request, TraceLevel::ids()).await;
    let ineligible: u64 = trace
        .sources
        .iter()
        .map(|s| {
            dropped(&s.dropped, DropReason::Ineligible) + dropped(&s.dropped, DropReason::Pruned)
        })
        .sum();
    assert!(ineligible > 0);
    let kept: Vec<&str> = trace
        .sources
        .iter()
        .flat_map(|s| s.ids.iter().flat_map(|ids| ids.ids.iter()))
        .filter(|id| id.reason.is_none())
        .map(|id| id.id.as_str())
        .collect();
    for hit in &response.hits {
        assert!(
            kept.contains(&hit.id.as_str()),
            "{} is not a kept candidate",
            hit.id
        );
    }
}

#[tokio::test]
async fn pruning_is_traced() {
    let ns = populated(common::memory()).await;
    // With top_k 1 the rare filter is not selective enough for filter-first
    //, so the indexed sources search through their cursors and
    // prune their candidates by the attribute index.
    let request = SearchRequest::dense(vec![0.1; DIM], 1).filter(rare());
    let (_, trace) = traced(&ns, &request, TraceLevel::Counts).await;
    let pruned: u64 = trace
        .sources
        .iter()
        .map(|s| dropped(&s.dropped, DropReason::Pruned))
        .sum();
    assert!(pruned > 0, "{trace:?}");
}

#[tokio::test]
async fn the_page_is_traced() {
    let ns = populated(common::memory()).await;
    for request in requests() {
        let (response, trace) = traced(&ns, &request, TraceLevel::Counts).await;
        let kept: u64 = trace.sources.iter().map(|s| s.kept).sum();
        let hits = response.hits.len() as u64;
        assert_eq!(trace.stages.len(), 2, "{trace:?}");
        let page = &trace.stages[0];
        assert_eq!(
            (page.stage, page.input, page.output),
            (Stage::Page, kept, hits)
        );
        assert_eq!(dropped(&page.dropped, DropReason::OutsidePage), kept - hits);
        let hydrate = &trace.stages[1];
        assert_eq!(
            (hydrate.stage, hydrate.input, hydrate.output),
            (Stage::Hydrate, hits, hits)
        );
        assert_eq!(trace.snapshot, response.snapshot);
        assert_eq!(trace.attempts, 1);
    }
}

#[tokio::test]
async fn requests_and_bytes_match_a_counting_store() {
    let counting = Arc::new(CountingStore::default());
    let ns = populated(counting.clone() as Arc<dyn ObjectStore>).await;
    for request in requests() {
        counting.reset();
        let (_, trace) = traced(&ns, &request, TraceLevel::Counts).await;
        let paths = counting.paths();
        let counted = paths
            .iter()
            .filter(|p| p.contains("/segments/") || p.contains("/wal/"))
            .count();
        let requests: u64 = trace.sources.iter().map(|s| s.requests).sum();
        assert_eq!(requests as usize, counted, "{paths:?}");
        assert!(trace.sources.iter().map(|s| s.bytes).sum::<u64>() > 0);
    }
}

#[tokio::test]
async fn an_exhaustive_trace_has_one_source() {
    let ns = populated(common::memory()).await;
    let request = SearchRequest::dense(vec![0.1; DIM], 10).exhaustive(true);
    let (_, trace) = traced(&ns, &request, TraceLevel::Counts).await;
    assert_eq!(trace.sources.len(), 1);
    assert_eq!(trace.sources[0].source, SourceLabel::Exhaustive);
    // 4 x 300 + 40 live documents; the tail overwrites ids that already exist.
    assert_eq!(trace.sources[0].proposed, 1_240);
}

/// `n` documents around `centre` in every dimension.
fn around(rng: &mut Lcg, prefix: &str, n: usize, centre: f32, rare_every: usize) -> Vec<Document> {
    (0..n)
        .map(|i| Document {
            id: format!("{prefix}-{i:04}"),
            vector: (0..DIM).map(|_| centre + rng.next_f32() * 0.5).collect(),
            attrs: Some(serde_json::json!({
                "tag": if i % rare_every == 0 { "rare" } else { "common" }
            })),
            sparse: Some(vec![(1, 1.0)]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}

/// One indexed segment near the origin, all `rare`, and three far from it
/// with one `rare` row in 100, a far unindexed one and a near tail. Filtered
/// on `rare`, a far source is short of matches after its first batch, so
/// whether it stops on the shared bound or reads on depends on whether the
/// near one has offered to the bound yet, which is timing.
async fn near_and_far(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(31);
    for (prefix, centre, rare_every) in [
        ("near", 0.0, 1),
        ("far1", 10.0, 100),
        ("far2", 12.0, 100),
        ("far3", 14.0, 100),
    ] {
        ns.upsert(around(&mut rng, prefix, 300, centre, rare_every))
            .await
            .unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    ns.index(&IndexOptions::default().min_rows(0).nlist(Some(4)))
        .await
        .unwrap();
    ns.upsert(around(&mut rng, "far4", 40, 16.0, 100))
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.upsert(around(&mut rng, "tail", 5, 0.0, 1))
        .await
        .unwrap();
    ns
}

#[tokio::test]
async fn a_trace_is_the_same_on_every_run() {
    // Built on the plain store, then queried through one whose reads each
    // wait a random few milliseconds, so the sources of one query really
    // finish in a different order from run to run.
    let base = common::memory();
    near_and_far(base.clone()).await;
    let jittered = Latency::jittered(base, std::time::Duration::from_millis(3), 7);
    let ns = Arc::new(
        Namespace::open(jittered as Arc<dyn ObjectStore>, "docs")
            .await
            .unwrap(),
    );
    let query = vec![0.0; DIM];
    let cases = [
        SearchRequest::dense(query.clone(), 10),
        SearchRequest::dense(query, 10).filter(rare()),
    ];
    for request in cases {
        let request = request.trace(TraceLevel::ids());
        let mut first: Option<Trace> = None;
        for concurrent in 1..=8 {
            let runs = (0..concurrent).map(|_| {
                let (ns, request) = (Arc::clone(&ns), request.clone());
                tokio::spawn(async move { ns.search(&request).await.unwrap() })
            });
            for run in futures::future::join_all(runs).await {
                let mut trace = run.unwrap().trace.unwrap();
                for source in &mut trace.sources {
                    source.requests = 0;
                    source.bytes = 0;
                }
                match &first {
                    None => first = Some(trace),
                    Some(first) => assert_eq!(&trace, first, "{request:?}"),
                }
            }
        }
    }
}

#[tokio::test]
async fn the_trace_changes_no_answer() {
    let ns = populated(common::memory()).await;
    for request in requests() {
        for exhaustive in [false, true] {
            let request = request.clone().exhaustive(exhaustive);
            let plain = ns.search(&request).await.unwrap();
            let traced = ns
                .search(&request.clone().trace(TraceLevel::ids()))
                .await
                .unwrap();
            assert_eq!(traced.hits, plain.hits, "{request:?}");
            assert_eq!(traced.snapshot, plain.snapshot, "{request:?}");
        }
    }
}

#[tokio::test]
async fn ids_are_capped_and_counted() {
    let ns = populated(common::memory()).await;
    let request = SearchRequest::dense(vec![0.1; DIM], 10)
        .exhaustive(true)
        .trace(TraceLevel::Ids { max_per_stage: 7 });
    let trace = ns.search(&request).await.unwrap().trace.unwrap();
    let ids = trace.sources[0].ids.as_ref().unwrap();
    assert_eq!(ids.ids.len(), 7);
    assert_eq!(ids.omitted, trace.sources[0].proposed - 7);
}

/// A flat run labels both segment versions, and the tail keeps its own label.
#[tokio::test]
async fn labels_follow_their_sources_over_mixed_versions() {
    for backend in cas_backends() {
        let store = backend.store.clone();
        let ns = Namespace::create(store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut rng = Lcg(41);
        ns.upsert(around(&mut rng, "old", 20, 5.0, 1))
            .await
            .unwrap();
        ns.compact(&ROOMY).await.unwrap();
        common::set_segment_format(&*store, 3).await;
        let ns = {
            drop(ns);
            Namespace::open(store.clone(), "docs").await.unwrap()
        };
        ns.upsert(around(&mut rng, "new", 20, 5.0, 1))
            .await
            .unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.upsert(around(&mut rng, "tail", 2, 0.0, 1))
            .await
            .unwrap();
        assert_eq!(common::live_segment_versions(&*store).await, vec![2, 3]);

        let request = SearchRequest::dense(vec![0.0; DIM], 2);
        let (_, trace) = traced(&ns, &request, TraceLevel::Counts).await;
        let labels: Vec<&SourceLabel> = trace.sources.iter().map(|s| &s.source).collect();
        assert_eq!(labels.len(), 2, "{}: {labels:?}", backend.name);
        assert!(matches!(labels[0], SourceLabel::Run { segments } if segments.len() == 2));
        assert_eq!(labels[1], &SourceLabel::Tail, "{}", backend.name);
        assert_eq!(
            trace.sources[1].kept, 2,
            "{}: the tail holds both hits",
            backend.name
        );
        assert!(
            trace.sources[1].requests > 0,
            "{}: the tail's reads",
            backend.name
        );
    }
}

/// The trace says how each source searched: filter-first where the attribute
/// index left few rows, the cursor where it left many or none, flat for the
/// tail and unindexed runs.
#[tokio::test]
async fn the_trace_names_each_sources_plan() {
    let ns = populated(common::memory()).await;
    let rare = SearchRequest::dense(vec![0.1; DIM], 10).filter(rare());
    let (_, trace) = traced(&ns, &rare, TraceLevel::Counts).await;
    for source in &trace.sources {
        match &source.source {
            SourceLabel::Segment { .. } => {
                assert!(
                    matches!(source.plan, itzma_core::SourcePlan::FilterFirst { .. }),
                    "{source:?}"
                );
                assert_eq!(source.stop, itzma_core::SourceStop::Exhausted, "{source:?}");
            }
            _ => assert_eq!(source.plan, itzma_core::SourcePlan::Flat, "{source:?}"),
        }
    }
    let unfiltered = SearchRequest::dense(vec![0.1; DIM], 10);
    let (_, trace) = traced(&ns, &unfiltered, TraceLevel::Counts).await;
    let indexed = trace
        .sources
        .iter()
        .find(|s| matches!(s.source, SourceLabel::Segment { .. }))
        .unwrap();
    assert_eq!(
        indexed.plan,
        itzma_core::SourcePlan::Cursor { resolved: None }
    );
}

#[tokio::test]
async fn a_lookup_trace_counts_what_it_read() {
    let counting = Arc::new(CountingStore::default());
    let ns = populated(counting.clone() as Arc<dyn ObjectStore>).await;
    let request = SearchRequest::lookup("tag", &["rare"], 5);
    counting.reset();
    let (response, trace) = traced(&ns, &request, TraceLevel::Counts).await;
    assert_eq!(response.hits.len(), 5);
    let paths = counting.paths();
    let counted = paths
        .iter()
        .filter(|p| p.contains("/segments/") || p.contains("/wal/"))
        .count();
    let [source] = trace.sources.as_slice() else {
        panic!("one source: {:?}", trace.sources);
    };
    assert!(counted > 0);
    assert_eq!(source.requests as usize, counted, "{paths:?}");
    assert!(source.bytes > 0);
}

fn hybrid_request() -> SearchRequest {
    use itzma_core::{LookupSource, SourceSpec, SparseSource};
    SearchRequest::dense(vec![0.1; DIM], 10)
        .source(SourceSpec::Sparse(SparseSource::new(vec![
            (3, 1.0),
            (8, 2.0),
        ])))
        .source(SourceSpec::Lookup(LookupSource::new("tag", &["rare"])))
}

fn per_request_source(trace: &Trace, request_source: usize) -> Vec<&itzma_core::SourceTrace> {
    trace
        .sources
        .iter()
        .filter(|s| s.request_source == request_source)
        .collect()
}

#[tokio::test]
async fn every_row_a_hybrid_source_proposed_is_kept_or_dropped() {
    let ns = populated(common::memory()).await;
    for request in [hybrid_request(), hybrid_request().filter(rare())] {
        let (_, trace) = traced(&ns, &request, TraceLevel::Counts).await;
        for at in 0..3 {
            let sources = per_request_source(&trace, at);
            assert!(!sources.is_empty(), "request source {at}: {trace:?}");
            for source in sources {
                let gone = dropped(&source.dropped, DropReason::Shadowed)
                    + dropped(&source.dropped, DropReason::Ineligible)
                    + dropped(&source.dropped, DropReason::Pruned);
                assert_eq!(source.proposed, source.kept + gone, "{source:?}");
            }
        }
        assert!(trace.sources.iter().all(|s| s.request_source < 3));
    }
}

#[tokio::test]
async fn the_fuse_stage_accounts_for_the_lists() {
    let ns = populated(common::memory()).await;
    let mut request = hybrid_request();
    for source in &mut request.sources {
        match source {
            itzma_core::SourceSpec::Dense(dense) => dense.depth = Some(50),
            itzma_core::SourceSpec::Sparse(sparse) => sparse.depth = Some(50),
            itzma_core::SourceSpec::Lookup(lookup) => lookup.depth = Some(50),
            _ => {}
        }
    }
    let (response, trace) = traced(
        &ns,
        &request,
        TraceLevel::Ids {
            max_per_stage: 1_000,
        },
    )
    .await;
    let stages: Vec<Stage> = trace.stages.iter().map(|s| s.stage).collect();
    assert_eq!(stages, [Stage::Fuse, Stage::Page, Stage::Hydrate]);
    let (fuse, page) = (&trace.stages[0], &trace.stages[1]);
    let kept: u64 = trace.sources.iter().map(|s| s.kept).sum();
    assert!(fuse.output < fuse.input, "the lists overlap: {fuse:?}");
    assert!(fuse.input <= kept, "{fuse:?} against {kept} kept");
    assert_eq!(page.input, fuse.output);
    assert_eq!(page.output, response.hits.len() as u64);
    assert_eq!(
        dropped(&page.dropped, DropReason::OutsidePage),
        fuse.output - page.output
    );
    let cut = page.ids.as_ref().unwrap();
    assert_eq!(
        cut.ids.len() as u64 + cut.omitted,
        fuse.output - page.output
    );
    assert!(
        cut.ids
            .iter()
            .all(|row| response.hits.iter().all(|h| h.id != row.id))
    );
}

#[tokio::test]
async fn a_one_source_trace_keeps_its_phase_0_shape() {
    let ns = populated(common::memory()).await;
    let (_, trace) = traced(
        &ns,
        &SearchRequest::dense(vec![0.1; DIM], 10),
        TraceLevel::Counts,
    )
    .await;
    assert!(trace.sources.iter().all(|s| s.request_source == 0));
    let stages: Vec<Stage> = trace.stages.iter().map(|s| s.stage).collect();
    assert_eq!(stages, [Stage::Page, Stage::Hydrate]);
}

#[tokio::test]
async fn an_exhaustive_hybrid_trace_has_a_source_per_scorer() {
    let ns = populated(common::memory()).await;
    let (_, trace) = traced(&ns, &hybrid_request().exhaustive(true), TraceLevel::Counts).await;
    let scored: Vec<_> = trace
        .sources
        .iter()
        .filter(|s| s.source == SourceLabel::Exhaustive)
        .collect();
    let mut at: Vec<usize> = scored.iter().map(|s| s.request_source).collect();
    at.sort_unstable();
    assert_eq!(at, [0, 1], "{trace:?}");
    assert!(
        trace
            .sources
            .iter()
            .any(|s| matches!(s.source, SourceLabel::Lookup { .. }) && s.request_source == 2)
    );
}

#[tokio::test]
async fn hybrid_requests_and_bytes_are_counted_per_source() {
    let counting = Arc::new(CountingStore::default());
    let ns = populated(counting.clone() as Arc<dyn ObjectStore>).await;
    let request = hybrid_request();
    counting.reset();
    let (_, trace) = traced(&ns, &request, TraceLevel::Counts).await;
    let paths = counting.paths();
    let counted = paths
        .iter()
        .filter(|p| p.contains("/segments/") || p.contains("/wal/"))
        .count();
    let total: u64 = trace.sources.iter().map(|s| s.requests).sum();
    assert_eq!(total as usize, counted, "{paths:?}");
    for at in 0..3 {
        let own: u64 = per_request_source(&trace, at)
            .iter()
            .map(|s| s.requests)
            .sum();
        assert!(own > 0, "request source {at} read nothing: {trace:?}");
    }
}

#[tokio::test]
async fn a_hybrid_trace_is_the_same_on_every_run() {
    let base = common::memory();
    near_and_far(base.clone()).await;
    let jittered = Latency::jittered(base, std::time::Duration::from_millis(3), 11);
    let ns = Arc::new(
        Namespace::open(jittered as Arc<dyn ObjectStore>, "docs")
            .await
            .unwrap(),
    );
    let request = SearchRequest::dense(vec![0.0; DIM], 10)
        .source(itzma_core::SourceSpec::Sparse(
            itzma_core::SparseSource::new(vec![(1, 1.0)]),
        ))
        .trace(TraceLevel::ids());
    let mut first: Option<Trace> = None;
    for concurrent in 1..=6 {
        let runs = (0..concurrent).map(|_| {
            let (ns, request) = (Arc::clone(&ns), request.clone());
            tokio::spawn(async move { ns.search(&request).await.unwrap() })
        });
        for run in futures::future::join_all(runs).await {
            let mut trace = run.unwrap().trace.unwrap();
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
async fn an_exhaustive_hybrid_counts_its_one_pass_once() {
    let counting = Arc::new(CountingStore::default());
    let ns = populated(counting.clone() as Arc<dyn ObjectStore>).await;
    counting.reset();
    let (_, trace) = traced(&ns, &hybrid_request().exhaustive(true), TraceLevel::Counts).await;
    let paths = counting.paths();
    let counted = paths
        .iter()
        .filter(|p| p.contains("/segments/") || p.contains("/wal/"))
        .count();
    let total: u64 = trace.sources.iter().map(|s| s.requests).sum();
    assert_eq!(total as usize, counted, "{paths:?}");
    let bytes: u64 = trace.sources.iter().map(|s| s.bytes).sum();
    // Everything but the manifest, which is no source's.
    assert!(bytes <= counting.bytes(), "{bytes} of {}", counting.bytes());
    assert!(
        bytes * 100 >= counting.bytes() * 99,
        "{bytes} of {}",
        counting.bytes()
    );
}

fn ranked_request() -> SearchRequest {
    use itzma_core::{Boost, Pin, SourceSpec, SparseSource};
    SearchRequest::dense(vec![0.1; DIM], 10)
        .source(SourceSpec::Sparse(
            SparseSource::new(vec![(3, 1.0), (8, 2.0)]).min_score(Some(1.5)),
        ))
        .boost(Boost::Match {
            predicate: Predicate::Text {
                field: "tag".into(),
                op: TextCompare::Eq,
                value: "rare".into(),
            },
            weight: 0.2,
            label: None,
        })
        .min_base(Some(0.45))
        .min_final(Some(0.9))
        .filter(rare())
        // One eligible, one the filter excludes, one nobody holds.
        .pin(Pin::Ids(vec![
            "b-0010".to_owned(),
            "b-0001".to_owned(),
            "nope".to_owned(),
        ]))
}

#[tokio::test]
async fn a_ranked_trace_accounts_for_every_stage_and_names_what_each_dropped() {
    let ns = populated(common::memory()).await;
    let ids = TraceLevel::Ids {
        max_per_stage: 10_000,
    };
    let (response, trace) = traced(&ns, &ranked_request(), ids).await;
    let stages: Vec<Stage> = trace.stages.iter().map(|s| s.stage).collect();
    assert_eq!(
        stages,
        [
            Stage::SourceThreshold,
            Stage::Fuse,
            Stage::BaseThreshold,
            Stage::FinalThreshold,
            Stage::Pin,
            Stage::Page,
            Stage::Hydrate
        ],
        "{trace:?}"
    );
    for stage in &trace.stages {
        let gone: u64 = stage.dropped.values().sum();
        assert_eq!(stage.input - stage.output, gone, "{stage:?}");
    }
    let [threshold, fuse, base, last, pin, page, _] = trace.stages.as_slice() else {
        panic!("{trace:?}");
    };
    assert!(
        dropped(&threshold.dropped, DropReason::BelowThreshold) > 0,
        "{threshold:?}"
    );
    assert_eq!(
        fuse.input, threshold.output,
        "fuse sees what the thresholds left"
    );
    assert_eq!(base.input, fuse.output);
    assert!(
        dropped(&base.dropped, DropReason::BelowThreshold) > 0,
        "{base:?}"
    );
    assert_eq!(last.input, base.output);
    assert!(
        dropped(&last.dropped, DropReason::BelowThreshold) > 0,
        "{last:?}"
    );
    assert_eq!((pin.input, pin.output), (3, 1));
    assert_eq!(dropped(&pin.dropped, DropReason::PinIneligible), 1);
    assert_eq!(dropped(&pin.dropped, DropReason::PinMissing), 1);
    let named: Vec<(&str, Option<DropReason>)> = pin
        .ids
        .as_ref()
        .unwrap()
        .ids
        .iter()
        .map(|t| (t.id.as_str(), t.reason))
        .collect();
    assert!(
        named.contains(&("b-0001", Some(DropReason::PinIneligible))),
        "{named:?}"
    );
    assert!(
        named.contains(&("nope", Some(DropReason::PinMissing))),
        "{named:?}"
    );
    assert_eq!(page.output, response.hits.len() as u64);
    assert_eq!(response.hits[0].id, "b-0010");
}

#[tokio::test]
async fn a_request_with_no_ranking_stage_adds_none_to_its_trace() {
    use itzma_core::{Boost, SourceSpec, SparseSource};
    let ns = populated(common::memory()).await;
    let boosted = SearchRequest::dense(vec![0.1; DIM], 10)
        .source(SourceSpec::Sparse(SparseSource::new(vec![(3, 1.0)])))
        .boost(Boost::Match {
            predicate: Predicate::Text {
                field: "tag".into(),
                op: TextCompare::Eq,
                value: "rare".into(),
            },
            weight: 0.2,
            label: None,
        });
    let (_, trace) = traced(&ns, &boosted, TraceLevel::Counts).await;
    let stages: Vec<Stage> = trace.stages.iter().map(|s| s.stage).collect();
    assert_eq!(stages, [Stage::Fuse, Stage::Page, Stage::Hydrate]);
}

#[tokio::test]
async fn a_ranked_trace_is_the_same_on_every_run() {
    let base = common::memory();
    populated(base.clone()).await;
    let jittered = Latency::jittered(base, std::time::Duration::from_millis(3), 13);
    let ns = Arc::new(
        Namespace::open(jittered as Arc<dyn ObjectStore>, "docs")
            .await
            .unwrap(),
    );
    let request = ranked_request().trace(TraceLevel::ids());
    let mut first: Option<Trace> = None;
    for concurrent in 1..=4 {
        let runs = (0..concurrent).map(|_| {
            let (ns, request) = (Arc::clone(&ns), request.clone());
            tokio::spawn(async move { ns.search(&request).await.unwrap() })
        });
        for run in futures::future::join_all(runs).await {
            let mut trace = run.unwrap().trace.unwrap();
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
