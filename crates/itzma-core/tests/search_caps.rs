//! Soft source caps: a source with `max_bytes` stops widening once
//! it has read that much, says so, and the request still answers. The
//! request's own budget still fails hard.

mod common;

use std::sync::Arc;

use common::Lcg;
use common::counting::CountingStore;
use common::latency::Latency;
use itzma_core::predicate::Compare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, DenseSource, Diversity, Document, GroupBy,
    IndexOptions, IndexSparseOptions, ItzmaError, Metric, Namespace, Predicate, Schema,
    SearchRequest, SearchResponse, SourceSpec, SourceStop, SparseSource, TraceLevel,
};
use object_store::ObjectStore;
use serde_json::json;

const DIM: usize = 8;
const ROWS: usize = 800;

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("k", AttrType::Number)
            .field("g", AttrType::Text),
    )
}

/// 800 records in one indexed segment. One in twenty has `k` 3, so a filter on
/// it leaves a source's first batch short and it has to widen.
fn docs() -> Vec<Document> {
    let mut rng = Lcg(11);
    (0..ROWS)
        .map(|i| Document {
            id: format!("d-{i:04}"),
            vector: rng.vector(DIM),
            attrs: Some(json!({ "k": i % 20, "g": format!("g-{}", i % 3) })),
            sparse: Some(vec![((i % 5) as u32, 1.0 + (i % 4) as f32), (9, 0.5)]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}

async fn built(store: Arc<dyn ObjectStore>) {
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    ns.upsert(docs()).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(300).nlist(Some(1)))
        .await
        .unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
}

fn rare() -> Predicate {
    Predicate::number("k", Compare::Eq, 3.0)
}

fn dense(cap: Option<u64>) -> SearchRequest {
    let mut request = SearchRequest::dense(Lcg(3).vector(DIM), 10).filter(Some(rare()));
    request.sources[0] = SourceSpec::Dense(DenseSource::new(Lcg(3).vector(DIM)).max_bytes(cap));
    request
}

fn sparse(cap: Option<u64>) -> SearchRequest {
    let mut request = SearchRequest::dense(Lcg(3).vector(DIM), 10).filter(Some(rare()));
    request.sources[0] =
        SourceSpec::Sparse(SparseSource::new(vec![(0, 1.0), (9, 1.0)]).max_bytes(cap));
    request
}

/// Ids with score bits, and the truncated sources.
type Answer = (Vec<(String, u32)>, Vec<usize>);

fn shape(response: &SearchResponse) -> Vec<(String, u32)> {
    response
        .hits
        .iter()
        .map(|h| (h.id.clone(), h.score.unwrap().to_bits()))
        .collect()
}

async fn opened() -> (Namespace, Arc<CountingStore>) {
    let counting = Arc::new(CountingStore::default());
    built(counting.clone() as Arc<dyn ObjectStore>).await;
    let ns = Namespace::open(counting.clone() as Arc<dyn ObjectStore>, "docs")
        .await
        .unwrap();
    (ns, counting)
}

#[tokio::test]
async fn a_capped_source_stops_marks_truncated_and_the_request_answers() {
    let (ns, _) = opened().await;
    let free = ns.search(&dense(None)).await.unwrap();
    assert_eq!(free.hits.len(), 10);
    assert!(free.truncated_sources.is_empty());
    let capped = ns.search(&dense(Some(1))).await.unwrap();
    assert_eq!(capped.truncated_sources, [0]);
    assert!(capped.hits.len() < free.hits.len());
    for hit in &capped.hits {
        assert!(free.hits.iter().any(|f| f.id == hit.id), "{}", hit.id);
    }
}

#[tokio::test]
async fn a_cap_larger_than_the_source_needs_changes_nothing() {
    let (ns, _) = opened().await;
    let free = ns.search(&dense(None)).await.unwrap();
    let roomy = ns.search(&dense(Some(1 << 40))).await.unwrap();
    assert_eq!(shape(&free), shape(&roomy));
    assert!(roomy.truncated_sources.is_empty());
}

#[tokio::test]
async fn a_capped_source_reads_no_more_after_its_cap() {
    let (ns, counting) = opened().await;
    counting.reset();
    ns.search(&dense(None)).await.unwrap();
    let free = counting.bytes();
    counting.reset();
    ns.search(&dense(Some(1))).await.unwrap();
    let capped = counting.bytes();
    assert!(capped < free, "{capped} < {free}");
}

#[tokio::test]
async fn the_trace_says_the_source_stopped_on_its_cap() {
    let (ns, _) = opened().await;
    let response = ns
        .search(&dense(Some(1)).trace(TraceLevel::Counts))
        .await
        .unwrap();
    let trace = response.trace.unwrap();
    assert!(trace.sources.iter().any(|s| s.stop == SourceStop::Cap));
}

#[tokio::test]
async fn the_request_budget_still_fails_hard() {
    let (ns, _) = opened().await;
    let tight = ns.with_read_budget(64);
    assert!(matches!(
        tight.search(&dense(Some(1 << 40))).await,
        Err(ItzmaError::ReadBudgetExceeded { .. })
    ));
}

#[tokio::test]
async fn a_cap_applies_to_a_dense_and_a_sparse_source() {
    let (ns, _) = opened().await;
    let free = ns.search(&sparse(None)).await.unwrap();
    assert_eq!(free.hits.len(), 10);
    let capped = ns.search(&sparse(Some(1))).await.unwrap();
    assert_eq!(capped.truncated_sources, [0]);
    assert!(capped.hits.len() < free.hits.len());
}

#[tokio::test]
async fn one_capped_source_leaves_the_other_whole() {
    let (ns, _) = opened().await;
    let request = dense(Some(1)).source(SourceSpec::Sparse(SparseSource::new(vec![(0, 1.0)])));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(response.truncated_sources, [0]);
}

#[tokio::test]
async fn a_capped_answer_is_the_same_under_jittered_latency_on_every_run() {
    let base = common::memory();
    built(base.clone()).await;
    let jittered = Latency::jittered(base, std::time::Duration::from_millis(3), 9);
    let ns = Arc::new(
        Namespace::open(jittered as Arc<dyn ObjectStore>, "docs")
            .await
            .unwrap(),
    );
    for request in [dense(Some(1)), sparse(Some(1))] {
        let mut first: Option<Answer> = None;
        for _ in 0..20 {
            let response = ns.search(&request).await.unwrap();
            let got = (shape(&response), response.truncated_sources.clone());
            match &first {
                None => first = Some(got),
                Some(first) => assert_eq!(&got, first),
            }
        }
    }
}

#[tokio::test]
async fn a_capped_source_in_an_expanding_search_stays_truncated_and_expansion_ends() {
    let (ns, _) = opened().await;
    let request = dense(Some(1)).diversity(Some(Diversity::new().group_by(GroupBy::new("g", 1))));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(response.truncated_sources, [0]);
    assert!(response.rounds <= 3);
}

#[tokio::test]
async fn the_round_count_of_a_capped_expansion_is_the_same_every_run() {
    let (ns, _) = opened().await;
    let request = dense(Some(1)).diversity(Some(Diversity::new().group_by(GroupBy::new("g", 1))));
    let first = ns.search(&request).await.unwrap();
    for _ in 0..5 {
        let again = ns.search(&request).await.unwrap();
        assert_eq!(again.rounds, first.rounds);
        assert_eq!(shape(&again), shape(&first));
    }
}

#[tokio::test]
async fn an_exhaustive_request_with_a_cap_is_refused() {
    let (ns, _) = opened().await;
    let request = dense(Some(10)).exhaustive(true);
    assert!(matches!(
        ns.search(&request).await,
        Err(ItzmaError::InvalidQuery(_))
    ));
}

/// Two indexed segments and a WAL tail, each a part of one source that must
/// widen under a selective filter: a cap between one part's reads and all of
/// them still gives one answer on every run, whichever part reads first.
#[tokio::test]
async fn a_cap_over_several_engine_parts_is_the_same_under_jitter_on_every_run() {
    let base = common::memory();
    {
        let ns = Namespace::create(base.clone(), "docs", schema())
            .await
            .unwrap();
        for half in 0..2 {
            let docs: Vec<Document> = docs()
                .into_iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == half)
                .map(|(_, d)| d)
                .collect();
            ns.upsert(docs).await.unwrap();
            ns.compact(&CompactionOptions {
                max_segments: 8,
                ..CompactionOptions::default()
            })
            .await
            .unwrap();
            ns.index(&IndexOptions::default().min_rows(100).nlist(Some(4)))
                .await
                .unwrap();
        }
        let mut tail = docs();
        tail.iter_mut()
            .for_each(|d| d.id = format!("tail-{}", d.id));
        ns.upsert(tail.into_iter().take(60).collect())
            .await
            .unwrap();
    }
    let jittered = Latency::jittered(base.clone(), std::time::Duration::from_millis(3), 4);
    let ns = Arc::new(
        Namespace::open(jittered as Arc<dyn ObjectStore>, "docs")
            .await
            .unwrap(),
    );
    let plain = Namespace::open(base, "docs").await.unwrap();
    let free = plain
        .search(&dense(None).trace(TraceLevel::Counts))
        .await
        .unwrap();
    let free_parts: Vec<u64> = free
        .trace
        .as_ref()
        .unwrap()
        .sources
        .iter()
        .map(|s| s.bytes)
        .collect();
    let spent: u64 = free_parts.iter().sum();
    // A cap that each part stays under on its own, though all together they
    // read more: the cap is for a part of the source, so nothing is cut.
    let biggest = free_parts.iter().copied().max().unwrap();
    assert!(
        biggest < spent,
        "{biggest} of {spent}: more than one part reads"
    );
    let roomy = plain.search(&dense(Some(biggest + 1))).await.unwrap();
    assert!(
        roomy.truncated_sources.is_empty(),
        "a cap above any one part's reads cut the source"
    );
    assert_eq!(shape(&roomy), shape(&free));
    for cap in [spent / 8, spent / 4, spent / 3, spent / 2] {
        let mut first: Option<Answer> = None;
        for run in 0..25 {
            let response = ns.search(&dense(Some(cap.max(1)))).await.unwrap();
            let got = (shape(&response), response.truncated_sources.clone());
            match &first {
                None => first = Some(got),
                Some(first) => assert_eq!(&got, first, "cap {cap}, run {run}"),
            }
        }
    }
}
