//! `Namespace::search_batch`: requests on one snapshot that share
//! their reads, each answered as it would be alone.

mod common;

use std::sync::Arc;

use common::Lcg;
use common::counting::CountingStore;
use common::faulty::{Fault, FaultyStore};
use common::latency::Latency;
use itzma_core::predicate::Compare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, DenseSource, Document, IndexOptions,
    IndexSparseOptions, ItzmaError, MAX_BATCH, Metric, Namespace, Predicate, Schema, SearchRequest,
    SearchResponse, SourceSpec, SparseSource,
};
use object_store::{ObjectStore, ObjectStoreExt};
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
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    ns.upsert(docs()).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.index(&IndexOptions::default().min_rows(300).nlist(Some(8)))
        .await
        .unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
}

async fn opened() -> (Namespace, Arc<CountingStore>) {
    let counting = Arc::new(CountingStore::default());
    built(counting.clone() as Arc<dyn ObjectStore>).await;
    let ns = Namespace::open(counting.clone() as Arc<dyn ObjectStore>, "docs")
        .await
        .unwrap();
    (ns, counting)
}

fn shape(response: &SearchResponse) -> Vec<(String, u32)> {
    response
        .hits
        .iter()
        .map(|h| (h.id.clone(), h.score.unwrap().to_bits()))
        .collect()
}

fn members() -> Vec<SearchRequest> {
    let rare = Predicate::number("k", Compare::Eq, 3.0);
    let sparse = SearchRequest::dense(Lcg(3).vector(DIM), 5).filter(None);
    let mut sparse = sparse;
    sparse.sources[0] = SourceSpec::Sparse(SparseSource::new(vec![(0, 1.0), (9, 1.0)]));
    vec![
        SearchRequest::dense(Lcg(1).vector(DIM), 10),
        sparse,
        SearchRequest::dense(Lcg(2).vector(DIM), 10).filter(Some(rare)),
        SearchRequest::dense(Lcg(4).vector(DIM), 5)
            .source(SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)]))),
        SearchRequest::dense(Lcg(5).vector(DIM), 7).exhaustive(true),
        SearchRequest::dense(Lcg(6).vector(DIM), 0),
    ]
}

#[tokio::test]
async fn each_response_equals_the_request_alone() {
    let (ns, _) = opened().await;
    let requests = members();
    let batch = ns.search_batch(&requests).await.unwrap();
    assert_eq!(batch.len(), requests.len());
    for (request, got) in requests.iter().zip(&batch) {
        let alone = ns.search(request).await.unwrap();
        let got = got.as_ref().unwrap();
        assert_eq!(shape(got), shape(&alone));
        assert_eq!(got.snapshot, alone.snapshot);
    }
}

#[tokio::test]
async fn every_response_carries_the_same_snapshot() {
    let (ns, _) = opened().await;
    let batch = ns.search_batch(&members()).await.unwrap();
    let first = batch[0].as_ref().unwrap().snapshot;
    for got in &batch {
        assert_eq!(got.as_ref().unwrap().snapshot, first);
    }
}

#[tokio::test]
async fn an_invalid_request_gets_its_own_error_and_the_rest_run() {
    let (ns, _) = opened().await;
    let bad = SearchRequest::dense(vec![0.0; DIM + 1], 5);
    let good = SearchRequest::dense(Lcg(1).vector(DIM), 5);
    let batch = ns
        .search_batch(&[good.clone(), bad, good.clone()])
        .await
        .unwrap();
    assert!(batch[0].is_ok());
    assert!(batch[1].is_err());
    assert_eq!(
        shape(batch[0].as_ref().unwrap()),
        shape(batch[2].as_ref().unwrap())
    );
}

#[tokio::test]
async fn an_empty_batch_and_one_over_the_limit_are_refused_before_any_read() {
    let (ns, counting) = opened().await;
    counting.reset();
    assert!(matches!(
        ns.search_batch(&[]).await,
        Err(ItzmaError::InvalidQuery(_))
    ));
    let many = vec![SearchRequest::dense(Lcg(1).vector(DIM), 1); MAX_BATCH + 1];
    assert!(matches!(
        ns.search_batch(&many).await,
        Err(ItzmaError::InvalidQuery(_))
    ));
    assert_eq!(counting.requests(), 0);
}

#[tokio::test]
async fn overlapping_requests_fetch_each_partition_once() {
    let (ns, counting) = opened().await;
    let request = SearchRequest::dense(Lcg(1).vector(DIM), 10);
    counting.reset();
    ns.search(&request).await.unwrap();
    let alone = counting.requests();
    let eight = vec![request; 8];
    counting.reset();
    ns.search_batch(&eight).await.unwrap();
    let batched = counting.requests();
    assert!(batched <= alone + 1, "{batched} <= {alone} + 1");
    assert!(alone > 1, "the fixture should read more than one object");
}

#[tokio::test]
async fn a_batch_is_spawnable() {
    let (ns, _) = opened().await;
    let ns = Arc::new(ns);
    let again = Arc::clone(&ns);
    let batch = tokio::spawn(async move { again.search_batch(&members()).await })
        .await
        .unwrap()
        .unwrap();
    assert_eq!(batch.len(), members().len());
}

#[tokio::test]
async fn concurrent_writes_during_a_batch_do_not_split_the_snapshot() {
    let base = common::memory();
    built(base.clone()).await;
    let slow = Latency::jittered(base.clone(), std::time::Duration::from_millis(3), 5);
    let ns = Arc::new(
        Namespace::open(slow as Arc<dyn ObjectStore>, "docs")
            .await
            .unwrap(),
    );
    let writer = Namespace::open(base, "docs").await.unwrap();
    let requests = vec![SearchRequest::dense(Lcg(1).vector(DIM), 5); 16];
    let reading = Arc::clone(&ns);
    let run = tokio::spawn(async move { reading.search_batch(&requests).await });
    for round in 0..5 {
        let doc = Document {
            id: format!("w-{round}"),
            vector: Lcg(100 + round).vector(DIM),
            attrs: Some(json!({ "k": 1, "g": "g-0" })),
            sparse: None,
            payload: None,
            named: Default::default(),
        };
        writer.upsert(vec![doc]).await.unwrap();
        tokio::task::yield_now().await;
    }
    let batch = run.await.unwrap().unwrap();
    let first = batch[0].as_ref().unwrap();
    for got in &batch {
        let got = got.as_ref().unwrap();
        assert_eq!(got.snapshot, first.snapshot);
        assert_eq!(shape(got), shape(first));
    }
}

#[tokio::test]
async fn a_dense_source_is_accepted_beside_other_kinds_in_one_batch() {
    let (ns, _) = opened().await;
    let mut request = SearchRequest::dense(Lcg(3).vector(DIM), 4);
    request.sources[0] = SourceSpec::Dense(DenseSource::new(Lcg(3).vector(DIM)));
    let batch = ns.search_batch(&[request]).await.unwrap();
    assert_eq!(batch[0].as_ref().unwrap().hits.len(), 4);
}

/// What another process does between the batch's manifest read and its first
/// read of the dense index: rebuild it and delete the old generation.
async fn rebuild_and_delete_old(store: Arc<dyn ObjectStore>) {
    let ns = Namespace::open(store.clone(), "docs").await.unwrap();
    let rebuilt = IndexOptions::default()
        .min_rows(300)
        .nlist(Some(8))
        .rebuild(true);
    ns.index(&rebuilt).await.unwrap();
    use futures::TryStreamExt;
    let old = store
        .list(None)
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.location)
        .find(|p| p.as_ref().ends_with("/index-1.bin"))
        .expect("generation 1 is there before it is deleted");
    store.delete(&old).await.unwrap();
}

#[tokio::test]
async fn a_stale_read_replans_the_whole_batch() {
    let faulty = FaultyStore::new(common::memory());
    built(faulty.clone() as Arc<dyn ObjectStore>).await;
    let ns = Namespace::open(faulty.clone() as Arc<dyn ObjectStore>, "docs")
        .await
        .unwrap();
    let requests: Vec<SearchRequest> = (1..5)
        .map(|n| SearchRequest::dense(Lcg(n).vector(DIM), 10))
        .collect();
    faulty.before_get("/index-1.bin", rebuild_and_delete_old(faulty.clone()));
    let batch = ns.search_batch(&requests).await.unwrap();
    let first = batch[0].as_ref().unwrap().snapshot;
    for (request, got) in requests.iter().zip(&batch) {
        let got = got.as_ref().unwrap();
        assert_eq!(got.snapshot, first);
        assert_eq!(shape(got), shape(&ns.search(request).await.unwrap()));
    }
}

#[tokio::test]
async fn a_fault_at_every_operation_of_a_batch_is_an_error_never_a_wrong_answer() {
    let faulty = FaultyStore::new(common::memory());
    built(faulty.clone() as Arc<dyn ObjectStore>).await;
    let ns = Namespace::open(faulty.clone() as Arc<dyn ObjectStore>, "docs")
        .await
        .unwrap();
    let requests: Vec<SearchRequest> = (1..4)
        .map(|n| SearchRequest::dense(Lcg(n).vector(DIM), 5))
        .collect();
    let model: Vec<_> = ns
        .search_batch(&requests)
        .await
        .unwrap()
        .iter()
        .map(|r| shape(r.as_ref().unwrap()))
        .collect();
    faulty.reset_ops();
    ns.search_batch(&requests).await.unwrap();
    let total = faulty.ops();
    assert!(total > 0);
    for fault in [Fault::Generic, Fault::LostAck] {
        for n in 0..total {
            faulty.fail_nth_op(n, fault);
            match ns.search_batch(&requests).await {
                Err(_) => {}
                Ok(batch) => {
                    let failed = batch.iter().filter(|r| r.is_err()).count();
                    assert!(failed > 0, "{fault:?} at op {n} was swallowed");
                    for (got, model) in batch.iter().zip(&model) {
                        if let Ok(got) = got {
                            assert_eq!(&shape(got), model);
                        }
                    }
                }
            }
        }
    }
    faulty.clear();
    assert!(
        ns.search_batch(&requests)
            .await
            .unwrap()
            .iter()
            .all(|r| r.is_ok())
    );
}

#[tokio::test]
async fn a_trace_names_each_source_by_label() {
    use itzma_core::TraceLevel;
    let (ns, _) = opened().await;
    let request = SearchRequest::dense(Lcg(1).vector(DIM), 5)
        .trace(TraceLevel::Counts)
        .source(SourceSpec::Sparse(
            SparseSource::new(vec![(0, 1.0)]).label("keywords"),
        ));
    let mut request = request;
    request.sources[0] = SourceSpec::Dense(DenseSource::new(Lcg(1).vector(DIM)).label("meaning"));
    let trace = ns.search(&request).await.unwrap().trace.unwrap();
    let labels: Vec<_> = trace
        .sources
        .iter()
        .map(|s| (s.request_source, s.label.as_deref()))
        .collect();
    assert!(labels.contains(&(0, Some("meaning"))), "{labels:?}");
    assert!(labels.contains(&(1, Some("keywords"))), "{labels:?}");
}

#[tokio::test]
async fn an_unlabelled_trace_has_no_labels() {
    use itzma_core::TraceLevel;
    let (ns, _) = opened().await;
    let request = SearchRequest::dense(Lcg(1).vector(DIM), 5).trace(TraceLevel::Counts);
    let trace = ns.search(&request).await.unwrap().trace.unwrap();
    assert!(trace.sources.iter().all(|s| s.label.is_none()));
    assert!(!serde_json::to_string(&trace).unwrap().contains("label"));
}

/// Fifty requests that probe the same partitions cost far fewer reads as one
/// batch than as fifty calls, and the answers are the same.
#[tokio::test]
async fn a_batch_of_fifty_reads_less_than_fifty_calls() {
    let (ns, counting) = opened().await;
    // Five distinct queries, each ten times: the partitions overlap.
    let requests: Vec<SearchRequest> = (0..50)
        .map(|i| SearchRequest::dense(Lcg(1 + i % 5).vector(DIM), 10))
        .collect();
    counting.reset();
    let mut alone = Vec::new();
    for request in &requests {
        alone.push(ns.search(request).await.unwrap());
    }
    let sequential = (counting.requests(), counting.bytes());
    counting.reset();
    let batch = ns.search_batch(&requests).await.unwrap();
    let batched = (counting.requests(), counting.bytes());
    for (one, got) in alone.iter().zip(&batch) {
        assert_eq!(shape(one), shape(got.as_ref().unwrap()));
    }
    eprintln!("fifty calls {sequential:?}, one batch {batched:?}");
    assert!(
        batched.0 * 4 <= sequential.0,
        "{} requests in a batch against {} in fifty calls",
        batched.0,
        sequential.0
    );
    assert!(
        batched.1 * 4 <= sequential.1,
        "{} bytes against {}",
        batched.1,
        sequential.1
    );
}

/// A WAL object the batch's tail read finds fenced, because a fold and a
/// collection ran after the batch loaded its manifest, sends the batch back to
/// plan again, as it does a single search.
#[tokio::test]
async fn a_fenced_tail_object_replans_the_batch_instead_of_failing_it() {
    let behind = common::memory();
    let faulty = FaultyStore::new(behind.clone());
    let store: Arc<dyn ObjectStore> = faulty.clone();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    ns.upsert(docs()).await.unwrap();
    faulty.before_get("/wal/", async move {
        let other = Namespace::open(behind.clone(), "docs").await.unwrap();
        other.compact(&CompactionOptions::default()).await.unwrap();
        common::fence_by_hand(&*behind, "docs", 1).await;
    });
    let requests = vec![SearchRequest::dense(Lcg(1).vector(DIM), 5); 3];
    let batch = ns.search_batch(&requests).await.unwrap();
    assert!(batch.iter().all(Result::is_ok), "{batch:?}");
}
