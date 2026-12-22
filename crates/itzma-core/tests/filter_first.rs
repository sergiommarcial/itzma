//! Filter-first per indexed source: a segment whose eligible rows
//! are few scores them directly instead of searching its vector index, with
//! the same answer.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use common::{Lcg, cas_backends};
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::predicate::TextCompare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, DenseSource, Document, IndexAttrsOptions, IndexKind,
    IndexOptions, IndexSparseOptions, Metric, Namespace, Predicate, Schema, SearchRequest,
    SourcePlan, SourceSpec, TraceLevel,
};
use object_store::ObjectStore;

const DIM: usize = 8;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2)
        .with_attrs(AttrSchema::new().indexed_field("region", AttrType::Text))
}

fn region(name: &str) -> Option<Predicate> {
    Some(Predicate::text("region", TextCompare::Eq, name))
}

/// `rows` records around 5.0 tagged `other`, the 100 nearest the origin tagged
/// `out`, and five farther ones, at 2.0, tagged `in`; `common` of the others
/// are retagged `common` instead.
fn fixture(rng: &mut Lcg, rows: usize, common: usize) -> Vec<Document> {
    let make = |id: String, centre: f32, tag: &str, rng: &mut Lcg| Document {
        id,
        vector: (0..DIM).map(|_| centre + rng.next_f32() * 0.1).collect(),
        attrs: Some(serde_json::json!({ "region": tag })),
        sparse: Some(vec![(1, 1.0 / (1.0 + centre)), (2, 0.5)]),
        payload: None,
        named: Default::default(),
    };
    let mut docs: Vec<Document> = (0..100)
        .map(|i| make(format!("out-{i:03}"), 0.1, "out", rng))
        .collect();
    docs.extend((0..5).map(|i| make(format!("in-{i}"), 2.0, "in", rng)));
    for i in 0..rows - 105 {
        let tag = if i < common { "common" } else { "other" };
        docs.push(make(format!("o-{i:05}"), 5.0, tag, rng));
    }
    docs
}

async fn indexed(
    store: Arc<dyn ObjectStore>,
    kind: IndexKind,
    rows: usize,
    common: usize,
) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(3);
    ns.upsert(fixture(&mut rng, rows, common)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index(
        &IndexOptions::default()
            .min_rows(0)
            .nlist(Some(1))
            .kind(kind),
    )
    .await
    .unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    ns
}

fn ids(hits: &[itzma_core::SearchHit]) -> Vec<&str> {
    hits.iter().map(|h| h.id.as_str()).collect()
}

fn dense(filter: Option<Predicate>) -> SearchRequest {
    SearchRequest::dense(vec![0.0; DIM], 10).filter(filter)
}

fn sparse(filter: Option<Predicate>) -> SearchRequest {
    SearchRequest::sparse(vec![(1, 1.0)], 10).filter(filter)
}

fn exact(request: SearchRequest) -> SearchRequest {
    let mut request = request;
    if let SourceSpec::Dense(source) = &request.sources[0] {
        request.sources[0] = SourceSpec::Dense(DenseSource::new(source.vector.clone()).exact(true));
    }
    request
}

#[tokio::test]
async fn the_five_come_back_on_every_path() {
    for kind in [IndexKind::Sq8, IndexKind::Hnsw] {
        for b in cas_backends() {
            let ns = indexed(b.store.clone(), kind, 2_000, 0).await;
            for request in [dense(region("in")), sparse(region("in"))] {
                let truth = ns
                    .search(&request.clone().exhaustive(true))
                    .await
                    .unwrap()
                    .hits;
                assert_eq!(truth.len(), 5, "{}: {kind:?}", b.name);
                for path in [request.clone(), exact(request.clone())] {
                    let hits = ns.search(&path).await.unwrap().hits;
                    assert_eq!(ids(&hits), ids(&truth), "{}: {kind:?} {path:?}", b.name);
                }
            }
        }
    }
}

#[tokio::test]
async fn filter_first_reads_only_the_eligible_rows() {
    let counting = Arc::new(CountingStore::default());
    let ns = indexed(
        counting.clone() as Arc<dyn ObjectStore>,
        IndexKind::Sq8,
        2_000,
        0,
    )
    .await;
    let reads = |paths: Vec<String>| {
        (
            paths.iter().filter(|p| p.contains("/index-")).count(),
            paths.iter().filter(|p| p.contains("data.bin")).count(),
        )
    };
    counting.reset();
    let first = ns.search(&dense(region("in"))).await.unwrap();
    assert_eq!(first.hits.len(), 5);
    let (index_reads, data_reads) = reads(counting.paths());
    assert_eq!(index_reads, 0, "filter-first never reads the vector index");
    // Unresolvable through the attribute index: the post-filter cursor.
    let unresolved = region("in").map(|p| Predicate::Not(Box::new(Predicate::Not(Box::new(p)))));
    counting.reset();
    let cursor = ns.search(&dense(unresolved)).await.unwrap();
    assert_eq!(ids(&cursor.hits), ids(&first.hits));
    let (cursor_index, cursor_data) = reads(counting.paths());
    assert!(cursor_index > 0, "the cursor reads the vector index");
    assert!(
        data_reads < cursor_data,
        "{data_reads} against {cursor_data}"
    );
}

#[tokio::test]
async fn a_common_value_keeps_the_cursor() {
    let ns = indexed(common::memory(), IndexKind::Sq8, 10_000, 6_000).await;
    let response = ns
        .search(&dense(region("common")).trace(TraceLevel::Counts))
        .await
        .unwrap();
    let plan = response.trace.unwrap().sources[0].plan;
    assert_eq!(
        plan,
        SourcePlan::Cursor {
            resolved: Some(6_000)
        }
    );
    let rare = ns
        .search(&dense(region("in")).trace(TraceLevel::Counts))
        .await
        .unwrap();
    assert_eq!(
        rare.trace.unwrap().sources[0].plan,
        SourcePlan::FilterFirst { resolved: 5 }
    );
}

#[tokio::test]
async fn filter_first_respects_shadowing() {
    for b in cas_backends() {
        let ns = indexed(b.store.clone(), IndexKind::Sq8, 2_000, 0).await;
        ns.delete(vec!["in-0".into()]).await.unwrap();
        let mut moved = Document {
            id: "in-1".into(),
            vector: vec![2.0; DIM],
            attrs: Some(serde_json::json!({ "region": "elsewhere" })),
            sparse: Some(vec![(1, 0.3)]),
            payload: None,
            named: Default::default(),
        };
        moved.vector[0] = 2.05;
        ns.upsert(vec![moved]).await.unwrap();
        for request in [dense(region("in")), sparse(region("in"))] {
            let hits = ns.search(&request).await.unwrap().hits;
            assert_eq!(ids(&hits).len(), 3, "{}: {:?}", b.name, ids(&hits));
            assert!(!ids(&hits).contains(&"in-0") && !ids(&hits).contains(&"in-1"));
        }
    }
}
