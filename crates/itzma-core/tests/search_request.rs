//! The shape of a `search` request and its hits: several sources
//! and a fusion are checked before any read, and a single source's hit says
//! where it came from.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use itzma_core::{
    AttrSchema, AttrType, DEFAULT_RRF_K, DenseSource, Document, Fusion, ItzmaError, LookupSource,
    MAX_SOURCES, Metric, Namespace, Predicate, Schema, SearchRequest, SourceMatch, SourceSpec,
    SparseSource,
};
use object_store::ObjectStore;

const DIM: usize = 4;

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("tag", AttrType::Text)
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
                rank: n as u32 + 1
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
            rank: 1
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
