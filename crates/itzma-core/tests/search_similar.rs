//! The `Similar` source: the seed's own vector, read at the
//! request's snapshot, ranked like a dense or named source with the seed left
//! out. A seed that gives nothing to search by is an empty source.

mod common;

use std::sync::Arc;

use common::synth;
use itzma_core::predicate::Compare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, Fusion, IndexOptions, Metric, NamedSource,
    Namespace, Predicate, Schema, SearchRequest, SimilarSource, SourceSpec, SourceStop,
    SparseSource, TraceLevel, VectorField,
};
use object_store::ObjectStore;

const DIM: usize = 6;

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2)
        .with_attrs(
            AttrSchema::new()
                .field("k", AttrType::Number)
                .field("g", AttrType::Text),
        )
        .with_vector_field("alt", VectorField::new(3, Metric::Cosine))
}

fn similar(id: &str, top_k: usize) -> SearchRequest {
    let mut request = SearchRequest::dense(vec![0.0; DIM], top_k);
    request.sources[0] = SourceSpec::Similar(SimilarSource::new(id).nprobe(Some(64)));
    request
}

fn ids(response: &itzma_core::SearchResponse) -> Vec<String> {
    response.hits.iter().map(|h| h.id.clone()).collect()
}

/// The reference: a dense search of `vector` for `k + 1`, the seed removed,
/// cut at `k`.
async fn reference(ns: &Namespace, seed: &str, vector: &[f32], k: usize) -> Vec<String> {
    let mut request = SearchRequest::dense(vector.to_vec(), k + 1);
    request.sources[0] =
        SourceSpec::Dense(itzma_core::DenseSource::new(vector.to_vec()).nprobe(Some(64)));
    let mut got = ids(&ns.search(&request).await.unwrap());
    got.retain(|id| id != seed);
    got.truncate(k);
    got
}

async fn folded(store: Arc<dyn ObjectStore>, indexed: bool) -> (Namespace, Vec<Document>) {
    let ns = Namespace::create(store, if indexed { "docs-ix" } else { "docs" }, schema())
        .await
        .unwrap();
    let mut docs = synth::records(7, "d", 400, DIM, 10);
    for (i, d) in docs.iter_mut().enumerate() {
        d.named.insert(
            "alt".into(),
            vec![(i % 7) as f32, 1.0, (i % 3) as f32 + 0.5],
        );
    }
    ns.upsert(docs.clone()).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    if indexed {
        ns.index(&IndexOptions::default().min_rows(100).nlist(Some(1)))
            .await
            .unwrap();
    }
    (ns, docs)
}

#[tokio::test]
async fn similar_equals_a_dense_search_of_the_seeds_vector_minus_the_seed() {
    for backend in common::cas_backends() {
        for indexed in [false, true] {
            let store = backend.store.clone();
            let (ns, docs) = folded(store, indexed).await;
            // One record in the WAL tail, past the fold.
            let mut tail = synth::records(99, "t", 1, DIM, 10);
            tail[0].named.insert("alt".into(), vec![1.0, 1.0, 1.0]);
            ns.upsert(tail.clone()).await.unwrap();
            for seed in [&docs[3], &docs[250], &tail[0]] {
                let got = ns.search(&similar(&seed.id, 10)).await.unwrap();
                assert!(!ids(&got).contains(&seed.id), "{}", backend.name);
                assert_eq!(
                    ids(&got),
                    reference(&ns, &seed.id, &seed.vector, 10).await,
                    "{} indexed={indexed}",
                    backend.name
                );
            }
        }
    }
}

#[tokio::test]
async fn depth_still_yields_depth_others_after_excluding_the_seed() {
    let (ns, docs) = folded(common::memory(), false).await;
    let got = ns.search(&similar(&docs[0].id, 25)).await.unwrap();
    assert_eq!(got.hits.len(), 25);
}

#[tokio::test]
async fn a_named_field_seed_uses_that_fields_vector_and_metric() {
    let (ns, docs) = folded(common::memory(), false).await;
    let mut request = SearchRequest::dense(vec![0.0; DIM], 8);
    request.sources[0] = SourceSpec::Similar(SimilarSource::new("d-0010").field("alt"));
    let got = ns.search(&request).await.unwrap();
    let mut by_named = SearchRequest::dense(vec![0.0; DIM], 9);
    by_named.sources[0] = SourceSpec::Named(NamedSource::new("alt", docs[10].named["alt"].clone()));
    let mut want = ids(&ns.search(&by_named).await.unwrap());
    want.retain(|id| id != "d-0010");
    want.truncate(8);
    assert_eq!(ids(&got), want);
    assert!(!ids(&got).is_empty());
}

#[tokio::test]
async fn a_missing_seed_is_an_empty_source_with_a_trace_line_and_the_request_answers() {
    let (ns, _) = folded(common::memory(), false).await;
    let request = similar("no-such", 5).trace(TraceLevel::Counts);
    let got = ns.search(&request).await.unwrap();
    assert!(got.hits.is_empty());
    let trace = got.trace.unwrap();
    assert_eq!(trace.sources[0].stop, SourceStop::SeedMissing);
}

#[tokio::test]
async fn a_deleted_seed_is_empty() {
    let (ns, docs) = folded(common::memory(), false).await;
    ns.delete(vec![docs[5].id.clone()]).await.unwrap();
    let got = ns.search(&similar(&docs[5].id, 5)).await.unwrap();
    assert!(got.hits.is_empty());
}

#[tokio::test]
async fn a_seed_that_fails_the_filter_is_an_empty_source() {
    let (ns, docs) = folded(common::memory(), false).await;
    let k = docs[0].attrs.as_ref().unwrap()["k"].as_f64().unwrap();
    let other = Predicate::number("k", Compare::Eq, k + 1.0);
    let got = ns
        .search(&similar(&docs[0].id, 5).filter(Some(other)))
        .await
        .unwrap();
    assert!(got.hits.is_empty());
    let same = Predicate::number("k", Compare::Eq, k);
    let got = ns
        .search(&similar(&docs[0].id, 5).filter(Some(same)))
        .await
        .unwrap();
    assert!(!got.hits.is_empty());
}

#[tokio::test]
async fn a_seed_record_without_the_field_is_empty_for_a_named_field() {
    let (ns, _) = folded(common::memory(), false).await;
    ns.upsert(vec![common::doc("plain", &[0.5; DIM])])
        .await
        .unwrap();
    let mut request = SearchRequest::dense(vec![0.0; DIM], 5);
    request.sources[0] = SourceSpec::Similar(SimilarSource::new("plain").field("alt"));
    assert!(ns.search(&request).await.unwrap().hits.is_empty());
}

#[tokio::test]
async fn similar_fuses_with_a_sparse_source() {
    let (ns, docs) = folded(common::memory(), false).await;
    let request = SearchRequest::dense(vec![0.0; DIM], 10)
        .source(SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)])))
        .fusion(Some(Fusion::rrf()));
    let mut request = request;
    request.sources[0] = SourceSpec::Similar(SimilarSource::new(&docs[1].id));
    let got = ns.search(&request).await.unwrap();
    assert!(!got.hits.is_empty());
}

#[tokio::test]
async fn an_unknown_field_or_bad_id_is_refused_before_any_read() {
    let (ns, _) = folded(common::memory(), false).await;
    let mut request = similar("d-0001", 5);
    request.sources[0] = SourceSpec::Similar(SimilarSource::new("d-0001").field("nope"));
    assert!(ns.search(&request).await.is_err());
    assert!(ns.search(&similar("", 5)).await.is_err());
}

/// An exhaustive search scans every record, and a similar source's seed has
/// to be read first, so the request is refused before any read.
#[tokio::test]
async fn an_exhaustive_similar_search_is_refused_before_any_read() {
    let (ns, docs) = folded(common::memory(), false).await;
    let err = ns
        .search(&similar(&docs[3].id, 10).exhaustive(true))
        .await
        .unwrap_err();
    assert!(
        matches!(err, itzma_core::ItzmaError::InvalidQuery(_)),
        "{err:?}"
    );
}
