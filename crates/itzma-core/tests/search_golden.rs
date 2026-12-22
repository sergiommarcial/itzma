//! Stable ranks and scores for a small search catalogue.

use std::sync::Arc;

use itzma_core::{
    AttrSchema, AttrType, Budget, ChunkIds, ContextAssembly, DenseSource, Diversity, Document,
    Fusion, GroupBy, Metric, NamedSource, Namespace, ParentSource, Predicate, Schema,
    SearchRequest, SourceSpec, SparseSource, TextCompare, VectorField,
};
use object_store::memory::InMemory;

const EXPECTED: u64 = 0xc1de5d7f1184b1cb;
/// The digest of the context answers below: a catalogue of chunks of its own, so
/// the answers above did not move when it was added.
const EXPECTED_CONTEXT: u64 = 0xf9f22e432913a73c;
/// The digest of the batch and named vector answers below, over a catalogue of
/// their own.
const EXPECTED_BATCH_NAMED: u64 = 0x940a7fdf885272ed;

fn digest_of(value: &impl serde::Serialize) -> u64 {
    serde_json::to_vec(value)
        .unwrap()
        .into_iter()
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
}

#[tokio::test]
async fn search_answers_have_stable_ids_scores_and_source_ranks() {
    let schema =
        Schema::new(2, Metric::L2).with_attrs(AttrSchema::new().field("group", AttrType::Text));
    let ns = Namespace::create(Arc::new(InMemory::new()), "golden", schema)
        .await
        .unwrap();
    let rows = [
        ("north-a", [1.0, 0.0], "north", 1.0),
        ("north-b", [1.0, 0.25], "north", 4.0),
        ("south", [-1.0, 0.0], "south", 3.0),
        ("east", [0.0, 0.5], "east", 2.0),
    ];
    ns.upsert(
        rows.into_iter()
            .map(|(id, vector, group, weight)| Document {
                id: id.into(),
                vector: vector.into(),
                attrs: Some(serde_json::json!({ "group": group })),
                sparse: Some(vec![(7, weight)]),
                payload: None,
                named: Default::default(),
            })
            .collect(),
    )
    .await
    .unwrap();

    let dense = SearchRequest::dense(vec![1.0, 0.0], 3);
    let hybrid = dense
        .clone()
        .source(SourceSpec::Sparse(SparseSource::new(vec![(7, 1.0)])));
    let diverse = hybrid
        .clone()
        .diversity(Some(Diversity::new().group_by(GroupBy::new("group", 1))));
    let mut answers = Vec::new();
    for request in [dense, hybrid, diverse] {
        let response = ns.search(&request).await.unwrap();
        let reference = ns.search(&request.exhaustive(true)).await.unwrap();
        // A page's cursor names its own request, and the exhaustive one is a
        // different request, so the rows are what must agree.
        assert_eq!(response.hits, reference.hits);
        assert_eq!(response.snapshot, reference.snapshot);
        answers.push(
            response
                .hits
                .into_iter()
                .map(|hit| {
                    let sources = hit
                        .sources
                        .into_iter()
                        .map(|source| (source.source, source.raw.map(f32::to_bits), source.rank))
                        .collect::<Vec<_>>();
                    (hit.id, hit.score.map(f32::to_bits), sources)
                })
                .collect::<Vec<_>>(),
        );
    }

    let digest = serde_json::to_vec(&answers)
        .unwrap()
        .into_iter()
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        });
    assert_eq!(
        digest, EXPECTED,
        "digest {digest:#018x}, answers {answers:?}"
    );
}

#[tokio::test]
async fn context_answers_have_stable_windows_payloads_and_budgets() {
    let schema = Schema::new(2, Metric::L2)
        .with_attrs(
            AttrSchema::new()
                .field("tag", AttrType::Text)
                .field("tokens", AttrType::Number),
        )
        .with_chunks(ChunkIds::new('#', 4));
    let ns = Namespace::create(Arc::new(InMemory::new()), "context-golden", schema)
        .await
        .unwrap();
    let mut docs = Vec::new();
    for parent in 0..2u32 {
        for chunk in 0..9u32 {
            docs.push(Document {
                id: format!("p{parent}#{chunk:04}"),
                vector: vec![parent as f32 * 10.0 + chunk as f32 * 0.5, 1.0],
                attrs: Some(serde_json::json!({
                    "tag": format!("t{}", chunk % 3),
                    "tokens": 10 + chunk
                })),
                sparse: None,
                payload: Some(format!("p{parent} chunk {chunk}").into_bytes().into()),
                named: Default::default(),
            });
        }
        docs.push(Document {
            id: format!("p{parent}"),
            vector: vec![500.0, 500.0],
            attrs: Some(serde_json::json!({ "tag": "t0", "tokens": 3 })),
            sparse: None,
            payload: Some(format!("title of p{parent}").into_bytes().into()),
            named: Default::default(),
        });
    }
    ns.upsert(docs).await.unwrap();

    let query = vec![2.0, 1.0];
    let requests = [
        SearchRequest::dense(query.clone(), 2).assembly(Some(ContextAssembly::new(2))),
        SearchRequest::dense(query.clone(), 2)
            .filter(Some(Predicate::text("tag", TextCompare::Ne, "t1")))
            .assembly(Some(
                ContextAssembly::new(1).parents(ParentSource::SameNamespace),
            )),
        SearchRequest::dense(query, 2).assembly(Some(
            ContextAssembly::new(3).budget(Budget::new().max_bytes(40)),
        )),
    ];
    let mut answers = Vec::new();
    for request in requests {
        let response = ns.search(&request).await.unwrap();
        let reference = ns.search(&request.exhaustive(true)).await.unwrap();
        assert_eq!(response.context, reference.context);
        let hits: Vec<_> = response
            .hits
            .iter()
            .map(|hit| (hit.id.clone(), hit.score.map(f32::to_bits)))
            .collect();
        let context: Vec<_> = response
            .context
            .iter()
            .map(|parent| {
                let windows: Vec<_> = parent
                    .windows
                    .iter()
                    .map(|window| {
                        let chunks: Vec<_> = window
                            .chunks
                            .iter()
                            .map(|chunk| {
                                (chunk.id.clone(), chunk.payload.as_ref().map(|p| p.to_vec()))
                            })
                            .collect();
                        (window.first, window.last, chunks)
                    })
                    .collect();
                let title = parent
                    .parent
                    .as_ref()
                    .and_then(|p| p.payload.as_ref().map(|p| p.to_vec()));
                (parent.parent_id.clone(), parent.best_rank, title, windows)
            })
            .collect();
        answers.push((hits, context));
    }
    let digest = digest_of(&answers);
    assert_eq!(
        digest, EXPECTED_CONTEXT,
        "digest {digest:#018x}, answers {answers:?}"
    );
}

#[tokio::test]
async fn batch_and_named_answers_have_stable_ids_scores_and_labels() {
    let schema = Schema::new(2, Metric::L2)
        .with_vector_field("title", VectorField::new(3, Metric::Cosine))
        .with_vector_field("image", VectorField::new(2, Metric::L2));
    let ns = Namespace::create(Arc::new(InMemory::new()), "batch-golden", schema)
        .await
        .unwrap();
    let docs: Vec<Document> = (0..24u32)
        .map(|n| {
            let x = n as f32;
            let mut named = std::collections::BTreeMap::new();
            named.insert("title".to_owned(), vec![1.0 + x * 0.1, 2.0 - x * 0.05, 0.5]);
            if n % 3 != 0 {
                named.insert("image".to_owned(), vec![x * 0.5, 10.0 - x]);
            }
            Document {
                id: format!("d{n:03}"),
                vector: vec![x, (n % 5) as f32],
                attrs: None,
                sparse: None,
                payload: None,
                named,
            }
        })
        .collect();
    ns.upsert(docs).await.unwrap();
    ns.compact(&Default::default()).await.unwrap();

    let named = |field: &str, vector: Vec<f32>, k: usize| {
        let mut request = SearchRequest::dense(vec![0.0, 0.0], k);
        request.sources[0] = SourceSpec::Named(NamedSource::new(field, vector).rerank(None));
        request
    };
    let mut fused = SearchRequest::dense(vec![3.0, 1.0], 5)
        .source(SourceSpec::Named(
            NamedSource::new("title", vec![1.2, 1.9, 0.5]).label("title"),
        ))
        .fusion(Some(Fusion::BestRank));
    fused.sources[0] = SourceSpec::Dense(DenseSource::new(vec![3.0, 1.0]).label("vector"));
    let requests = [
        SearchRequest::dense(vec![5.0, 2.0], 4),
        named("title", vec![1.5, 1.8, 0.5], 4),
        named("image", vec![2.0, 8.0], 4),
        fused,
    ];

    let batched = ns.search_batch(&requests).await.unwrap();
    let mut answers = Vec::new();
    for (request, batched) in requests.iter().zip(batched) {
        let alone = ns.search(request).await.unwrap();
        let batched = batched.unwrap();
        assert_eq!(batched.snapshot, alone.snapshot);
        let summarize = |response: &itzma_core::SearchResponse| {
            response
                .hits
                .iter()
                .map(|hit| {
                    let sources: Vec<_> = hit
                        .sources
                        .iter()
                        .map(|m| (m.source, m.rank, m.label.clone(), m.raw.map(f32::to_bits)))
                        .collect();
                    (hit.id.clone(), hit.score.map(f32::to_bits), sources)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(summarize(&batched), summarize(&alone));
        answers.push(summarize(&alone));
    }
    let digest = digest_of(&answers);
    assert_eq!(
        digest, EXPECTED_BATCH_NAMED,
        "digest {digest:#018x}, answers {answers:?}"
    );
}
