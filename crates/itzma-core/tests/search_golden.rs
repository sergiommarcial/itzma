//! Stable ranks and scores for a small search catalogue.

use std::sync::Arc;

use itzma_core::{
    AttrSchema, AttrType, Diversity, Document, GroupBy, Metric, Namespace, Schema, SearchRequest,
    SourceSpec, SparseSource,
};
use object_store::memory::InMemory;

const EXPECTED: u64 = 0xc1de5d7f1184b1cb;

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
        assert_eq!(response, reference);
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
