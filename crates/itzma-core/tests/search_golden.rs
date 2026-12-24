//! Stable ranks and scores for a small search catalogue.

use std::sync::Arc;

use itzma_core::geo::GeoPoint;
use itzma_core::{
    AttrSchema, AttrType, Budget, ChunkIds, ContextAssembly, DenseSource, Diversity, Document,
    FacetScope, FacetSpec, Feature, Fusion, GroupBy, LinearReranker, Metric, NamedSource,
    Namespace, ParentSource, Predicate, RerankSpec, Schema, SearchRequest, SimilarSource,
    SourceSpec, SparseSource, TextCompare, VectorField,
};
use object_store::memory::InMemory;

const EXPECTED: u64 = 0xc1de5d7f1184b1cb;
/// The digest of the context answers below: a catalogue of chunks of its own, so
/// the answers above did not move when it was added.
const EXPECTED_CONTEXT: u64 = 0xf9f22e432913a73c;
/// The digest of the batch and named vector answers below, over a catalogue of
/// their own.
const EXPECTED_BATCH_NAMED: u64 = 0x940a7fdf885272ed;

/// The digest of the navigation answers below (cursor pages, facets, nearest
/// and similar records), over a catalogue of their own.
const EXPECTED_NAVIGATION: u64 = 0x19e2370fea6758d2;

/// The digest of the rerank answers below, over a catalogue of their own.
const EXPECTED_RERANK: u64 = 0x9b67c06c82b0ee7c;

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

#[tokio::test]
async fn navigation_answers_have_stable_pages_facets_nearest_and_similar() {
    let schema = Schema::new(2, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("brand", AttrType::Text)
            .field("loc", AttrType::GeoPoint),
    );
    let ns = Namespace::create(Arc::new(InMemory::new()), "navigation-golden", schema)
        .await
        .unwrap();
    let brands = ["acme", "delta", "ember"];
    let docs: Vec<Document> = (0..30u32)
        .map(|n| {
            let attrs = match n % 7 {
                // No brand at all, and a null brand: two different gaps.
                5 => {
                    serde_json::json!({ "loc": { "lat": 44.0 + f64::from(n) / 10.0, "lon": 2.0 } })
                }
                6 => serde_json::json!({
                    "brand": null,
                    "loc": { "lat": 44.0 + f64::from(n) / 10.0, "lon": 2.0 },
                }),
                _ => serde_json::json!({
                    "brand": brands[(n % 3) as usize],
                    "loc": { "lat": 44.0 + f64::from(n) / 10.0, "lon": 2.0 },
                }),
            };
            Document {
                id: format!("n{n:03}"),
                vector: vec![(n % 10) as f32, (n / 10) as f32],
                attrs: Some(attrs),
                sparse: None,
                payload: None,
                named: Default::default(),
            }
        })
        .collect();
    ns.upsert(docs).await.unwrap();
    ns.compact(&Default::default()).await.unwrap();

    let summarize = |response: &itzma_core::SearchResponse| {
        response
            .hits
            .iter()
            .map(|hit| {
                let sources: Vec<_> = hit
                    .sources
                    .iter()
                    .map(|m| (m.source, m.rank, m.raw.map(f32::to_bits)))
                    .collect();
                (hit.id.clone(), hit.score.map(f32::to_bits), sources)
            })
            .collect::<Vec<_>>()
    };

    // Three pages of one request, each handed the cursor of the one before.
    let walk = SearchRequest::dense(vec![4.0, 1.0], 4);
    let mut pages = Vec::new();
    let mut cursor = None;
    for _ in 0..3 {
        let page = ns
            .search(&walk.clone().cursor(cursor.take()))
            .await
            .unwrap();
        pages.push(summarize(&page));
        cursor = page.next;
    }
    let whole = ns
        .search(&SearchRequest::dense(vec![4.0, 1.0], 12))
        .await
        .unwrap();
    assert_eq!(
        pages
            .iter()
            .flatten()
            .map(|h| h.0.clone())
            .collect::<Vec<_>>(),
        whole.hits.iter().map(|h| h.id.clone()).collect::<Vec<_>>(),
        "three pages are one search of twelve"
    );

    let facets = ns
        .search(&SearchRequest::dense(vec![4.0, 1.0], 3).facets(vec![
            FacetSpec::new("brand", FacetScope::Eligible, 10),
            FacetSpec::new("brand", FacetScope::Candidates, 10),
            FacetSpec::new("brand", FacetScope::Page, 10),
        ]))
        .await
        .unwrap();

    let origin = GeoPoint::new(45.0, 2.0).unwrap();
    let nearest = ns
        .search(&SearchRequest::geo_nearest("loc", origin, 5))
        .await
        .unwrap();
    let reference = ns
        .search(&SearchRequest::geo_nearest("loc", origin, 5).exhaustive(true))
        .await
        .unwrap();
    assert_eq!(nearest.hits, reference.hits);

    let mut similar = SearchRequest::dense(vec![0.0, 0.0], 4);
    similar.sources[0] = SourceSpec::Similar(SimilarSource::new("n012"));
    let similar = ns.search(&similar).await.unwrap();
    assert!(similar.hits.iter().all(|hit| hit.id != "n012"));

    let answers = (
        pages,
        &facets.facets,
        summarize(&nearest),
        summarize(&similar),
    );
    let digest = digest_of(&answers);
    assert_eq!(
        digest, EXPECTED_NAVIGATION,
        "digest {digest:#018x}, answers {answers:?}"
    );
}

/// Twelve records on a line, `n / 4` from the origin, with a rating each. A
/// model that scores `rating - distance / 2` moves the highly rated ones up.
#[tokio::test]
async fn rerank_answers_have_stable_order_scores_and_reports() {
    let schema =
        Schema::new(2, Metric::L2).with_attrs(AttrSchema::new().field("rating", AttrType::Number));
    let ns = Namespace::create(Arc::new(InMemory::new()), "rerank-golden", schema)
        .await
        .unwrap();
    let ratings = [1, 5, 1, 4, 2, 5, 3, 1, 5, 2, 4, 1];
    let docs: Vec<Document> = ratings
        .iter()
        .enumerate()
        .map(|(n, rating)| Document {
            id: format!("n{n:02}"),
            vector: vec![n as f32 / 4.0, 0.0],
            attrs: Some(serde_json::json!({ "rating": rating })),
            sparse: None,
            payload: None,
            named: Default::default(),
        })
        .collect();
    ns.upsert(docs).await.unwrap();
    ns.compact(&Default::default()).await.unwrap();

    let model = Arc::new(
        LinearReranker::new(
            "golden",
            0.0,
            vec![
                "source_raw:0".parse::<Feature>().unwrap(),
                "attr:rating".parse::<Feature>().unwrap(),
            ],
            [
                ("source_raw:0".parse().unwrap(), -0.5),
                ("attr:rating".parse().unwrap(), 1.0),
            ]
            .into(),
            Default::default(),
        )
        .unwrap(),
    );
    let ask = |top_k: usize, window: usize| {
        SearchRequest::dense(vec![0.0, 0.0], top_k).rerank_with(
            RerankSpec::with_model(model.clone())
                .window(window)
                .attrs(vec!["rating".into()]),
        )
    };
    let ids = |response: &itzma_core::SearchResponse| -> Vec<String> {
        response.hits.iter().map(|hit| hit.id.clone()).collect()
    };

    // The best eight by distance, reordered by `rating - distance / 2`:
    // n01 4.97, n05 4.22, n03 3.72, n06 1.88, n04 1.5, n00 1, n02 0.88, n07 -0.53.
    let wide = ns.search(&ask(8, 8)).await.unwrap();
    assert_eq!(
        ids(&wide),
        ["n01", "n05", "n03", "n06", "n04", "n00", "n02", "n07"],
    );
    // A window of four sees only n00 to n03, so n05 never gets in.
    let narrow = ns.search(&ask(4, 4)).await.unwrap();
    assert_eq!(ids(&narrow), ["n01", "n03", "n00", "n02"]);
    let plain = ns
        .search(&SearchRequest::dense(vec![0.0, 0.0], 5))
        .await
        .unwrap();
    assert_eq!(ids(&plain), ["n00", "n01", "n02", "n03", "n04"]);

    let report = |response: &itzma_core::SearchResponse| {
        response
            .rerank
            .as_ref()
            .map(|r| (r.name.clone(), r.window, r.scored, r.fell_back))
    };
    assert_eq!(report(&wide), Some(("golden".into(), 8, 8, false)));
    assert_eq!(report(&narrow), Some(("golden".into(), 4, 4, false)));

    let summarize = |response: &itzma_core::SearchResponse| {
        response
            .hits
            .iter()
            .map(|hit| (hit.id.clone(), hit.score.map(f32::to_bits)))
            .collect::<Vec<_>>()
    };
    let answers = (
        summarize(&wide),
        report(&wide),
        summarize(&narrow),
        report(&narrow),
    );
    let digest = digest_of(&answers);
    assert_eq!(
        digest, EXPECTED_RERANK,
        "digest {digest:#018x}, answers {answers:?}"
    );
}

/// The digest of the graph answers below, over a catalogue of their own.
const EXPECTED_GRAPH: u64 = 0x4a23ce706a909523;

#[tokio::test]
async fn graph_answers_have_stable_ids_scores_and_cuts() {
    use itzma_core::{Direction, EdgeSpec, GraphSource, Seeds};

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let chunks = Arc::new(
        Namespace::create(
            store.clone(),
            "chunks",
            Schema::new(2, Metric::L2).with_attrs(
                AttrSchema::new()
                    .indexed_field("link", AttrType::TextSet)
                    .field("group", AttrType::Text),
            ),
        )
        .await
        .unwrap(),
    );
    let edges = Arc::new(
        Namespace::create(
            store,
            "edges",
            Schema::new(1, Metric::L2).with_attrs(
                AttrSchema::new()
                    .indexed_field("src", AttrType::Text)
                    .indexed_field("dst", AttrType::Text)
                    .field("rel", AttrType::Text)
                    .field("weight", AttrType::Number),
            ),
        )
        .await
        .unwrap(),
    );
    // a -cites-> b, a -owns-> c, b -cites-> d, x -cites-> a; e touches nothing.
    let edge_docs: Vec<Document> = [
        ("a", "cites", "b", 0.9),
        ("a", "owns", "c", 0.5),
        ("b", "cites", "d", 0.8),
        ("x", "cites", "a", 0.7),
    ]
    .into_iter()
    .map(|(src, rel, dst, weight)| Document {
        id: format!("{src}|{rel}|{dst}"),
        vector: vec![0.0],
        attrs: Some(serde_json::json!({
            "src": src, "dst": dst, "rel": rel, "weight": weight,
        })),
        sparse: None,
        payload: None,
        named: Default::default(),
    })
    .collect();
    edges.upsert(edge_docs[..3].to_vec()).await.unwrap();
    edges.compact(&Default::default()).await.unwrap();
    edges.upsert(edge_docs[3..].to_vec()).await.unwrap();

    // Squared distance from the origin: k-a .25, k-e .0625, k-b 1, k-x 1,
    // k-bd 4, k-c 4, k-d 9. The two ties fall to the id.
    let chunk_docs: Vec<Document> = [
        ("k-a", [0.5, 0.0], vec!["a"], "g1"),
        ("k-b", [1.0, 0.0], vec!["b"], "g2"),
        ("k-c", [0.0, 2.0], vec!["c"], "g3"),
        ("k-d", [3.0, 0.0], vec!["d"], "g3"),
        ("k-x", [0.0, 1.0], vec!["x"], "g1"),
        ("k-e", [0.25, 0.0], vec!["e"], "g1"),
        ("k-bd", [2.0, 0.0], vec!["b", "d"], "g2"),
    ]
    .into_iter()
    .map(|(id, vector, link, group)| Document {
        id: id.into(),
        vector: vector.into(),
        attrs: Some(serde_json::json!({ "link": link, "group": group })),
        sparse: None,
        payload: None,
        named: Default::default(),
    })
    .collect();
    chunks.upsert(chunk_docs[..4].to_vec()).await.unwrap();
    chunks.compact(&Default::default()).await.unwrap();
    chunks.upsert(chunk_docs[4..].to_vec()).await.unwrap();

    let walk = |query: [f32; 2], hops: u8, direction: Direction| {
        GraphSource::new(
            Seeds::Ids(vec!["a".into()]),
            EdgeSpec::in_namespace(edges.clone()),
            query.into(),
            "link",
        )
        .hops(hops)
        .direction(direction)
    };
    let origin = [0.0, 0.0];
    let ids = |response: &itzma_core::SearchResponse| -> Vec<String> {
        response.hits.iter().map(|hit| hit.id.clone()).collect()
    };
    type Summary = (&'static str, (Vec<(String, Option<u32>)>, Vec<usize>));
    async fn ask(
        chunks: &Namespace,
        label: &'static str,
        request: SearchRequest,
        want: &[&str],
        cut: &[usize],
    ) -> Summary {
        let response = chunks.search(&request).await.unwrap();
        let got: Vec<String> = response.hits.iter().map(|hit| hit.id.clone()).collect();
        assert_eq!(got, want, "{label}");
        assert_eq!(response.truncated_sources, cut, "{label}");
        let scored = response
            .hits
            .iter()
            .map(|hit| (hit.id.clone(), hit.score.map(f32::to_bits)))
            .collect();
        (label, (scored, response.truncated_sources))
    }
    let mut answers: Vec<Summary> = Vec::new();

    // One hop either way reaches b, c and x; k-e names an entity nothing joins.
    answers.push(
        ask(
            &chunks,
            "both-1",
            SearchRequest::graph(walk(origin, 1, Direction::Both), 8),
            &["k-a", "k-b", "k-x", "k-bd", "k-c"],
            &[],
        )
        .await,
    );
    answers.push(
        ask(
            &chunks,
            "out-1",
            SearchRequest::graph(walk(origin, 1, Direction::Out), 8),
            &["k-a", "k-b", "k-bd", "k-c"],
            &[],
        )
        .await,
    );
    answers.push(
        ask(
            &chunks,
            "out-2",
            SearchRequest::graph(walk(origin, 2, Direction::Out), 8),
            &["k-a", "k-b", "k-bd", "k-c", "k-d"],
            &[],
        )
        .await,
    );
    answers.push(
        ask(
            &chunks,
            "both-2",
            SearchRequest::graph(walk(origin, 2, Direction::Both), 8),
            &["k-a", "k-b", "k-x", "k-bd", "k-c", "k-d"],
            &[],
        )
        .await,
    );
    answers.push(
        ask(
            &chunks,
            "cites-2",
            SearchRequest::graph(walk(origin, 2, Direction::Out).rel(&["cites"]), 8),
            &["k-a", "k-b", "k-bd", "k-d"],
            &[],
        )
        .await,
    );
    // Fan-out 2 keeps b (0.9) and x (0.7) and drops c (0.5).
    answers.push(
        ask(
            &chunks,
            "cut",
            SearchRequest::graph(walk(origin, 1, Direction::Both).fan_out(2), 8),
            &["k-a", "k-b", "k-x", "k-bd"],
            &[0],
        )
        .await,
    );
    // One chunk of each group: k-x and k-bd repeat a group.
    answers.push(
        ask(
            &chunks,
            "capped",
            SearchRequest::graph(walk(origin, 1, Direction::Both), 8)
                .diversity(Some(Diversity::new().group_by(GroupBy::new("group", 1)))),
            &["k-a", "k-b", "k-c"],
            &[],
        )
        .await,
    );
    // Fused with the dense list, k-e (nearest, but not connected) comes last.
    answers.push(
        ask(
            &chunks,
            "fused",
            SearchRequest::dense(origin.into(), 6)
                .source(SourceSpec::Graph(walk(origin, 1, Direction::Both)))
                .fusion(Some(Fusion::rrf())),
            &["k-a", "k-b", "k-x", "k-bd", "k-c", "k-e"],
            &[],
        )
        .await,
    );
    // The dense source's best chunk names the seed, so no seed is given.
    let near = [0.5, 0.0];
    let mut from = walk(near, 1, Direction::Both);
    from.seeds = Seeds::FromSource { source: 0, k: 1 };
    answers.push(
        ask(
            &chunks,
            "from-dense",
            SearchRequest::dense(near.into(), 6)
                .source(SourceSpec::Graph(from))
                .fusion(Some(Fusion::rrf())),
            &["k-a", "k-b", "k-x", "k-bd", "k-c", "k-e"],
            &[],
        )
        .await,
    );
    // Pages of two follow the one-hop answer.
    let base = SearchRequest::graph(walk(origin, 1, Direction::Both), 2);
    let mut request = base.clone();
    let mut pages = Vec::new();
    loop {
        let page = chunks.search(&request).await.unwrap();
        pages.push(ids(&page));
        match page.next {
            Some(next) => request = base.clone().cursor(Some(next)),
            None => break,
        }
    }
    assert_eq!(
        pages,
        [vec!["k-a", "k-b"], vec!["k-x", "k-bd"], vec!["k-c"]]
    );

    let digest = digest_of(&(&answers, &pages));
    assert_eq!(
        digest, EXPECTED_GRAPH,
        "digest {digest:#018x}, answers {answers:?}"
    );
}
