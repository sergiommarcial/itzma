//! The graph source of `search`: a bounded walk over edge records, then the
//! records that name what it reached.
//!
//! The oracle is an application-side recipe, written in plain `filter` and
//! `search` calls and its own frontier arithmetic, so it shares no walking
//! code with the engine.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use common::counting::CountingStore;
use common::faulty::{Fault, FaultyStore};
use common::{Lcg, cas_backends};
use itzma_core::{
    AttrSchema, AttrType, AttrValue, CompactionOptions, Direction, Diversity, Document, EdgeSpec,
    FilterOptions, GcOptions, GraphSource, GroupBy, IndexAttrsOptions, ItzmaError, LookupOptions,
    Metric, Namespace, Predicate, Schema, SearchRequest, Seeds, SourceSpec, TraceLevel,
};
use object_store::{ObjectStore, ObjectStoreExt};

const DIM: usize = 8;

const TOP: usize = 10;

const RELS: [&str; 3] = ["cites", "owns", "part_of"];

struct Edge {
    src: String,
    dst: String,
    rel: &'static str,
    weight: f64,
}

struct Fixture {
    entity_vectors: Vec<Vec<f32>>,
    edges: Vec<Edge>,
    chunks: Vec<(String, Vec<usize>, Vec<f32>)>,
}

fn ent(i: usize) -> String {
    format!("e{i:03}")
}

fn edge_id(e: &Edge) -> String {
    format!("{}|{}|{}", e.src, e.rel, e.dst)
}

fn fixture(entities: usize, seed: u64) -> Fixture {
    let mut rng = Lcg(seed);
    let entity_vectors: Vec<Vec<f32>> = (0..entities).map(|_| rng.vector(DIM)).collect();
    let mut seen = BTreeSet::new();
    let mut edges = Vec::new();
    for src in 0..entities {
        for _ in 0..3 {
            let dst = rng.below(entities as u64) as usize;
            let rel = RELS[rng.below(3) as usize];
            if dst != src && seen.insert((src, dst, rel)) {
                edges.push(Edge {
                    src: ent(src),
                    dst: ent(dst),
                    rel,
                    // A few ties on purpose: the cut breaks them by id.
                    weight: (rng.below(5) as f64 + 1.0) / 5.0,
                });
            }
        }
    }
    let mut chunks = Vec::new();
    for anchor in 0..entities {
        for k in 0..3 {
            let mut ents = vec![anchor];
            for _ in 0..rng.below(3) {
                let other = rng.below(entities as u64) as usize;
                if !ents.contains(&other) {
                    ents.push(other);
                }
            }
            chunks.push((format!("c{anchor:03}-{k}"), ents, rng.vector(DIM)));
        }
    }
    Fixture {
        entity_vectors,
        edges,
        chunks,
    }
}

fn chunk_schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("entities", AttrType::TextSet)
            .field("group", AttrType::Text)
            .field("public", AttrType::Bool),
    )
}

fn edge_schema() -> Schema {
    Schema::new(1, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("src", AttrType::Text)
            .indexed_field("dst", AttrType::Text)
            .field("rel", AttrType::Text)
            .field("weight", AttrType::Number)
            .field("since", AttrType::Number)
            .field("until", AttrType::Number),
    )
}

fn doc(id: String, vector: Vec<f32>, attrs: serde_json::Value) -> Document {
    Document {
        id,
        vector,
        attrs: Some(attrs),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

fn edge_doc(e: &Edge) -> Document {
    doc(
        edge_id(e),
        vec![0.0],
        serde_json::json!({ "src": e.src, "dst": e.dst, "rel": e.rel, "weight": e.weight }),
    )
}

struct World {
    chunks: Arc<Namespace>,
    entities: Arc<Namespace>,
    edges: Arc<Namespace>,
    fixture: Fixture,
}

/// How the data is laid out when a test runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// Everything in the WAL tail.
    Tail,
    /// Folded into one segment and attribute-indexed.
    Folded,
    /// Folded, then an edge updated, one deleted and one added in the tail.
    Shadowed,
}

async fn open_all(
    store: &Arc<dyn ObjectStore>,
) -> (Arc<Namespace>, Arc<Namespace>, Arc<Namespace>) {
    let open = |id: &'static str| {
        let store = store.clone();
        async move { Arc::new(Namespace::open(store, id).await.expect("open")) }
    };
    (
        open("chunks").await,
        open("entities").await,
        open("edges").await,
    )
}

async fn world(store: Arc<dyn ObjectStore>, entities: usize, stage: Stage) -> World {
    let fixture = fixture(entities, 7);
    let chunks = Namespace::create(store.clone(), "chunks", chunk_schema())
        .await
        .expect("chunks");
    let ents = Namespace::create(store.clone(), "entities", Schema::new(DIM, Metric::L2))
        .await
        .expect("entities");
    let edges = Namespace::create(store.clone(), "edges", edge_schema())
        .await
        .expect("edges");
    chunks
        .upsert(
            fixture
                .chunks
                .iter()
                .enumerate()
                .map(|(i, (id, mentions, vector))| {
                    doc(
                        id.clone(),
                        vector.clone(),
                        serde_json::json!({
                            "entities": mentions.iter().map(|e| ent(*e)).collect::<Vec<_>>(),
                            "group": format!("g{}", mentions[0] % 3),
                            "public": i % 5 != 0,
                        }),
                    )
                })
                .collect(),
        )
        .await
        .expect("chunk upsert");
    ents.upsert(
        fixture
            .entity_vectors
            .iter()
            .enumerate()
            .map(|(i, v)| Document {
                id: ent(i),
                vector: v.clone(),
                attrs: None,
                sparse: None,
                payload: None,
                named: Default::default(),
            })
            .collect(),
    )
    .await
    .expect("entity upsert");
    edges
        .upsert(fixture.edges.iter().map(edge_doc).collect())
        .await
        .expect("edge upsert");
    if stage != Stage::Tail {
        for ns in [&chunks, &ents, &edges] {
            ns.compact(&CompactionOptions {
                max_segments: 1,
                max_segment_bytes: u64::MAX,
            })
            .await
            .expect("compact");
        }
        for ns in [&chunks, &edges] {
            ns.index_attrs(&IndexAttrsOptions::default())
                .await
                .expect("index attrs");
        }
    }
    drop((chunks, ents, edges));
    let (chunks, entities_ns, edges) = open_all(&store).await;
    if stage == Stage::Shadowed {
        // Newer versions that must shadow the folded ones: one edge now goes
        // elsewhere, one is gone, one is new.
        let moved = &fixture.edges[0];
        let to = ent((entities - 1) % entities);
        edges
            .upsert(vec![edge_doc(&Edge {
                src: moved.src.clone(),
                dst: to,
                rel: moved.rel,
                weight: 1.0,
            })])
            .await
            .expect("update");
        edges
            .upsert(vec![edge_doc(&Edge {
                src: ent(0),
                dst: ent(1),
                rel: "cites",
                weight: 1.0,
            })])
            .await
            .expect("add");
        edges
            .delete(vec![edge_id(&fixture.edges[1])])
            .await
            .expect("delete");
    }
    World {
        chunks,
        entities: entities_ns,
        edges,
        fixture,
    }
}

fn source(world: &World, seeds: &[usize], hops: u8, direction: Direction) -> GraphSource {
    GraphSource::new(
        Seeds::Ids(seeds.iter().map(|i| ent(*i)).collect()),
        EdgeSpec::in_namespace(world.edges.clone()),
        vec![0.1; DIM],
        "entities",
    )
    .hops(hops)
    .direction(direction)
}

async fn graph_hits(world: &World, source: GraphSource, filter: Option<Predicate>) -> Vec<String> {
    let request = SearchRequest::graph(source, TOP).filter(filter);
    world
        .chunks
        .search(&request)
        .await
        .expect("graph search")
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect()
}

/// The entities the recipe's walk reaches.
async fn recipe_hits_visited(world: &World, source: &GraphSource) -> BTreeSet<String> {
    let Seeds::Ids(seeds) = &source.seeds else {
        panic!("the recipe takes seed ids");
    };
    let mut visited: BTreeSet<String> = seeds.iter().cloned().collect();
    let mut frontier: BTreeSet<String> = visited.clone();
    for _ in 0..source.hops {
        let values: Vec<String> = frontier.iter().cloned().collect();
        if values.is_empty() {
            break;
        }
        let near = Predicate::Or(vec![
            Predicate::TextIn {
                field: "src".into(),
                values: values.clone(),
            },
            Predicate::TextIn {
                field: "dst".into(),
                values,
            },
        ]);
        let near = match &source.edges.filter {
            Some(own) => Predicate::And(vec![near, (**own).clone()]),
            None => near,
        };
        let mut rows = Vec::new();
        let mut after: Option<String> = None;
        loop {
            let mut options = FilterOptions::default().limit(10_000);
            if let Some(a) = &after {
                options = options.after(a.clone());
            }
            let page = world.edges.filter(&near, &options).await.expect("filter");
            rows.extend(page.rows);
            match page.next {
                Some(n) => after = Some(n),
                None => break,
            }
        }
        let mut best: BTreeMap<String, f64> = BTreeMap::new();
        for row in rows {
            let attrs = row.attrs.expect("attrs");
            let (src, dst) = (
                attrs["src"].as_str().unwrap().to_owned(),
                attrs["dst"].as_str().unwrap().to_owned(),
            );
            let rel = attrs["rel"].as_str().unwrap();
            if source
                .rel
                .as_ref()
                .is_some_and(|wanted| !wanted.iter().any(|w| w == rel))
            {
                continue;
            }
            let weight = attrs["weight"].as_f64().unwrap_or(0.0);
            let mut ends = Vec::new();
            if source.direction != Direction::In {
                ends.push((src.clone(), dst.clone()));
            }
            if source.direction != Direction::Out {
                ends.push((dst, src));
            }
            for (mine, other) in ends {
                if frontier.contains(&mine) && !visited.contains(&other) {
                    let w = best.entry(other).or_insert(weight);
                    if weight > *w {
                        *w = weight;
                    }
                }
            }
        }
        let mut ranked: Vec<(String, f64)> = best.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        ranked.truncate(source.fan_out);
        frontier = ranked.iter().map(|(id, _)| id.clone()).collect();
        visited.extend(frontier.iter().cloned());
    }
    visited
}

/// The recipe: the walk by plain `filter` calls and arithmetic of its own,
/// then an ordinary dense search over the chunks that name what it reached.
async fn recipe_hits(
    world: &World,
    source: &GraphSource,
    filter: Option<Predicate>,
) -> Vec<String> {
    let visited = recipe_hits_visited(world, source).await;
    let reached = Predicate::ContainsAny {
        field: "entities".into(),
        values: visited.into_iter().map(AttrValue::Text).collect(),
    };
    let filter = match filter {
        Some(own) => Predicate::And(vec![own, reached]),
        None => reached,
    };
    world
        .chunks
        .search(&SearchRequest::dense(source.vector.clone(), TOP).filter(Some(filter)))
        .await
        .expect("recipe search")
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect()
}

#[tokio::test]
async fn the_engine_walk_equals_the_filter_recipe_at_every_stage() {
    let mut nonempty = 0;
    let mut by_stage: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    for backend in cas_backends() {
        for stage in [Stage::Tail, Stage::Folded, Stage::Shadowed] {
            let world = world(backend.store.clone(), 60, stage).await;
            // Each backend's store is shared by the stages, so start clean.
            let mut answers = Vec::new();
            for seeds in [vec![3usize], vec![10, 20]] {
                for hops in [1u8, 2] {
                    for direction in [Direction::Out, Direction::In, Direction::Both] {
                        for rel in [None, Some(vec!["cites", "owns"])] {
                            for fan_out in [3usize, 50] {
                                let mut graph =
                                    source(&world, &seeds, hops, direction).fan_out(fan_out);
                                if let Some(rel) = &rel {
                                    graph = graph.rel(rel);
                                }
                                let want = recipe_hits(&world, &graph, None).await;
                                let got = graph_hits(&world, graph.clone(), None).await;
                                assert_eq!(
                                    got, want,
                                    "{} {stage:?} seeds {seeds:?} hops {hops} {direction:?} \
                                     rel {rel:?} fan_out {fan_out}",
                                    backend.name
                                );
                                // The exhaustive reference scans the edges with `filter`
                                // and the chunks with no index.
                                let exact = world
                                    .chunks
                                    .search(
                                        &SearchRequest::graph(graph.clone(), TOP).exhaustive(true),
                                    )
                                    .await
                                    .expect("exhaustive");
                                assert_eq!(ids_of(&exact), got, "exhaustive: {stage:?}");
                                nonempty += usize::from(!got.is_empty());
                                answers.push(got);
                            }
                        }
                    }
                }
            }
            by_stage
                .entry(format!("{}-{stage:?}", backend.name))
                .or_default()
                .push(answers.concat());
            // Fresh stores for the next stage: `world` created its namespaces.
            drop(world);
            wipe(&backend.store).await;
        }
    }
    assert!(nonempty > 100, "the sweep must find something: {nonempty}");
    for backend in cas_backends() {
        let folded = &by_stage[&format!("{}-Folded", backend.name)];
        let shadowed = &by_stage[&format!("{}-Shadowed", backend.name)];
        assert_ne!(
            folded, shadowed,
            "{}: the newer edges must change some answer, or the stage proves nothing",
            backend.name
        );
    }
}

/// Delete every object so the next stage can create its namespaces.
async fn wipe(store: &Arc<dyn ObjectStore>) {
    use futures::TryStreamExt;
    let paths: Vec<_> = store
        .list(None)
        .map_ok(|m| m.location)
        .try_collect()
        .await
        .expect("list");
    for path in paths {
        store.delete(&path).await.expect("delete");
    }
}

#[tokio::test]
async fn the_requests_filter_applies_to_the_records_the_walk_returns() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(50);
    let public = Predicate::is_true("public");
    let all = graph_hits(&world, graph.clone(), None).await;
    let filtered = graph_hits(&world, graph.clone(), Some(public.clone())).await;
    assert_eq!(filtered, recipe_hits(&world, &graph, Some(public)).await);
    assert!(!filtered.is_empty());
    for id in &filtered {
        let at = world
            .fixture
            .chunks
            .iter()
            .position(|(c, _, _)| c == id)
            .unwrap();
        assert_ne!(at % 5, 0, "{id} is not public and must not be returned");
    }
    assert_ne!(all, filtered, "the filter must have removed something");
}

#[tokio::test]
async fn seeds_that_match_nothing_answer_nothing_and_leave_a_fused_request_alone() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let nowhere = GraphSource::new(
        Seeds::Ids(vec!["nobody".into()]),
        EdgeSpec::in_namespace(world.edges.clone()),
        vec![0.1; DIM],
        "entities",
    );
    let alone = world
        .chunks
        .search(&SearchRequest::graph(nowhere.clone(), TOP))
        .await
        .expect("search");
    // "nobody" is a seed with no edges: it is visited, so chunks naming it
    // would match, and none does.
    assert!(alone.hits.is_empty());
    let fused = SearchRequest::dense(vec![0.1; DIM], TOP)
        .source(SourceSpec::Graph(nowhere))
        .fusion(Some(itzma_core::Fusion::rrf()));
    let hits = world.chunks.search(&fused).await.expect("fused").hits;
    let dense = world
        .chunks
        .search(&SearchRequest::dense(vec![0.1; DIM], TOP))
        .await
        .expect("dense")
        .hits;
    assert_eq!(
        hits.iter().map(|h| &h.id).collect::<Vec<_>>(),
        dense.iter().map(|h| &h.id).collect::<Vec<_>>(),
        "an empty source adds nothing to the fusion"
    );
}

#[tokio::test]
async fn nearest_seeds_are_the_entities_nearest_the_vector() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let query = world.fixture.entity_vectors[5].clone();
    let near = world
        .entities
        .query_with(&query, 3, &itzma_core::QueryOptions::default())
        .await
        .expect("entities");
    let mut graph = GraphSource::new(
        Seeds::Nearest { k: 3 },
        EdgeSpec::in_namespace(world.edges.clone()),
        query.clone(),
        "entities",
    )
    .entities_in(world.entities.clone());
    graph.fan_out = 20;
    let got = graph_hits(&world, graph.clone(), None).await;
    let mut by_ids = graph.clone();
    by_ids.seeds = Seeds::Ids(near.into_iter().map(|h| h.id).collect());
    by_ids.entities = None;
    assert_eq!(got, graph_hits(&world, by_ids, None).await);
    assert!(!got.is_empty());
}

#[tokio::test]
async fn a_cut_fan_out_is_reported_as_a_truncated_source() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let tight = source(&world, &[3], 2, Direction::Both).fan_out(1);
    let response = world
        .chunks
        .search(&SearchRequest::graph(tight, TOP))
        .await
        .expect("search");
    assert_eq!(response.truncated_sources, vec![0]);
    let roomy = source(&world, &[3], 1, Direction::Out).fan_out(200);
    let response = world
        .chunks
        .search(&SearchRequest::graph(roomy, TOP))
        .await
        .expect("search");
    assert!(response.truncated_sources.is_empty(), "nothing was dropped");
}

#[tokio::test]
async fn a_bad_request_is_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let world = world(store, 40, Stage::Folded).await;
    counting.reset();
    let refused = |request: SearchRequest| {
        let chunks = world.chunks.clone();
        async move { chunks.search(&request).await }
    };
    for (what, request) in [
        (
            "three hops",
            SearchRequest::graph(source(&world, &[1], 1, Direction::Out).hops(3), TOP),
        ),
        ("a link that is not indexed", {
            let mut g = source(&world, &[1], 1, Direction::Out);
            g.link = "group".into();
            SearchRequest::graph(g, TOP)
        }),
        ("a link that is not declared", {
            let mut g = source(&world, &[1], 1, Direction::Out);
            g.link = "nope".into();
            SearchRequest::graph(g, TOP)
        }),
        ("an edge field that is not indexed", {
            let mut g = source(&world, &[1], 1, Direction::Out);
            g.edges = g.edges.ends("rel", "dst");
            SearchRequest::graph(g, TOP)
        }),
        ("a weight that is not a number", {
            let mut g = source(&world, &[1], 1, Direction::Out);
            g.edges = g.edges.weight("rel");
            SearchRequest::graph(g, TOP)
        }),
        ("a relation list with no relation field", {
            let g = source(&world, &[1], 1, Direction::Out).rel(&["cites"]);
            let mut g = g;
            g.edges = g.edges.rel("missing");
            SearchRequest::graph(g, TOP)
        }),
        ("a vector of the wrong dimension", {
            let mut g = source(&world, &[1], 1, Direction::Out);
            g.vector = vec![0.1; DIM + 1];
            SearchRequest::graph(g, TOP)
        }),
    ] {
        let err = refused(request).await.expect_err(what);
        assert!(
            matches!(
                err,
                ItzmaError::InvalidQuery(_)
                    | ItzmaError::UnknownAttr { .. }
                    | ItzmaError::DimensionMismatch { .. }
            ),
            "{what}: {err:?}"
        );
    }
    assert_eq!(counting.requests(), 0, "every refusal came before a read");
    // A request that lost its handles in JSON is refused the same way.
    let json = serde_json::to_value(source(&world, &[1], 1, Direction::Out)).unwrap();
    let bare: GraphSource = serde_json::from_value(json).unwrap();
    let err = refused(SearchRequest::graph(bare, TOP)).await.unwrap_err();
    assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
    assert_eq!(counting.requests(), 0);
}

/// Requests a graph search makes against an edge namespace of `entities`
/// entities, the chunk namespace being the same small one each time.
async fn requests_for(entities: usize) -> (usize, usize) {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let world = world(store.clone(), entities, Stage::Folded).await;
    let (chunks, _, edges) = open_all(&store).await;
    let fresh = World {
        chunks,
        entities: world.entities.clone(),
        edges,
        fixture: fixture(1, 1),
    };
    let graph = source(&fresh, &[3], 1, Direction::Both).fan_out(20);
    counting.reset();
    let _ = fresh
        .chunks
        .search(&SearchRequest::graph(graph.clone(), TOP))
        .await
        .expect("graph search");
    let engine = counting.requests();
    counting.reset();
    let _ = recipe_hits(&fresh, &graph, None).await;
    (engine, counting.requests())
}

#[tokio::test]
async fn a_hop_costs_the_same_requests_however_big_the_edge_namespace_is() {
    let (small, small_recipe) = requests_for(150).await;
    let (large, large_recipe) = requests_for(1_200).await;
    // The chunk namespace grows with the entities too (3 chunks each), so
    // allow what its own search costs; the point is that the hop is not linear.
    assert!(
        large <= small * 2,
        "a hop over lookups must not scale with the edges: {small} then {large}"
    );
    assert!(
        large_recipe > small_recipe,
        "the filter walk does scale ({small_recipe} then {large_recipe}), which is why the \
         engine does not use it"
    );
    assert!(large < large_recipe, "lookups beat the filter walk");
}

#[tokio::test]
async fn a_graph_search_can_be_spawned() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let request = SearchRequest::graph(source(&world, &[3], 2, Direction::Both), TOP);
    let chunks = world.chunks.clone();
    let hits = tokio::spawn(async move { chunks.search(&request).await })
        .await
        .expect("join")
        .expect("search")
        .hits;
    assert!(!hits.is_empty());
}

/// The key of an edges WAL object, as a needle for `before_get`.
fn edges_wal(seq: u64) -> String {
    format!("edges/wal/{seq:020}.json")
}

/// What another process does between a walk's manifest read and its first
/// WAL read: fold the edges into a segment and fence the folded objects.
async fn fold_and_fence_edges(store: Arc<dyn ObjectStore>, through: u64) {
    let ns = Namespace::open(store.clone(), "edges").await.unwrap();
    ns.compact(&CompactionOptions {
        max_segments: 64,
        max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
    })
    .await
    .unwrap();
    for seq in 1..=through {
        common::fence_by_hand(&*store, "edges", seq).await;
    }
}

#[tokio::test]
async fn the_response_names_the_state_of_the_edges_the_walk_read() {
    for backend in cas_backends() {
        let world = world(backend.store.clone(), 60, Stage::Folded).await;
        let graph = source(&world, &[3], 1, Direction::Both);
        let response = world
            .chunks
            .search(&SearchRequest::graph(graph, TOP))
            .await
            .expect("search");
        let edges_now = world
            .edges
            .lookup("src", &["no-such-entity"], &LookupOptions::default())
            .await
            .expect("lookup")
            .snapshot;
        assert_eq!(response.graph_snapshot, Some(edges_now), "{}", backend.name);
        // The two namespaces move on their own: a write to the edges moves
        // only the edges' snapshot.
        world
            .edges
            .upsert(vec![edge_doc(&Edge {
                src: ent(3),
                dst: ent(4),
                rel: "owns",
                weight: 0.5,
            })])
            .await
            .expect("write");
        let again = world
            .chunks
            .search(&SearchRequest::graph(
                source(&world, &[3], 1, Direction::Both),
                TOP,
            ))
            .await
            .expect("search");
        assert_eq!(again.snapshot, response.snapshot);
        let (before, after) = (
            response.graph_snapshot.expect("graph"),
            again.graph_snapshot.expect("graph"),
        );
        assert!(after.seq > before.seq, "{before:?} then {after:?}");
        let plain = world
            .chunks
            .search(&SearchRequest::dense(vec![0.1; DIM], TOP))
            .await
            .expect("dense");
        assert_eq!(plain.graph_snapshot, None, "no graph source, no snapshot");
    }
}

#[tokio::test]
async fn a_walk_behind_a_fold_and_a_fence_of_the_edges_reads_again() {
    for backend in cas_backends() {
        let faulty = FaultyStore::new(backend.store.clone());
        let store: Arc<dyn ObjectStore> = faulty.clone();
        let world = world(store, 60, Stage::Tail).await;
        let graph = source(&world, &[3, 10], 2, Direction::Both);
        // The answer from handles of their own: the handle under test must not
        // have read the edges' WAL yet, or it would not read it again.
        let (chunks, entities, edges) = open_all(&backend.store).await;
        let plain = World {
            chunks,
            entities,
            edges,
            fixture: fixture(1, 1),
        };
        let want = recipe_hits(&plain, &source(&plain, &[3, 10], 2, Direction::Both), None).await;
        assert!(!want.is_empty());

        // The edges were one batch: WAL seq 1. The first read of it finds the
        // namespace folded and the object fenced.
        faulty.before_get(
            &edges_wal(1),
            fold_and_fence_edges(backend.store.clone(), 1),
        );
        let response = world
            .chunks
            .search(&SearchRequest::graph(graph, TOP))
            .await
            .expect("a stale walk reads again");
        let got: Vec<String> = response.hits.into_iter().map(|h| h.id).collect();
        assert_eq!(got, want, "{}", backend.name);
        let (manifest, _) = itzma_core::manifest::load(&*backend.store, "edges")
            .await
            .expect("manifest");
        assert!(manifest.wal_folded_through >= 1, "the fold really happened");
    }
}

#[tokio::test]
async fn an_edge_namespace_over_the_read_budget_fails_the_search_and_returns_nothing_partial() {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let world = world(store.clone(), 60, Stage::Folded).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both);
    let dense = SearchRequest::dense(graph.vector.clone(), TOP);
    counting.reset();
    world.chunks.search(&dense).await.expect("dense");
    let dense_bytes = counting.bytes();
    counting.reset();
    world
        .chunks
        .search(&SearchRequest::graph(graph.clone(), TOP))
        .await
        .expect("graph");
    let graph_bytes = counting.bytes();
    assert!(
        graph_bytes > dense_bytes,
        "{dense_bytes} then {graph_bytes}"
    );

    // A budget that holds the dense read and not the walk on top of it.
    let budget = dense_bytes + (graph_bytes - dense_bytes) / 2;
    let (chunks, _, _) = open_all(&store).await;
    let tight = Arc::into_inner(chunks)
        .expect("one handle")
        .with_read_budget(budget);
    tight.search(&dense).await.expect("the dense read fits");
    let err = tight
        .search(&SearchRequest::graph(graph, TOP))
        .await
        .expect_err("the walk does not");
    assert!(
        matches!(err, ItzmaError::ReadBudgetExceeded { .. }),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_graph_search_survives_a_fault_at_every_operation() {
    let faulty = FaultyStore::new(common::memory());
    let store: Arc<dyn ObjectStore> = faulty.clone();
    let world = world(store, 40, Stage::Shadowed).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both);
    let request = SearchRequest::graph(graph.clone(), TOP);
    let want = recipe_hits(&world, &graph, None).await;
    faulty.reset_ops();
    world.chunks.search(&request).await.expect("clean run");
    let ops = faulty.ops();
    assert!(ops > 10, "the search reads a few objects: {ops}");
    for fault in [Fault::Generic, Fault::LostAck] {
        for n in 1..=ops {
            faulty.fail_nth_op(n, fault);
            // A query never writes, so one set of handles serves every run:
            // either the fault surfaces, or the answer is the right one.
            if let Ok(response) = world.chunks.search(&request).await {
                let got: Vec<String> = response.hits.into_iter().map(|h| h.id).collect();
                assert_eq!(got, want, "{fault:?} at operation {n}");
            }
        }
    }
    faulty.fail_nth_op(usize::MAX, Fault::Generic);
    let got: Vec<String> = world
        .chunks
        .search(&request)
        .await
        .expect("after the sweep")
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert_eq!(got, want);
}

#[tokio::test]
async fn a_traced_walk_counts_its_hops_edges_and_requests_and_names_no_entity() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(4);
    let plain = world
        .chunks
        .search(&SearchRequest::graph(graph.clone(), TOP))
        .await
        .expect("plain");
    assert!(plain.trace.is_none());
    for level in [TraceLevel::Counts, TraceLevel::ids()] {
        let traced = world
            .chunks
            .search(&SearchRequest::graph(graph.clone(), TOP).trace(level))
            .await
            .expect("traced");
        let ids = |r: &itzma_core::SearchResponse| -> Vec<String> {
            r.hits.iter().map(|h| h.id.clone()).collect()
        };
        assert_eq!(ids(&traced), ids(&plain), "tracing changed the answer");
        let trace = traced.trace.as_ref().expect("trace");
        let walks: Vec<_> = trace.sources.iter().filter_map(|s| s.graph).collect();
        assert_eq!(walks.len(), 1, "one walk, on one source");
        let walk = walks[0];
        assert_eq!(walk.hops, 2);
        assert!(walk.edges_read > 0 && walk.cut > 0, "{walk:?}");
        assert!(walk.requests > 0 && walk.bytes > 0, "{walk:?}");
        assert_eq!(Some(walk.snapshot), traced.graph_snapshot);
        // Counts only: no entity id is in what the walk reports.
        let text = serde_json::to_string(&walk).expect("json");
        assert!(!text.contains("e0"), "{text}");
    }
    // A walk that ran dry stops early and says so.
    let lonely = SearchRequest::graph(
        GraphSource::new(
            Seeds::Ids(vec!["nobody".into()]),
            EdgeSpec::in_namespace(world.edges.clone()),
            vec![0.1; DIM],
            "entities",
        )
        .hops(2),
        TOP,
    )
    .trace(TraceLevel::Counts);
    let got = world.chunks.search(&lonely).await.expect("lonely");
    let walk = got.trace.unwrap().sources[0].graph.expect("walk");
    assert_eq!((walk.hops, walk.edges_read, walk.cut), (1, 0, 0));
}

#[tokio::test]
async fn a_hidden_chunk_and_an_entity_only_the_edges_know_are_named_nowhere() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    // An edge to an entity no chunk mentions: the walk reaches it, and the
    // answer must never say so.
    world
        .edges
        .upsert(vec![edge_doc(&Edge {
            src: ent(3),
            dst: "ghost-entity".to_owned(),
            rel: "owns",
            weight: 1.0,
        })])
        .await
        .expect("write");
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(50);
    let public = Predicate::is_true("public");
    let all = graph_hits(&world, graph.clone(), None).await;
    let shown = graph_hits(&world, graph.clone(), Some(public.clone())).await;
    let hidden: Vec<&String> = all.iter().filter(|id| !shown.contains(id)).collect();
    assert!(!hidden.is_empty(), "the filter must hide a reached chunk");
    for level in [TraceLevel::Off, TraceLevel::Counts, TraceLevel::ids()] {
        let response = world
            .chunks
            .search(
                &SearchRequest::graph(graph.clone(), TOP)
                    .filter(Some(public.clone()))
                    .trace(level),
            )
            .await
            .expect("search");
        let json = serde_json::to_string(&response).expect("json");
        assert!(!json.contains("ghost-entity"), "{level:?}: {json}");
        // A chunk the filter removed is named by no part of the response
        // that the filter's result does not already carry; the trace names
        // it only at the id level, where the engine lists every dropped row.
        if level != TraceLevel::ids() {
            for id in &hidden {
                assert!(!json.contains(id.as_str()), "{level:?}: {id} in {json}");
            }
        }
    }
}

fn ids_of(response: &itzma_core::SearchResponse) -> Vec<String> {
    response.hits.iter().map(|h| h.id.clone()).collect()
}

#[tokio::test]
async fn a_graph_source_fuses_with_a_dense_source_by_reciprocal_rank() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let query = vec![0.3; DIM];
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(50);
    let depth = 20;
    let mut walked = graph.clone();
    walked.vector = query.clone();
    walked.depth = Some(depth);
    let fused = SearchRequest::dense(query.clone(), 5)
        .source(SourceSpec::Graph(walked.clone()))
        .fusion(Some(itzma_core::Fusion::rrf()));
    let mut fused = fused;
    if let SourceSpec::Dense(d) = &mut fused.sources[0] {
        d.depth = Some(depth);
    }
    let got = world.chunks.search(&fused).await.expect("fused");
    // The oracle: each list on its own, fused by hand.
    let alone = |source: SourceSpec| {
        let chunks = world.chunks.clone();
        async move {
            let mut request = SearchRequest::dense(query_of(&source), depth);
            request.sources = vec![source];
            ids_of(&chunks.search(&request).await.expect("alone"))
        }
    };
    let dense = alone(fused.sources[0].clone()).await;
    let walk = alone(SourceSpec::Graph(walked)).await;
    let mut score: BTreeMap<String, f64> = BTreeMap::new();
    for list in [&dense, &walk] {
        for (rank, id) in list.iter().enumerate() {
            *score.entry(id.clone()).or_default() += 1.0 / (60.0 + rank as f64 + 1.0);
        }
    }
    let mut want: Vec<(String, f64)> = score.into_iter().collect();
    want.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let want: Vec<String> = want.into_iter().take(5).map(|(id, _)| id).collect();
    assert_eq!(ids_of(&got), want);
    for hit in &got.hits {
        for m in &hit.sources {
            assert!(m.source < 2);
        }
    }
    let in_walk = got
        .hits
        .iter()
        .find(|h| walk.contains(&h.id))
        .expect("a hit from the walk");
    let seen = in_walk
        .sources
        .iter()
        .find(|m| m.source == 1)
        .expect("source 1");
    assert!(seen.raw.is_some(), "a graph match carries its distance");
}

fn query_of(source: &SourceSpec) -> Vec<f32> {
    match source {
        SourceSpec::Dense(d) => d.vector.clone(),
        SourceSpec::Graph(g) => g.vector.clone(),
        _ => unreachable!("the test builds only these"),
    }
}

#[tokio::test]
async fn a_group_cap_holds_over_a_graph_source_and_a_fused_request() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(50);
    let capped = Diversity::new().group_by(GroupBy::new("group", 2));
    let fused_graph = SearchRequest::dense(vec![0.3; DIM], 6)
        .source(SourceSpec::Graph(graph.clone()))
        .fusion(Some(itzma_core::Fusion::rrf()));
    for request in [SearchRequest::graph(graph.clone(), 6), fused_graph.clone()] {
        let response = world
            .chunks
            .search(&request.diversity(Some(capped.clone())))
            .await
            .expect("search");
        let mut per_group: BTreeMap<String, usize> = BTreeMap::new();
        for hit in &response.hits {
            let at = world
                .fixture
                .chunks
                .iter()
                .position(|(c, _, _)| *c == hit.id)
                .unwrap();
            let group = format!("g{}", world.fixture.chunks[at].1[0] % 3);
            *per_group.entry(group).or_default() += 1;
        }
        assert!(per_group.values().all(|n| *n <= 2), "{per_group:?}");
        assert_eq!(response.hits.len(), 6, "expansion filled the page");
    }
}

#[tokio::test]
async fn a_cursor_pages_a_graph_source_while_the_edges_stay_as_they_were() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(50);
    let whole = ids_of(
        &world
            .chunks
            .search(&SearchRequest::graph(graph.clone(), 9))
            .await
            .expect("whole"),
    );
    assert_eq!(whole.len(), 9);
    let page = |cursor| SearchRequest::graph(graph.clone(), 3).cursor(cursor);
    let first = world.chunks.search(&page(None)).await.expect("first");
    let second = world
        .chunks
        .search(&page(first.next.clone()))
        .await
        .expect("second");
    let third = world
        .chunks
        .search(&page(second.next.clone()))
        .await
        .expect("third");
    let paged: Vec<String> = [&first, &second, &third]
        .into_iter()
        .flat_map(ids_of)
        .collect();
    assert_eq!(paged, whole);
    assert_eq!(second.graph_snapshot, first.graph_snapshot);
    // A cursor made for another request is still refused.
    let other = SearchRequest::graph(graph.clone().hops(1), 3).cursor(first.next.clone());
    assert!(matches!(
        world.chunks.search(&other).await,
        Err(ItzmaError::InvalidQuery(_))
    ));
}

#[tokio::test]
async fn a_cursor_page_after_a_write_to_the_edges_has_expired() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(50);
    let page = |cursor| SearchRequest::graph(graph.clone(), 3).cursor(cursor);
    let first = world.chunks.search(&page(None)).await.expect("first");
    // There is no history to read the first page's edges back from, so a new
    // edge from a seed ends the walk's paging.
    world
        .edges
        .upsert(vec![edge_doc(&Edge {
            src: ent(3),
            dst: ent(59),
            rel: "owns",
            weight: 9.0,
        })])
        .await
        .expect("write");
    let err = world
        .chunks
        .search(&page(first.next.clone()))
        .await
        .expect_err("the edges moved");
    assert!(matches!(err, ItzmaError::CursorExpired { .. }), "{err:?}");
    // A search from the first page again walks the new state.
    world.chunks.search(&page(None)).await.expect("again");
}

#[tokio::test]
async fn two_graph_members_of_a_batch_over_one_edge_namespace_answer_as_they_do_alone() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let a = SearchRequest::graph(source(&world, &[3], 2, Direction::Both), 6);
    let b = SearchRequest::graph(source(&world, &[10], 1, Direction::Out), 6);
    let batch = world
        .chunks
        .search_batch(&[a.clone(), b.clone()])
        .await
        .expect("batch");
    for (got, request) in batch.into_iter().zip([a, b]) {
        let got = got.expect("member");
        let alone = world.chunks.search(&request).await.expect("alone");
        assert_eq!(ids_of(&got), ids_of(&alone));
        assert_eq!(got.graph_snapshot, alone.graph_snapshot);
    }
}

#[tokio::test]
async fn a_cut_walk_still_lets_a_capped_page_ask_for_deeper_candidates() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let mut graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(4);
    // Few candidates at first, so a cap of one per group leaves the page short.
    graph.depth = Some(3);
    let request = SearchRequest::graph(graph, 3)
        .diversity(Some(Diversity::new().group_by(GroupBy::new("group", 1))));
    let response = world.chunks.search(&request).await.expect("search");
    assert!(response.rounds > 0, "the short page must ask for more");
    assert_eq!(response.hits.len(), 3, "{:?}", ids_of(&response));
    assert_eq!(
        response.truncated_sources,
        vec![0],
        "the cut is still reported"
    );
}

#[tokio::test]
async fn a_walk_whose_edge_segments_were_collected_under_it_walks_the_new_state() {
    for backend in cas_backends() {
        let faulty = FaultyStore::new(backend.store.clone());
        let store: Arc<dyn ObjectStore> = faulty.clone();
        let world = world(store, 60, Stage::Folded).await;
        let graph = source(&world, &[3], 2, Direction::Both).fan_out(50);
        let raw = backend.store.clone();
        // Between the walk's manifest read and its first segment read, another
        // process adds an edge, merges the segments, indexes the result and
        // collects the old objects, index included.
        faulty.before_get("edges/segments/", async move {
            let ns = Namespace::open(raw, "edges").await.unwrap();
            ns.upsert(vec![edge_doc(&Edge {
                src: ent(3),
                dst: ent(59),
                rel: "owns",
                weight: 9.0,
            })])
            .await
            .unwrap();
            ns.compact(&CompactionOptions {
                max_segments: 1,
                max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
            })
            .await
            .unwrap();
            ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
            ns.gc(&GcOptions {
                min_age: std::time::Duration::ZERO,
                dry_run: false,
                fence_wal: false,
            })
            .await
            .unwrap();
        });
        let got = world
            .chunks
            .search(&SearchRequest::graph(graph.clone(), TOP))
            .await
            .expect("a collected segment replans the walk, never a short answer");
        let (chunks, entities, edges) = open_all(&backend.store).await;
        let plain = World {
            chunks,
            entities,
            edges,
            fixture: fixture(1, 1),
        };
        let want = recipe_hits(&plain, &source(&plain, &[3], 2, Direction::Both), None).await;
        assert_eq!(ids_of(&got), want, "{}", backend.name);
    }
}

#[tokio::test]
async fn a_cursor_made_over_one_edge_namespace_is_refused_over_another() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let twin = Arc::new(
        Namespace::create(backend.store.clone(), "edges-twin", edge_schema())
            .await
            .expect("create"),
    );
    // The same operations in the same order, so the twin is at the very state
    // (generation and seq) the first page names.
    twin.upsert(world.fixture.edges.iter().map(edge_doc).collect())
        .await
        .expect("copy");
    twin.compact(&CompactionOptions {
        max_segments: 64,
        max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
    })
    .await
    .expect("fold");
    twin.index_attrs(&IndexAttrsOptions::default())
        .await
        .expect("index");
    let page = |edges: &Arc<Namespace>, cursor| {
        let mut graph = source(&world, &[3, 10], 2, Direction::Both);
        graph.edges = EdgeSpec::in_namespace(edges.clone());
        SearchRequest::graph(graph, 3).cursor(cursor)
    };
    let first = world
        .chunks
        .search(&page(&world.edges, None))
        .await
        .expect("first");
    assert!(first.next.is_some());
    let err = world
        .chunks
        .search(&page(&twin, first.next.clone()))
        .await
        .expect_err("another edge namespace is another request");
    assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
    world
        .chunks
        .search(&page(&world.edges, first.next))
        .await
        .expect("the same namespace still pages");
}

#[tokio::test]
async fn a_cursor_page_after_the_edges_were_merged_has_expired() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Tail).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(50);
    let page = |cursor| SearchRequest::graph(graph.clone(), 3).cursor(cursor);
    let first = world.chunks.search(&page(None)).await.expect("first");
    // Folding the edges' WAL into a segment moves the manifest, though no
    // record changed.
    world
        .edges
        .compact(&CompactionOptions {
            max_segments: 1,
            max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
        })
        .await
        .expect("compact");
    let err = world
        .chunks
        .search(&page(first.next.clone()))
        .await
        .expect_err("the manifest moved");
    assert!(matches!(err, ItzmaError::CursorExpired { .. }), "{err:?}");
}

#[tokio::test]
async fn parallel_edges_with_one_triple_coexist() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let graph = source(&world, &[3], 1, Direction::Out).fan_out(200);
    let read = |world: &World| {
        let request = SearchRequest::graph(graph.clone(), TOP).trace(TraceLevel::Counts);
        let chunks = world.chunks.clone();
        async move {
            let got = chunks.search(&request).await.expect("search");
            got.trace.unwrap().sources[0]
                .graph
                .expect("walk")
                .edges_read
        }
    };
    let before = read(&world).await;
    // Three assertions of one triple: ids are the client's fact ids and
    // versions, not `src|rel|dst`, so none shadows another.
    let versions: Vec<Document> = ["fact-a@1", "fact-a@2", "fact-b@1"]
        .into_iter()
        .map(|id| {
            doc(
                id.to_owned(),
                vec![0.0],
                serde_json::json!({ "src": ent(3), "dst": ent(58), "rel": "cites", "weight": 0.5 }),
            )
        })
        .collect();
    world.edges.upsert(versions).await.expect("write");
    assert_eq!(read(&world).await, before + 3);
}

fn timed_edge(dst: usize, weight: f64, since: Option<f64>, until: Option<f64>) -> Document {
    let mut attrs = serde_json::json!({
        "src": ent(3), "dst": ent(dst), "rel": "cites", "weight": weight,
    });
    if let Some(since) = since {
        attrs["since"] = since.into();
    }
    if let Some(until) = until {
        attrs["until"] = until.into();
    }
    doc(format!("t-{dst}"), vec![0.0], attrs)
}

/// Valid at `t`: a missing bound is unknown, and an unknown bound passes.
fn valid_at(t: f64) -> Predicate {
    Predicate::And(vec![
        Predicate::Or(vec![
            Predicate::IsNull("since".into()),
            Predicate::number("since", itzma_core::Compare::Le, t),
        ]),
        Predicate::Or(vec![
            Predicate::IsNull("until".into()),
            Predicate::number("until", itzma_core::Compare::Gt, t),
        ]),
    ])
}

async fn hits_with(world: &World, graph: GraphSource, top: usize) -> Vec<String> {
    ids_of(
        &world
            .chunks
            .search(&SearchRequest::graph(graph, top))
            .await
            .expect("search"),
    )
}

/// Entities the seed `e003` has no edge to, each with a chunk that names only
/// it: that chunk comes back exactly when a walk reaches the entity.
fn probes(world: &World, count: usize) -> Vec<(usize, String)> {
    let touching: BTreeSet<usize> = world
        .fixture
        .edges
        .iter()
        .filter(|e| e.src == ent(3) || e.dst == ent(3))
        .flat_map(|e| [e.src.clone(), e.dst.clone()])
        .filter_map(|id| id[1..].parse().ok())
        .collect();
    let picks: Vec<(usize, String)> = (4..60)
        .filter(|e| !touching.contains(e))
        .filter_map(|e| {
            world
                .fixture
                .chunks
                .iter()
                .find(|(_, ents, _)| ents == &[e])
                .map(|(id, _, _)| (e, id.clone()))
        })
        .take(count)
        .collect();
    assert_eq!(picks.len(), count, "the fixture has {count} probes");
    picks
}

#[tokio::test]
async fn an_edge_filter_keeps_only_the_edges_valid_at_the_time_asked() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let picks = probes(&world, 3);
    let ((old, old_probe), (late, late_probe), (open, open_probe)) =
        (picks[0].clone(), picks[1].clone(), picks[2].clone());
    world
        .edges
        .upsert(vec![
            timed_edge(old, 0.5, Some(10.0), Some(20.0)),
            timed_edge(late, 0.5, Some(30.0), None),
            timed_edge(open, 0.5, None, None),
        ])
        .await
        .expect("write");
    let walk = |t: Option<f64>| {
        let mut graph = source(&world, &[3], 1, Direction::Out).fan_out(200);
        graph.edges = graph.edges.clone().filter(t.map(valid_at));
        graph
    };
    let mut seen: Vec<Vec<String>> = Vec::new();
    for t in [Some(15.0), Some(40.0), None] {
        let graph = walk(t);
        let got = hits_with(&world, graph.clone(), 200).await;
        let want = recipe_hits_top(&world, &graph, 200).await;
        assert_eq!(got, want, "t = {t:?}");
        let has = |probe: &String| got.contains(probe);
        match t {
            Some(15.0) => assert!(has(&old_probe) && !has(&late_probe) && has(&open_probe)),
            Some(40.0) => assert!(!has(&old_probe) && has(&late_probe) && has(&open_probe)),
            _ => assert!(has(&old_probe) && has(&late_probe) && has(&open_probe)),
        }
        seen.push(got);
    }
    assert!(
        seen[0] != seen[1] && seen[1] != seen[2],
        "the filter changed nothing"
    );
}

/// [`recipe_hits`] with a deeper page.
async fn recipe_hits_top(world: &World, source: &GraphSource, top: usize) -> Vec<String> {
    let visited = recipe_hits_visited(world, source).await;
    let reached = Predicate::ContainsAny {
        field: "entities".into(),
        values: visited.into_iter().map(AttrValue::Text).collect(),
    };
    world
        .chunks
        .search(&SearchRequest::dense(source.vector.clone(), top).filter(Some(reached)))
        .await
        .expect("recipe search")
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect()
}

#[tokio::test]
async fn the_cut_counts_only_the_edges_the_filter_lets_through() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let picks = probes(&world, 3);
    world
        .edges
        .upsert(vec![
            timed_edge(picks[0].0, 0.9, Some(100.0), None),
            timed_edge(picks[1].0, 0.8, Some(100.0), None),
            timed_edge(picks[2].0, 0.7, Some(200.0), None),
        ])
        .await
        .expect("write");
    let late = |since: f64| {
        let mut graph = source(&world, &[3], 1, Direction::Out).fan_out(1);
        graph.edges = graph.edges.clone().filter(Some(Predicate::number(
            "since",
            itzma_core::Compare::Ge,
            since,
        )));
        SearchRequest::graph(graph, 200)
    };
    // Three edges pass: two are dropped by the cut, and that is reported.
    let two = world.chunks.search(&late(100.0)).await.expect("search");
    assert_eq!(two.truncated_sources, vec![0]);
    assert!(
        two.hits.iter().any(|h| h.id == picks[0].1),
        "the heaviest passes"
    );
    assert!(
        !two.hits
            .iter()
            .any(|h| h.id == picks[1].1 || h.id == picks[2].1)
    );
    // One edge passes: the fixture's own edges, which the filter removes,
    // are not candidates, so nothing was dropped.
    let one = world.chunks.search(&late(150.0)).await.expect("search");
    assert!(
        one.truncated_sources.is_empty(),
        "{:?}",
        one.truncated_sources
    );
    assert!(one.hits.iter().any(|h| h.id == picks[2].1));
}

#[tokio::test]
async fn an_edge_filter_on_an_unknown_field_is_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let world = world(store, 60, Stage::Folded).await;
    let mut graph = source(&world, &[3], 1, Direction::Out);
    graph.edges = graph.edges.clone().filter(Some(Predicate::number(
        "nope",
        itzma_core::Compare::Ge,
        1.0,
    )));
    counting.reset();
    let err = world
        .chunks
        .search(&SearchRequest::graph(graph, TOP))
        .await
        .expect_err("refused");
    assert!(
        matches!(
            err,
            ItzmaError::UnknownAttr { .. } | ItzmaError::InvalidQuery(_)
        ),
        "{err:?}"
    );
    assert_eq!(counting.requests(), 0, "refused before any read");
}

#[tokio::test]
async fn a_cursor_made_with_one_edge_filter_is_refused_with_another() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let page = |t: f64, cursor| {
        let mut graph = source(&world, &[3, 10], 2, Direction::Both);
        graph.edges = graph.edges.clone().filter(Some(valid_at(t)));
        SearchRequest::graph(graph, 3).cursor(cursor)
    };
    let first = world.chunks.search(&page(15.0, None)).await.expect("first");
    assert!(first.next.is_some());
    let err = world
        .chunks
        .search(&page(16.0, first.next.clone()))
        .await
        .expect_err("another filter is another request");
    assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
    world
        .chunks
        .search(&page(15.0, first.next))
        .await
        .expect("the same filter still pages");
}

fn facts_schema() -> Schema {
    Schema::new(1, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("src", AttrType::Text)
            .indexed_field("dst", AttrType::Text)
            .field("rel", AttrType::Text)
            .field("weight", AttrType::Number)
            .field("v_s", AttrType::Number)
            .field("v_e", AttrType::Number)
            .field("x_s", AttrType::Number)
            .field("x_e", AttrType::Number),
    )
}

/// One version of one fact: the id is `<fact>@<version>`, `v_*` is valid time
/// and `x_*` transaction time, an open end is a missing attribute.
fn fact(
    id: &str,
    src: String,
    dst: usize,
    v: (f64, Option<f64>),
    x: (f64, Option<f64>),
) -> Document {
    let mut attrs = serde_json::json!({
        "src": src, "dst": ent(dst), "rel": "cites", "weight": 1.0,
        "v_s": v.0, "x_s": x.0,
    });
    if let Some(end) = v.1 {
        attrs["v_e"] = end.into();
    }
    if let Some(end) = x.1 {
        attrs["x_e"] = end.into();
    }
    doc(id.to_owned(), vec![0.0], attrs)
}

/// What was known at transaction time `x` about what held at valid time `v`.
fn known_at(x: f64, v: f64) -> Predicate {
    let open = |field: &str, op, t| {
        Predicate::Or(vec![
            Predicate::IsNull(field.into()),
            Predicate::number(field, op, t),
        ])
    };
    Predicate::And(vec![
        Predicate::number("x_s", itzma_core::Compare::Le, x),
        open("x_e", itzma_core::Compare::Gt, x),
        Predicate::number("v_s", itzma_core::Compare::Le, v),
        open("v_e", itzma_core::Compare::Gt, v),
    ])
}

#[tokio::test]
async fn a_bitemporal_edge_namespace_answers_each_historical_question_on_its_own() {
    for backend in cas_backends() {
        let world = world(backend.store.clone(), 60, Stage::Folded).await;
        let edges = Arc::new(
            Namespace::create(backend.store.clone(), "facts", facts_schema())
                .await
                .expect("create"),
        );
        let picks = probes(&world, 4);
        let (a, b, c, d) = (picks[0].0, picks[1].0, picks[2].0, picks[3].0);
        // The class: e003 and 63 member ids no chunk names, one of which
        // holds fact-d.
        let member = |i: usize| format!("class-member-{i}");
        edges
            .upsert(vec![
                // fact-a pointed at `a` until the correction at 5 moved it to `b`.
                fact("fact-a@1", ent(3), a, (10.0, None), (1.0, Some(5.0))),
                fact("fact-a@2", ent(3), b, (10.0, None), (5.0, None)),
                // fact-c was retracted at 7: the version stays, its x_e closes.
                fact("fact-c@1", ent(3), c, (10.0, None), (2.0, Some(7.0))),
                // fact-d belongs to a class member, valid from the start.
                fact("fact-d@1", member(40), d, (0.0, None), (1.0, None)),
            ])
            .await
            .expect("write");
        let mut seeds: Vec<String> = (0..64).map(member).collect();
        seeds[0] = ent(3);
        let walk = |x: f64, v: f64| {
            GraphSource::new(
                Seeds::Ids(seeds.clone()),
                EdgeSpec::in_namespace(edges.clone()).filter(Some(known_at(x, v))),
                vec![0.1; DIM],
                "entities",
            )
            .hops(1)
            .fan_out(200)
        };
        let probe_of = |e: usize| {
            world
                .fixture
                .chunks
                .iter()
                .find(|(_, ents, _)| ents == &[e])
                .map(|(id, _, _)| id.clone())
                .expect("probe")
        };
        let (pa, pb, pc, pd) = (probe_of(a), probe_of(b), probe_of(c), probe_of(d));
        // (tx, valid time) and the probes that may be reached.
        let cases: [(f64, f64, [bool; 4]); 5] = [
            (3.0, 15.0, [true, false, true, true]),
            (6.0, 15.0, [false, true, true, true]),
            (8.0, 15.0, [false, true, false, true]),
            // Before the facts were valid only fact-d held.
            (8.0, 5.0, [false, false, false, true]),
            // Before anything was recorded.
            (0.5, 15.0, [false, false, false, false]),
        ];
        for (x, v, want) in cases {
            let got = hits_with(&world, walk(x, v), 200).await;
            for (probe, want) in [&pa, &pb, &pc, &pd].into_iter().zip(want) {
                assert_eq!(got.contains(probe), want, "tx {x} valid {v}: {probe}");
            }
        }
    }
}

#[tokio::test]
async fn an_edge_filter_adds_no_request_to_a_hop() {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let world = world(store, 600, Stage::Folded).await;
    let mut costs = Vec::new();
    for filter in [None, Some(valid_at(10.0))] {
        let mut graph = source(&world, &[3], 2, Direction::Both).fan_out(20);
        graph.edges = graph.edges.clone().filter(filter);
        counting.reset();
        world
            .chunks
            .search(&SearchRequest::graph(graph, TOP))
            .await
            .expect("search");
        costs.push(counting.requests());
    }
    assert_eq!(
        costs[0], costs[1],
        "the filter runs on the rows a lookup returns, so it costs no request"
    );
}

// Seeds taken from another source.

/// The entities the best `k` chunks of a plain dense search name: the
/// application-side recipe for seeds taken from another source.
async fn recipe_seeds(world: &World, query: &[f32], depth: usize, k: usize) -> Vec<usize> {
    let dense = world
        .chunks
        .search(&SearchRequest::dense(query.to_vec(), depth))
        .await
        .expect("dense");
    let mut seeds: Vec<usize> = Vec::new();
    for hit in dense.hits.iter().take(k) {
        let (_, ents, _) = world
            .fixture
            .chunks
            .iter()
            .find(|(id, _, _)| id == &hit.id)
            .expect("chunk");
        for e in ents {
            if !seeds.contains(e) {
                seeds.push(*e);
            }
        }
    }
    seeds
}

fn source_of(world: &World) -> GraphSource {
    source(world, &[0], 1, Direction::Both)
}

/// A dense source plus a graph source whose seeds are the dense source's best
/// `k` hits, fused.
fn from_dense_request(world: &World, query: &[f32], k: usize, top: usize) -> SearchRequest {
    let mut graph = source(world, &[0], 2, Direction::Both).fan_out(50);
    graph.seeds = Seeds::FromSource { source: 0, k };
    graph.vector = query.to_vec();
    graph.depth = Some(10);
    let mut request = SearchRequest::dense(query.to_vec(), top)
        .source(SourceSpec::Graph(graph))
        .fusion(Some(itzma_core::Fusion::rrf()));
    if let SourceSpec::Dense(d) = &mut request.sources[0] {
        d.depth = Some(5);
    }
    request
}

#[tokio::test]
async fn a_cursor_pages_a_request_whose_seeds_come_from_a_source() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let query = vec![0.3; DIM];
    let whole = ids_of(
        &world
            .chunks
            .search(&from_dense_request(&world, &query, 3, 9))
            .await
            .expect("whole"),
    );
    assert_eq!(whole.len(), 9);
    let mut paged: Vec<String> = Vec::new();
    let mut cursor = None;
    for _ in 0..3 {
        let page = world
            .chunks
            .search(&from_dense_request(&world, &query, 3, 3).cursor(cursor))
            .await
            .expect("page");
        paged.extend(ids_of(&page));
        cursor = page.next.clone();
    }
    assert_eq!(paged, whole);
}

#[tokio::test]
async fn a_class_of_64_seeds_walks_and_65_is_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let world = world(store, 60, Stage::Folded).await;
    let seeds = |n: usize| {
        let mut graph = source(&world, &[3], 2, Direction::Both).fan_out(200);
        graph.seeds = Seeds::Ids((0..n).map(|i| format!("class-member-{i}")).collect());
        graph
    };
    let mut sixty_four = seeds(64);
    if let Seeds::Ids(ids) = &mut sixty_four.seeds {
        ids[0] = ent(3);
    }
    let walked = graph_hits(&world, sixty_four, None).await;
    assert!(!walked.is_empty(), "the seed that has edges still walks");
    let mut nearest = source(&world, &[3], 1, Direction::Out);
    nearest.seeds = Seeds::Nearest { k: 64 };
    nearest = nearest.entities_in(world.entities.clone());
    graph_hits(&world, nearest.clone(), None).await;
    for refused in [seeds(65), {
        nearest.seeds = Seeds::Nearest { k: 65 };
        nearest
    }] {
        counting.reset();
        let err = world
            .chunks
            .search(&SearchRequest::graph(refused, TOP))
            .await
            .expect_err("refused");
        assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
        assert_eq!(counting.requests(), 0, "refused before any read");
    }
}

#[tokio::test]
async fn seeds_from_a_source_hold_through_expansion_rounds() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let query = vec![0.3; DIM];
    let request = from_dense_request(&world, &query, 3, 4)
        .diversity(Some(Diversity::new().group_by(GroupBy::new("group", 1))));
    let got = world.chunks.search(&request).await.expect("search");
    assert!(got.rounds > 0, "the group cap must force a deeper round");
    let exact = world
        .chunks
        .search(&request.clone().exhaustive(true))
        .await
        .expect("exhaustive");
    assert_eq!(ids_of(&got), ids_of(&exact));
    assert_eq!(got.hits.len(), 3, "one hit per group, three groups");
    let mut groups: Vec<usize> = got
        .hits
        .iter()
        .map(|hit| {
            let at = world
                .fixture
                .chunks
                .iter()
                .position(|(c, _, _)| *c == hit.id)
                .unwrap();
            world.fixture.chunks[at].1[0] % 3
        })
        .collect();
    groups.sort_unstable();
    groups.dedup();
    assert_eq!(groups.len(), 3, "every hit is from its own group");
}

#[tokio::test]
async fn seeds_that_wait_for_a_source_that_is_not_there_are_refused_before_any_read() {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let world = world(store, 30, Stage::Folded).await;
    let graph = |source: usize, k: usize| {
        let mut g = source_of(&world);
        g.seeds = Seeds::FromSource { source, k };
        g
    };
    let dense = || SearchRequest::dense(vec![0.3; DIM], TOP).sources[0].clone();
    let two = |g: GraphSource, at: usize| {
        let mut sources = vec![dense()];
        sources.insert(at, SourceSpec::Graph(g));
        let mut request = SearchRequest::dense(vec![0.3; DIM], TOP);
        request.sources = sources;
        request.fusion(Some(itzma_core::Fusion::rrf()))
    };
    for (what, request) in [
        ("itself", two(graph(0, 3), 0)),
        ("a source that is not there", two(graph(5, 3), 1)),
        ("no hits", two(graph(0, 0), 1)),
        ("65 hits", two(graph(0, 65), 1)),
        ("a graph source", {
            let mut request = two(graph(0, 3), 1);
            let mut second = source_of(&world);
            second.seeds = Seeds::FromSource { source: 1, k: 3 };
            request.sources.push(SourceSpec::Graph(second));
            request
        }),
    ] {
        counting.reset();
        let err = world.chunks.search(&request).await.expect_err(what);
        assert!(
            matches!(err, ItzmaError::InvalidQuery(_)),
            "{what}: {err:?}"
        );
        assert_eq!(counting.requests(), 0, "{what}: refused before any read");
    }
}

#[tokio::test]
async fn seeds_taken_from_another_source_are_the_entities_its_best_hits_name() {
    for backend in cas_backends() {
        for stage in [Stage::Tail, Stage::Folded, Stage::Shadowed] {
            let world = world(backend.store.clone(), 60, stage).await;
            let query = vec![0.3; DIM];
            let depth = 20;
            // The dense list is short, so the walk has chunks it lacks.
            let dense_depth = 5;
            for (hops, direction, k) in [
                (1u8, Direction::Out, 2usize),
                (2, Direction::Both, 3),
                (1, Direction::Both, 5),
            ] {
                let seeds = recipe_seeds(&world, &query, dense_depth, k).await;
                // The oracle: the walk from those seeds by plain calls, the
                // two lists fused by hand.
                let mut by_ids = source(&world, &seeds, hops, direction).fan_out(50);
                by_ids.vector = query.clone();
                let walked = recipe_hits_top(&world, &by_ids, depth).await;
                let dense: Vec<String> = ids_of(
                    &world
                        .chunks
                        .search(&SearchRequest::dense(query.clone(), dense_depth))
                        .await
                        .expect("dense"),
                );
                assert!(
                    walked.iter().any(|id| !dense.contains(id)),
                    "the walk must add chunks the dense list lacks, or the seeds prove nothing"
                );
                let mut score: BTreeMap<String, f64> = BTreeMap::new();
                for list in [&dense, &walked] {
                    for (rank, id) in list.iter().enumerate() {
                        *score.entry(id.clone()).or_default() += 1.0 / (60.0 + rank as f64 + 1.0);
                    }
                }
                let mut want: Vec<(String, f64)> = score.into_iter().collect();
                want.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let want: Vec<String> = want.into_iter().take(8).map(|(id, _)| id).collect();

                let mut from_source = source(&world, &[0], hops, direction).fan_out(50);
                from_source.seeds = Seeds::FromSource { source: 0, k };
                from_source.vector = query.clone();
                from_source.depth = Some(depth);
                let mut request = SearchRequest::dense(query.clone(), 8)
                    .source(SourceSpec::Graph(from_source))
                    .fusion(Some(itzma_core::Fusion::rrf()));
                if let SourceSpec::Dense(d) = &mut request.sources[0] {
                    d.depth = Some(dense_depth);
                }
                let got = world.chunks.search(&request).await.expect("search");
                assert_eq!(ids_of(&got), want, "{stage:?} hops {hops} k {k}");
                let exact = world
                    .chunks
                    .search(&request.clone().exhaustive(true))
                    .await
                    .expect("exhaustive");
                assert_eq!(
                    ids_of(&exact),
                    want,
                    "exhaustive {stage:?} hops {hops} k {k}"
                );
            }
            drop(world);
            wipe(&backend.store).await;
        }
    }
}

#[tokio::test]
async fn an_exhaustive_graph_search_pages_batches_and_traces_as_the_engine_does() {
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Folded).await;
    let graph = source(&world, &[3, 10], 2, Direction::Both).fan_out(50);
    let engine_whole = ids_of(
        &world
            .chunks
            .search(&SearchRequest::graph(graph.clone(), 9))
            .await
            .expect("engine"),
    );
    assert_eq!(engine_whole.len(), 9);

    // A cursor over the exhaustive walk pages the same list.
    let page = |cursor| {
        SearchRequest::graph(graph.clone(), 3)
            .exhaustive(true)
            .cursor(cursor)
    };
    let mut paged: Vec<String> = Vec::new();
    let mut cursor = None;
    for _ in 0..3 {
        let got = world.chunks.search(&page(cursor)).await.expect("page");
        paged.extend(ids_of(&got));
        cursor = got.next.clone();
    }
    assert_eq!(paged, engine_whole);

    // A batch of exhaustive members answers each as it does alone.
    let a = SearchRequest::graph(graph.clone(), 6).exhaustive(true);
    let b = SearchRequest::graph(source(&world, &[10], 1, Direction::Out), 6).exhaustive(true);
    let batch = world
        .chunks
        .search_batch(&[a.clone(), b.clone()])
        .await
        .expect("batch");
    for (got, request) in batch.into_iter().zip([a, b]) {
        let got = got.expect("member");
        let alone = world.chunks.search(&request).await.expect("alone");
        assert_eq!(ids_of(&got), ids_of(&alone));
        assert_eq!(got.graph_snapshot, alone.graph_snapshot);
    }

    // A trace changes nothing about the answer and names a walk of its own.
    let plain = world
        .chunks
        .search(&SearchRequest::graph(graph.clone(), 9).exhaustive(true))
        .await
        .expect("plain");
    let traced = world
        .chunks
        .search(
            &SearchRequest::graph(graph.clone(), 9)
                .exhaustive(true)
                .trace(TraceLevel::Counts),
        )
        .await
        .expect("traced");
    assert_eq!(ids_of(&traced), ids_of(&plain));
    let walks: Vec<_> = traced
        .trace
        .as_ref()
        .expect("trace")
        .sources
        .iter()
        .filter_map(|s| s.graph)
        .collect();
    assert_eq!(walks.len(), 1);
    assert!(
        walks[0].edges_read > 0 && walks[0].requests > 0,
        "{:?}",
        walks[0]
    );
    let text = serde_json::to_string(&walks[0]).expect("json");
    assert!(!text.contains("e0"), "{text}");
}

#[tokio::test]
async fn an_exhaustive_graph_search_equals_the_engine_with_nearest_seeds_an_edge_filter_and_fusion()
{
    let backend = &cas_backends()[0];
    let world = world(backend.store.clone(), 60, Stage::Shadowed).await;
    let picks = probes(&world, 3);
    world
        .edges
        .upsert(vec![
            timed_edge(picks[0].0, 0.5, Some(10.0), Some(20.0)),
            timed_edge(picks[1].0, 0.5, Some(30.0), None),
            timed_edge(picks[2].0, 0.5, None, None),
        ])
        .await
        .expect("write");
    let mut nearest = source(&world, &[3], 2, Direction::Both).fan_out(8);
    nearest.seeds = Seeds::Nearest { k: 5 };
    nearest = nearest.entities_in(world.entities.clone());
    let mut timed = source(&world, &[3], 1, Direction::Out).fan_out(200);
    timed.edges = timed.edges.clone().filter(Some(valid_at(15.0)));
    let fused = |graph: GraphSource| {
        SearchRequest::dense(vec![0.3; DIM], TOP)
            .source(SourceSpec::Graph(graph))
            .fusion(Some(itzma_core::Fusion::rrf()))
    };
    for (what, request) in [
        ("nearest seeds", SearchRequest::graph(nearest.clone(), TOP)),
        ("an edge filter", SearchRequest::graph(timed.clone(), TOP)),
        ("fused with a dense source", fused(timed)),
    ] {
        let engine = world.chunks.search(&request).await.expect("engine");
        let exact = world
            .chunks
            .search(&request.clone().exhaustive(true))
            .await
            .expect("exhaustive");
        assert!(!engine.hits.is_empty(), "{what}: nothing to compare");
        assert_eq!(ids_of(&exact), ids_of(&engine), "{what}");
        assert!(
            exact.graph_snapshot.is_some(),
            "{what}: names the edges' state"
        );
    }
}
