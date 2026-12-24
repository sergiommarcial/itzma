//! What a graph walk finds that similarity buries, and what it reads.
//!
//! ```text
//! cargo run --release --example graph_cost -- <dir> [--out <file>]
//! ```
//!
//! `<dir>` is the `graph-walk` synthetic dataset (`make synthetic ONLY=graph-walk
//! SIZE=full`): `schema.json`, `edges.jsonl` (one record per edge, with `src`,
//! `dst`, `rel` and `weight`), `chunks.jsonl` (a vector and the `link` set of
//! entities each chunk mentions), `queries.json` (a seed entity, a query vector
//! and the grade of every chunk that answers it) and `hubs.json` (two entities
//! with more edges than a walk keeps). Each query asks what is connected to its
//! seed; a chunk that mentions the seed has grade 2, a chunk that mentions one
//! of its neighbours grade 1. The seed's own chunks are the nearest to the query
//! and fill a plain list, so every case but `dense` caps each community at five
//! chunks, as a client asking for connected material would. The same queries
//! run five ways, each asking for the best 20:
//!
//! - `dense`: nearest chunks to the query vector, no graph, no cap;
//! - `dense-capped`: the same with the cap, to show the cap alone does not
//!   reach the neighbours;
//! - `graph`: one hop from the seed over the edge records, then the chunks that
//!   name what the walk reached;
//! - `fused`: the dense source and the graph source, fused with RRF;
//! - `from-dense`: as `fused`, but the walk starts from the entities the dense
//!   source's best three chunks name, so no seed is given.
//!
//! A fifth case, `hub`, walks one hop from each hub, whose edges outnumber the
//! default fan-out.
//!
//! The bytes and requests each way read go to `--out` (default
//! `<dir>/demo-results.json`) for the charts, and the mean NDCG@10 and the
//! recall of the chunks that reach across a community (`bridge`) are printed.
//! Plain `dense` scores the best NDCG because the seed's own chunks, the
//! nearest, fill its list; the cap trades some of them for neighbours, which is
//! what the bridge recall shows. The exit code is 1 when a check fails: `graph`
//! and `fused` must beat `dense-capped` on NDCG (the same cap, so the walk is
//! the only difference), `graph` must find more of the bridge than either dense
//! case, and each hub's walk must report that it cut its edges.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use itzma_core::{
    AttrSchema, CompactionOptions, Diversity, Document, EdgeSpec, FetchPolicy, Fusion, GraphSource,
    GroupBy, IndexAttrsOptions, Metric, Namespace, Schema, SearchRequest, Seeds, SourceSpec,
};
use object_store::ObjectStore;
use serde_json::{Value, json};

#[path = "common/counting.rs"]
mod counting;
use counting::CountingStore;

const CHUNK_DIM: usize = 16;
const BATCH: usize = 2_000;
const TOP: usize = 20;
const NDCG_AT: usize = 10;
const FROM_DENSE_SEEDS: usize = 3;
/// The most chunks of one community a capped case keeps.
const COMMUNITY_CAP: usize = 5;
const COMPACT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: u64::MAX,
};

/// What one way of asking cost, summed over every query.
#[derive(Debug, Clone, PartialEq)]
pub struct Cost {
    pub name: &'static str,
    pub requests: usize,
    pub bytes: u64,
    /// The mean NDCG@10 against the queries' grades.
    pub ndcg: f64,
    /// The mean share of the bridge chunks in the best 20, over the queries
    /// that have any.
    pub bridge_recall: f64,
    /// The ids each query returned, in order.
    pub answers: Vec<Vec<String>>,
}

/// Everything one run found.
#[derive(Debug, Default)]
pub struct Findings {
    pub costs: Vec<Cost>,
    /// The cost of walking from each hub, and whether the walk said it cut.
    pub hubs: Vec<(Cost, bool)>,
}

impl Findings {
    fn cost(&self, name: &str) -> Option<&Cost> {
        self.costs.iter().find(|c| c.name == name)
    }

    /// The walk beat the capped similarity list on NDCG, alone and fused, found
    /// more of the bridge than either dense case, and every hub reported its cut.
    pub fn passed(&self) -> bool {
        let (Some(dense), Some(capped), Some(graph), Some(fused)) = (
            self.cost("dense"),
            self.cost("dense-capped"),
            self.cost("graph"),
            self.cost("fused"),
        ) else {
            return false;
        };
        graph.ndcg > capped.ndcg
            && fused.ndcg > capped.ndcg
            && graph.bridge_recall > dense.bridge_recall
            && graph.bridge_recall > capped.bridge_recall
            && !self.hubs.is_empty()
            && self.hubs.iter().all(|(_, truncated)| *truncated)
    }

    /// The charts' data: what ran, on what, and what each way read.
    pub fn results(&self, size: &str, rows: usize) -> Value {
        let named = self
            .costs
            .iter()
            .chain(self.hubs.iter().map(|(cost, _)| cost));
        json!({
            "functionality": "graph-walk",
            "version": env!("CARGO_PKG_VERSION"),
            "dataset": "graph-walk",
            "size": size,
            "rows": rows,
            "results": named.map(|c| json!({
                "name": c.name,
                "rows": c.answers.len(),
                "requests": c.requests,
                "bytes": c.bytes,
            })).collect::<Vec<_>>(),
        })
    }
}

type Failure = Box<dyn std::error::Error>;

fn documents(text: &str) -> Result<Vec<Document>, serde_json::Error> {
    text.lines()
        .map(|line| {
            let row: Value = serde_json::from_str(line)?;
            Ok(Document {
                id: row["id"].as_str().unwrap_or_default().to_string(),
                vector: vector_of(&row["vector"]),
                attrs: Some(row["attrs"].clone()),
                sparse: None,
                payload: None,
                named: Default::default(),
            })
        })
        .collect()
}

fn vector_of(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .map(|x| x.as_f64().unwrap_or_default() as f32)
        .collect()
}

/// NDCG@10 of `ids` against a query's grades, each gain being `2^grade - 1`.
fn ndcg(ids: &[String], grades: &Value) -> f64 {
    let gain = |grade: f64| 2f64.powf(grade) - 1.0;
    let grade_of = |id: &str| grades[id].as_f64().unwrap_or(0.0);
    let dcg = |gains: &[f64]| {
        gains
            .iter()
            .enumerate()
            .map(|(rank, g)| gain(*g) / ((rank + 2) as f64).log2())
            .sum::<f64>()
    };
    let got: Vec<f64> = ids.iter().take(NDCG_AT).map(|id| grade_of(id)).collect();
    let mut ideal: Vec<f64> = grades
        .as_object()
        .into_iter()
        .flatten()
        .map(|(_, g)| g.as_f64().unwrap_or(0.0))
        .collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    ideal.truncate(NDCG_AT);
    let best = dcg(&ideal);
    if best == 0.0 { 0.0 } else { dcg(&got) / best }
}

/// The share of the bridge chunks among the first `TOP` ids, or `None` when
/// the query has none.
fn bridge_recall(ids: &[String], bridge: &BTreeSet<&str>) -> Option<f64> {
    if bridge.is_empty() {
        return None;
    }
    let found = ids
        .iter()
        .take(TOP)
        .filter(|id| bridge.contains(id.as_str()))
        .count();
    Some(found as f64 / bridge.len().min(TOP) as f64)
}

/// The graph source of a walk from `seeds`, over `edges`.
fn walk(seeds: Seeds, edges: &Arc<Namespace>, vector: Vec<f32>) -> GraphSource {
    GraphSource::new(seeds, EdgeSpec::in_namespace(edges.clone()), vector, "link").hops(1)
}

/// The request one case sends for `query`.
fn request(case: &str, query: &Value, edges: &Arc<Namespace>) -> SearchRequest {
    let vector = vector_of(&query["vector"]);
    let seed = query["seed"].as_str().unwrap_or_default().to_string();
    let graph = |seeds| SourceSpec::Graph(walk(seeds, edges, vector.clone()));
    let cap = Diversity::new().group_by(GroupBy::new("community", COMMUNITY_CAP));
    let request = match case {
        "graph" => SearchRequest::graph(walk(Seeds::Ids(vec![seed]), edges, vector), TOP),
        "fused" => SearchRequest::dense(vector.clone(), TOP)
            .source(graph(Seeds::Ids(vec![seed])))
            .fusion(Some(Fusion::rrf())),
        "from-dense" => SearchRequest::dense(vector.clone(), TOP)
            .source(graph(Seeds::FromSource {
                source: 0,
                k: FROM_DENSE_SEEDS,
            }))
            .fusion(Some(Fusion::rrf())),
        _ => SearchRequest::dense(vector, TOP),
    };
    if case == "dense" {
        request
    } else {
        request.diversity(Some(cap))
    }
}

/// Run every query one way and add up what the reads cost.
async fn cost(
    name: &'static str,
    chunks: &Namespace,
    edges: &Arc<Namespace>,
    store: &CountingStore,
    queries: &[Value],
) -> Result<Cost, Failure> {
    let (mut requests, mut bytes, mut total, mut recalls) = (0, 0, 0.0, Vec::new());
    let mut answers = Vec::new();
    for query in queries {
        store.reset();
        let response = chunks.search(&request(name, query, edges)).await?;
        requests += store.requests();
        bytes += store.bytes();
        let ids: Vec<String> = response.hits.iter().map(|h| h.id.clone()).collect();
        total += ndcg(&ids, &query["grades"]);
        let bridge: BTreeSet<&str> = query["bridge"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        recalls.extend(bridge_recall(&ids, &bridge));
        answers.push(ids);
    }
    Ok(Cost {
        name,
        requests,
        bytes,
        ndcg: total / queries.len().max(1) as f64,
        bridge_recall: recalls.iter().sum::<f64>() / recalls.len().max(1) as f64,
        answers,
    })
}

/// Walk one hop from a hub and say whether the walk cut its edges.
async fn hub_cost(
    chunks: &Namespace,
    edges: &Arc<Namespace>,
    store: &CountingStore,
    hub: &str,
) -> Result<(Cost, bool), Failure> {
    store.reset();
    let source = walk(
        Seeds::Ids(vec![hub.to_string()]),
        edges,
        vec![0.1; CHUNK_DIM],
    );
    let response = chunks.search(&SearchRequest::graph(source, TOP)).await?;
    let cost = Cost {
        name: "hub",
        requests: store.requests(),
        bytes: store.bytes(),
        ndcg: 0.0,
        bridge_recall: 0.0,
        answers: vec![response.hits.iter().map(|h| h.id.clone()).collect()],
    };
    Ok((cost, !response.truncated_sources.is_empty()))
}

/// Everything `run` reads, as the dataset's files.
pub struct Dataset<'a> {
    pub schema: &'a Value,
    pub edges: &'a str,
    pub chunks: &'a str,
    pub queries: &'a Value,
    pub hubs: &'a Value,
}

/// Load the chunks and the edges once and ask the same queries every way.
pub async fn run(data: &Dataset<'_>) -> Result<Findings, Failure> {
    let store = Arc::new(CountingStore::default());
    let origin: Arc<dyn ObjectStore> = store.clone();
    let link: AttrSchema = serde_json::from_value(data.schema["chunks"].clone())?;
    let chunks = Namespace::create(
        origin.clone(),
        "chunks",
        Schema::new(CHUNK_DIM, Metric::Cosine).with_attrs(link),
    )
    .await?
    .with_fetch_policy(FetchPolicy::local());
    let ends: AttrSchema = serde_json::from_value(data.schema["edges"].clone())?;
    // An edge carries no embedding: dimension 1, L2, `[0.0]`.
    let edges = Arc::new(
        Namespace::create(origin, "edges", Schema::new(1, Metric::L2).with_attrs(ends))
            .await?
            .with_fetch_policy(FetchPolicy::local()),
    );
    for (ns, rows) in [(&chunks, data.chunks), (&*edges, data.edges)] {
        for batch in documents(rows)?.chunks(BATCH) {
            ns.upsert(batch.to_vec()).await?;
        }
        ns.compact(&COMPACT).await?;
        ns.index_attrs(&IndexAttrsOptions::default()).await?;
    }
    let queries = data.queries.as_array().cloned().unwrap_or_default();
    let mut findings = Findings::default();
    for name in ["dense", "dense-capped", "graph", "fused", "from-dense"] {
        findings
            .costs
            .push(cost(name, &chunks, &edges, &store, &queries).await?);
    }
    for hub in data.hubs.as_array().into_iter().flatten() {
        let hub = hub.as_str().unwrap_or_default();
        findings
            .hubs
            .push(hub_cost(&chunks, &edges, &store, hub).await?);
    }
    Ok(findings)
}

fn read_json(path: &Path) -> Result<Value, Failure> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, out) = match args.as_slice() {
        [dir] => (Path::new(dir), Path::new(dir).join("demo-results.json")),
        [dir, flag, out] if flag == "--out" => (Path::new(dir), Path::new(out).to_path_buf()),
        _ => {
            eprintln!("usage: graph_cost <dir> [--out <file>]");
            return ExitCode::from(2);
        }
    };
    let load = || -> Result<_, Failure> {
        Ok((
            read_json(&dir.join("schema.json"))?,
            std::fs::read_to_string(dir.join("edges.jsonl"))?,
            std::fs::read_to_string(dir.join("chunks.jsonl"))?,
            read_json(&dir.join("queries.json"))?,
            read_json(&dir.join("hubs.json"))?,
            read_json(&dir.join("meta.json"))?,
        ))
    };
    let (schema, edges, chunks, queries, hubs, meta) = match load() {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "{}: {error}; run: make synthetic ONLY=graph-walk SIZE=full",
                dir.display()
            );
            return ExitCode::from(2);
        }
    };
    let data = Dataset {
        schema: &schema,
        edges: &edges,
        chunks: &chunks,
        queries: &queries,
        hubs: &hubs,
    };
    match run(&data).await {
        Ok(found) => {
            for c in &found.costs {
                println!(
                    "{:<11} requests {:>6}  bytes {:>10}  ndcg@{NDCG_AT} {:.3}  bridge recall@{TOP} {:.3}",
                    c.name, c.requests, c.bytes, c.ndcg, c.bridge_recall
                );
            }
            for (c, truncated) in &found.hubs {
                println!(
                    "{:<11} requests {:>6}  bytes {:>10}  cut {truncated}",
                    c.name, c.requests, c.bytes
                );
            }
            let size = meta["size"].as_str().unwrap_or("small");
            let rows = meta["rows"].as_u64().unwrap_or(0) as usize;
            let results = found.results(size, rows);
            if let Err(error) = std::fs::write(&out, results.to_string() + "\n") {
                eprintln!("{}: {error}", out.display());
                return ExitCode::from(2);
            }
            if found.passed() {
                ExitCode::SUCCESS
            } else {
                eprintln!("a check failed: see the figures above");
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("graph_cost: {error}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(lines: &[Value]) -> String {
        lines
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn edge(src: &str, dst: &str) -> Value {
        json!({"id": format!("{src}|part_of|{dst}"), "vector": [0.0],
               "attrs": {"src": src, "dst": dst, "rel": "part_of", "weight": 1.0}})
    }

    fn chunk(id: &str, linked: &[&str], axis: usize) -> Value {
        let mut vector = vec![0.0; CHUNK_DIM];
        vector[axis] = 1.0;
        json!({"id": id, "vector": vector, "attrs": {"link": linked, "community": "k0"}})
    }

    /// `e0` is joined to `e1` and `e2`; the chunk nearest the query names `e3`,
    /// which nothing joins to `e0`.
    fn data() -> (Value, String, String, Value, Value) {
        let schema = json!({
            "edges": {"src": {"type": "string", "indexed": true},
                      "dst": {"type": "string", "indexed": true},
                      "rel": "string", "weight": "number"},
            "chunks": {"link": {"type": "set<string>", "indexed": true},
                       "community": "string"},
        });
        let edges = rows(&[edge("e0", "e1"), edge("e0", "e2")]);
        let chunks = rows(&[
            chunk("far", &["e3"], 0),
            chunk("seed", &["e0"], 1),
            chunk("near1", &["e1"], 2),
            chunk("near2", &["e2"], 3),
        ]);
        let mut vector = vec![0.0; CHUNK_DIM];
        vector[0] = 1.0;
        vector[1] = 0.2;
        let queries = json!([{
            "seed": "e0",
            "vector": vector,
            "grades": {"seed": 2, "near1": 1, "near2": 1},
            "bridge": ["near2"],
        }]);
        (schema, edges, chunks, queries, json!([]))
    }

    #[tokio::test]
    async fn the_walk_reaches_what_the_nearest_chunks_miss() {
        let (schema, edges, chunks, queries, hubs) = data();
        let found = run(&Dataset {
            schema: &schema,
            edges: &edges,
            chunks: &chunks,
            queries: &queries,
            hubs: &hubs,
        })
        .await
        .expect("run");
        let ids = |name: &str| found.cost(name).expect("case").answers[0].clone();
        assert_eq!(ids("dense")[0], "far");
        let mut graph = ids("graph");
        graph.sort();
        assert_eq!(graph, ["near1", "near2", "seed"]);
        assert!(
            found.cost("graph").expect("graph").ndcg > found.cost("dense").expect("dense").ndcg
        );
        assert!(found.cost("graph").expect("graph").requests > 0);
    }

    #[tokio::test]
    async fn the_walk_from_the_nearest_chunks_starts_where_they_point() {
        let (schema, edges, chunks, queries, hubs) = data();
        let found = run(&Dataset {
            schema: &schema,
            edges: &edges,
            chunks: &chunks,
            queries: &queries,
            hubs: &hubs,
        })
        .await
        .expect("run");
        let answer = &found.cost("from-dense").expect("case").answers[0];
        // The three nearest chunks name `e3`, `e0` and one more, so the walk
        // from them reaches the seed's neighbours too.
        assert!(answer.contains(&"near1".to_string()), "{answer:?}");
    }

    #[test]
    fn results_carry_the_version_and_every_case() {
        let findings = Findings {
            costs: vec![Cost {
                name: "dense",
                requests: 3,
                bytes: 10,
                ndcg: 0.5,
                bridge_recall: 0.0,
                answers: vec![vec![]],
            }],
            hubs: vec![],
        };
        let data = findings.results("small", 4);
        assert_eq!(data["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(data["results"][0]["bytes"], 10);
        assert_eq!(data["functionality"], "graph-walk");
    }
}
