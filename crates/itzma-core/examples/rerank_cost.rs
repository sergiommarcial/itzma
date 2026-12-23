//! What a rerank window reads, counted at the object store.
//!
//! ```text
//! cargo run --release --example rerank_cost -- <dir> [--out <file>]
//! ```
//!
//! `<dir>` is the `rerank-grades` synthetic dataset (`make synthetic
//! ONLY=rerank-grades SIZE=full`): `schema.json`, `rows.jsonl` (a vector, a
//! rating and a text for each record) and `queries.json` (each query's
//! nearest records with a grade and the feature columns a model is fitted
//! on). The same queries run four ways, each asking for the best ten:
//!
//! - `plain`: nearest first, no model;
//! - `features`: a model over the distance alone, which can change nothing;
//! - `attrs`: a model that weighs each record's rating, handed the ratings of
//!   the best 50;
//! - `payloads`: the same model, also handed those 50 records' texts.
//!
//! The bytes and requests each way read go to `--out` (default
//! `<dir>/demo-results.json`) for the charts, and the mean NDCG@10 against the
//! grades is printed. The exit code is 1 when a check fails: `features` must
//! return the plain order, `attrs` and `payloads` must agree and beat the
//! plain NDCG, and the texts must cost more bytes than the ratings.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use bytes::Bytes;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::{
    AttrSchema, CompactionOptions, Document, Feature, FetchPolicy, LinearReranker, Metric,
    Namespace, RerankSpec, Schema, SearchRequest,
};
use object_store::ObjectStore;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::str::FromStr;

#[path = "common/counting.rs"]
mod counting;
use counting::CountingStore;

const DIM: usize = 4;
const BATCH: usize = 1_250;
const TOP_K: usize = 10;
const WINDOW: usize = 50;
const COMPACT: CompactionOptions = CompactionOptions {
    max_segments: 8,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

/// What one way of asking cost, summed over every query.
#[derive(Debug, Clone, PartialEq)]
pub struct Cost {
    pub name: &'static str,
    pub requests: usize,
    pub bytes: u64,
    /// The mean NDCG@10 against the dataset's grades.
    pub ndcg: f64,
    /// The ids each query returned, in order.
    pub answers: Vec<Vec<String>>,
}

/// Everything one run found.
#[derive(Debug, Default)]
pub struct Findings {
    pub costs: Vec<Cost>,
}

impl Findings {
    fn cost(&self, name: &str) -> Option<&Cost> {
        self.costs.iter().find(|c| c.name == name)
    }

    /// The model over the distance changed nothing, the rating model beat the
    /// plain order and agreed with itself once it also read the texts, and the
    /// texts were the dearer read.
    pub fn passed(&self) -> bool {
        let (Some(plain), Some(features), Some(attrs), Some(payloads)) = (
            self.cost("plain"),
            self.cost("features"),
            self.cost("attrs"),
            self.cost("payloads"),
        ) else {
            return false;
        };
        features.answers == plain.answers
            && attrs.answers == payloads.answers
            && attrs.ndcg > plain.ndcg
            && payloads.bytes > attrs.bytes
    }

    /// The charts' data: what ran, on what, and what each way read.
    pub fn results(&self, size: &str, rows: usize) -> Value {
        json!({
            "functionality": "rerank-grades",
            "version": env!("CARGO_PKG_VERSION"),
            "dataset": "rerank-grades",
            "size": size,
            "rows": rows,
            "results": self.costs.iter().map(|c| json!({
                "name": c.name,
                "rows": c.answers.len(),
                "requests": c.requests,
                "bytes": c.bytes,
            })).collect::<Vec<_>>(),
        })
    }
}

fn documents(text: &str) -> Result<Vec<Document>, serde_json::Error> {
    text.lines()
        .map(|line| {
            let row: Value = serde_json::from_str(line)?;
            let vector = row["vector"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|x| x.as_f64().unwrap_or_default() as f32)
                .collect();
            Ok(Document {
                id: row["id"].as_str().unwrap_or_default().to_string(),
                vector,
                attrs: Some(row["attrs"].clone()),
                sparse: None,
                payload: row["payload"]
                    .as_str()
                    .map(|text| Bytes::from(text.as_bytes().to_vec())),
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

/// A model that is a weighted sum: the distance a record was found at, and
/// optionally its rating.
fn model(with_rating: bool) -> Result<Arc<LinearReranker>, Box<dyn std::error::Error>> {
    let raw = Feature::from_str("source_raw:0")?;
    let mut features = vec![raw.clone()];
    let mut weights = BTreeMap::from([(raw, -0.5)]);
    if with_rating {
        let rating = Feature::from_str("attr:rating")?;
        features.push(rating.clone());
        weights.insert(rating, 1.0);
    }
    Ok(Arc::new(LinearReranker::new(
        if with_rating { "rating" } else { "distance" },
        0.0,
        features,
        weights,
        BTreeMap::new(),
    )?))
}

/// NDCG@10 of `ids` against a query's candidates, each gain being its grade.
fn ndcg(ids: &[String], candidates: &[Value]) -> f64 {
    let grade = |id: &str| {
        candidates
            .iter()
            .find(|c| c["id"] == id)
            .and_then(|c| c["grade"].as_f64())
            .unwrap_or(0.0)
    };
    let dcg = |grades: &[f64]| {
        grades
            .iter()
            .enumerate()
            .map(|(rank, g)| g / ((rank + 2) as f64).log2())
            .sum::<f64>()
    };
    let got: Vec<f64> = ids.iter().take(TOP_K).map(|id| grade(id)).collect();
    let mut ideal: Vec<f64> = candidates
        .iter()
        .map(|c| c["grade"].as_f64().unwrap_or(0.0))
        .collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    ideal.truncate(TOP_K);
    let best = dcg(&ideal);
    if best == 0.0 { 0.0 } else { dcg(&got) / best }
}

/// Run every query with `spec` (or none) and add up what the reads cost.
async fn cost(
    name: &'static str,
    ns: &Namespace,
    store: &CountingStore,
    queries: &[Value],
    spec: Option<RerankSpec>,
) -> Result<Cost, Box<dyn std::error::Error>> {
    let (mut requests, mut bytes, mut total) = (0, 0, 0.0);
    let mut answers = Vec::new();
    for query in queries {
        let mut request = SearchRequest::dense(vector_of(&query["vector"]), TOP_K);
        if let Some(spec) = &spec {
            request = request.rerank_with(spec.clone());
        }
        store.reset();
        let response = ns.search(&request).await?;
        requests += store.requests();
        bytes += store.bytes();
        let ids: Vec<String> = response.hits.iter().map(|h| h.id.clone()).collect();
        let candidates = query["candidates"].as_array().cloned().unwrap_or_default();
        total += ndcg(&ids, &candidates);
        answers.push(ids);
    }
    Ok(Cost {
        name,
        requests,
        bytes,
        ndcg: total / queries.len().max(1) as f64,
        answers,
    })
}

/// Load `rows` once and ask the same queries four ways.
pub async fn run(
    schema: &Value,
    rows: &str,
    queries: &Value,
) -> Result<Findings, Box<dyn std::error::Error>> {
    let attrs: AttrSchema = serde_json::from_value(schema.clone())?;
    let store = Arc::new(CountingStore::default());
    let origin: Arc<dyn ObjectStore> = store.clone();
    let ns = Namespace::create(
        origin,
        "documents",
        Schema::new(DIM, Metric::L2).with_attrs(attrs),
    )
    .await?
    .with_fetch_policy(FetchPolicy::local());
    for chunk in documents(rows)?.chunks(BATCH) {
        ns.upsert(chunk.to_vec()).await?;
    }
    ns.compact(&COMPACT).await?;
    let queries = queries.as_array().cloned().unwrap_or_default();
    let distance = RerankSpec::with_model(model(false)?).window(WINDOW);
    let rating = RerankSpec::with_model(model(true)?)
        .window(WINDOW)
        .attrs(vec!["rating".into()]);
    let texts = rating.clone().payloads(true);
    Ok(Findings {
        costs: vec![
            cost("plain", &ns, &store, &queries, None).await?,
            cost("features", &ns, &store, &queries, Some(distance)).await?,
            cost("attrs", &ns, &store, &queries, Some(rating)).await?,
            cost("payloads", &ns, &store, &queries, Some(texts)).await?,
        ],
    })
}

/// Schema, rows, queries and meta.
type Loaded = (Value, String, Value, Value);

fn read_json(path: &Path) -> Result<Value, Box<dyn std::error::Error>> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, out) = match args.as_slice() {
        [dir] => (Path::new(dir), Path::new(dir).join("demo-results.json")),
        [dir, flag, out] if flag == "--out" => (Path::new(dir), Path::new(out).to_path_buf()),
        _ => {
            eprintln!("usage: rerank_cost <dir> [--out <file>]");
            return ExitCode::from(2);
        }
    };
    let load = || -> Result<Loaded, Box<dyn std::error::Error>> {
        Ok((
            read_json(&dir.join("schema.json"))?,
            std::fs::read_to_string(dir.join("rows.jsonl"))?,
            read_json(&dir.join("queries.json"))?,
            read_json(&dir.join("meta.json"))?,
        ))
    };
    let (schema, rows, queries, meta) = match load() {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "{}: {error}; run: make synthetic ONLY=rerank-grades SIZE=full",
                dir.display()
            );
            return ExitCode::from(2);
        }
    };
    match run(&schema, &rows, &queries).await {
        Ok(found) => {
            for c in &found.costs {
                println!(
                    "{:<9} {:>6} requests {:>11} bytes  ndcg@10 {:.4}",
                    c.name, c.requests, c.bytes, c.ndcg
                );
            }
            let size = meta["size"].as_str().unwrap_or_default();
            let count = meta["rows"].as_u64().unwrap_or_default() as usize;
            let text =
                serde_json::to_string_pretty(&found.results(size, count)).unwrap_or_default();
            if let Err(error) = std::fs::write(&out, text + "\n") {
                eprintln!("{}: {error}", out.display());
                return ExitCode::from(1);
            }
            if found.passed() {
                ExitCode::SUCCESS
            } else {
                eprintln!("rerank_cost: a check failed");
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("rerank_cost: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records on a line; the nearest to the origin have the lowest ratings.
    fn rows(count: usize) -> String {
        (0..count)
            .map(|n| {
                json!({
                    "id": format!("doc-{n:04}"),
                    "vector": [n as f64 / 8.0, 0.0, 0.0, 0.0],
                    "attrs": {"rating": 1 + (n * 7) % 5},
                    "payload": format!("text {n} ").repeat(30),
                })
                .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn queries(rows: usize) -> Value {
        let candidates: Vec<Value> = (0..rows.min(50))
            .map(|n| {
                let rating = 1 + (n * 7) % 5;
                json!({
                    "id": format!("doc-{n:04}"),
                    "grade": rating.saturating_sub(2),
                })
            })
            .collect();
        json!([{ "vector": [0.0, 0.0, 0.0, 0.0], "candidates": candidates }])
    }

    #[tokio::test]
    async fn a_rating_model_beats_nearest_first_and_texts_cost_more_than_ratings() {
        let found = run(&json!({"rating": "number"}), &rows(200), &queries(200))
            .await
            .unwrap();
        assert!(found.passed(), "{found:#?}");
        let results = found.results("small", 200);
        assert_eq!(results["functionality"], "rerank-grades");
        assert_eq!(results["results"][0]["name"], "plain");
        assert_eq!(results["results"].as_array().map(Vec::len), Some(4));
    }
}
