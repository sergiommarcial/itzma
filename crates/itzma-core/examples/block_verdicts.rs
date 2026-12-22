//! What a block verdict saves a filter, counted at the object store.
//!
//! ```text
//! cargo run --release --example block_verdicts -- <dir> [--out <file>]
//! ```
//!
//! `<dir>` is the `block-verdicts` synthetic dataset (`make synthetic
//! ONLY=block-verdicts SIZE=full`): `schema.json`, `predicate.json` (the
//! filter and the count the generator worked out) and two files of the same
//! ids and prices, `rows.jsonl` with the prices in order and
//! `rows-shuffled.jsonl` with them shuffled. On segment format 3 each block
//! carries a zone map, so a block whose price range cannot match is skipped
//! and its attributes are never read. In order, a selective filter skips most
//! blocks. Shuffled, every block spans the whole range and none can be
//! skipped. Both return the same count; the bytes read are what differs and
//! go to `--out` (default `<dir>/demo-results.json`) for the charts. The exit
//! code is 1 when a check fails.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::filter::MAX_FILTER_LIMIT;
use itzma_core::{
    AttrSchema, CompactionOptions, Document, FetchPolicy, FilterOptions, Metric, Namespace,
    Predicate, Schema,
};
use object_store::ObjectStore;
use serde_json::{Value, json};

#[path = "common/counting.rs"]
mod counting;
use counting::CountingStore;

const DIM: usize = 4;
const BATCH: usize = 1_250;
const COMPACT: CompactionOptions = CompactionOptions {
    max_segments: 8,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

/// What one order of the prices cost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cost {
    pub name: &'static str,
    pub rows: usize,
    pub requests: usize,
    pub bytes: u64,
}

/// Everything one run found.
#[derive(Debug, Default)]
pub struct Findings {
    pub expected: usize,
    pub costs: Vec<Cost>,
}

impl Findings {
    fn bytes(&self, name: &str) -> u64 {
        self.costs
            .iter()
            .find(|c| c.name == name)
            .map_or(0, |c| c.bytes)
    }

    /// Both orders returned the expected count, and the sorted one read at
    /// most four fifths of the shuffled one's bytes (a margin, not a figure:
    /// the ids of a skipped block are still read).
    pub fn passed(&self) -> bool {
        self.costs.len() == 2
            && self.costs.iter().all(|c| c.rows == self.expected)
            && self.bytes("sorted") * 5 < self.bytes("shuffled") * 4
    }

    /// The charts' data: what ran, on what, and what each order read.
    pub fn results(&self, size: &str, rows: usize) -> Value {
        json!({
            "functionality": "block-verdicts",
            "version": env!("CARGO_PKG_VERSION"),
            "dataset": "block-verdicts",
            "size": size,
            "rows": rows,
            "expected": self.expected,
            "results": self.costs.iter().map(|c| json!({
                "name": c.name,
                "rows": c.rows,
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
                payload: None,
                named: Default::default(),
            })
        })
        .collect()
}

/// Load `rows` into a fresh format 3 namespace and run the filter once.
async fn cost(
    name: &'static str,
    attrs: &AttrSchema,
    rows: &str,
    predicate: &Predicate,
) -> Result<Cost, Box<dyn std::error::Error>> {
    let store = Arc::new(CountingStore::default());
    let origin: Arc<dyn ObjectStore> = store.clone();
    let ns = Namespace::create(
        origin,
        "docs",
        Schema::new(DIM, Metric::L2).with_attrs(attrs.clone()),
    )
    .await?
    .with_fetch_policy(FetchPolicy::local());
    ns.upgrade_segment_format(3).await?;
    for chunk in documents(rows)?.chunks(BATCH) {
        ns.upsert(chunk.to_vec()).await?;
    }
    ns.compact(&COMPACT).await?;
    store.reset();
    let page = ns
        .filter(predicate, &FilterOptions::default().limit(MAX_FILTER_LIMIT))
        .await?;
    Ok(Cost {
        name,
        rows: page.rows.len(),
        requests: store.requests(),
        bytes: store.bytes(),
    })
}

/// Read the same filter over the prices in order and shuffled.
pub async fn run(
    schema: &Value,
    sorted: &str,
    shuffled: &str,
    filter: &Value,
) -> Result<Findings, Box<dyn std::error::Error>> {
    let attrs: AttrSchema = serde_json::from_value(schema.clone())?;
    let predicate: Predicate = serde_json::from_value(filter["predicate"].clone())?;
    Ok(Findings {
        expected: filter["expected"].as_u64().unwrap_or_default() as usize,
        costs: vec![
            cost("sorted", &attrs, sorted, &predicate).await?,
            cost("shuffled", &attrs, shuffled, &predicate).await?,
        ],
    })
}

/// Schema, sorted rows, shuffled rows, filter and meta.
type Loaded = (Value, String, String, Value, Value);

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
            eprintln!("usage: block_verdicts <dir> [--out <file>]");
            return ExitCode::from(2);
        }
    };
    let load = || -> Result<Loaded, Box<dyn std::error::Error>> {
        Ok((
            read_json(&dir.join("schema.json"))?,
            std::fs::read_to_string(dir.join("rows.jsonl"))?,
            std::fs::read_to_string(dir.join("rows-shuffled.jsonl"))?,
            read_json(&dir.join("predicate.json"))?,
            read_json(&dir.join("meta.json"))?,
        ))
    };
    let (schema, sorted, shuffled, filter, meta) = match load() {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "{}: {error}; run: make synthetic ONLY=block-verdicts SIZE=full",
                dir.display()
            );
            return ExitCode::from(2);
        }
    };
    match run(&schema, &sorted, &shuffled, &filter).await {
        Ok(found) => {
            for c in &found.costs {
                println!(
                    "{:<9} {:>5} requests {:>10} bytes ({} rows)",
                    c.name, c.requests, c.bytes, c.rows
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
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("block_verdicts: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(count: usize, price_of: impl Fn(usize) -> usize) -> String {
        (0..count)
            .map(|n| {
                json!({
                    "id": format!("item-{n:08}"),
                    "vector": [n as f64, 0.0, 1.0, 0.5],
                    "attrs": {"price": price_of(n) as f64},
                })
                .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[tokio::test]
    async fn zone_maps_spare_a_sorted_filter_the_attributes_of_skipped_blocks() {
        let filter = json!({
            "predicate": {"Number": {"field": "price", "op": "Lt", "value": 100.0}},
            "expected": 100,
        });
        // 1237 shares no factor with 5000, so the stride visits every price once.
        let found = run(
            &json!({"price": "number"}),
            &rows(5_000, |n| n),
            &rows(5_000, |n| (n * 1237) % 5_000),
            &filter,
        )
        .await
        .unwrap();
        assert!(found.passed(), "{found:#?}");
        let results = found.results("small", 5_000);
        assert_eq!(results["functionality"], "block-verdicts");
        assert_eq!(results["results"][0]["name"], "sorted");
    }
}
