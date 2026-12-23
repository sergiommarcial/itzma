//! What an eligible facet reads, counted at the object store.
//!
//! ```text
//! cargo run --release --example facet_cost -- <dir> [--out <file>]
//! ```
//!
//! `<dir>` is the `facet-attributes` synthetic dataset (`make synthetic
//! ONLY=facet-attributes SIZE=full`): `schema.json`, `rows.jsonl` and
//! `facets.json` (the counts the generator worked out). Every row carries a
//! 120 character note, so reading attributes whole is expensive. The same
//! facet, counting `brand` over every record, runs on two namespaces:
//!
//! - `columns`: segment format 3, where a facet loads only its own column;
//! - `whole`: segment format 2, where attributes are read whole.
//!
//! Both must return the generator's counts. The bytes and requests each read
//! go to `--out` (default `<dir>/demo-results.json`) for the charts. The exit
//! code is 1 when a check fails.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::{
    AttrSchema, CompactionOptions, Document, FacetScope, FacetSpec, FetchPolicy, Metric, Namespace,
    Schema, SearchRequest,
};
use object_store::ObjectStore;
use serde_json::{Value, json};

#[path = "common/counting.rs"]
mod counting;
use counting::CountingStore;

const DIM: usize = 4;
const BATCH: usize = 1_250;
const LIMIT: usize = 50;
const COMPACT: CompactionOptions = CompactionOptions {
    max_segments: 8,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

/// What one segment format cost for the facet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cost {
    pub name: &'static str,
    /// Records the facet accounted for: counted values, nulls and missing.
    pub rows: usize,
    pub requests: usize,
    pub bytes: u64,
    /// The counts equal the generator's.
    pub exact: bool,
}

/// Everything one run found.
#[derive(Debug, Default)]
pub struct Findings {
    pub costs: Vec<Cost>,
}

impl Findings {
    fn bytes(&self, name: &str) -> u64 {
        self.costs
            .iter()
            .find(|c| c.name == name)
            .map_or(0, |c| c.bytes)
    }

    /// Both formats counted exactly, and the columns read under half of the
    /// bytes the whole attributes did (a margin, not a figure: the note is
    /// most of a row).
    pub fn passed(&self) -> bool {
        self.costs.len() == 2
            && self.costs.iter().all(|c| c.exact)
            && self.bytes("columns") * 2 < self.bytes("whole")
    }

    /// The charts' data: what ran, on what, and what each format read.
    pub fn results(&self, size: &str, rows: usize) -> Value {
        json!({
            "functionality": "facet-attributes",
            "version": env!("CARGO_PKG_VERSION"),
            "dataset": "facet-attributes",
            "size": size,
            "rows": rows,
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

/// The facet's counts as the generator writes them: `[[value, count], ..]`.
fn as_pairs(counts: &[itzma_core::FacetCount]) -> Value {
    Value::Array(
        counts
            .iter()
            .map(|c| json!([c.value, c.count]))
            .collect::<Vec<_>>(),
    )
}

/// Load `rows` into a fresh namespace at `level` and run the facet once.
async fn cost(
    name: &'static str,
    level: Option<u32>,
    attrs: &AttrSchema,
    rows: &str,
    expected: &Value,
) -> Result<Cost, Box<dyn std::error::Error>> {
    let store = Arc::new(CountingStore::default());
    let origin: Arc<dyn ObjectStore> = store.clone();
    let ns = Namespace::create(
        origin,
        "items",
        Schema::new(DIM, Metric::L2).with_attrs(attrs.clone()),
    )
    .await?
    .with_fetch_policy(FetchPolicy::local());
    if let Some(level) = level {
        ns.upgrade_segment_format(level).await?;
    }
    for chunk in documents(rows)?.chunks(BATCH) {
        ns.upsert(chunk.to_vec()).await?;
    }
    ns.compact(&COMPACT).await?;
    store.reset();
    let request = SearchRequest::dense(vec![0.0; DIM], 0).facets(vec![FacetSpec::new(
        "brand",
        FacetScope::Eligible,
        LIMIT,
    )]);
    let response = ns.search(&request).await?;
    let (requests, bytes) = (store.requests(), store.bytes());
    let facet = response.facets.first().ok_or("the response has no facet")?;
    let counted: u64 = facet.counts.iter().map(|c| c.count).sum();
    let exact = as_pairs(&facet.counts) == expected["counts"]
        && Some(facet.null) == expected["null"].as_u64()
        && Some(facet.missing) == expected["missing"].as_u64()
        && facet.other == 0;
    Ok(Cost {
        name,
        rows: (counted + facet.null + facet.missing) as usize,
        requests,
        bytes,
        exact,
    })
}

/// Run the same facet on segment format 3 and on format 2.
pub async fn run(
    schema: &Value,
    rows: &str,
    facets: &Value,
) -> Result<Findings, Box<dyn std::error::Error>> {
    let attrs: AttrSchema = serde_json::from_value(schema.clone())?;
    let expected = &facets["eligible"]["brand"];
    Ok(Findings {
        costs: vec![
            cost("columns", Some(3), &attrs, rows, expected).await?,
            cost("whole", None, &attrs, rows, expected).await?,
        ],
    })
}

/// Schema, rows, expected facets and meta.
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
            eprintln!("usage: facet_cost <dir> [--out <file>]");
            return ExitCode::from(2);
        }
    };
    let load = || -> Result<Loaded, Box<dyn std::error::Error>> {
        Ok((
            read_json(&dir.join("schema.json"))?,
            std::fs::read_to_string(dir.join("rows.jsonl"))?,
            read_json(&dir.join("facets.json"))?,
            read_json(&dir.join("meta.json"))?,
        ))
    };
    let (schema, rows, facets, meta) = match load() {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "{}: {error}; run: make synthetic ONLY=facet-attributes SIZE=full",
                dir.display()
            );
            return ExitCode::from(2);
        }
    };
    match run(&schema, &rows, &facets).await {
        Ok(found) => {
            for c in &found.costs {
                println!(
                    "{:<8} {:>5} requests {:>10} bytes ({} records, exact: {})",
                    c.name, c.requests, c.bytes, c.rows, c.exact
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
            eprintln!("facet_cost: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(count: usize) -> String {
        (0..count)
            .map(|n| {
                let brand = match n % 5 {
                    0 | 1 => json!("acme"),
                    2 => json!("delta"),
                    3 => Value::Null,
                    _ => return row(n, json!({"note": filler(n)})),
                };
                row(n, json!({"brand": brand, "note": filler(n)}))
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn filler(n: usize) -> String {
        format!("{n:0>3}").repeat(40)
    }

    fn row(n: usize, attrs: Value) -> String {
        json!({
            "id": format!("item-{n:07}"),
            "vector": [n as f64, 0.0, 1.0, 0.5],
            "attrs": attrs,
        })
        .to_string()
    }

    #[tokio::test]
    async fn a_facet_reads_less_from_columns_than_from_whole_attributes() {
        // 2000 rows: 800 acme, 400 delta, 400 null and 400 with no brand.
        let facets = json!({"eligible": {"brand": {
            "counts": [["acme", 800], ["delta", 400]],
            "null": 400,
            "missing": 400,
        }}});
        let found = run(
            &json!({"brand": "string", "note": "string"}),
            &rows(2_000),
            &facets,
        )
        .await
        .unwrap();
        assert!(found.passed(), "{found:#?}");
        let results = found.results("small", 2_000);
        assert_eq!(results["functionality"], "facet-attributes");
        assert_eq!(results["results"][0]["name"], "columns");
    }
}
