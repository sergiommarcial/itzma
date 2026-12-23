//! How well nearest-first geo search skips blocks as ids lose their place,
//! counted at the object store.
//!
//! ```text
//! cargo run --release --example geo_sweep -- <dir> [--out <file>]
//! ```
//!
//! `<dir>` is the `geo-nearest` synthetic dataset (`make synthetic
//! ONLY=geo-nearest SIZE=full`): `schema.json`, `origins.json` and one file of
//! points per id scheme, `geo-<scheme>.jsonl`. Each file holds the same kind of
//! points in one segment of format 3, where every block carries a bounding box
//! of its points. A scheme whose ids say where the point is keeps a block's box
//! small, so a search for the nearest points can leave most blocks unread:
//!
//! - `zorder`: the id leads with the point's Morton code, the best locality;
//! - `lat_band`: latitude band, then longitude;
//! - `cell_1deg`: the one-degree cell, then a hash, so a block is a cell;
//! - `city_major`: points drawn around 20 cities and ids led by the city, as
//!   when records arrive city by city;
//! - `random`: a hash, no locality.
//!
//! For each scheme and each origin the 10 nearest points are asked for. The
//! median requests and bytes read go to `--out` (default
//! `<dir>/demo-results.json`) for the charts. Each answer must equal the
//! exhaustive one. The exit code is 1 when a check fails. Not part of `make
//! ci`; `cargo test --example geo_sweep` runs a smoke test.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use itzma_core::geo::GeoPoint;
use itzma_core::{
    AttrSchema, CompactionOptions, Document, FetchPolicy, Metric, Namespace, Schema, SearchRequest,
};
use object_store::ObjectStore;
use serde_json::{Value, json};

#[path = "common/counting.rs"]
mod counting;
use counting::CountingStore;

const SCHEMES: [&str; 5] = ["zorder", "lat_band", "cell_1deg", "city_major", "random"];
const TOP_K: usize = 10;
const BATCH: usize = 10_000;
/// One segment, so the block boxes of the whole namespace are what is searched.
const COMPACT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: u64::MAX,
};

/// What one id scheme cost, as medians over the origins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cost {
    pub name: String,
    pub rows: usize,
    pub requests: usize,
    pub bytes: u64,
    /// Every origin's answer equals the exhaustive one.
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

    /// Every scheme answered exactly.
    pub fn exact(&self) -> bool {
        self.costs.len() == SCHEMES.len() && self.costs.iter().all(|c| c.exact)
    }

    /// Exact everywhere, and the Morton ids read fewer bytes than the hash
    /// ids, which have no locality at all.
    pub fn passed(&self) -> bool {
        self.exact() && self.bytes("zorder") < self.bytes("random")
    }

    /// The charts' data: what ran, on what, and what each scheme read.
    pub fn results(&self, size: &str) -> Value {
        json!({
            "functionality": "geo-nearest",
            "version": env!("CARGO_PKG_VERSION"),
            "dataset": "geo-nearest",
            "size": size,
            "rows": self.costs.first().map_or(0, |c| c.rows),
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

fn median<T: Ord + Copy + Default>(mut values: Vec<T>) -> T {
    values.sort();
    values.get(values.len() / 2).copied().unwrap_or_default()
}

/// Load one scheme's points into a format 3 namespace and ask from every origin.
async fn cost(
    scheme: &str,
    attrs: &AttrSchema,
    rows: &str,
    origins: &[GeoPoint],
) -> Result<Cost, Box<dyn std::error::Error>> {
    let store = Arc::new(CountingStore::default());
    let origin_store: Arc<dyn ObjectStore> = store.clone();
    let ns = Namespace::create(
        origin_store,
        "sweep",
        Schema::new(2, Metric::L2).with_attrs(attrs.clone()),
    )
    .await?
    .with_fetch_policy(FetchPolicy::local());
    ns.upgrade_segment_format(3).await?;
    let docs = documents(rows)?;
    for chunk in docs.chunks(BATCH) {
        ns.upsert(chunk.to_vec()).await?;
    }
    ns.compact(&COMPACT).await?;
    let (mut requests, mut bytes, mut exact) = (vec![], vec![], true);
    for origin in origins {
        let request = SearchRequest::geo_nearest("loc", *origin, TOP_K);
        store.reset();
        let found = ns.search(&request).await?;
        requests.push(store.requests());
        bytes.push(store.bytes());
        let reference = ns.search(&request.clone().exhaustive(true)).await?;
        let ids = |hits: &[itzma_core::SearchHit]| -> Vec<String> {
            hits.iter().map(|h| h.id.clone()).collect()
        };
        exact &= ids(&found.hits) == ids(&reference.hits);
    }
    Ok(Cost {
        name: scheme.to_string(),
        rows: docs.len(),
        requests: median(requests),
        bytes: median(bytes),
        exact,
    })
}

/// Ask every origin for its nearest points under every scheme.
pub async fn run(
    schema: &Value,
    origins: &Value,
    files: &[(&str, String)],
) -> Result<Findings, Box<dyn std::error::Error>> {
    let attrs: AttrSchema = serde_json::from_value(schema.clone())?;
    let origins = origins
        .as_array()
        .into_iter()
        .flatten()
        .map(|pair| {
            GeoPoint::new(
                pair[0].as_f64().unwrap_or_default(),
                pair[1].as_f64().unwrap_or_default(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut costs = Vec::new();
    for (scheme, rows) in files {
        costs.push(cost(scheme, &attrs, rows, &origins).await?);
    }
    Ok(Findings { costs })
}

/// Schema, origins, one file of points per scheme, and meta.
type Loaded = (Value, Value, Vec<(&'static str, String)>, Value);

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
            eprintln!("usage: geo_sweep <dir> [--out <file>]");
            return ExitCode::from(2);
        }
    };
    let load = || -> Result<Loaded, Box<dyn std::error::Error>> {
        let mut files = Vec::new();
        for scheme in SCHEMES {
            files.push((
                scheme,
                std::fs::read_to_string(dir.join(format!("geo-{scheme}.jsonl")))?,
            ));
        }
        Ok((
            read_json(&dir.join("schema.json"))?,
            read_json(&dir.join("origins.json"))?,
            files,
            read_json(&dir.join("meta.json"))?,
        ))
    };
    let (schema, origins, files, meta) = match load() {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "{}: {error}; run: make synthetic ONLY=geo-nearest SIZE=full",
                dir.display()
            );
            return ExitCode::from(2);
        }
    };
    match run(&schema, &origins, &files).await {
        Ok(found) => {
            for c in &found.costs {
                println!(
                    "{:<11} {:>5} requests {:>10} bytes ({} points, exact: {})",
                    c.name, c.requests, c.bytes, c.rows, c.exact
                );
            }
            let size = meta["size"].as_str().unwrap_or_default();
            let text = serde_json::to_string_pretty(&found.results(size)).unwrap_or_default();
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
            eprintln!("geo_sweep: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few hundred points, each scheme with its own ids.
    fn points(prefix: &str, count: usize) -> String {
        (0..count)
            .map(|n| {
                json!({
                    "id": format!("{prefix}-{:08}", (n * 7919) % count),
                    "vector": [0.0, 0.0],
                    "attrs": {"loc": {
                        "lat": 40.0 + (n % 100) as f64 / 10.0,
                        "lon": (n / 100) as f64 + (n % 7) as f64 / 10.0,
                    }},
                })
                .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[tokio::test]
    async fn every_scheme_answers_what_the_exhaustive_search_does() {
        let files: Vec<(&str, String)> = SCHEMES.iter().map(|s| (*s, points(s, 600))).collect();
        let found = run(
            &json!({"loc": "geo_point"}),
            &json!([[41.5, 2.5], [48.0, 9.0], [44.0, 0.1]]),
            &files,
        )
        .await
        .unwrap();
        assert!(found.exact(), "{found:#?}");
        let results = found.results("small");
        assert_eq!(results["functionality"], "geo-nearest");
        assert_eq!(results["results"][0]["name"], "zorder");
        assert_eq!(results["results"].as_array().map(Vec::len), Some(5));
    }
}
