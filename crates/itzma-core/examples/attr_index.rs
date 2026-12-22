//! What an attribute index saves a filter, counted at the object store.
//!
//! ```text
//! cargo run --release --example attr_index -- <dir> [--out <file>]
//! ```
//!
//! `<dir>` is the `attr-indexes` synthetic dataset (`make synthetic
//! ONLY=attr-indexes SIZE=full`): `schema.json`, `docs.jsonl` and
//! `predicates.json`, each predicate with the count the generator worked out
//! without the filter. Each filter runs over the same rows twice, in a fresh
//! in-memory store under a counting layer: once with no attribute index built
//! and once with one. The answers must be the same and equal the expected
//! count; the requests and bytes read are what differs. The results go to
//! `--out` (default `<dir>/demo-results.json`) for the charts. The exit code
//! is 1 when a check fails.

use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use async_trait::async_trait;
use futures::stream::BoxStream;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::filter::MAX_FILTER_LIMIT;
use itzma_core::{
    AttrSchema, CompactionOptions, Document, FetchPolicy, FilterOptions, IndexAttrsOptions,
    ItzmaError, Metric, Namespace, Predicate, Schema,
};
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use serde_json::{Value, json};

const DIM: usize = 4;
const BATCH: usize = 500;
const COMPACT: CompactionOptions = CompactionOptions {
    max_segments: 8,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

/// An `InMemory` store that counts every `get` and the bytes it returns.
#[derive(Debug, Default)]
struct CountingStore {
    inner: InMemory,
    requests: AtomicUsize,
    bytes: AtomicU64,
}

impl CountingStore {
    fn reset(&self) {
        self.requests.store(0, Ordering::SeqCst);
        self.bytes.store(0, Ordering::SeqCst);
    }

    fn requests(&self) -> usize {
        self.requests.load(Ordering::SeqCst)
    }

    fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::SeqCst)
    }
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

#[async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &StorePath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &StorePath,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &StorePath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let got = self.inner.get_opts(location, options).await?;
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.bytes
            .fetch_add(got.range.end - got.range.start, Ordering::SeqCst);
        Ok(got)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<StorePath>>,
    ) -> BoxStream<'static, object_store::Result<StorePath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&StorePath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&StorePath>,
    ) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &StorePath,
        to: &StorePath,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// What one filter cost, with and without the index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cost {
    pub name: String,
    pub field: String,
    /// Distinct values of the filtered field, `None` for a range.
    pub cardinality: Option<u64>,
    pub expected: usize,
    pub requests_without: usize,
    pub bytes_without: u64,
    pub requests_with: usize,
    pub bytes_with: u64,
}

/// Everything one run found.
#[derive(Debug, Default)]
pub struct Findings {
    pub costs: Vec<Cost>,
    /// Every filter returned the expected count, with and without the index.
    pub counts_match: bool,
    /// The two namespaces returned the same ids for every filter.
    pub answers_agree: bool,
}

impl Findings {
    pub fn passed(&self) -> bool {
        self.counts_match && self.answers_agree
    }

    /// The charts' data: what ran, on what, and what each filter read.
    pub fn results(&self, size: &str, rows: usize) -> Value {
        json!({
            "functionality": "attr-indexes",
            "version": env!("CARGO_PKG_VERSION"),
            "dataset": "attr-indexes",
            "size": size,
            "rows": rows,
            "results": self.costs.iter().map(|c| json!({
                "name": c.name,
                "field": c.field,
                "cardinality": c.cardinality,
                "expected": c.expected,
                "without_index": {"requests": c.requests_without, "bytes": c.bytes_without},
                "with_index": {"requests": c.requests_with, "bytes": c.bytes_with},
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

/// A compacted namespace over a counting store, with the attribute index built
/// when `indexed`.
async fn build(
    docs: &[Document],
    attrs: &AttrSchema,
    indexed: bool,
) -> Result<(Namespace, Arc<CountingStore>), ItzmaError> {
    let store = Arc::new(CountingStore::default());
    let schema = Schema::new(DIM, Metric::L2).with_attrs(attrs.clone());
    let ns = Namespace::create(
        store.clone() as Arc<dyn ObjectStore>,
        "attr-index-demo",
        schema,
    )
    .await?
    .with_fetch_policy(FetchPolicy::local());
    for chunk in docs.chunks(BATCH) {
        ns.upsert(chunk.to_vec()).await?;
    }
    ns.compact(&COMPACT).await?;
    if indexed {
        ns.index_attrs(&IndexAttrsOptions::default()).await?;
    }
    Ok((ns, store))
}

/// Every id the filter matches, and what reading them cost.
async fn run_filter(
    ns: &Namespace,
    store: &CountingStore,
    predicate: &Predicate,
) -> Result<(BTreeSet<String>, usize, u64), ItzmaError> {
    store.reset();
    let mut ids = BTreeSet::new();
    let mut after = None;
    loop {
        let mut options = FilterOptions::default();
        options.limit = MAX_FILTER_LIMIT;
        options.after = after;
        let page = ns.filter(predicate, &options).await?;
        ids.extend(page.rows.into_iter().map(|row| row.id));
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    Ok((ids, store.requests(), store.bytes()))
}

/// Build the rows with and without the index and run every predicate on both.
pub async fn run(
    schema: &Value,
    rows: &str,
    predicates: &Value,
) -> Result<Findings, Box<dyn std::error::Error>> {
    let attrs: AttrSchema = serde_json::from_value(schema.clone())?;
    let docs = documents(rows)?;
    let (plain, plain_store) = build(&docs, &attrs, false).await?;
    let (fast, fast_store) = build(&docs, &attrs, true).await?;
    let mut found = Findings {
        counts_match: true,
        answers_agree: true,
        ..Findings::default()
    };
    for entry in predicates.as_array().into_iter().flatten() {
        let predicate: Predicate = serde_json::from_value(entry["predicate"].clone())?;
        let expected = entry["expected"].as_u64().unwrap_or_default() as usize;
        let (without, requests_without, bytes_without) =
            run_filter(&plain, &plain_store, &predicate).await?;
        let (with, requests_with, bytes_with) = run_filter(&fast, &fast_store, &predicate).await?;
        found.counts_match &= without.len() == expected && with.len() == expected;
        found.answers_agree &= without == with;
        found.costs.push(Cost {
            name: entry["name"].as_str().unwrap_or_default().to_string(),
            field: entry["field"].as_str().unwrap_or_default().to_string(),
            cardinality: entry["cardinality"].as_u64(),
            expected,
            requests_without,
            bytes_without,
            requests_with,
            bytes_with,
        });
    }
    Ok(found)
}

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
            eprintln!("usage: attr_index <dir> [--out <file>]");
            return ExitCode::from(2);
        }
    };
    let read = || -> Result<(Value, String, Value, Value), Box<dyn std::error::Error>> {
        Ok((
            read_json(&dir.join("schema.json"))?,
            std::fs::read_to_string(dir.join("docs.jsonl"))?,
            read_json(&dir.join("predicates.json"))?,
            read_json(&dir.join("meta.json"))?,
        ))
    };
    let (schema, rows, predicates, meta) = match read() {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "{}: {error}; run: make synthetic ONLY=attr-indexes SIZE=full",
                dir.display()
            );
            return ExitCode::from(2);
        }
    };
    match run(&schema, &rows, &predicates).await {
        Ok(found) => {
            for c in &found.costs {
                println!(
                    "{:<12} without: {:>5} requests {:>10} bytes   with: {:>5} requests {:>10} bytes",
                    c.name, c.requests_without, c.bytes_without, c.requests_with, c.bytes_with
                );
            }
            println!("counts_match: {}", found.counts_match);
            println!("answers_agree: {}", found.answers_agree);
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
            eprintln!("attr_index: {error}");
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
                json!({
                    "id": format!("item-{n:04}"),
                    "vector": [n as f64, 0.0, 1.0, 0.5],
                    "attrs": {"sku": format!("s-{n:04}"), "filler": "x".repeat(200)},
                })
                .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[tokio::test]
    async fn the_index_changes_the_bytes_and_never_the_answer() {
        let schema = json!({"sku": {"type": "string", "indexed": true}, "filler": "string"});
        let predicates = json!([{
            "name": "one", "field": "sku", "cardinality": 1000, "expected": 1,
            "predicate": {"Text": {"field": "sku", "op": "Eq", "value": "s-0007"}},
        }]);
        let found = run(&schema, &rows(1000), &predicates).await.unwrap();
        assert!(found.passed(), "{found:#?}");
        let cost = &found.costs[0];
        assert!(cost.bytes_with < cost.bytes_without, "{cost:?}");
        let results = found.results("small", 1000);
        assert_eq!(results["functionality"], "attr-indexes");
        assert_eq!(
            results["results"][0]["with_index"]["bytes"],
            cost.bytes_with
        );
    }
}
