//! What the fetch planner, the RAM cache and the decoded cache do to a Zipf
//! query log, counted at the object store, and a compute pool that must not
//! change an answer.
//!
//! ```text
//! cargo run --release --example caches -- <dir> [--threads N]
//! ```
//!
//! `<dir>` is the `zipf-queries` synthetic dataset (`make synthetic
//! ONLY=zipf-queries SIZE=full`): `rows.jsonl`, `pool.jsonl` and `log.json`.
//! The rows are indexed with SQ8 in an in-memory store under a counting layer,
//! and the log runs under each setup on a fresh handle. `--threads` sizes the
//! query compute pool before any work; the printed `answers` digest must be the
//! same for every thread count. The exit code is 1 when a check fails.

use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use async_trait::async_trait;
use futures::stream::BoxStream;
use itzma_core::{
    CacheOptions, CacheStore, CompactionOptions, CpuThreads, DecodedCache, DecodedCacheOptions,
    Document, FetchPolicy, IndexKind, IndexOptions, ItzmaError, Metric, Namespace, Schema,
    configure_cpu,
};
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use serde_json::Value;

/// Rows, the query pool and the log, as read from the dataset.
type Data = (Vec<Value>, Vec<Value>, Vec<usize>);

const ID: &str = "caches-demo";
const TOP_K: usize = 10;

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

/// What one setup cost over the whole log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cost {
    pub setup: &'static str,
    pub queries: usize,
    pub requests: usize,
    pub bytes: u64,
    /// A digest of every answer, in order: equal digests mean equal answers.
    pub answers: u64,
}

/// The costs of every setup, and the second pass over a warm cache.
#[derive(Debug, Default)]
pub struct Findings {
    pub costs: Vec<Cost>,
    pub warm_cache_requests: usize,
}

impl Findings {
    fn cost(&self, setup: &str) -> Option<&Cost> {
        self.costs.iter().find(|c| c.setup == setup)
    }

    pub fn answers_agree(&self) -> bool {
        self.costs.windows(2).all(|w| w[0].answers == w[1].answers)
    }

    pub fn cache_saves_requests(&self) -> bool {
        match (self.cost("uncached"), self.cost("ram cache")) {
            (Some(plain), Some(cached)) => cached.requests < plain.requests,
            _ => false,
        }
    }

    /// A warm cache reads only the manifest: about one request per query.
    pub fn warm_cache_is_one_request_per_query(&self) -> bool {
        let queries = self.cost("ram cache").map_or(0, |c| c.queries);
        queries > 0 && self.warm_cache_requests <= queries * 2
    }

    /// The decoded cache sits above the object store: it never sends more requests.
    pub fn decoded_cache_adds_no_requests(&self) -> bool {
        match (self.cost("ram cache"), self.cost("ram + decoded cache")) {
            (Some(ram), Some(both)) => both.requests <= ram.requests,
            _ => false,
        }
    }

    pub fn passed(&self) -> bool {
        self.answers_agree()
            && self.decoded_cache_adds_no_requests()
            && self.cache_saves_requests()
            && self.warm_cache_is_one_request_per_query()
    }
}

fn vector(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .map(|x| x.as_f64().unwrap_or_default() as f32)
        .collect()
}

async fn replay(
    ns: &Namespace,
    pool: &[Vec<f32>],
    log: &[usize],
) -> Result<(usize, u64), ItzmaError> {
    let mut hasher = DefaultHasher::new();
    for &index in log {
        for hit in ns.query(&pool[index], TOP_K).await? {
            hit.id.hash(&mut hasher);
            hit.distance.to_bits().hash(&mut hasher);
        }
    }
    Ok((log.len(), hasher.finish()))
}

async fn measure(
    counting: &Arc<CountingStore>,
    setup: &'static str,
    ns: &Namespace,
    pool: &[Vec<f32>],
    log: &[usize],
) -> Result<Cost, ItzmaError> {
    counting.reset();
    let (queries, answers) = replay(ns, pool, log).await?;
    Ok(Cost {
        setup,
        queries,
        requests: counting.requests(),
        bytes: counting.bytes(),
        answers,
    })
}

/// Index the rows once, then replay the log under each setup.
pub async fn run(
    rows: &[Value],
    pool: &[Value],
    log: &[usize],
) -> Result<Findings, Box<dyn std::error::Error>> {
    let counting = Arc::new(CountingStore::default());
    let store: Arc<dyn ObjectStore> = counting.clone();
    let dim = rows
        .first()
        .map_or(0, |row| row["vector"].as_array().map_or(0, Vec::len));
    let writer = Namespace::create(store.clone(), ID, Schema::new(dim, Metric::L2)).await?;
    for chunk in rows.chunks(500) {
        let docs: Vec<Document> = chunk
            .iter()
            .map(|row| Document {
                id: row["id"].as_str().unwrap_or_default().to_string(),
                vector: vector(&row["vector"]),
                attrs: None,
                sparse: None,
                payload: None,
                named: Default::default(),
            })
            .collect();
        writer.upsert(docs).await?;
    }
    writer
        .compact(&CompactionOptions {
            max_segments: 8,
            max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
        })
        .await?;
    let mut options = IndexOptions::default().min_rows(1);
    options.kind = IndexKind::Sq8;
    writer.index(&options).await?;
    let queries: Vec<Vec<f32>> = pool.iter().map(|q| vector(&q["vector"])).collect();

    let mut found = Findings::default();
    let open = || Namespace::open(store.clone(), ID);

    let plain = open().await?;
    found
        .costs
        .push(measure(&counting, "uncached", &plain, &queries, log).await?);

    for (setup, policy) in [
        ("fetch policy object_store", FetchPolicy::object_store()),
        ("fetch policy local", FetchPolicy::local()),
    ] {
        let ns = open().await?.with_fetch_policy(policy);
        found
            .costs
            .push(measure(&counting, setup, &ns, &queries, log).await?);
    }

    let mut cache_options = CacheOptions::default();
    cache_options.ram_max_bytes = 256 << 20;
    let cached: Arc<dyn ObjectStore> = Arc::new(CacheStore::new(store.clone(), cache_options)?);
    let with_ram = open().await?.with_cache(cached.clone());
    found
        .costs
        .push(measure(&counting, "ram cache", &with_ram, &queries, log).await?);
    counting.reset();
    replay(&with_ram, &queries, log).await?;
    found.warm_cache_requests = counting.requests();

    let decoded = DecodedCache::new(DecodedCacheOptions::default());
    let with_both = open().await?.with_cache(cached).with_decoded_cache(decoded);
    found
        .costs
        .push(measure(&counting, "ram + decoded cache", &with_both, &queries, log).await?);
    Ok(found)
}

fn read_lines(path: &Path) -> Result<Vec<Value>, Box<dyn std::error::Error>> {
    std::fs::read_to_string(path)?
        .lines()
        .map(|line| Ok(serde_json::from_str(line)?))
        .collect()
}

#[tokio::main]
async fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let threads = args.iter().position(|arg| arg == "--threads").map(|at| {
        let value = args.get(at + 1).and_then(|v| v.parse::<usize>().ok());
        args.drain(at..(at + 2).min(args.len()));
        value
    });
    let [dir] = args.as_slice() else {
        eprintln!("usage: caches <dir> [--threads N]");
        return ExitCode::from(2);
    };
    if let Some(threads) = threads {
        let Some(n) = threads else {
            eprintln!("--threads takes a number");
            return ExitCode::from(2);
        };
        if let Err(error) = configure_cpu(CpuThreads::default().query(n)) {
            eprintln!("caches: {error}");
            return ExitCode::from(2);
        }
    }
    let dir = Path::new(dir);
    let read = || -> Result<Data, Box<dyn std::error::Error>> {
        let log: Vec<usize> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("log.json"))?)?;
        Ok((
            read_lines(&dir.join("rows.jsonl"))?,
            read_lines(&dir.join("pool.jsonl"))?,
            log,
        ))
    };
    let (rows, pool, log) = match read() {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "{}: {error}; run: make synthetic ONLY=zipf-queries SIZE=full",
                dir.display()
            );
            return ExitCode::from(2);
        }
    };
    match run(&rows, &pool, &log).await {
        Ok(found) => {
            for cost in &found.costs {
                println!(
                    "{:<28} requests {:>7}  bytes {:>11}  answers {:016x}",
                    cost.setup, cost.requests, cost.bytes, cost.answers
                );
            }
            println!(
                "warm ram cache, second pass: {} requests",
                found.warm_cache_requests
            );
            println!("answers_agree: {}", found.answers_agree());
            if found.passed() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("caches: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rows(n: usize) -> Vec<Value> {
        (0..n)
            .map(|i| {
                let v: Vec<f64> = (0..8)
                    .map(|d| ((i * 7 + d * 3) % 17) as f64 / 3.0)
                    .collect();
                json!({"id": format!("v{i:04}"), "vector": v})
            })
            .collect()
    }

    #[tokio::test]
    async fn every_setup_answers_alike_and_a_cache_saves_requests() {
        let rows = rows(400);
        let pool: Vec<Value> = rows.iter().take(5).cloned().collect();
        let log: Vec<usize> = (0..40).map(|i| i % 3).collect();
        let found = run(&rows, &pool, &log).await.unwrap();
        assert!(found.passed(), "{found:#?}");
        assert_eq!(found.costs.len(), 5);
    }
}
