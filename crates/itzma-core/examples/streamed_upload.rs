//! What a streamed upload does that one PUT does not, counted at the object
//! store, and that it leaves the same bytes behind.
//!
//! ```text
//! cargo run --release --example streamed_upload -- <dir> [--out <file>]
//! ```
//!
//! `<dir>` is the `streamed-uploads` synthetic dataset (`make synthetic
//! ONLY=streamed-uploads SIZE=full`): `schema.json` and `rows.jsonl`. The rows
//! are loaded twice into an in-memory store under a counting layer, in two
//! folds and then a merge: once with `stream_above` out of reach, so every
//! segment is one PUT, and once with it at 256 KiB, so each goes up in parts
//! to a staging key and is copied to its own with put-if-absent. The segment
//! objects must be byte for byte the same, no staging object may be left, and
//! the answers must agree. The counts go to `--out` (default
//! `<dir>/demo-results.json`). The exit code is 1 when a check fails.

use std::fmt;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use futures::TryStreamExt;
use futures::stream::BoxStream;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::{
    AttrSchema, CompactionOptions, Document, ItzmaError, Metric, Namespace, Schema, UploadOptions,
};
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use serde_json::{Value, json};

const DIM: usize = 4;
const ID: &str = "streamed-demo";
const STREAM_ABOVE: u64 = 256 * 1024;
const FOLD: CompactionOptions = CompactionOptions {
    max_segments: 8,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
const MERGE: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

/// An `InMemory` store that counts every put, multipart upload and copy.
#[derive(Debug, Default)]
struct CountingStore {
    inner: InMemory,
    puts: AtomicUsize,
    multiparts: AtomicUsize,
    copies: AtomicUsize,
}

impl CountingStore {
    fn puts(&self) -> usize {
        self.puts.load(Ordering::SeqCst)
    }

    fn multiparts(&self) -> usize {
        self.multiparts.load(Ordering::SeqCst)
    }

    fn copies(&self) -> usize {
        self.copies.load(Ordering::SeqCst)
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
        self.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &StorePath,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.multiparts.fetch_add(1, Ordering::SeqCst);
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &StorePath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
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
        self.copies.fetch_add(1, Ordering::SeqCst);
        self.inner.copy_opts(from, to, options).await
    }
}

/// What one setup did, and what it left in the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Setup {
    pub name: &'static str,
    pub puts: usize,
    pub multipart_uploads: usize,
    pub copies: usize,
    /// Objects in the store whose name starts `staging-` when the load ended.
    pub staging_left: usize,
    /// Every `data.bin` under `segments/`, by key, with its bytes.
    pub segments: Vec<(String, Vec<u8>)>,
    /// The ids of the first ten rows by `n`, to check the answers agree.
    pub answer: Vec<String>,
}

/// Everything one run found.
#[derive(Debug, Default)]
pub struct Findings {
    pub setups: Vec<Setup>,
    /// Both setups left the same segment keys with the same bytes.
    pub same_bytes: bool,
    /// The streamed setup used a multipart upload and a copy, and the other
    /// did neither.
    pub streamed_used: bool,
    pub no_staging_left: bool,
    pub answers_agree: bool,
}

impl Findings {
    pub fn passed(&self) -> bool {
        self.same_bytes && self.streamed_used && self.no_staging_left && self.answers_agree
    }

    /// The charts' data.
    pub fn results(&self, size: &str, rows: usize) -> Value {
        json!({
            "functionality": "streamed-uploads",
            "version": env!("CARGO_PKG_VERSION"),
            "dataset": "streamed-uploads",
            "size": size,
            "rows": rows,
            "results": self.setups.iter().map(|s| json!({
                "setup": s.name,
                "puts": s.puts,
                "multipart_uploads": s.multipart_uploads,
                "copies": s.copies,
                "staging_left": s.staging_left,
                "segments": s.segments.len(),
                "segment_bytes": s.segments.iter().map(|(_, b)| b.len()).sum::<usize>(),
            })).collect::<Vec<_>>(),
            "same_bytes": self.same_bytes,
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

/// Load `docs` in two folds and a merge under `upload`, and report.
async fn load(
    name: &'static str,
    docs: &[Document],
    attrs: &AttrSchema,
    upload: UploadOptions,
) -> Result<Setup, ItzmaError> {
    let store = Arc::new(CountingStore::default());
    let schema = Schema::new(DIM, Metric::L2).with_attrs(attrs.clone());
    let ns = Namespace::create(store.clone() as Arc<dyn ObjectStore>, ID, schema)
        .await?
        .with_upload_options(upload)?;
    let (first, second) = docs.split_at(docs.len() / 2);
    for half in [first, second] {
        for chunk in half.chunks(500) {
            ns.upsert(chunk.to_vec()).await?;
        }
        ns.compact(&FOLD).await?;
    }
    ns.compact(&MERGE).await?;
    let answer = ns
        .query(&docs[0].vector, 10)
        .await?
        .into_iter()
        .map(|hit| hit.id)
        .collect();

    let listed: Vec<ObjectMeta> = store.list(None).try_collect().await?;
    let staging_left = listed
        .iter()
        .filter(|m| {
            m.location
                .filename()
                .is_some_and(|f| f.starts_with("staging-"))
        })
        .count();
    let mut segments = Vec::new();
    for meta in &listed {
        let key = meta.location.to_string();
        if key.contains("/segments/") && key.ends_with("/data.bin") {
            let bytes = store.get(&meta.location).await?.bytes().await?;
            segments.push((key, bytes.to_vec()));
        }
    }
    segments.sort();
    Ok(Setup {
        name,
        puts: store.puts(),
        multipart_uploads: store.multiparts(),
        copies: store.copies(),
        staging_left,
        segments,
        answer,
    })
}

/// Load the rows with one PUT per segment and again streamed, and compare.
pub async fn run(schema: &Value, rows: &str) -> Result<Findings, Box<dyn std::error::Error>> {
    let attrs: AttrSchema = serde_json::from_value(schema.clone())?;
    let docs = documents(rows)?;
    let whole = UploadOptions::default().stream_above(u64::MAX);
    let streamed = UploadOptions::default().stream_above(STREAM_ABOVE);
    let single = load("one put", &docs, &attrs, whole).await?;
    let parts = load("streamed", &docs, &attrs, streamed).await?;
    let found = Findings {
        same_bytes: single.segments == parts.segments && !single.segments.is_empty(),
        streamed_used: parts.multipart_uploads > 0
            && parts.copies > 0
            && single.multipart_uploads == 0
            && single.copies == 0,
        no_staging_left: single.staging_left == 0 && parts.staging_left == 0,
        answers_agree: single.answer == parts.answer,
        setups: vec![single, parts],
    };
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
            eprintln!("usage: streamed_upload <dir> [--out <file>]");
            return ExitCode::from(2);
        }
    };
    let read = || -> Result<(Value, String, Value), Box<dyn std::error::Error>> {
        Ok((
            read_json(&dir.join("schema.json"))?,
            std::fs::read_to_string(dir.join("rows.jsonl"))?,
            read_json(&dir.join("meta.json"))?,
        ))
    };
    let (schema, rows, meta) = match read() {
        Ok(data) => data,
        Err(error) => {
            eprintln!(
                "{}: {error}; run: make synthetic ONLY=streamed-uploads SIZE=full",
                dir.display()
            );
            return ExitCode::from(2);
        }
    };
    match run(&schema, &rows).await {
        Ok(found) => {
            for s in &found.setups {
                println!(
                    "{:<10} puts: {:>4}  multipart uploads: {:>3}  copies: {:>3}  segments: {}",
                    s.name,
                    s.puts,
                    s.multipart_uploads,
                    s.copies,
                    s.segments.len()
                );
            }
            println!("same_bytes: {}", found.same_bytes);
            println!("streamed_used: {}", found.streamed_used);
            println!("no_staging_left: {}", found.no_staging_left);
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
            eprintln!("streamed_upload: {error}");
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
                // Varied hex, so a segment is large enough to stream.
                let filler: String = (0..400)
                    .map(|i| format!("{:04x}", (n * 31 + i * 17) % 65536))
                    .collect();
                json!({
                    "id": format!("row-{n:05}"),
                    "vector": [n as f64, 0.0, 1.0, 0.5],
                    "attrs": {"n": n, "filler": filler},
                })
                .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[tokio::test]
    async fn a_streamed_load_leaves_the_same_bytes_and_no_staging_object() {
        let schema = json!({"n": "number", "filler": "string"});
        let found = run(&schema, &rows(1000)).await.unwrap();
        assert!(found.passed(), "{found:#?}");
        let results = found.results("small", 1000);
        assert_eq!(results["functionality"], "streamed-uploads");
        assert_eq!(results["same_bytes"], true);
    }
}
