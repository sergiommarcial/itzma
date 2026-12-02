//! Whole, ranged and suffix reads of blobs written whole and in parts, on the
//! edges where a store's code is most likely wrong.
//!
//! ```text
//! cargo run --example store_blobs -- <dir> [--s3 <key prefix>]
//! ```
//!
//! `<dir>` is the `store-blobs` synthetic dataset (`make synthetic
//! ONLY=store-blobs SIZE=full`). Each blob is written with one `put` and again
//! as a multipart upload cut into the dataset's `unit`, then read back whole,
//! by every window and by every suffix in `ranges.json`, and compared with the
//! file. Runs on `InMemory` and a temporary directory; `--s3` adds the MinIO
//! from `compose.yaml` (`make s3-up`), read from the `ITZMA_TEST_S3_*`
//! variables like the tests, under a key prefix. GCS and Azure are covered by
//! their adapters' conformance runs, which need their emulators. The exit code
//! is 1 when any read differs.

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::prefix::PrefixStore;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt, PutPayload};
use serde_json::Value;

/// What one store did with the blobs.
#[derive(Debug, Default)]
pub struct Findings {
    pub store: String,
    pub blobs: usize,
    pub reads: usize,
    pub mismatches: Vec<String>,
}

type Failure = Box<dyn std::error::Error>;

async fn ranged(
    store: &dyn ObjectStore,
    key: &StorePath,
    range: GetRange,
) -> Result<bytes::Bytes, Failure> {
    let options = GetOptions {
        range: Some(range),
        ..GetOptions::default()
    };
    Ok(store.get_opts(key, options).await?.bytes().await?)
}

/// Write and read back every blob on one store.
pub async fn check(
    label: &str,
    store: Arc<dyn ObjectStore>,
    dir: &Path,
    unit: usize,
    ranges: &[Value],
) -> Result<Findings, Failure> {
    let mut found = Findings {
        store: label.to_string(),
        ..Findings::default()
    };
    for entry in ranges {
        let name = entry["name"].as_str().unwrap_or_default();
        let body = std::fs::read(dir.join("blobs").join(format!("{name}.bin")))?;
        found.blobs += 1;
        for how in ["put", "multipart"] {
            let key = StorePath::from(format!("{how}/{name}"));
            if how == "put" {
                store.put(&key, PutPayload::from(body.clone())).await?;
            } else {
                let mut upload = store.put_multipart(&key).await?;
                for part in body.chunks(unit.max(1)) {
                    upload.put_part(PutPayload::from(part.to_vec())).await?;
                }
                upload.complete().await?;
            }
            let mut check = |what: String, got: &[u8], want: &[u8]| {
                found.reads += 1;
                if got != want {
                    found
                        .mismatches
                        .push(format!("{label} {how} {name} {what}"));
                }
            };
            let whole = store.get(&key).await?.bytes().await?;
            check("whole".into(), &whole, &body);
            for window in entry["windows"].as_array().into_iter().flatten() {
                let start = window[0].as_u64().unwrap_or_default();
                let end = window[1].as_u64().unwrap_or_default();
                let got = ranged(&*store, &key, GetRange::Bounded(start..end)).await?;
                check(
                    format!("[{start},{end})"),
                    &got,
                    &body[start as usize..end as usize],
                );
            }
            for suffix in entry["suffixes"].as_array().into_iter().flatten() {
                let n = suffix.as_u64().unwrap_or_default();
                let got = ranged(&*store, &key, GetRange::Suffix(n)).await?;
                check(format!("last {n}"), &got, &body[body.len() - n as usize..]);
            }
        }
    }
    Ok(found)
}

fn s3(prefix: &str) -> Result<Arc<dyn ObjectStore>, Failure> {
    let var = |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let store = AmazonS3Builder::new()
        .with_endpoint(var("ITZMA_TEST_S3_ENDPOINT", "http://127.0.0.1:9000"))
        .with_bucket_name(var("ITZMA_TEST_S3_BUCKET", "itzma-test"))
        .with_access_key_id(var("ITZMA_TEST_S3_ACCESS_KEY", "itzma"))
        .with_secret_access_key(var("ITZMA_TEST_S3_SECRET_KEY", "itzma-test-secret"))
        .with_region("us-east-1")
        .with_allow_http(true)
        .build()?;
    Ok(Arc::new(PrefixStore::new(store, prefix)))
}

/// Run every store on the blobs in `dir`.
pub async fn run(dir: &Path, s3_prefix: Option<&str>) -> Result<Vec<Findings>, Failure> {
    let blobs: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("blobs.json"))?)?;
    let unit = blobs["unit"].as_u64().unwrap_or(1) as usize;
    let ranges: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("ranges.json"))?)?;
    let scratch = std::env::temp_dir().join(format!("itzma-store-blobs-{}", std::process::id()));
    std::fs::create_dir_all(&scratch)?;
    let local: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&scratch)?);
    let mut stores: Vec<(&str, Arc<dyn ObjectStore>)> = vec![
        ("memory", Arc::new(InMemory::new())),
        ("local files", local),
    ];
    if let Some(prefix) = s3_prefix {
        stores.push(("s3 (minio)", s3(prefix)?));
    }
    let mut all = Vec::new();
    for (label, store) in stores {
        all.push(check(label, store, dir, unit, &ranges).await?);
    }
    std::fs::remove_dir_all(&scratch)?;
    Ok(all)
}

#[tokio::main]
async fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let prefix = args.iter().position(|arg| arg == "--s3").map(|at| {
        let value = args.get(at + 1).cloned();
        args.drain(at..(at + 2).min(args.len()));
        value
    });
    let [dir] = args.as_slice() else {
        eprintln!("usage: store_blobs <dir> [--s3 <key prefix>]");
        return ExitCode::from(2);
    };
    let prefix = match prefix {
        Some(Some(prefix)) => Some(prefix),
        Some(None) => {
            eprintln!("--s3 takes a key prefix");
            return ExitCode::from(2);
        }
        None => None,
    };
    let dir = Path::new(dir);
    if !dir.join("blobs.json").exists() {
        eprintln!(
            "{}: no blobs.json; run: make synthetic ONLY=store-blobs SIZE=full",
            dir.display()
        );
        return ExitCode::from(2);
    }
    match run(dir, prefix.as_deref()).await {
        Ok(all) => {
            let mut ok = true;
            for found in &all {
                println!(
                    "{:<12} blobs {:>2}  reads {:>4}  mismatches {}",
                    found.store,
                    found.blobs,
                    found.reads,
                    found.mismatches.len()
                );
                for line in &found.mismatches {
                    println!("  {line}");
                }
                ok &= found.mismatches.is_empty();
            }
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("store_blobs: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn blobs_on_the_edges_read_back_whole_and_in_ranges() {
        let dir = std::env::temp_dir().join(format!("itzma-blobs-test-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        let unit = 16usize;
        let mut ranges = Vec::new();
        for length in [1usize, 15, 16, 17, 32, 33] {
            let body: Vec<u8> = (0..length).map(|i| (i * 7 % 251) as u8).collect();
            std::fs::write(dir.join("blobs").join(format!("b{length}.bin")), &body).unwrap();
            ranges.push(json!({
                "name": format!("b{length}"),
                "windows": [[0, 1], [length - 1, length], [0, length]],
                "suffixes": [1],
            }));
        }
        let found = check("memory", Arc::new(InMemory::new()), &dir, unit, &ranges)
            .await
            .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(found.mismatches.is_empty(), "{found:#?}");
        assert_eq!(found.blobs, 6);
        assert!(found.reads > 6 * 2 * 4);
    }
}
