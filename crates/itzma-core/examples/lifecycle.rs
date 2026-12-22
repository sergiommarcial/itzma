//! A namespace's whole life: writes, compaction, garbage collection, a lost
//! manifest and its recovery, checked at each step against what the data says.
//!
//! ```text
//! cargo run --example lifecycle -- <ops.jsonl>
//! ```
//!
//! `ops.jsonl` is the `lifecycle` synthetic dataset (`make synthetic
//! ONLY=lifecycle SIZE=full`): one JSON object per line, in write order,
//! either `{"op": "upsert", "rows": [{"id", "vector"}]}` or
//! `{"op": "delete", "ids": [...]}`. Runs on an in-memory store. The exit code
//! is 1 when a check fails.

use std::collections::{BTreeSet, HashMap};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::inspect::{self, SegmentState};
use itzma_core::{
    CompactionOptions, Document, GcOptions, ItzmaError, Metric, Namespace, Schema, manifest,
};
use object_store::memory::InMemory;
use object_store::{ObjectStore, ObjectStoreExt};
use serde_json::Value;

const DIM: usize = 4;
const ID: &str = "lifecycle-demo";
const FOLD_EVERY: usize = 3;
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 3,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
const COLLECT_ANYTHING: GcOptions = GcOptions {
    min_age: Duration::ZERO,
    dry_run: false,
    fence_wal: false,
};

/// What the example found, so a test can check it without parsing output.
#[derive(Debug, Default)]
pub struct Findings {
    pub writes: usize,
    pub live_documents: usize,
    pub dead_segments: usize,
    pub gc_dry_run_would_delete: usize,
    pub gc_deleted: usize,
    pub same_after_gc: bool,
    pub problems_with_manifest_lost: usize,
    pub recovered_segments: usize,
    pub same_after_recover: bool,
    pub problems_after_recover: usize,
}

impl Findings {
    pub fn passed(&self) -> bool {
        self.dead_segments > 0
            && self.gc_dry_run_would_delete == self.gc_deleted
            && self.gc_deleted > 0
            && self.same_after_gc
            && self.problems_with_manifest_lost > 0
            && self.same_after_recover
            && self.problems_after_recover == 0
    }
}

fn documents(rows: &Value) -> Vec<Document> {
    rows.as_array()
        .into_iter()
        .flatten()
        .map(|row| Document {
            id: row["id"].as_str().unwrap_or_default().to_string(),
            vector: row["vector"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|x| x.as_f64().unwrap_or_default() as f32)
                .collect(),
            attrs: None,
            sparse: None,
            payload: None,
            named: Default::default(),
        })
        .collect()
}

async fn everything(ns: &Namespace, count: usize) -> Result<BTreeSet<String>, ItzmaError> {
    let hits = ns.query(&[0.0; DIM], count + 10).await?;
    Ok(hits.into_iter().map(|hit| hit.id).collect())
}

/// Run every write, then collect, lose the manifest and recover it.
pub async fn run(ops: &[Value]) -> Result<Findings, ItzmaError> {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = Namespace::create(store.clone(), ID, Schema::new(DIM, Metric::L2)).await?;
    let mut newest: HashMap<String, ()> = HashMap::new();
    for (index, op) in ops.iter().enumerate() {
        if op["op"] == "upsert" {
            let docs = documents(&op["rows"]);
            newest.extend(docs.iter().map(|doc| (doc.id.clone(), ())));
            ns.upsert(docs).await?;
        } else {
            let ids: Vec<String> = op["ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|id| id.as_str().map(String::from))
                .collect();
            for id in &ids {
                newest.remove(id);
            }
            ns.delete(ids).await?;
        }
        if index % FOLD_EVERY == FOLD_EVERY - 1 {
            ns.compact(&TIGHT).await?;
        }
    }
    ns.compact(&TIGHT).await?;
    let expected: BTreeSet<String> = newest.keys().cloned().collect();
    let live = expected.len();

    let mut found = Findings {
        writes: ops.len(),
        live_documents: live,
        ..Findings::default()
    };
    let before = inspect::report(&*store, ID).await?;
    found.dead_segments = before
        .segments
        .iter()
        .filter(|segment| segment.state == SegmentState::Dead)
        .count();

    let dry = ns
        .gc(&GcOptions {
            dry_run: true,
            ..COLLECT_ANYTHING
        })
        .await?;
    found.gc_dry_run_would_delete = dry.segments_deleted;
    found.gc_deleted = ns.gc(&COLLECT_ANYTHING).await?.segments_deleted;
    found.same_after_gc = everything(&ns, live).await? == expected;

    store.delete(&manifest::manifest_path(ID)).await?;
    found.problems_with_manifest_lost = inspect::report(&*store, ID).await?.problems.len();
    let (recovered, report) = Namespace::recover(store.clone(), ID).await?;
    found.recovered_segments = report.live_segments.len();
    found.same_after_recover = everything(&recovered, live).await? == expected;
    found.problems_after_recover = inspect::report(&*store, ID).await?.problems.len();
    Ok(found)
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path] = args.as_slice() else {
        eprintln!("usage: lifecycle <ops.jsonl>");
        return ExitCode::from(2);
    };
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("{path}: {error}; run: make synthetic ONLY=lifecycle SIZE=full");
            return ExitCode::from(2);
        }
    };
    let ops: Vec<Value> = match text.lines().map(serde_json::from_str).collect() {
        Ok(ops) => ops,
        Err(error) => {
            eprintln!("{path}: {error}");
            return ExitCode::from(2);
        }
    };
    match run(&ops).await {
        Ok(found) => {
            println!("{found:#?}");
            if found.passed() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("lifecycle: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ops() -> Vec<Value> {
        (0..12)
            .map(|batch| {
                if batch % 4 == 3 {
                    json!({"op": "delete", "ids": [format!("doc-{}", batch % 5)]})
                } else {
                    let rows: Vec<Value> = (0..6)
                        .map(|n| {
                            let id = format!("doc-{}", (batch + n) % 9);
                            json!({"id": id, "vector": [batch as f64, n as f64, 1.0, 0.5]})
                        })
                        .collect();
                    json!({"op": "upsert", "rows": rows})
                }
            })
            .collect()
    }

    #[tokio::test]
    async fn the_whole_life_checks_out() {
        let found = run(&ops()).await.unwrap();
        assert!(found.passed(), "{found:#?}");
    }
}
