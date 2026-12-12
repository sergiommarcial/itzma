//! The exhaustive reference: every live record of one snapshot,
//! read through `scan`'s merge with no index of any kind, scored exactly.
//!
//! It shares no planning, shadowing or ranking code with the query engine,
//! so a bug there cannot hide in the answer it is compared with.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use serde_json::Value;

use crate::cpu::{self, Cost, Lane};
use crate::document::Metric;
use crate::error::Result;
use crate::layer::Layer;
use crate::manifest::Manifest;
use crate::predicate::Predicate;
use crate::retrieval::trace::{
    BatchRecord, DropReason, Recorder, RowRecord, SourceLabel, SourceStop,
};
use crate::scan::batch::{BatchPlan, next_batch};
use crate::scan::merge::{Merge, Open};
use crate::scan::{AttrColumns, DEFAULT_SCAN_BATCH_ROWS, ScanBatch};
use crate::search::{self, Hit};
use crate::sparse_query;

/// How every live record is scored.
pub(crate) enum Scorer {
    /// [`search::distance`] under `metric`.
    Dense { metric: Metric, vector: Arc<[f32]> },
    /// The negated sparse dot product; a record sharing no term with the
    /// query is not a candidate, as in `query_sparse`.
    Sparse(Arc<HashMap<u32, f32>>),
}

impl Scorer {
    fn is_dense(&self) -> bool {
        matches!(self, Self::Dense { .. })
    }
}

/// A scored record, ordered so the heap's top is the worst kept: farther
/// first, then the larger id.
struct Ranked {
    distance: f32,
    id: String,
    attrs: Option<Value>,
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Ranked {}

/// The best `top_k` records of `manifest` and `tail` that pass `predicate`,
/// closest first, equal distances by id.
///
/// `open` must carry no predicate: the merge uses one only to prune by
/// attribute index, and the reference reads no index. The predicate is tested
/// here on every winner. One budget covers the whole request.
///
/// # Errors
///
/// The merge's read errors (a missing segment or a fence is a stale read the
/// caller replans for), and
/// [`ItzmaError::ReadBudgetExceeded`](crate::ItzmaError::ReadBudgetExceeded).
pub(crate) async fn run(
    open: &Open<'_>,
    manifest: &Manifest,
    tail: impl Future<Output = Result<Arc<Layer>>>,
    predicate: Option<Predicate>,
    scorer: Arc<Scorer>,
    top_k: usize,
    trace: Option<&Recorder>,
) -> Result<Vec<Hit>> {
    if let Some(recorder) = trace {
        recorder.begin(vec![SourceLabel::Exhaustive], false);
    }
    debug_assert!(open.predicate.is_none());
    let mut merge = Merge::open(open, &manifest.live_segments, tail).await?;
    let plan = Arc::new(BatchPlan {
        predicate,
        attrs: AttrColumns::All,
        vectors: scorer.is_dense(),
        sparse: !scorer.is_dense(),
        dim: open.dim,
        renew: false,
        lane: Lane::Query,
        drawn: AtomicU64::new(0),
    });
    let mut returned: u64 = 0;
    // `top_k` is the caller's and unbounded; reserve what one batch can fill.
    let mut best: BinaryHeap<Ranked> =
        BinaryHeap::with_capacity(top_k.min(DEFAULT_SCAN_BATCH_ROWS) + 1);
    while let Some(batch) =
        next_batch(&mut merge, DEFAULT_SCAN_BATCH_ROWS, &plan, open.budget).await?
    {
        let cost = match &*scorer {
            Scorer::Dense { vector, .. } => Cost::Distances {
                rows: batch.ids.len(),
                dim: vector.len(),
            },
            Scorer::Sparse(_) => Cost::Bytes(batch.ids.len()),
        };
        returned += batch.ids.len() as u64;
        let scorer = Arc::clone(&scorer);
        let scored = cpu::run(Lane::Query, cost, move || score(&scorer, batch)).await;
        if let Some(recorder) = trace {
            let rows = scored
                .iter()
                .map(|r| RowRecord {
                    id: r.id.clone(),
                    reason: None,
                    distance: Some(r.distance),
                })
                .collect();
            recorder.batch(
                0,
                BatchRecord {
                    rows,
                    rest_lower_bound: None,
                    exhausted: false,
                },
            );
        }
        for ranked in scored {
            if best.len() < top_k {
                best.push(ranked);
            } else if best.peek().is_some_and(|worst| ranked < *worst) {
                best.pop();
                best.push(ranked);
            }
        }
    }
    if let Some(recorder) = trace {
        let drawn = plan.drawn.load(AtomicOrdering::Relaxed);
        recorder.upfront(0, DropReason::Ineligible, drawn.saturating_sub(returned));
        recorder.stop(0, SourceStop::Exhausted);
    }
    Ok(best
        .into_sorted_vec()
        .into_iter()
        .map(|r| Hit {
            id: r.id,
            distance: r.distance,
            attrs: r.attrs,
        })
        .collect())
}

/// Score every row of `batch`; rows that are not candidates are left out.
fn score(scorer: &Scorer, batch: ScanBatch) -> Vec<Ranked> {
    let ScanBatch {
        ids,
        vectors,
        attrs,
        sparse,
        ..
    } = batch;
    let attrs = attrs.unwrap_or_else(|| vec![None; ids.len()]);
    let mut out = Vec::with_capacity(ids.len());
    for (row, (id, attrs)) in ids.into_iter().zip(attrs).enumerate() {
        let distance = match scorer {
            Scorer::Dense { metric, vector } => vectors
                .as_ref()
                .map(|m| search::distance(*metric, vector, m.row(row))),
            Scorer::Sparse(weights) => sparse
                .as_ref()
                .and_then(|rows| rows[row].as_ref())
                .and_then(|doc| sparse_query::score(weights, doc))
                .map(|score| -score),
        };
        if let Some(distance) = distance {
            out.push(Ranked {
                distance,
                id,
                attrs,
            });
        }
    }
    out
}
