//! The exhaustive reference: every live record of one snapshot,
//! read through `scan`'s merge with no index of any kind, scored exactly. A
//! hybrid request scores the one pass against every source at once,
//! a heap each, so the namespace is read, and charged to the budget, once.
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
use crate::geo::{self, GeoPoint};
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
use crate::sparse;

/// How every live record is scored.
pub(crate) enum Scorer {
    /// [`search::distance`] under `metric`.
    Dense { metric: Metric, vector: Arc<[f32]> },
    /// The negated sparse dot product; a record sharing no term with the
    /// query is not a candidate, as in `query_sparse`.
    Sparse(Arc<HashMap<u32, f32>>),
    /// The haversine distance in metres from `origin` to the record's point
    /// in `field`; a record without a point is not a candidate.
    Geo { field: String, origin: GeoPoint },
}

impl Scorer {
    fn is_dense(&self) -> bool {
        matches!(self, Self::Dense { .. })
    }

    fn is_sparse(&self) -> bool {
        matches!(self, Self::Sparse(_))
    }
}

/// A scored record, ordered so the heap's top is the worst kept: farther
/// first, then the larger id.
struct Ranked {
    distance: f32,
    /// What the order uses: the distance itself, or for a geo source the
    /// exact `f64` metres, so two points a hair apart keep their order.
    exact: f64,
    id: String,
    attrs: Option<Value>,
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.exact
            .total_cmp(&other.exact)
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

/// For each scorer, the best `top_ks[i]` records of `manifest` and `tail` that
/// pass `predicate`, closest first, equal distances by id.
///
/// `open` must carry no predicate: the merge uses one only to prune by
/// attribute index, and the reference reads no index. The predicate is tested
/// here on every winner. One budget covers the whole request, and the
/// namespace is read once however many scorers there are.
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
    scorers: &[Arc<Scorer>],
    top_ks: &[usize],
    trace: Option<&Recorder>,
) -> Result<Vec<Vec<Hit>>> {
    debug_assert_eq!(scorers.len(), top_ks.len());
    if let Some(recorder) = trace {
        recorder.begin(vec![SourceLabel::Exhaustive; scorers.len()], false);
    }
    debug_assert!(open.predicate.is_none());
    let mut merge = Merge::open(open, &manifest.live_segments, tail).await?;
    let plan = Arc::new(BatchPlan {
        predicate,
        attrs: AttrColumns::All,
        vectors: scorers.iter().any(|scorer| scorer.is_dense()),
        sparse: scorers.iter().any(|scorer| scorer.is_sparse()),
        dim: open.dim,
        renew: false,
        lane: Lane::Query,
        drawn: AtomicU64::new(0),
    });
    let mut returned: u64 = 0;
    // A `top_k` is the caller's and unbounded; reserve what one batch can fill.
    let mut best: Vec<BinaryHeap<Ranked>> = top_ks
        .iter()
        .map(|top_k| BinaryHeap::with_capacity((*top_k).min(DEFAULT_SCAN_BATCH_ROWS) + 1))
        .collect();
    while let Some(batch) =
        next_batch(&mut merge, DEFAULT_SCAN_BATCH_ROWS, &plan, open.budget).await?
    {
        returned += batch.ids.len() as u64;
        let batch = Arc::new(batch);
        for (at, scorer) in scorers.iter().enumerate() {
            let cost = match &**scorer {
                Scorer::Dense { vector, .. } => Cost::Distances {
                    rows: batch.ids.len(),
                    dim: vector.len(),
                },
                Scorer::Sparse(_) | Scorer::Geo { .. } => Cost::Bytes(batch.ids.len()),
            };
            let scorer = Arc::clone(scorer);
            let batch = Arc::clone(&batch);
            let scored = cpu::run(Lane::Query, cost, move || score(&scorer, &batch)).await;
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
                    at,
                    BatchRecord {
                        rows,
                        rest_lower_bound: None,
                        exhausted: false,
                    },
                );
            }
            for ranked in scored {
                if best[at].len() < top_ks[at] {
                    best[at].push(ranked);
                } else if best[at].peek().is_some_and(|worst| ranked < *worst) {
                    best[at].pop();
                    best[at].push(ranked);
                }
            }
        }
    }
    if let Some(recorder) = trace {
        let drawn = plan.drawn.load(AtomicOrdering::Relaxed);
        for at in 0..scorers.len() {
            recorder.upfront(at, DropReason::Ineligible, drawn.saturating_sub(returned));
            recorder.stop(at, SourceStop::Exhausted);
        }
    }
    Ok(best
        .into_iter()
        .map(|heap| {
            heap.into_sorted_vec()
                .into_iter()
                .map(|r| Hit {
                    id: r.id,
                    distance: r.distance,
                    attrs: r.attrs,
                })
                .collect()
        })
        .collect())
}

/// Score every row of `batch`; rows that are not candidates are left out.
fn score(scorer: &Scorer, batch: &ScanBatch) -> Vec<Ranked> {
    let mut out = Vec::with_capacity(batch.ids.len());
    for (row, id) in batch.ids.iter().enumerate() {
        let distance = match scorer {
            Scorer::Dense { metric, vector } => batch
                .vectors
                .as_ref()
                .map(|m| search::distance(*metric, vector, m.row(row))),
            Scorer::Geo { field, origin } => {
                let point = crate::document::geo::point_in(
                    batch.attrs.as_ref().and_then(|a| a[row].as_ref()),
                    field,
                );
                if let Some(point) = point {
                    let metres = geo::distance_m(*origin, point);
                    out.push(Ranked {
                        distance: metres as f32,
                        exact: metres,
                        id: id.clone(),
                        attrs: batch.attrs.as_ref().and_then(|attrs| attrs[row].clone()),
                    });
                }
                continue;
            }
            Scorer::Sparse(weights) => batch
                .sparse
                .as_ref()
                .and_then(|rows| rows[row].as_ref())
                .and_then(|doc| sparse::score(weights, doc))
                .map(|score| -score),
        };
        if let Some(distance) = distance {
            out.push(Ranked {
                distance,
                exact: f64::from(distance),
                id: id.clone(),
                attrs: batch.attrs.as_ref().and_then(|attrs| attrs[row].clone()),
            });
        }
    }
    out
}
