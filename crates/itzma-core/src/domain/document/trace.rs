//! What a candidate source writes down while it works, when a search is traced
//!. Search assembles these records into the `Trace` it reports.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};

/// How many ids [`TraceLevel::ids`] keeps per stage.
pub const DEFAULT_TRACE_IDS: usize = 1_000;

/// What a search reports about its candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TraceLevel {
    /// Nothing, at no cost.
    #[default]
    Off,
    /// Counts per source and per stage.
    Counts,
    /// Counts, and up to `max_per_stage` ids per source and per stage.
    Ids {
        /// Ids kept per source and per stage; at least 1.
        max_per_stage: usize,
    },
}

impl TraceLevel {
    /// [`TraceLevel::Ids`] keeping [`DEFAULT_TRACE_IDS`] per stage.
    #[must_use]
    pub fn ids() -> Self {
        Self::Ids {
            max_per_stage: DEFAULT_TRACE_IDS,
        }
    }
}

/// Which part of the namespace a source is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SourceLabel {
    /// One segment read through its index.
    Segment {
        /// The segment id.
        id: String,
        /// The index kind's name and generation.
        index: IndexLabel,
    },
    /// Consecutive segments read flat, oldest first.
    Run {
        /// The segment ids.
        segments: Vec<String>,
    },
    /// The WAL past the manifest's fold point.
    Tail,
    /// The exhaustive reference: every live record of the snapshot.
    Exhaustive,
    /// A lookup by an indexed key field.
    Lookup {
        /// The field.
        field: String,
    },
    /// The seed record of a similar source, when it gave nothing
    /// to search by.
    Seed {
        /// The seed's id.
        id: String,
    },
    /// A nearest-first geo source: every source it weighed, the
    /// tail and each segment, as one.
    Nearest {
        /// The `geo_point` field.
        field: String,
    },
}

impl SourceLabel {
    pub(crate) fn segment(id: &str, kind: &str, generation: u32) -> Self {
        Self::Segment {
            id: id.to_owned(),
            index: IndexLabel {
                kind: kind.to_owned(),
                generation,
            },
        }
    }
}

/// An index a source read through.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IndexLabel {
    /// Its kind's name (`sq8`, `hnsw`, `sparse`).
    pub kind: String,
    /// Its generation.
    pub generation: u32,
}

/// Why a candidate left the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DropReason {
    /// A newer source holds the id as a document or a tombstone.
    Shadowed,
    /// Its attributes fail the request's predicate.
    Ineligible,
    /// An attribute index proved it cannot match.
    Pruned,
    /// Ranked below the page.
    OutsidePage,
    /// Below a threshold or a floor of the request: a source's
    /// `max_distance` or `min_score`, `min_base` or `min_final`; the stage
    /// says which.
    BelowThreshold,
    /// A pinned record the request's filter excludes.
    PinIneligible,
    /// A pinned id, or a lookup value, that found no live record.
    PinMissing,
    /// Its group already held the request's cap of hits.
    GroupFull,
    /// Another hit already had its fingerprint or a near-identical vector
    ///.
    Duplicate,
    /// A chunk a context wanted that is not available to it: it has no live
    /// record, or the request's filter excludes it. The two are not
    /// told apart and neither is named, so a trace cannot be used to find out
    /// that a record the filter hides exists.
    Missing,
    /// A chunk a context wanted that would have gone over its budget
    ///.
    OverBudget,
}

/// How a source searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SourcePlan {
    /// An indexed source whose attribute index resolved the filter to few
    /// rows: it scored them directly, never reading its vector index.
    FilterFirst {
        /// The rows the attribute index resolved.
        resolved: u64,
    },
    /// An indexed source that searched through its index, its candidates
    /// pruned by the resolved rows when there were any.
    Cursor {
        /// The rows the attribute index resolved, if it resolved the filter.
        resolved: Option<u64>,
    },
    /// A source read whole: a flat run, the tail, the exhaustive reference
    /// or a lookup.
    Flat,
}

/// Why a source stopped proposing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SourceStop {
    /// It had `top_k` kept rows.
    TopK,
    /// It had nothing more to propose.
    Exhausted,
    /// Nothing it had left could be closer than the answer's `top_k`-th hit.
    Bound,
    /// It had read its `max_bytes` and stopped with more to look at.
    Cap,
    /// A similar source's seed was missing, restricted by the filter or had no
    /// vector for the field, so nothing was searched.
    SeedMissing,
}

/// One row a source handed out.
pub(crate) struct RowRecord {
    pub(crate) id: String,
    pub(crate) reason: Option<DropReason>,
    pub(crate) distance: Option<f32>,
}

/// One batch a source handed out, and what it knew about the rest.
pub(crate) struct BatchRecord {
    pub(crate) rows: Vec<RowRecord>,
    /// A lower bound on the exact distance of everything not yet handed out.
    pub(crate) rest_lower_bound: Option<f32>,
    pub(crate) exhausted: bool,
}

/// Everything one source recorded.
pub(crate) struct SourceRecord {
    pub(crate) label: SourceLabel,
    /// Whether the source stopped on the shared bound, so the trace replays
    /// it against the final one; a source with no shared bound reports what
    /// it did.
    pub(crate) replay: bool,
    /// Rows dropped before anything was ranked.
    pub(crate) upfront: BTreeMap<DropReason, u64>,
    pub(crate) batches: Vec<BatchRecord>,
    pub(crate) stop: SourceStop,
    pub(crate) plan: SourcePlan,
}

/// Per-source records of one attempt, in plan order.
pub(crate) struct Recorder {
    pub(crate) level: TraceLevel,
    pub(crate) sources: Mutex<Vec<SourceRecord>>,
}

impl Recorder {
    pub(crate) fn new(level: TraceLevel) -> Self {
        Self {
            level,
            sources: Mutex::new(Vec::new()),
        }
    }

    /// Start recording an attempt's sources, dropping an earlier attempt's.
    /// `replay` is whether the engine stops sources on a shared bound.
    pub(crate) fn begin(&self, labels: Vec<SourceLabel>, replay: bool) {
        *self.lock() = labels
            .into_iter()
            .map(|label| SourceRecord {
                label,
                replay,
                upfront: BTreeMap::new(),
                batches: Vec::new(),
                stop: SourceStop::Exhausted,
                plan: SourcePlan::Flat,
            })
            .collect();
    }

    /// Rows source `at` dropped before ranking anything.
    pub(crate) fn upfront(&self, at: usize, reason: DropReason, rows: u64) {
        if rows > 0 {
            if let Some(source) = self.lock().get_mut(at) {
                *source.upfront.entry(reason).or_insert(0) += rows;
            }
        }
    }

    /// One batch source `at` handed out.
    pub(crate) fn batch(&self, at: usize, batch: BatchRecord) {
        if let Some(source) = self.lock().get_mut(at) {
            source.batches.push(batch);
        }
    }

    /// How source `at` searched.
    pub(crate) fn plan(&self, at: usize, plan: SourcePlan) {
        if let Some(source) = self.lock().get_mut(at) {
            source.plan = plan;
        }
    }

    /// Why source `at` really stopped (used when nothing is replayed, and
    /// when a replay reaches the last recorded batch).
    pub(crate) fn stop(&self, at: usize, stop: SourceStop) {
        if let Some(source) = self.lock().get_mut(at) {
            source.stop = stop;
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<SourceRecord>> {
        self.sources.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
