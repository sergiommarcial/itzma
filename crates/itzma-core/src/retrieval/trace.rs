//! What a traced search reports about its candidates.
//!
//! Each source records its batches as it reads them. The dense engine's
//! sources share a top-k bound, so how far one reads before it
//! stops depends on when the others offered to the bound. The trace does not
//! report that: it replays each source's batches against the final bound,
//! the `top_k`-th distance of the answer, and reports where that replay
//! stops, which is the same on every run. The live bound is never tighter
//! than the final one, so a source always read at least as far as its replay.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};

use super::fuse::SourceList;
use super::request::{SearchHit, Snapshot, TraceLevel};
use super::tally_store::PathTally;
use crate::search::Hit;

/// How a search found its answer, when [`TraceLevel`] asks for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Trace {
    /// The state the answering attempt read; the response's own snapshot.
    pub snapshot: Snapshot,
    /// How many plans the search made: 1, plus one per stale read that sent
    /// it back to plan again (a segment collected or a WAL object fenced
    /// under it). The rest of the trace describes the last one.
    pub attempts: u32,
    /// One per candidate source, oldest first.
    pub sources: Vec<SourceTrace>,
    /// One per pipeline stage that ran after the sources, in order.
    pub stages: Vec<StageTrace>,
    /// Why the model failed, when a [`Fallback`](super::OnError::Fallback)
    /// kept the boosted order. Never in the response itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_failure: Option<String>,
    /// What the model was handed, when the request is traced. A feature can be
    /// personal data, so it is in the trace and never in the response itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_matrix: Option<RerankMatrix>,
}

/// The feature matrix a model scored, as the trace keeps it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RerankMatrix {
    /// The feature names, in column order (`attr:price`).
    pub features: Vec<String>,
    /// The candidates, best boosted first.
    pub ids: Vec<String>,
    /// One row per id; a value the record does not have is `None`.
    pub values: Vec<Vec<Option<f32>>>,
}

/// What one candidate source proposed and what became of it.
///
/// `proposed == kept + Shadowed + Ineligible + Pruned`. Every count except
/// `requests` and `bytes` is the same on every run against the same state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SourceTrace {
    /// Which of the request's sources this part of the search belongs to, by
    /// position in [`SearchRequest::sources`](super::SearchRequest::sources):
    /// 0 for a one-source request, whose every source this is. One request
    /// source can span several (a segment each); the lookup and the
    /// exhaustive scan have one per request source.
    #[serde(default)]
    pub request_source: usize,
    /// The label the request gave that source, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// The named vector field this part of the search read; `None`
    /// for the default vector and for the other kinds of source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    /// Which source.
    pub source: SourceLabel,
    /// Rows the source considered: those it ranked, plus those it dropped
    /// before ranking (a flat source tests the predicate first).
    pub proposed: u64,
    /// Rows dropped, by reason.
    pub dropped: BTreeMap<DropReason, u64>,
    /// Rows that survived shadowing, pruning and the predicate: the source's
    /// candidates for the answer.
    pub kept: u64,
    /// Why the source stopped.
    pub stop: SourceStop,
    /// How the source searched.
    pub plan: SourcePlan,
    /// Requests the engine sent for this source's objects. A
    /// [`CacheStore`](crate::CacheStore) hit counts; a decoded-cache hit
    /// sends nothing and counts nothing. Not part of the
    /// determinism promise: cache state changes it.
    pub requests: u64,
    /// Bytes those requests returned. Like `requests`, it can vary.
    pub bytes: u64,
    /// With [`TraceLevel::Ids`], the rows themselves.
    pub ids: Option<TracedIds>,
    /// What the walk of a graph source did before this source ranked
    /// anything; `None` for every other source. Counts only, never
    /// an entity id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<GraphTrace>,
}

/// What a graph source's walk over the edges namespace did. Counts
/// and the state it read, never an id: an entity the request may not see is
/// not named here, and neither is one the cut dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GraphTrace {
    /// Hops the walk ran (fewer than asked when the frontier ran dry).
    pub hops: u32,
    /// Edge records it read, over all hops.
    pub edges_read: u64,
    /// New entities the `fan_out` cut dropped, over all hops.
    pub cut: u64,
    /// The state of the edges namespace it read.
    pub snapshot: Snapshot,
    /// Requests the walk sent to the edges namespace's store. Like
    /// [`SourceTrace::requests`], it varies with cache state.
    pub requests: u64,
    /// Bytes those requests returned.
    pub bytes: u64,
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
    /// The seed record of a similar source, when it gave nothing to search
    /// by.
    Seed {
        /// The seed's id.
        id: String,
    },
    /// A nearest-first geo source: every source it weighed, the tail and each
    /// segment, as one.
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
    /// A similar source's seed was missing, restricted by the filter or had
    /// no vector for the field, so nothing was searched.
    SeedMissing,
}

/// A stage of the pipeline after the sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Stage {
    /// Matches a source's own threshold removed, before fusion.
    SourceThreshold,
    /// The sources' lists deduplicated by id and fused: one
    /// record, however many sources returned it. Only in a hybrid search.
    Fuse,
    /// Candidates whose base relevance is below `min_base`.
    BaseThreshold,
    /// Candidates whose final score is below `min_final`.
    FinalThreshold,
    /// The records the request's pins named: the eligible ones out, the
    /// rest dropped.
    Pin,
    /// One round of expansion: the sources asked again at twice
    /// the depth. `input` and `output` are the sources' depths, added up,
    /// before and after.
    Expand,
    /// Candidates a group cap or a fingerprint passed over.
    Diversity,
    /// Every source's kept rows ranked together and cut at `top_k`.
    Page,
    /// The page's attributes read.
    Hydrate,
    /// The context built around the page: `input` is the chunks it
    /// wanted (the page's own and their neighbours), `output` the chunks it
    /// placed, and what it did not place is dropped by reason.
    Context,
    /// The pass over every eligible record for `Eligible` facets: `input` is
    /// the live records it read, `output` those the filter let through.
    /// Nothing is dropped by name.
    Facet,
    /// The model scored the top of the boosted order: `input` is
    /// the candidates the floors left, `output` the ones the model scored
    /// (none after a fallback).
    Rerank,
}

/// What one stage took in and gave out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StageTrace {
    /// Which stage.
    pub stage: Stage,
    /// Rows in.
    pub input: u64,
    /// Rows out.
    pub output: u64,
    /// Rows dropped, by reason.
    pub dropped: BTreeMap<DropReason, u64>,
    /// With [`TraceLevel::Ids`], the rows it dropped.
    pub ids: Option<TracedIds>,
}

/// Up to `max_per_stage` rows, closest first, and how many were left out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TracedIds {
    /// Kept rows first, then each drop reason in order; within each, by
    /// distance where known, then id.
    pub ids: Vec<TracedId>,
    /// Rows past the cap.
    pub omitted: u64,
}

/// One traced row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TracedId {
    /// The record's id.
    pub id: String,
    /// Why it was dropped; `None` for a kept row.
    pub reason: Option<DropReason>,
    /// Its exact distance, when the source computed one.
    pub distance: Option<f32>,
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
    label: SourceLabel,
    /// Whether the source stopped on the shared bound, so the trace replays
    /// it against the final one; a source with no shared bound reports what
    /// it did.
    replay: bool,
    /// Rows dropped before anything was ranked.
    upfront: BTreeMap<DropReason, u64>,
    batches: Vec<BatchRecord>,
    stop: SourceStop,
    plan: SourcePlan,
}

/// Per-source records of one attempt, in plan order.
pub(crate) struct Recorder {
    level: TraceLevel,
    sources: Mutex<Vec<SourceRecord>>,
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

    /// The sources' part of the trace of the attempt that answered with
    /// `hits`, each source assigned to the request source `request_source`
    /// names for its position in the recorder.
    pub(crate) fn finish_sources(
        self,
        top_k: usize,
        hits: &[Hit],
        paths: &PathTally,
        namespace: &str,
        request_source: &dyn Fn(usize) -> usize,
    ) -> SourceTraces {
        let cap = match self.level {
            TraceLevel::Ids { max_per_stage } => Some(max_per_stage),
            _ => None,
        };
        let final_bound = if hits.len() >= top_k {
            hits.last().map_or(f32::INFINITY, |hit| hit.distance)
        } else {
            f32::INFINITY
        };
        let records = self
            .sources
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        let mut kept_ids: Vec<RowRecord> = Vec::new();
        let sources: Vec<SourceTrace> = records
            .into_iter()
            .enumerate()
            .map(|(at, record)| {
                // The exhaustive pass is one read of the namespace for every
                // scorer, so its first record carries the counts and the
                // others none.
                let (requests, bytes) = if record.label == SourceLabel::Exhaustive && at > 0 {
                    (0, 0)
                } else {
                    paths.of(&record.label, namespace)
                };
                let mut trace = source_trace(
                    record,
                    top_k,
                    final_bound,
                    cap,
                    requests,
                    bytes,
                    &mut kept_ids,
                );
                trace.request_source = request_source(at);
                trace
            })
            .collect();
        SourceTraces { sources, kept_ids }
    }

    /// The trace of the attempt that answered with `hits`.
    pub(crate) fn finish(
        self,
        top_k: usize,
        hits: &[Hit],
        snapshot: Snapshot,
        attempts: u32,
        paths: &PathTally,
        namespace: &str,
    ) -> Trace {
        let cap = match self.level {
            TraceLevel::Ids { max_per_stage } => Some(max_per_stage),
            _ => None,
        };
        let SourceTraces { sources, kept_ids } =
            self.finish_sources(top_k, hits, paths, namespace, &|_| 0);

        let kept: u64 = sources.iter().map(|s| s.kept).sum();
        let output = hits.len() as u64;
        let on_page: HashSet<&str> = hits.iter().map(|hit| hit.id.as_str()).collect();
        let cut: Vec<RowRecord> = kept_ids
            .into_iter()
            .filter(|row| !on_page.contains(row.id.as_str()))
            .map(|row| RowRecord {
                reason: Some(DropReason::OutsidePage),
                ..row
            })
            .collect();
        let page = StageTrace {
            stage: Stage::Page,
            input: kept,
            output,
            dropped: counted(DropReason::OutsidePage, kept.saturating_sub(output)),
            ids: cap.map(|cap| traced_ids(cut, cap)),
        };
        let hydrate = StageTrace {
            stage: Stage::Hydrate,
            input: output,
            output,
            dropped: BTreeMap::new(),
            ids: cap.map(|cap| traced_ids(Vec::new(), cap)),
        };
        Trace {
            snapshot,
            attempts,
            sources,
            stages: vec![page, hydrate],
            rerank_failure: None,
            rerank_matrix: None,
        }
    }
}

/// What the sources of one recorder reported.
pub(crate) struct SourceTraces {
    pub(crate) sources: Vec<SourceTrace>,
    kept_ids: Vec<RowRecord>,
}

/// What the ranking stages after fusion did, for the trace.
#[derive(Debug, Default)]
pub(crate) struct RankTrace {
    /// Whether any source has a threshold, and the matches they removed.
    pub(crate) source_thresholds: bool,
    pub(crate) removed: Vec<String>,
    /// Whether `min_base` and `min_final` are set, and who they dropped.
    pub(crate) min_base: bool,
    pub(crate) below_base: Vec<String>,
    pub(crate) min_final: bool,
    pub(crate) below_final: Vec<String>,
    /// Whether the request pins, and what its pins resolved to.
    pub(crate) pinned: bool,
    pub(crate) pin_found: Vec<String>,
    pub(crate) pin_ineligible: Vec<String>,
    pub(crate) pin_missing: Vec<String>,
    /// Whether the request has a diversity stage, and who it passed over.
    pub(crate) diversity: bool,
    pub(crate) diversity_dropped: Vec<(String, DropReason)>,
    /// Each expansion round's total depth before and after.
    pub(crate) expansions: Vec<(u64, u64)>,
    /// What the context stage placed and left out, when the request has one.
    pub(crate) context: Option<ContextRecord>,
    /// Live records an `Eligible` facet pass read and how many of them the
    /// filter let through.
    pub(crate) eligible: Option<(u64, u64)>,
    /// What the rerank stage did, when the request has one.
    pub(crate) rerank: Option<RerankRecord>,
}

/// What the model call did, for the trace.
#[derive(Debug, Clone, Default)]
pub(crate) struct RerankRecord {
    pub(crate) scored: u64,
    pub(crate) failure: Option<String>,
    pub(crate) matrix: Option<RerankMatrix>,
}

/// What a request's context placed and what it left out, for the trace.
#[derive(Debug, Clone, Default)]
pub(crate) struct ContextRecord {
    pub(crate) placed: u64,
    pub(crate) dropped: Vec<(String, DropReason)>,
}

/// The trace of a hybrid search: every engine's sources by
/// request source, the thresholds, the fuse stage (the lists in, the
/// distinct ids out), the floors and pins, the page and the hydration. A
/// stage appears only when the request asked for what it does. `lists` are
/// the sources' lists after their thresholds, and `listed` their length
/// before.
pub(crate) fn hybrid_trace(
    level: TraceLevel,
    parts: Vec<SourceTraces>,
    lists: &[SourceList],
    walks: &[(usize, GraphTrace)],
    page: &[SearchHit],
    ranking: &RankTrace,
    (snapshot, attempts): (Snapshot, u32),
) -> Trace {
    let cap = match level {
        TraceLevel::Ids { max_per_stage } => Some(max_per_stage),
        _ => None,
    };
    let mut sources: Vec<SourceTrace> = parts.into_iter().flat_map(|part| part.sources).collect();
    sources.sort_by_key(|source| source.request_source);
    for (at, walk) in walks {
        if let Some(source) = sources.iter_mut().find(|s| s.request_source == *at) {
            source.graph = Some(*walk);
        }
    }
    let listed: u64 = lists.iter().map(|list| list.hits.len() as u64).sum();
    let distinct: std::collections::BTreeSet<&str> = lists
        .iter()
        .flat_map(|list| list.hits.iter().map(|hit| hit.id.as_str()))
        .collect();
    let fused = distinct.len() as u64;
    let output = page.len() as u64;
    let stage = |stage, input, output, dropped, ids: Vec<RowRecord>| StageTrace {
        stage,
        input,
        output,
        dropped,
        ids: cap.map(|cap| traced_ids(ids, cap)),
    };
    let rows = |ids: &[String], reason| -> Vec<RowRecord> {
        ids.iter()
            .map(|id| RowRecord {
                id: id.clone(),
                reason: Some(reason),
                distance: None,
            })
            .collect()
    };
    let mut stages = Vec::new();
    for &(before, after) in &ranking.expansions {
        stages.push(stage(
            Stage::Expand,
            before,
            after,
            BTreeMap::new(),
            Vec::new(),
        ));
    }
    if ranking.source_thresholds {
        let gone = ranking.removed.len() as u64;
        stages.push(stage(
            Stage::SourceThreshold,
            listed + gone,
            listed,
            counted(DropReason::BelowThreshold, gone),
            rows(&ranking.removed, DropReason::BelowThreshold),
        ));
    }
    stages.push(stage(
        Stage::Fuse,
        listed,
        fused,
        BTreeMap::new(),
        Vec::new(),
    ));
    let mut left = fused;
    for (on, stage_kind, ids) in [
        (ranking.min_base, Stage::BaseThreshold, &ranking.below_base),
        (
            ranking.min_final,
            Stage::FinalThreshold,
            &ranking.below_final,
        ),
    ] {
        if on {
            let gone = ids.len() as u64;
            stages.push(stage(
                stage_kind,
                left,
                left - gone,
                counted(DropReason::BelowThreshold, gone),
                rows(ids, DropReason::BelowThreshold),
            ));
            left -= gone;
        }
    }
    // What can reach the page: the candidates the floors left and every
    // pinned record, which skips the floors.
    let below: HashSet<&str> = ranking
        .below_base
        .iter()
        .chain(&ranking.below_final)
        .map(String::as_str)
        .collect();
    let mut reachable: std::collections::BTreeSet<&str> = distinct
        .into_iter()
        .filter(|id| !below.contains(id))
        .collect();
    if let Some(rerank) = &ranking.rerank {
        stages.push(stage(
            Stage::Rerank,
            left,
            rerank.scored,
            BTreeMap::new(),
            Vec::new(),
        ));
    }
    if ranking.pinned {
        let (found, ineligible, missing) = (
            ranking.pin_found.len() as u64,
            ranking.pin_ineligible.len() as u64,
            ranking.pin_missing.len() as u64,
        );
        let mut dropped = counted(DropReason::PinIneligible, ineligible);
        dropped.extend(counted(DropReason::PinMissing, missing));
        let mut ids = rows(&ranking.pin_ineligible, DropReason::PinIneligible);
        ids.extend(rows(&ranking.pin_missing, DropReason::PinMissing));
        stages.push(stage(
            Stage::Pin,
            found + ineligible + missing,
            found,
            dropped,
            ids,
        ));
        reachable.extend(ranking.pin_found.iter().map(String::as_str));
    }
    if ranking.diversity {
        let reached = reachable.len() as u64;
        let gone = ranking.diversity_dropped.len() as u64;
        let mut dropped = BTreeMap::new();
        for (_, reason) in &ranking.diversity_dropped {
            *dropped.entry(*reason).or_insert(0) += 1;
        }
        let ids = ranking
            .diversity_dropped
            .iter()
            .map(|(id, reason)| RowRecord {
                id: id.clone(),
                reason: Some(*reason),
                distance: None,
            })
            .collect();
        stages.push(stage(
            Stage::Diversity,
            reached,
            reached.saturating_sub(gone),
            dropped,
            ids,
        ));
        for (id, _) in &ranking.diversity_dropped {
            reachable.remove(id.as_str());
        }
    }
    let on_page: HashSet<&str> = page.iter().map(|hit| hit.id.as_str()).collect();
    let reached = reachable.len() as u64;
    let cut: Vec<RowRecord> = reachable
        .into_iter()
        .filter(|id| !on_page.contains(id))
        .map(|id| RowRecord {
            id: id.to_owned(),
            reason: Some(DropReason::OutsidePage),
            distance: None,
        })
        .collect();
    stages.push(stage(
        Stage::Page,
        reached,
        output,
        counted(DropReason::OutsidePage, reached.saturating_sub(output)),
        cut,
    ));
    stages.push(stage(
        Stage::Hydrate,
        output,
        output,
        BTreeMap::new(),
        Vec::new(),
    ));
    if let Some(context) = &ranking.context {
        let mut dropped = BTreeMap::new();
        for (_, reason) in &context.dropped {
            *dropped.entry(*reason).or_insert(0) += 1;
        }
        // A chunk that is unavailable is counted and never named, whether it
        // is missing or hidden by the filter: the trace of a search must not
        // say which record the filter hid. Only a chunk left out for the
        // budget (a record the request could read) is named.
        let ids = context
            .dropped
            .iter()
            .filter(|(_, reason)| *reason != DropReason::Missing)
            .map(|(id, reason)| RowRecord {
                id: id.clone(),
                reason: Some(*reason),
                distance: None,
            })
            .collect();
        stages.push(stage(
            Stage::Context,
            context.placed + context.dropped.len() as u64,
            context.placed,
            dropped,
            ids,
        ));
    }
    if let Some((live, in_scope)) = ranking.eligible {
        stages.push(stage(
            Stage::Facet,
            live,
            in_scope,
            BTreeMap::new(),
            Vec::new(),
        ));
    }
    Trace {
        snapshot,
        attempts,
        sources,
        stages,
        rerank_failure: ranking.rerank.as_ref().and_then(|r| r.failure.clone()),
        rerank_matrix: ranking.rerank.as_ref().and_then(|r| r.matrix.clone()),
    }
}

fn counted(reason: DropReason, rows: u64) -> BTreeMap<DropReason, u64> {
    let mut map = BTreeMap::new();
    if rows > 0 {
        map.insert(reason, rows);
    }
    map
}

/// One source's trace: its batches up to where the replay (or the source)
/// stopped, counted. Its kept rows are added to `kept_ids` for the page.
fn source_trace(
    record: SourceRecord,
    top_k: usize,
    final_bound: f32,
    cap: Option<usize>,
    requests: u64,
    bytes: u64,
    kept_ids: &mut Vec<RowRecord>,
) -> SourceTrace {
    let mut dropped = record.upfront.clone();
    let mut proposed: u64 = record.upfront.values().sum();
    let mut kept: u64 = 0;
    let mut rows: Vec<RowRecord> = Vec::new();
    let mut stop = record.stop;
    for batch in record.batches {
        for row in batch.rows {
            proposed += 1;
            match row.reason {
                None => kept += 1,
                Some(reason) => *dropped.entry(reason).or_insert(0) += 1,
            }
            rows.push(row);
        }
        // Filter-first scores every eligible row in one batch and stops
        // there, whatever any bound says: nothing to replay.
        if !record.replay || matches!(record.plan, SourcePlan::FilterFirst { .. }) {
            continue;
        }
        // The engine's own stopping rules, with the final bound for the live
        // one; the last recorded batch keeps the engine's reason.
        let replayed = if kept >= top_k as u64 {
            Some(SourceStop::TopK)
        } else if batch.exhausted {
            Some(SourceStop::Exhausted)
        } else if batch.rest_lower_bound.is_some_and(|lb| lb > final_bound) {
            Some(SourceStop::Bound)
        } else {
            None
        };
        if let Some(replayed) = replayed {
            stop = replayed;
            break;
        }
    }
    for row in &rows {
        if row.reason.is_none() {
            kept_ids.push(RowRecord {
                id: row.id.clone(),
                reason: None,
                distance: row.distance,
            });
        }
    }
    SourceTrace {
        request_source: 0,
        label: None,
        field: None,
        source: record.label,
        proposed,
        dropped,
        kept,
        stop,
        plan: record.plan,
        requests,
        bytes,
        ids: cap.map(|cap| traced_ids(rows, cap)),
        graph: None,
    }
}

/// `rows` in their trace order, cut to `cap`.
fn traced_ids(mut rows: Vec<RowRecord>, cap: usize) -> TracedIds {
    rows.sort_by(|a, b| {
        a.reason
            .cmp(&b.reason)
            .then_with(|| match (a.distance, b.distance) {
                (Some(x), Some(y)) => x.total_cmp(&y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
            .then_with(|| a.id.cmp(&b.id))
    });
    let omitted = rows.len().saturating_sub(cap) as u64;
    rows.truncate(cap);
    TracedIds {
        ids: rows
            .into_iter()
            .map(|row| TracedId {
                id: row.id,
                reason: row.reason,
                distance: row.distance,
            })
            .collect(),
        omitted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: &str, reason: Option<DropReason>, distance: f32) -> RowRecord {
        RowRecord {
            id: id.into(),
            reason,
            distance: Some(distance),
        }
    }

    fn hit(id: &str, distance: f32) -> Hit {
        Hit {
            id: id.into(),
            distance,
            attrs: None,
        }
    }

    #[test]
    fn ids_are_capped_and_counted() {
        let rows: Vec<RowRecord> = (0..1_005)
            .rev()
            .map(|i| row(&format!("r{i:04}"), None, i as f32))
            .collect();
        let ids = traced_ids(rows, 1_000);
        assert_eq!(ids.ids.len(), 1_000);
        assert_eq!(ids.omitted, 5);
        assert_eq!(ids.ids[0].id, "r0000");
    }

    #[test]
    fn the_replay_stops_where_the_final_bound_says() {
        let recorder = Recorder::new(TraceLevel::Counts);
        recorder.begin(vec![SourceLabel::Tail], true);
        // The answer's 2nd distance is 1.0; after the first batch nothing
        // left can be under 5.0, so the replay stops there even though the
        // engine went on (its live bound was looser at the time).
        recorder.batch(
            0,
            BatchRecord {
                rows: vec![row("a", None, 6.0)],
                rest_lower_bound: Some(5.0),
                exhausted: false,
            },
        );
        recorder.batch(
            0,
            BatchRecord {
                rows: vec![row("b", None, 7.0)],
                rest_lower_bound: Some(8.0),
                exhausted: false,
            },
        );
        recorder.stop(0, SourceStop::Bound);
        let trace = recorder.finish(
            2,
            &[hit("x", 0.5), hit("y", 1.0)],
            Snapshot::default(),
            1,
            &PathTally::default(),
            "docs",
        );
        let source = &trace.sources[0];
        assert_eq!(
            (source.proposed, source.kept, source.stop),
            (1, 1, SourceStop::Bound)
        );
    }

    #[test]
    fn a_source_without_a_shared_bound_reports_what_it_did() {
        let recorder = Recorder::new(TraceLevel::Counts);
        recorder.begin(vec![SourceLabel::Tail], false);
        recorder.upfront(0, DropReason::Ineligible, 3);
        recorder.batch(
            0,
            BatchRecord {
                rows: vec![
                    row("a", None, 1.0),
                    row("b", Some(DropReason::Shadowed), 2.0),
                ],
                rest_lower_bound: Some(0.0),
                exhausted: false,
            },
        );
        recorder.stop(0, SourceStop::TopK);
        let trace = recorder.finish(
            5,
            &[hit("a", 1.0)],
            Snapshot::default(),
            1,
            &PathTally::default(),
            "docs",
        );
        let source = &trace.sources[0];
        assert_eq!(source.proposed, 5);
        assert_eq!(source.kept, 1);
        assert_eq!(source.dropped.get(&DropReason::Shadowed), Some(&1));
        assert_eq!(source.dropped.get(&DropReason::Ineligible), Some(&3));
        assert_eq!(source.stop, SourceStop::TopK);
    }
}
