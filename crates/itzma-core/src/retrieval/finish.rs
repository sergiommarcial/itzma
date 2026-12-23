//! Hybrid search applies thresholds, fusion, base, boosts, floors, pins and the
//! diversity stage. Pure: everything it needs was read already, so the
//! expansion loop can run it again on a deeper window.

use std::collections::{BTreeSet, HashMap};

use super::diversity::{self, Bound, Dropped, Window};
use super::fuse::{ListedHit, SourceList};
use super::rank::{self, RankSpec, Ranked, Thresholded};
use super::request::{SearchHit, SearchRequest};
use super::trace::{DropReason, RankTrace};
use crate::document::Metric;
use crate::retrieval::GroupCount;

/// What the sources and the pins returned from one attempt's snapshot.
#[derive(Default)]
pub(crate) struct Gathered {
    pub(crate) lists: Vec<SourceList>,
    pub(crate) pins: Pinned,
    /// The exact vectors of every candidate, by id, when the request's
    /// diversity reads them (MMR, near-duplicates); empty otherwise.
    pub(crate) vectors: HashMap<String, Vec<f32>>,
    /// Expansion rounds that ran to produce these lists.
    pub(crate) rounds: u32,
    /// The bound that stopped expansion with the page still short.
    pub(crate) bound: Option<Bound>,
    /// The last round's answer, when expansion already ranked it.
    pub(crate) finished: Option<Finished>,
    /// The context built from the page, when the request asked for one
    pub(crate) context: Option<super::context::Built>,
    /// What the pass over every eligible record counted, when a facet asked
    /// for it.
    pub(crate) eligible: Option<super::facet::Eligible>,
}

/// What a request's pins resolved to on the attempt's snapshot.
#[derive(Default)]
pub(crate) struct Pinned {
    /// Eligible records, each once, in pin order.
    pub(crate) found: Vec<ListedHit>,
    /// Named records the filter excludes.
    pub(crate) ineligible: Vec<String>,
    /// Named ids and lookup values that found no live record.
    pub(crate) missing: Vec<String>,
}

/// The page and what the stages before it did.
pub(crate) struct Finished {
    pub(crate) hits: Vec<SearchHit>,
    pub(crate) group_counts: Vec<GroupCount>,
    /// The sources' lists after their thresholds.
    pub(crate) cut_lists: Vec<SourceList>,
    pub(crate) rank_trace: RankTrace,
    /// What the rerank stage did, when the request had one.
    pub(crate) rerank: Option<super::rerank::RerankReport>,
}

/// What the ranking stages kept, before pins, diversity and the page.
pub(crate) struct Staged {
    pub(crate) ranked: Ranked,
    pub(crate) rank_trace: RankTrace,
    thresholded: Thresholded,
    pinned: BTreeSet<String>,
    cut_lists: Vec<SourceList>,
}

fn rank_spec<'a>(
    request: &'a SearchRequest,
    metric: Metric,
    now: i64,
    pinned: &'a BTreeSet<String>,
    keep_parts: bool,
) -> RankSpec<'a> {
    RankSpec {
        boosts: &request.boosts,
        base: rank::resolve_base(request, metric),
        min_base: request.min_base,
        min_final: request.min_final,
        now,
        pinned,
        explain: request.explain,
        keep_parts,
    }
}

/// Thresholds, fusion, base, boosts and floors: the candidates in order, with
/// what a reranker's features need when `keep_parts` is set.
pub(crate) fn rank_stage(
    request: &SearchRequest,
    metric: Metric,
    now: i64,
    gathered: &Gathered,
    keep_parts: bool,
) -> Staged {
    let pins = &gathered.pins;
    let pinned: BTreeSet<String> = pins
        .found
        .iter()
        .take(request.top_k)
        .map(|hit| hit.id.clone())
        .collect();
    let mut cut_lists = gathered.lists.clone();
    let thresholded =
        rank::apply_source_thresholds(&mut cut_lists, &rank::thresholds(&request.sources), &pinned);
    let spec = rank_spec(request, metric, now, &pinned, keep_parts);
    let fusion = rank::resolve_request(request);
    let ranked = rank::rank(&cut_lists, fusion.as_ref(), &spec);
    let rank_trace = RankTrace {
        source_thresholds: rank::thresholds(&request.sources)
            .iter()
            .any(Option::is_some),
        removed: thresholded
            .removed
            .iter()
            .map(|(_, id)| id.clone())
            .collect(),
        min_base: request.min_base.is_some(),
        below_base: ranked.below_base.clone(),
        min_final: request.min_final.is_some(),
        below_final: ranked.below_final.clone(),
        pinned: !request.pins.is_empty(),
        pin_found: pins.found.iter().map(|hit| hit.id.clone()).collect(),
        pin_ineligible: pins.ineligible.clone(),
        pin_missing: pins.missing.clone(),
        diversity: request.diversity.is_some(),
        diversity_dropped: Vec::new(),
        expansions: Vec::new(),
        context: None,
        eligible: None,
        rerank: None,
    };
    Staged {
        ranked,
        thresholded,
        pinned,
        cut_lists,
        rank_trace,
    }
}

/// Pins, diversity and the page, on what [`rank_stage`] kept (and a model
/// may have reordered).
pub(crate) fn place_stage(
    request: &SearchRequest,
    metric: Metric,
    now: i64,
    gathered: &Gathered,
    staged: Staged,
) -> Finished {
    let Staged {
        ranked,
        thresholded,
        pinned,
        cut_lists,
        mut rank_trace,
    } = staged;
    let pins = &gathered.pins;
    let spec = rank_spec(request, metric, now, &pinned, false);
    let (hits, group_counts, dropped) = match &request.diversity {
        None => {
            let page = rank::place_pins(
                ranked,
                pins.found.clone(),
                thresholded.pinned,
                &spec,
                request.top_k,
            );
            (page, Vec::new(), Vec::new())
        }
        Some(diversity) => {
            let placed = rank::split_pins(
                ranked,
                pins.found.clone(),
                thresholded.pinned,
                &spec,
                request.top_k,
            );
            let selection = diversity::select(
                &Window {
                    hits: &placed.rest,
                    vectors: &gathered.vectors,
                },
                &placed.pins,
                diversity,
                metric,
                request.top_k,
            );
            (selection.hits, selection.group_counts, selection.dropped)
        }
    };
    rank_trace.diversity_dropped = dropped
        .into_iter()
        .map(|(id, why)| {
            let reason = match why {
                Dropped::GroupFull => DropReason::GroupFull,
                Dropped::Duplicate => DropReason::Duplicate,
            };
            (id, reason)
        })
        .collect();
    Finished {
        hits,
        group_counts,
        cut_lists,
        rank_trace,
        rerank: None,
    }
}

/// Rank `gathered` and cut the page, without a model.
pub(crate) fn finish(
    request: &SearchRequest,
    metric: Metric,
    now: i64,
    gathered: &Gathered,
) -> Finished {
    let staged = rank_stage(request, metric, now, gathered, false);
    place_stage(request, metric, now, gathered, staged)
}
