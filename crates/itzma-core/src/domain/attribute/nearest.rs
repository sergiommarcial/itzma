//! The nearest-first geo engine: the `depth` eligible records
//! whose point is closest to an origin, exactly.
//!
//! Sources are the WAL tail, then the live segments, newest first. A format 3
//! segment keeps the bounding box of each id block's points (its zone
//! section), so its blocks are queued by a lower bound on their distance and
//! read best-first; every other source (the tail, a segment with no zone for
//! the field) is read whole. A candidate is checked
//! against every newer source before it can enter the answer, so a record a
//! newer version moved away or deleted never tightens the bound; the answer is
//! then the exhaustive reference, ties by id, and pruning only changes what is
//! read. With ids that carry no place every block's box spans the region and
//! nothing is pruned; there is no spatial index.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use futures::stream::{self, StreamExt, TryStreamExt};
use serde_json::Value;

use crate::document::geo::{self, GeoPoint};
use crate::document::predicate::Predicate;
use crate::document::trace::{DropReason, RowRecord};
use crate::error::Result;
use crate::fetch::FETCH_CONCURRENCY;
use crate::layer::Layer;
use crate::manifest::Manifest;
use crate::retrieval::get::{GetOpen, open_one};
use crate::segment::{GeoZone, Held, RangedSegment};

/// How many blocks one round fetches together before the bound is looked at
/// again.
const WAVE: usize = 8;

/// What to find.
pub(crate) struct Query<'a> {
    pub(crate) field: &'a str,
    pub(crate) origin: GeoPoint,
    pub(crate) depth: usize,
    pub(crate) filter: Option<&'a Predicate>,
}

/// One record of the answer.
pub(crate) struct Found {
    pub(crate) id: String,
    pub(crate) distance_m: f64,
    pub(crate) attrs: Option<Value>,
}

/// The answer and what the engine did on the way.
#[derive(Default)]
pub(crate) struct Outcome {
    /// Nearest first, ties by id.
    pub(crate) hits: Vec<Found>,
    /// Every candidate whose distance was weighed, with what became of it.
    pub(crate) rows: Vec<RowRecord>,
    /// Whether any block was left unread because it could not beat the answer.
    pub(crate) pruned: bool,
}

impl PartialEq for Found {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Found {}
impl PartialOrd for Found {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Found {
    /// Nearer first, then the smaller id: the order of the answer.
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance_m
            .total_cmp(&other.distance_m)
            .then_with(|| self.id.cmp(&other.id))
    }
}

enum Source<'a> {
    /// The tail: every row is a candidate.
    Layer(Arc<Layer>),
    Ranged(Box<RangedSegment<'a>>),
}

/// A candidate row, borrowed from the block or layer it came from.
struct Row<'r> {
    distance_m: f64,
    id: &'r str,
    attrs: Option<std::borrow::Cow<'r, Value>>,
}

/// The `depth` nearest eligible records of `tail` and the manifest's live
/// segments.
///
/// # Errors
///
/// [`ItzmaError::ReadBudgetExceeded`](crate::ItzmaError::ReadBudgetExceeded)
/// before a read that would pass the budget, a missing object as the stale
/// read the caller replans on, [`ItzmaError::CorruptSegment`](crate::ItzmaError::CorruptSegment)
/// for a zone section or block that does not parse.
pub(crate) async fn run<'a>(
    open: &GetOpen<'a>,
    manifest: &Manifest,
    tail: Arc<Layer>,
    query: &Query<'_>,
) -> Result<Outcome> {
    let mut outcome = Outcome::default();
    if query.depth == 0 {
        return Ok(outcome);
    }
    let sources = open_sources(open, manifest, tail).await?;
    let queue = queue_blocks(&sources, query).await?;
    let mut best: BinaryHeap<Found> = BinaryHeap::with_capacity(query.depth + 1);

    for at in 0..sources.len() {
        if let Source::Layer(layer) = &sources[at] {
            let rows: Vec<Row<'_>> = layer
                .docs()
                .filter_map(|doc| {
                    let point = geo::point_in(doc.attrs.as_ref(), query.field)?;
                    Some(Row {
                        distance_m: geo::distance_m(query.origin, point),
                        id: doc.id.as_str(),
                        attrs: doc.attrs.as_ref().map(std::borrow::Cow::Borrowed),
                    })
                })
                .collect();
            offer(&sources, at, rows, query, &mut best, &mut outcome).await?;
        }
    }

    let mut next = 0;
    while next < queue.len() {
        let bound = bound_of(&best, query.depth);
        let mut wave: Vec<(f64, usize, usize)> = Vec::with_capacity(WAVE);
        while next < queue.len() && wave.len() < WAVE {
            if bound.is_some_and(|bound| queue[next].0 > bound) {
                // Sorted by bound: nothing after this one can be nearer.
                outcome.pruned = true;
                next = queue.len();
                break;
            }
            wave.push(queue[next]);
            next += 1;
        }
        if wave.is_empty() {
            break;
        }
        let windows: Vec<Option<crate::segment::IdAttrWindow>> = stream::iter(0..wave.len())
            .map(|i| fetch(&sources, wave[i]))
            .buffered(FETCH_CONCURRENCY)
            .try_collect()
            .await?;
        for ((lower, at, _), window) in wave.into_iter().zip(windows) {
            let Some(window) = window else { continue };
            if bound_of(&best, query.depth).is_some_and(|bound| lower > bound) {
                outcome.pruned = true;
                continue;
            }
            let Source::Ranged(ranged) = &sources[at] else {
                continue;
            };
            let name = ranged.label();
            let mut rows = Vec::new();
            for row in 0..window.ids.len() {
                let attrs = window.attrs.get(row).value(&name)?;
                let Some(point) = geo::point_in(attrs.as_ref(), query.field) else {
                    continue;
                };
                rows.push(Row {
                    distance_m: geo::distance_m(query.origin, point),
                    id: window.ids.get(row),
                    attrs: attrs.map(std::borrow::Cow::Owned),
                });
            }
            offer(&sources, at, rows, query, &mut best, &mut outcome).await?;
        }
    }
    outcome.hits = best.into_sorted_vec();
    Ok(outcome)
}

/// The distance the answer's last record sits at, once it holds `depth`.
fn bound_of(best: &BinaryHeap<Found>, depth: usize) -> Option<f64> {
    (best.len() >= depth)
        .then(|| best.peek().map(|worst| worst.distance_m))
        .flatten()
}

/// Weigh `rows`, nearest first, of source `at`: each that could still make
/// the answer is checked against the filter and the newer sources.
async fn offer(
    sources: &[Source<'_>],
    at: usize,
    mut rows: Vec<Row<'_>>,
    query: &Query<'_>,
    best: &mut BinaryHeap<Found>,
    outcome: &mut Outcome,
) -> Result<()> {
    rows.sort_by(|a, b| {
        a.distance_m
            .total_cmp(&b.distance_m)
            .then_with(|| a.id.cmp(b.id))
    });
    for row in rows {
        if let Some(worst) = bound_of(best, query.depth).and_then(|_| best.peek()) {
            let beaten = row
                .distance_m
                .total_cmp(&worst.distance_m)
                .then_with(|| row.id.cmp(worst.id.as_str()))
                != Ordering::Less;
            if beaten {
                break;
            }
        }
        let eligible = query
            .filter
            .is_none_or(|predicate| predicate.matches(row.attrs.as_deref()));
        let reason = if !eligible {
            Some(DropReason::Ineligible)
        } else if shadowed(sources, at, row.id).await? {
            Some(DropReason::Shadowed)
        } else {
            None
        };
        outcome.rows.push(RowRecord {
            id: row.id.to_owned(),
            reason,
            distance: Some(row.distance_m as f32),
        });
        if reason.is_none() {
            best.push(Found {
                id: row.id.to_owned(),
                distance_m: row.distance_m,
                attrs: row.attrs.map(std::borrow::Cow::into_owned),
            });
            if best.len() > query.depth {
                best.pop();
            }
        }
    }
    Ok(())
}

/// Whether a source newer than `at` holds `id`, as a document or a tombstone.
async fn shadowed(sources: &[Source<'_>], at: usize, id: &str) -> Result<bool> {
    let newer = &sources[..at];
    if newer
        .iter()
        .any(|source| matches!(source, Source::Layer(layer) if layer.holds(id)))
    {
        return Ok(true);
    }
    for source in newer {
        if let Source::Ranged(ranged) = source {
            if !matches!(ranged.holds(id).await?, Held::No) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The tail, then the live segments newest first, every one with its Bloom
/// filter loaded.
async fn open_sources<'a>(
    open: &GetOpen<'a>,
    manifest: &Manifest,
    tail: Arc<Layer>,
) -> Result<Vec<Source<'a>>> {
    let segments: Vec<String> = manifest.live_segments.iter().rev().cloned().collect();
    let opened: Vec<(String, RangedSegment<'a>)> = stream::iter(0..segments.len())
        .map(|at| open_one(open, segments[at].clone()))
        .buffered(FETCH_CONCURRENCY)
        .try_collect()
        .await?;
    let mut sources = vec![Source::Layer(tail)];
    sources.extend(
        opened
            .into_iter()
            .map(|(_, ranged)| Source::Ranged(Box::new(ranged))),
    );
    Ok(sources)
}

/// Every id block that could hold a point, as (lower bound, source, block),
/// nearest bound first.
async fn queue_blocks(
    sources: &[Source<'_>],
    query: &Query<'_>,
) -> Result<Vec<(f64, usize, usize)>> {
    let zones: Vec<Option<Arc<Vec<GeoZone>>>> = stream::iter(0..sources.len())
        .map(|at| async move {
            match &sources[at] {
                Source::Ranged(ranged) => ranged.geo_zones(query.field).await,
                Source::Layer(_) => Ok(None),
            }
        })
        .buffered(FETCH_CONCURRENCY)
        .try_collect()
        .await?;
    let mut queue = Vec::new();
    for (at, source) in sources.iter().enumerate() {
        let Source::Ranged(ranged) = source else {
            continue;
        };
        let blocks = ranged.doc_block_count();
        match &zones[at] {
            None => queue.extend((0..blocks).map(|block| (0.0, at, block))),
            Some(zones) => {
                if zones.len() != blocks {
                    return Err(ranged.corrupt("the geo zones do not match the id blocks"));
                }
                for (block, zone) in zones.iter().enumerate() {
                    if let Some(bbox) = &zone.bbox {
                        let lower = geo::lower_bound_m(
                            query.origin,
                            bbox.south,
                            bbox.west,
                            bbox.north,
                            bbox.east,
                        );
                        queue.push((lower, at, block));
                    }
                }
            }
        }
    }
    queue.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    Ok(queue)
}

/// The ids and attributes of one queued block, `None` for a layer.
async fn fetch(
    sources: &[Source<'_>],
    (_, at, block): (f64, usize, usize),
) -> Result<Option<crate::segment::IdAttrWindow>> {
    match &sources[at] {
        Source::Ranged(ranged) => ranged.id_attr_window(block..block + 1).await.map(Some),
        Source::Layer(_) => Ok(None),
    }
}
