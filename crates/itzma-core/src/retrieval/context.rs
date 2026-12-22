//! What a search can return around its hits so a prompt can be built from
//! them: each matched chunk's neighbours, the parent document's record, the
//! pieces of one parent merged into ordered windows, all within a budget and
//! nothing the request's filter excludes.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::get::Record;
use crate::document::ChunkIds;
use crate::namespace::Namespace;
use crate::scan::AttrColumns;

/// The widest window a request may ask for: neighbours on each side of a
/// matched chunk.
pub const MAX_CONTEXT_WINDOW: u32 = 32;

/// How a search's page is expanded into a context: which neighbours
/// of each matched chunk come back, where the parent document's record is
/// read from, how much may be returned and what each record carries.
///
/// A namespace with no [`ChunkIds`](crate::ChunkIds) convention has no
/// neighbours to find: every hit is then its own parent context with one
/// chunk, and the request is still valid.
///
/// # Examples
///
/// ```
/// use itzma_core::{Budget, ContextAssembly, ParentSource};
///
/// let assembly = ContextAssembly::new(1)
///     .parents(ParentSource::SameNamespace)
///     .budget(Budget::new().max_bytes(8_000));
/// assert_eq!(assembly.window, 1);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ContextAssembly {
    /// Neighbours taken on each side of a matched chunk, at most
    /// [`MAX_CONTEXT_WINDOW`]. 0 returns the matches alone, grouped by
    /// parent.
    pub window: u32,
    /// Where each parent's own record comes from.
    #[serde(default)]
    pub parents: ParentSource,
    /// The most that may come back, filled in a fixed order. `None` is no
    /// bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    /// What each chunk and parent record carries.
    #[serde(default)]
    pub hydrate: ContextHydrate,
    /// The namespace [`ParentSource::Namespace`] reads parents from. Not
    /// part of the serialized request: a request deserialized with that
    /// source and no handle is refused.
    #[serde(skip)]
    pub parent_namespace: Option<ParentHandle>,
}

impl ContextAssembly {
    /// A window of `window` neighbours on each side, no parents, no budget,
    /// every attribute and the payload, no vectors.
    #[must_use]
    pub fn new(window: u32) -> Self {
        Self {
            window,
            parents: ParentSource::None,
            budget: None,
            hydrate: ContextHydrate::default(),
            parent_namespace: None,
        }
    }

    /// Set [`parents`](Self::parents).
    #[must_use]
    pub fn parents(mut self, parents: ParentSource) -> Self {
        self.parents = parents;
        self
    }

    /// Read parents from `namespace`, a namespace of their own, at a snapshot
    /// taken in the same request.
    #[must_use]
    pub fn parents_in(mut self, namespace: Arc<Namespace>) -> Self {
        self.parents = ParentSource::Namespace;
        self.parent_namespace = Some(ParentHandle(namespace));
        self
    }

    /// Set [`budget`](Self::budget).
    #[must_use]
    pub fn budget(mut self, budget: Budget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Set [`hydrate`](Self::hydrate).
    #[must_use]
    pub fn hydrate(mut self, hydrate: ContextHydrate) -> Self {
        self.hydrate = hydrate;
        self
    }
}

/// A handle to the namespace parents are read from, comparable by identity.
#[derive(Clone)]
pub struct ParentHandle(pub(crate) Arc<Namespace>);

impl std::fmt::Debug for ParentHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ParentHandle({})", self.0.id())
    }
}

impl PartialEq for ParentHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Where a chunk's parent document is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ParentSource {
    /// No parent records: only the chunks.
    #[default]
    None,
    /// The parent is a record of this namespace whose id is the chunk id's
    /// prefix.
    SameNamespace,
    /// The parent is a record of another namespace, the one given to
    /// [`ContextAssembly::parents_in`]. It needs a handle, which is not part of the
    /// request's JSON.
    Namespace,
}

/// How much a context may hold, counted over the chunks placed.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Budget {
    /// The most payload bytes, summed over the placed chunks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
    /// The most units, summed over a `number` attribute the application
    /// stored at write time (token counts, say; Itzma has no tokenizer). A
    /// chunk with no value counts 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_units: Option<UnitBudget>,
}

impl Budget {
    /// No bound yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`max_bytes`](Self::max_bytes).
    #[must_use]
    pub fn max_bytes(mut self, bytes: u64) -> Self {
        self.max_bytes = Some(bytes);
        self
    }

    /// Set [`max_units`](Self::max_units): at most `max` of the sum of
    /// `field`.
    #[must_use]
    pub fn max_units(mut self, field: impl Into<String>, max: u64) -> Self {
        self.max_units = Some(UnitBudget {
            field: field.into(),
            max,
        });
        self
    }
}

/// A bound on the sum of one `number` attribute over the placed chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct UnitBudget {
    /// A declared `number` attribute.
    pub field: String,
    /// The most the placed chunks may sum to.
    pub max: u64,
}

/// What each chunk and parent record of a context carries (the projection
/// of [`GetOptions`](crate::GetOptions)).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct ContextHydrate {
    /// Which attributes come back. Every one by default.
    pub attrs: AttrColumns,
    /// The payload. On by default: chunk text is what a context is for.
    pub payload: bool,
    /// The dense vector. Off by default.
    pub vectors: bool,
}

impl Default for ContextHydrate {
    fn default() -> Self {
        Self {
            attrs: AttrColumns::All,
            payload: true,
            vectors: false,
        }
    }
}

/// Where a chunk stood on the page that matched it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Evidence {
    /// Its place on the page, from 1.
    pub rank: u32,
    /// The score the page gave it.
    pub score: f32,
}

/// One chunk of a context: a hit (it has [`evidence`](Self::evidence)) or a
/// neighbour that was added around one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ContextChunk {
    /// The record's id.
    pub id: String,
    /// Its place in its parent. A hit that is not a chunk of any parent has
    /// position 0.
    pub position: u32,
    /// Set for a chunk the search matched; none for a neighbour.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Evidence>,
    /// Its attributes, as [`ContextHydrate::attrs`] asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attrs: Option<Value>,
    /// Its vector, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<Vec<f32>>,
    /// Its payload, when asked for and it has one.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::document::payload_serde"
    )]
    pub payload: Option<Bytes>,
}

/// A run of adjacent chunks of one parent, in position order. A chunk the
/// request's filter excludes, one that does not exist and one the budget left
/// out each end a window and leave no marker where they were.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Window {
    /// The position of the first chunk.
    pub first: u32,
    /// The position of the last chunk.
    pub last: u32,
    /// The chunks, by position.
    pub chunks: Vec<ContextChunk>,
}

/// Everything returned for one parent document: its record (when parents are
/// read and it is eligible) and the windows of its chunks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ParentContext {
    /// The parent's id: the chunk ids' prefix, or the hit's own id when it is
    /// not a chunk.
    pub parent_id: String,
    /// The parent's record, when [`ParentSource`] reads one and the request's
    /// filter lets it through.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<Record>,
    /// The best rank on the page among this parent's hits.
    pub best_rank: u32,
    /// The windows, by position.
    pub windows: Vec<Window>,
}

// What follows is pure: no storage, no clock. `plan` decides which records a
// context wants, the caller fetches and filters them, and `assemble` decides
// which of those fit and what windows they make.

/// A hit on the page, as the planner sees it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PageHit {
    pub(crate) id: String,
    /// Its place on the page, from 1.
    pub(crate) rank: u32,
    pub(crate) score: f32,
}

/// What a context wants around one parent's hits.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParentPlan {
    pub(crate) parent_id: String,
    /// The best rank among this parent's hits.
    pub(crate) best_rank: u32,
    /// Whether the parent's records are chunks by the namespace's id
    /// convention. A hit that is not a chunk is its own parent with one
    /// chunk at position 0 and nothing around it.
    pub(crate) chunked: bool,
    /// The matched positions, with the id of the hit and its evidence.
    pub(crate) matched: BTreeMap<u32, (String, Evidence)>,
    /// The positions wanted, as inclusive ranges that neither overlap nor
    /// touch, in order. Each matched position is inside one.
    pub(crate) ranges: Vec<(u32, u32)>,
}

/// Every parent a page touches, by the best rank among its hits.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Plan {
    pub(crate) parents: Vec<ParentPlan>,
}

/// Group the page's hits by parent, expand each matched chunk to
/// `[p - window, p + window]` (clamped to the positions the convention can
/// write) and merge ranges of one parent that overlap or touch.
///
/// `chunks` is the namespace's convention; without one every hit is its own
/// parent. The page is in rank order, so parents come out by best rank.
pub(crate) fn plan(page: &[PageHit], chunks: Option<&ChunkIds>, window: u32) -> Plan {
    let mut parents: Vec<ParentPlan> = Vec::new();
    let mut by_parent: HashMap<&str, usize> = HashMap::new();
    for hit in page {
        let evidence = Evidence {
            rank: hit.rank,
            score: hit.score,
        };
        match chunks.and_then(|c| c.split(&hit.id).map(|split| (c, split))) {
            Some((convention, (parent, position))) => {
                let at = *by_parent.entry(parent).or_insert_with(|| {
                    parents.push(ParentPlan {
                        parent_id: parent.to_owned(),
                        best_rank: hit.rank,
                        chunked: true,
                        matched: BTreeMap::new(),
                        ranges: Vec::new(),
                    });
                    parents.len() - 1
                });
                let plan = &mut parents[at];
                plan.best_rank = plan.best_rank.min(hit.rank);
                plan.matched.insert(position, (hit.id.clone(), evidence));
                let last = max_position(convention);
                plan.ranges.push((
                    position.saturating_sub(window),
                    position.saturating_add(window).min(last),
                ));
            }
            None => parents.push(ParentPlan {
                parent_id: hit.id.clone(),
                best_rank: hit.rank,
                chunked: false,
                matched: BTreeMap::from([(0, (hit.id.clone(), evidence))]),
                ranges: vec![(0, 0)],
            }),
        }
    }
    for parent in &mut parents {
        parent.ranges = merge_ranges(std::mem::take(&mut parent.ranges));
    }
    parents.sort_by_key(|parent| parent.best_rank);
    Plan { parents }
}

/// The largest position a convention can write: `10^width - 1`.
fn max_position(chunks: &ChunkIds) -> u32 {
    10u32.saturating_pow(u32::from(chunks.width)) - 1
}

/// Sort inclusive ranges and join those that overlap or touch.
fn merge_ranges(mut ranges: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for (first, last) in ranges {
        match merged.last_mut() {
            Some((_, end)) if first <= end.saturating_add(1) => *end = (*end).max(last),
            _ => merged.push((first, last)),
        }
    }
    merged
}

/// The ids to fetch to build the context: every wanted position that is not
/// already a hit on the page, parents in order, positions ascending.
pub(crate) fn wanted_ids(plan: &Plan, chunks: Option<&ChunkIds>) -> Vec<String> {
    let Some(chunks) = chunks else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    for parent in plan.parents.iter().filter(|p| p.chunked) {
        for &(first, last) in &parent.ranges {
            for position in first..=last {
                if !parent.matched.contains_key(&position) {
                    ids.extend(chunks.id(&parent.parent_id, position));
                }
            }
        }
    }
    ids
}

/// Why a chunk is not in the context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dropped {
    /// The request's filter excludes it.
    Restricted,
    /// No live record has that id in the snapshot.
    Missing,
    /// It would have gone over the budget.
    OverBudget,
}

/// A chunk the caller fetched, with what it counts toward the budget.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ChunkInfo {
    /// The chunk as it would be returned, without evidence.
    pub(crate) chunk: ContextChunk,
    /// Payload bytes, counted by `max_bytes`.
    pub(crate) bytes: u64,
    /// The `number` attribute `max_units` sums; 0 for none, a negative value
    /// or NaN.
    pub(crate) units: f64,
}

/// What the caller found for a wanted id.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Fetched {
    /// A live record that passes the request's filter.
    Admitted(ChunkInfo),
    /// A live record the filter excludes.
    Restricted,
    /// No live record.
    Missing,
}

/// The limits of a [`Budget`], with units as a number.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Limits {
    pub(crate) bytes: Option<u64>,
    pub(crate) units: Option<f64>,
}

impl Budget {
    /// The limits to fill against.
    pub(crate) fn limits(&self) -> Limits {
        Limits {
            bytes: self.max_bytes,
            units: self.max_units.as_ref().map(|units| units.max as f64),
        }
    }
}

/// One parent's windows, without its record.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AssembledParent {
    pub(crate) parent_id: String,
    /// Whether the parent's chunks follow the id convention, so the parent
    /// has a record of its own to read; false for a hit that is no chunk.
    pub(crate) chunked: bool,
    pub(crate) best_rank: u32,
    pub(crate) windows: Vec<Window>,
}

/// What [`assemble`] decided.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Assembled {
    /// Parents by best rank; a parent none of whose chunks fit is left out.
    pub(crate) parents: Vec<AssembledParent>,
    /// How many chunks were placed.
    pub(crate) placed: usize,
    /// Every wanted chunk that is not in the context, with why, in the order
    /// it was decided.
    pub(crate) dropped: Vec<(String, Dropped)>,
}

/// A chunk waiting for the budget: where it sits and what it counts.
struct Slot<'a> {
    parent: usize,
    position: u32,
    id: &'a str,
}

/// Place what fits and cut the windows.
///
/// The fill order is fixed: matched chunks by page rank (all parents), then
/// neighbours nearest a match first, parents in rank order, positions
/// breaking ties. A chunk that would go over the budget is skipped whole,
/// never cut, and filling goes on with the rest. A chunk that is restricted,
/// missing or skipped ends the window it was in and leaves no marker, so
/// nothing in the output says it exists. Windows are rebuilt from what was
/// placed: runs of consecutive positions.
pub(crate) fn assemble(
    plan: &Plan,
    chunks: Option<&ChunkIds>,
    fetched: &HashMap<String, Fetched>,
    limits: Limits,
) -> Assembled {
    let mut order: Vec<(u64, Slot<'_>)> = Vec::new();
    for (at, parent) in plan.parents.iter().enumerate() {
        for (&position, (id, evidence)) in &parent.matched {
            // Matches go first, by page rank; a neighbour's key is above
            // every rank.
            order.push((
                u64::from(evidence.rank),
                Slot {
                    parent: at,
                    position,
                    id,
                },
            ));
        }
    }
    order.sort_by_key(|(rank, slot)| (*rank, slot.parent, slot.position));
    let mut neighbours: Vec<(u32, Slot<'_>, String)> = Vec::new();
    if let Some(chunks) = chunks {
        for (at, parent) in plan.parents.iter().enumerate().filter(|(_, p)| p.chunked) {
            for &(first, last) in &parent.ranges {
                for position in first..=last {
                    if parent.matched.contains_key(&position) {
                        continue;
                    }
                    let Some(id) = chunks.id(&parent.parent_id, position) else {
                        continue;
                    };
                    neighbours.push((
                        distance_to_a_match(parent, position),
                        Slot {
                            parent: at,
                            position,
                            id: "",
                        },
                        id,
                    ));
                }
            }
        }
    }
    neighbours.sort_by_key(|(distance, slot, _)| (*distance, slot.parent, slot.position));

    let mut placed: Vec<BTreeMap<u32, ContextChunk>> = vec![BTreeMap::new(); plan.parents.len()];
    let mut dropped = Vec::new();
    let (mut bytes, mut units) = (0u64, 0f64);
    let mut offer = |slot: &Slot<'_>, id: &str, evidence: Option<Evidence>| {
        let info = match fetched.get(id) {
            Some(Fetched::Admitted(info)) => info,
            Some(Fetched::Restricted) => {
                dropped.push((id.to_owned(), Dropped::Restricted));
                return;
            }
            Some(Fetched::Missing) | None => {
                dropped.push((id.to_owned(), Dropped::Missing));
                return;
            }
        };
        let fits_bytes = limits
            .bytes
            .is_none_or(|max| bytes.checked_add(info.bytes).is_some_and(|sum| sum <= max));
        let fits_units = limits.units.is_none_or(|max| units + info.units <= max);
        if !(fits_bytes && fits_units) {
            dropped.push((id.to_owned(), Dropped::OverBudget));
            return;
        }
        bytes += info.bytes;
        units += info.units;
        let mut chunk = info.chunk.clone();
        chunk.evidence = evidence;
        chunk.position = slot.position;
        placed[slot.parent].insert(slot.position, chunk);
    };
    for (_, slot) in &order {
        let evidence = plan.parents[slot.parent].matched[&slot.position].1;
        offer(slot, slot.id, Some(evidence));
    }
    for (_, slot, id) in &neighbours {
        offer(slot, id, None);
    }

    let mut count = 0;
    let parents = plan
        .parents
        .iter()
        .zip(placed)
        .filter(|(_, chunks)| !chunks.is_empty())
        .map(|(parent, chunks)| {
            count += chunks.len();
            AssembledParent {
                parent_id: parent.parent_id.clone(),
                chunked: parent.chunked,
                best_rank: parent.best_rank,
                windows: windows_of(chunks),
            }
        })
        .collect();
    Assembled {
        parents,
        placed: count,
        dropped,
    }
}

/// How far `position` is from the nearest matched position of `parent`.
fn distance_to_a_match(parent: &ParentPlan, position: u32) -> u32 {
    let below = parent
        .matched
        .range(..=position)
        .next_back()
        .map(|(&p, _)| position - p);
    let above = parent
        .matched
        .range(position..)
        .next()
        .map(|(&p, _)| p - position);
    match (below, above) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => u32::MAX,
    }
}

/// Cut placed chunks into windows: runs of consecutive positions.
fn windows_of(chunks: BTreeMap<u32, ContextChunk>) -> Vec<Window> {
    let mut windows: Vec<Window> = Vec::new();
    for (position, chunk) in chunks {
        match windows.last_mut() {
            Some(window) if window.last.checked_add(1) == Some(position) => {
                window.last = position;
                window.chunks.push(chunk);
            }
            _ => windows.push(Window {
                first: position,
                last: position,
                chunks: vec![chunk],
            }),
        }
    }
    windows
}

/// What one attempt built for a request's context.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Built {
    /// The context, one entry per parent that has a chunk placed.
    pub(crate) parents: Vec<ParentContext>,
    /// The parents namespace's state, when parents came from another one.
    pub(crate) parent_snapshot: Option<super::request::Snapshot>,
    /// The chunks placed, and every wanted chunk that was not, with why.
    pub(crate) placed: usize,
    pub(crate) dropped: Vec<(String, Dropped)>,
}

/// The number a `number` attribute holds, counted toward a unit budget: 0
/// for none, a value that is not a number, a negative one or NaN.
pub(crate) fn units_of(attrs: Option<&Value>, field: &str) -> f64 {
    attrs
        .and_then(|attrs| attrs.get(field))
        .and_then(Value::as_f64)
        .filter(|units| *units > 0.0)
        .unwrap_or(0.0)
}

/// A fetched record as a chunk, with what it counts toward the budget. The
/// record was read with every attribute the filter and the budget need; the
/// chunk carries what `hydrate` asks for. Its payload is counted even when
/// it is not returned.
pub(crate) fn chunk_info(
    record: Record,
    hydrate: &ContextHydrate,
    units_field: Option<&str>,
) -> ChunkInfo {
    let bytes = record
        .payload
        .as_ref()
        .map_or(0, |payload| payload.len() as u64);
    let units = units_field.map_or(0.0, |field| units_of(record.attrs.as_ref(), field));
    ChunkInfo {
        chunk: ContextChunk {
            id: record.id,
            position: 0,
            evidence: None,
            attrs: crate::scan::batch::project(record.attrs, &hydrate.attrs),
            vector: record.vector.filter(|_| hydrate.vectors),
            payload: record.payload.filter(|_| hydrate.payload),
        },
        bytes,
        units,
    }
}

/// A parent's record as returned: only what `hydrate` asks for.
pub(crate) fn parent_record(mut record: Record, hydrate: &ContextHydrate) -> Record {
    record.attrs = crate::scan::batch::project(record.attrs, &hydrate.attrs);
    record.vector = record.vector.filter(|_| hydrate.vectors);
    record.payload = record.payload.filter(|_| hydrate.payload);
    record
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: ChunkIds = ChunkIds::new('#', 4);

    fn hit(id: &str, rank: u32) -> PageHit {
        PageHit {
            id: id.into(),
            rank,
            score: -(rank as f32),
        }
    }

    fn info(id: &str, bytes: u64) -> Fetched {
        Fetched::Admitted(ChunkInfo {
            chunk: ContextChunk {
                id: id.into(),
                position: 0,
                evidence: None,
                attrs: None,
                vector: None,
                payload: Some(Bytes::from(vec![7u8; bytes as usize])),
            },
            bytes,
            units: 0.0,
        })
    }

    /// Every id the plan wants or matched, admitted at `bytes` each.
    fn all_admitted(plan: &Plan, bytes: u64) -> HashMap<String, Fetched> {
        let mut map = HashMap::new();
        for id in wanted_ids(plan, Some(&IDS)) {
            map.insert(id.clone(), info(&id, bytes));
        }
        for parent in &plan.parents {
            for (id, _) in parent.matched.values() {
                map.insert(id.clone(), info(id, bytes));
            }
        }
        map
    }

    fn ids_of(assembled: &Assembled) -> Vec<Vec<Vec<String>>> {
        assembled
            .parents
            .iter()
            .map(|p| {
                p.windows
                    .iter()
                    .map(|w| w.chunks.iter().map(|c| c.id.clone()).collect())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn the_adr_fixture_hits_4_and_6_give_one_window_3_to_7() {
        let page = [hit("doc-17#0004", 2), hit("doc-17#0006", 5)];
        let plan = plan(&page, Some(&IDS), 1);
        assert_eq!(plan.parents.len(), 1);
        assert_eq!(plan.parents[0].ranges, [(3, 7)]);
        assert_eq!(plan.parents[0].best_rank, 2);
        assert_eq!(
            wanted_ids(&plan, Some(&IDS)),
            ["doc-17#0003", "doc-17#0005", "doc-17#0007"]
        );
        let got = assemble(
            &plan,
            Some(&IDS),
            &all_admitted(&plan, 10),
            Limits::default(),
        );
        let window = &got.parents[0].windows;
        assert_eq!(window.len(), 1);
        assert_eq!((window[0].first, window[0].last), (3, 7));
        let positions: Vec<u32> = window[0].chunks.iter().map(|c| c.position).collect();
        assert_eq!(positions, [3, 4, 5, 6, 7]);
        let evidence: Vec<Option<Evidence>> = window[0].chunks.iter().map(|c| c.evidence).collect();
        assert_eq!(evidence[0], None);
        assert_eq!(evidence[1].map(|e| e.rank), Some(2));
        assert_eq!(evidence[2], None);
        assert_eq!(evidence[3].map(|e| e.rank), Some(5));
        assert_eq!(evidence[4], None);
        assert_eq!(got.placed, 5);
        assert!(got.dropped.is_empty());
    }

    #[test]
    fn touching_ranges_merge_and_a_gap_does_not() {
        let touching = plan(&[hit("p#0004", 1), hit("p#0007", 2)], Some(&IDS), 1);
        assert_eq!(touching.parents[0].ranges, [(3, 8)]);
        let apart = plan(&[hit("p#0004", 1), hit("p#0008", 2)], Some(&IDS), 1);
        assert_eq!(apart.parents[0].ranges, [(3, 5), (7, 9)]);
        // Overlapping, and out of order on the page.
        let overlapping = plan(&[hit("p#0009", 1), hit("p#0007", 2)], Some(&IDS), 2);
        assert_eq!(overlapping.parents[0].ranges, [(5, 11)]);
    }

    #[test]
    fn window_zero_returns_the_matches_grouped_by_parent() {
        let page = [hit("a#0001", 1), hit("b#0001", 2), hit("a#0003", 3)];
        let plan = plan(&page, Some(&IDS), 0);
        assert!(wanted_ids(&plan, Some(&IDS)).is_empty());
        let got = assemble(
            &plan,
            Some(&IDS),
            &all_admitted(&plan, 1),
            Limits::default(),
        );
        assert_eq!(
            ids_of(&got),
            vec![
                vec![vec!["a#0001".to_owned()], vec!["a#0003".to_owned()]],
                vec![vec!["b#0001".to_owned()]],
            ]
        );
    }

    #[test]
    fn positions_clamp_at_zero_and_at_the_most_the_convention_can_write() {
        let low = plan(&[hit("p#0000", 1)], Some(&IDS), 2);
        assert_eq!(low.parents[0].ranges, [(0, 2)]);
        let high = plan(&[hit("p#9999", 1)], Some(&IDS), 3);
        assert_eq!(high.parents[0].ranges, [(9996, 9999)]);
        assert_eq!(
            wanted_ids(&high, Some(&IDS)),
            ["p#9996", "p#9997", "p#9998"]
        );
        let wide = ChunkIds::new('#', 9);
        let top = plan(&[hit("p#999999999", 1)], Some(&wide), 32);
        assert_eq!(top.parents[0].ranges, [(999_999_967, 999_999_999)]);
        let narrow = ChunkIds::new('#', 1);
        let one_digit = plan(&[hit("p#9", 1)], Some(&narrow), 5);
        assert_eq!(one_digit.parents[0].ranges, [(4, 9)]);
    }

    #[test]
    fn parents_are_ordered_by_best_rank_and_a_hit_that_is_not_a_chunk_is_its_own() {
        let page = [
            hit("lone-record", 1),
            hit("doc-a#0001", 2),
            hit("doc-b#0001", 3),
            hit("doc-a#0009", 4),
        ];
        let plan = plan(&page, Some(&IDS), 1);
        let order: Vec<(&str, u32, bool)> = plan
            .parents
            .iter()
            .map(|p| (p.parent_id.as_str(), p.best_rank, p.chunked))
            .collect();
        assert_eq!(
            order,
            [
                ("lone-record", 1, false),
                ("doc-a", 2, true),
                ("doc-b", 3, true)
            ]
        );
        // A single record gets nothing around it.
        assert_eq!(plan.parents[0].ranges, [(0, 0)]);
        assert!(
            !wanted_ids(&plan, Some(&IDS))
                .iter()
                .any(|id| id.contains("lone"))
        );
        // Without a convention every hit is alone, even one that looks like a chunk.
        let flat = super::plan(&page, None, 3);
        assert_eq!(flat.parents.len(), 4);
        assert!(flat.parents.iter().all(|p| !p.chunked));
        assert!(wanted_ids(&flat, None).is_empty());
    }

    #[test]
    fn a_restricted_neighbour_splits_the_window_and_leaves_no_marker() {
        let page = [hit("doc-17#0004", 1), hit("doc-17#0006", 2)];
        let plan = plan(&page, Some(&IDS), 1);
        let mut fetched = all_admitted(&plan, 10);
        fetched.insert("doc-17#0005".into(), Fetched::Restricted);
        let got = assemble(&plan, Some(&IDS), &fetched, Limits::default());
        let windows = &got.parents[0].windows;
        assert_eq!(
            windows
                .iter()
                .map(|w| (w.first, w.last))
                .collect::<Vec<_>>(),
            [(3, 4), (6, 7)]
        );
        // Nothing the caller returns says chunk 5 exists.
        let text = serde_json::to_string(&got.parents[0].windows).unwrap();
        assert!(
            !text.contains("0005") && !text.contains("\"position\":5"),
            "{text}"
        );
        assert_eq!(
            got.dropped,
            [("doc-17#0005".to_owned(), Dropped::Restricted)]
        );
    }

    #[test]
    fn a_missing_neighbour_splits_the_same_way() {
        let page = [hit("doc-17#0004", 1)];
        let plan = plan(&page, Some(&IDS), 1);
        let mut fetched = all_admitted(&plan, 10);
        fetched.remove("doc-17#0003");
        fetched.insert("doc-17#0005".into(), Fetched::Missing);
        let got = assemble(&plan, Some(&IDS), &fetched, Limits::default());
        assert_eq!(ids_of(&got), vec![vec![vec!["doc-17#0004".to_owned()]]]);
        assert!(got.dropped.iter().all(|(_, why)| *why == Dropped::Missing));
        assert_eq!(got.dropped.len(), 2);
    }

    #[test]
    fn a_match_that_was_not_fetched_is_dropped_never_a_panic() {
        let plan = plan(&[hit("p#0001", 1)], Some(&IDS), 0);
        let got = assemble(&plan, Some(&IDS), &HashMap::new(), Limits::default());
        assert!(got.parents.is_empty());
        assert_eq!(got.dropped, [("p#0001".to_owned(), Dropped::Missing)]);
    }

    /// Four parents, one match each at position 5, window 1, 10 bytes a chunk.
    fn four_parents() -> Plan {
        plan(
            &[
                hit("a#0005", 1),
                hit("b#0005", 2),
                hit("c#0005", 3),
                hit("d#0005", 4),
            ],
            Some(&IDS),
            1,
        )
    }

    fn placed_ids(got: &Assembled) -> Vec<String> {
        let mut ids: Vec<String> = got
            .parents
            .iter()
            .flat_map(|p| {
                p.windows
                    .iter()
                    .flat_map(|w| w.chunks.iter().map(|c| c.id.clone()))
            })
            .collect();
        ids.sort();
        ids
    }

    #[test]
    fn the_budget_fills_matches_first_then_neighbours_nearest_first_parents_in_rank_order() {
        let plan = four_parents();
        let fetched = all_admitted(&plan, 10);
        let limits = |bytes| Limits {
            bytes: Some(bytes),
            units: None,
        };
        // Room for the four matches and three neighbours: a's two (positions
        // 4 and 6), then b's first.
        let got = assemble(&plan, Some(&IDS), &fetched, limits(70));
        assert_eq!(
            placed_ids(&got),
            [
                "a#0004", "a#0005", "a#0006", "b#0004", "b#0005", "c#0005", "d#0005"
            ]
        );
        // Room for the matches only.
        let got = assemble(&plan, Some(&IDS), &fetched, limits(40));
        assert_eq!(placed_ids(&got), ["a#0005", "b#0005", "c#0005", "d#0005"]);
        // Room for three matches: the best ranked.
        let got = assemble(&plan, Some(&IDS), &fetched, limits(30));
        assert_eq!(placed_ids(&got), ["a#0005", "b#0005", "c#0005"]);
        assert!(
            got.dropped
                .iter()
                .any(|(id, why)| id == "d#0005" && *why == Dropped::OverBudget)
        );
        // The plain budget is exact: 10 bytes a chunk, 9 is one less than one.
        let got = assemble(&plan, Some(&IDS), &fetched, limits(9));
        assert!(got.parents.is_empty() && got.placed == 0);
    }

    #[test]
    fn a_chunk_over_the_budget_is_skipped_whole_and_smaller_ones_after_it_still_fit() {
        let plan = plan(&[hit("a#0005", 1)], Some(&IDS), 2);
        let mut fetched = all_admitted(&plan, 5);
        // The nearest neighbours are big; the farther ones are small.
        fetched.insert("a#0004".into(), info("a#0004", 100));
        fetched.insert("a#0006".into(), info("a#0006", 100));
        let got = assemble(
            &plan,
            Some(&IDS),
            &fetched,
            Limits {
                bytes: Some(20),
                units: None,
            },
        );
        // 4 and 6 are skipped whole, so 3 and 7 are islands: windows split.
        assert_eq!(
            ids_of(&got),
            vec![vec![
                vec!["a#0003".to_owned()],
                vec!["a#0005".to_owned()],
                vec!["a#0007".to_owned()],
            ]]
        );
        let skipped: Vec<&str> = got
            .dropped
            .iter()
            .filter(|(_, why)| *why == Dropped::OverBudget)
            .map(|(id, _)| id.as_str())
            .collect();
        assert_eq!(skipped, ["a#0004", "a#0006"]);
        // No chunk was cut: every placed payload is whole.
        assert!(
            got.parents[0]
                .windows
                .iter()
                .flat_map(|w| &w.chunks)
                .all(|c| c.payload.as_ref().map(Bytes::len) == Some(5))
        );
    }

    #[test]
    fn a_budget_that_fits_only_the_matches_returns_one_chunk_windows() {
        let plan = plan(&[hit("a#0004", 1), hit("a#0006", 2)], Some(&IDS), 1);
        let got = assemble(
            &plan,
            Some(&IDS),
            &all_admitted(&plan, 10),
            Limits {
                bytes: Some(20),
                units: None,
            },
        );
        assert_eq!(
            ids_of(&got),
            vec![vec![vec!["a#0004".to_owned()], vec!["a#0006".to_owned()]]]
        );
    }

    #[test]
    fn a_zero_budget_and_a_match_bigger_than_the_budget_place_nothing_and_say_so() {
        let plan = plan(&[hit("a#0004", 1)], Some(&IDS), 1);
        let fetched = all_admitted(&plan, 10);
        for bytes in [0, 9] {
            let got = assemble(
                &plan,
                Some(&IDS),
                &fetched,
                Limits {
                    bytes: Some(bytes),
                    units: None,
                },
            );
            assert!(got.parents.is_empty(), "{bytes}");
            assert_eq!(got.placed, 0);
            assert!(
                got.dropped
                    .contains(&("a#0004".to_owned(), Dropped::OverBudget))
            );
        }
    }

    fn info_with_units(id: &str, units: f64) -> Fetched {
        let Fetched::Admitted(info) = info(id, 1) else {
            unreachable!()
        };
        Fetched::Admitted(ChunkInfo { units, ..info })
    }

    #[test]
    fn units_are_summed_and_a_missing_value_counts_zero() {
        let plan = plan(&[hit("a#0005", 1)], Some(&IDS), 1);
        let mut fetched = all_admitted(&plan, 1);
        fetched.insert("a#0005".into(), info_with_units("a#0005", 6.0));
        fetched.insert("a#0004".into(), info_with_units("a#0004", 5.0));
        fetched.insert("a#0006".into(), info_with_units("a#0006", 0.0));
        let got = assemble(
            &plan,
            Some(&IDS),
            &fetched,
            Limits {
                bytes: None,
                units: Some(10.0),
            },
        );
        // 6 for the match, 5 more does not fit, the zero one does.
        assert_eq!(placed_ids(&got), ["a#0005", "a#0006"]);
    }

    /// xorshift64, so every run sees the same cases without a dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    /// A parent's windows: first position, last position and chunk ids.
    type Shape = Vec<(String, Vec<(u32, u32, Vec<String>)>)>;

    /// What the ADR says, written the slow way: positions in plain vectors,
    /// the fill order as one sort over a list of every candidate.
    fn naive(
        page: &[PageHit],
        window: u32,
        fetched: &HashMap<String, Fetched>,
        bytes_limit: Option<u64>,
    ) -> Shape {
        // Parents by first appearance on the page, which is by best rank.
        let mut names: Vec<String> = Vec::new();
        let mut hits: Vec<(usize, u32, u32)> = Vec::new(); // parent, position, rank
        for h in page {
            let (parent, position) = IDS.split(&h.id).unwrap();
            let pi = match names.iter().position(|n| n == parent) {
                Some(pi) => pi,
                None => {
                    names.push(parent.to_owned());
                    names.len() - 1
                }
            };
            hits.push((pi, position, h.rank));
        }
        // (phase, rank or distance, parent, position)
        let mut candidates: Vec<(u32, u32, usize, u32)> = Vec::new();
        for (pi, _) in names.iter().enumerate() {
            let mine: Vec<&(usize, u32, u32)> = hits.iter().filter(|h| h.0 == pi).collect();
            for position in 0..=9999u32 {
                let Some(near) = mine.iter().map(|h| h.1.abs_diff(position)).min() else {
                    continue;
                };
                if near > window {
                    continue;
                }
                match mine.iter().find(|h| h.1 == position) {
                    Some(h) => candidates.push((0, h.2, pi, position)),
                    None => candidates.push((1, near, pi, position)),
                }
            }
        }
        candidates.sort_unstable();
        let mut used = 0u64;
        let mut placed: Vec<Vec<u32>> = vec![Vec::new(); names.len()];
        for (_, _, pi, position) in candidates {
            let id = IDS.id(&names[pi], position).unwrap();
            let Some(Fetched::Admitted(info)) = fetched.get(&id) else {
                continue;
            };
            if bytes_limit.is_none_or(|m| used + info.bytes <= m) {
                used += info.bytes;
                placed[pi].push(position);
            }
        }
        names
            .iter()
            .zip(placed)
            .filter(|(_, p)| !p.is_empty())
            .map(|(name, mut positions)| {
                positions.sort_unstable();
                let mut windows: Vec<(u32, u32, Vec<String>)> = Vec::new();
                for p in positions {
                    let id = IDS.id(name, p).unwrap();
                    match windows.last_mut() {
                        Some(w) if w.1 + 1 == p => {
                            w.1 = p;
                            w.2.push(id);
                        }
                        _ => windows.push((p, p, vec![id])),
                    }
                }
                (name.clone(), windows)
            })
            .collect()
    }

    #[test]
    fn assemble_equals_a_naive_reference_on_random_pages() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for case in 0..400 {
            let parents = 1 + rng.below(4);
            let window = rng.below(4) as u32;
            let mut page: Vec<PageHit> = Vec::new();
            let mut used = std::collections::HashSet::new();
            for rank in 1..=(1 + rng.below(8)) {
                let id = format!("p{}#{:04}", rng.below(parents), rng.below(20));
                if used.insert(id.clone()) {
                    page.push(hit(&id, rank as u32));
                }
            }
            let plan_ = plan(&page, Some(&IDS), window);
            let mut fetched: HashMap<String, Fetched> = HashMap::new();
            let mut wanted = wanted_ids(&plan_, Some(&IDS));
            wanted.extend(page.iter().map(|h| h.id.clone()));
            for id in wanted {
                let size = 1 + rng.below(30);
                // A hit on the page is eligible by construction; a neighbour
                // may be restricted or missing.
                let entry = match rng.below(6) {
                    0 if !page.iter().any(|h| h.id == id) => Fetched::Restricted,
                    1 if !page.iter().any(|h| h.id == id) => Fetched::Missing,
                    _ => info(&id, size),
                };
                fetched.insert(id, entry);
            }
            let limit = (rng.below(3) != 0).then(|| rng.below(200));
            let got = assemble(
                &plan_,
                Some(&IDS),
                &fetched,
                Limits {
                    bytes: limit,
                    units: None,
                },
            );
            let got: Shape = got
                .parents
                .iter()
                .map(|p| {
                    (
                        p.parent_id.clone(),
                        p.windows
                            .iter()
                            .map(|w| {
                                (
                                    w.first,
                                    w.last,
                                    w.chunks.iter().map(|c| c.id.clone()).collect(),
                                )
                            })
                            .collect(),
                    )
                })
                .collect();
            let want = naive(&page, window, &fetched, limit);
            assert_eq!(
                got, want,
                "case {case}: page {page:?} window {window} limit {limit:?}"
            );
        }
    }
}
