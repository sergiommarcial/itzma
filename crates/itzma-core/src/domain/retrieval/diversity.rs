//! What a search does to keep a page from being right record by record and
//! poor as a whole: a cap per group, content fingerprints, MMR, and the
//! bounded expansion that fills a page those leave short.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::request::SearchHit;
use crate::document::Metric;

/// The `lambda` of MMR when a request names none: how much relevance counts
/// against similarity to what is already picked. An engine constant,
/// versioned with the release and covered by the golden test.
pub const DEFAULT_MMR_LAMBDA: f32 = 0.7;

/// The rounds of expansion a request gets when it names none.
pub const DEFAULT_EXPANSION_ROUNDS: usize = 3;

/// The deepest a source goes through expansion when a request names none.
pub const DEFAULT_EXPANSION_CANDIDATES: usize = 1_000;

/// How a page is kept diverse. Every part is optional; an empty
/// `Diversity` changes nothing but still allows expansion bounds to be
/// stated.
///
/// Candidates come from the sources' lists, so a cap or a fingerprint can
/// only choose among the records the sources returned. When that leaves the
/// page short, the sources are extended in rounds; the result is what the
/// same request returns with each source's depth set to where expansion
/// stopped.
///
/// # Examples
///
/// ```
/// use itzma_core::{Diversity, GroupBy};
///
/// let diversity = Diversity::new().group_by(GroupBy::new("supplier", 1));
/// assert_eq!(diversity.expansion.max_rounds, 3);
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Diversity {
    /// At most `cap` hits per value of a field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_by: Option<GroupBy>,
    /// Records that are the same content count once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<Fingerprint>,
    /// Order the page by relevance minus similarity to what is picked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmr: Option<Mmr>,
    /// How far the sources are extended when the page comes up short.
    #[serde(default)]
    pub expansion: Expansion,
}

impl Diversity {
    /// No cap, no fingerprint, no MMR and the default expansion bounds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`group_by`](Self::group_by).
    #[must_use]
    pub fn group_by(mut self, group_by: GroupBy) -> Self {
        self.group_by = Some(group_by);
        self
    }

    /// Set [`fingerprint`](Self::fingerprint).
    #[must_use]
    pub fn fingerprint(mut self, fingerprint: Fingerprint) -> Self {
        self.fingerprint = Some(fingerprint);
        self
    }

    /// Set [`mmr`](Self::mmr).
    #[must_use]
    pub fn mmr(mut self, mmr: Mmr) -> Self {
        self.mmr = Some(mmr);
        self
    }

    /// Set [`expansion`](Self::expansion).
    #[must_use]
    pub fn expansion(mut self, expansion: Expansion) -> Self {
        self.expansion = expansion;
        self
    }
}

/// A cap per value of one attribute.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GroupBy {
    /// A `string`, `number` or `bool` attribute. A set type is refused, since
    /// a record in two groups makes a cap ambiguous.
    pub field: String,
    /// The most hits per group. At least 1.
    pub cap: usize,
    /// What a record with no value for the field is.
    #[serde(default)]
    pub missing: MissingGroup,
}

impl GroupBy {
    /// At most `cap` hits per value of `field`.
    #[must_use]
    pub fn new(field: impl Into<String>, cap: usize) -> Self {
        Self {
            field: field.into(),
            cap,
            missing: MissingGroup::Own,
        }
    }

    /// Set [`missing`](Self::missing).
    #[must_use]
    pub fn missing(mut self, missing: MissingGroup) -> Self {
        self.missing = missing;
        self
    }
}

/// How records with a missing or `null` group value are capped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MissingGroup {
    /// Each is a group of its own, so records without a supplier are not
    /// capped together.
    #[default]
    Own,
    /// All of them are one group.
    Shared,
}

/// What makes two candidates the same content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Fingerprint {
    /// Equal values of a `string` attribute the application fills with a
    /// content hash. The better ranked of two stays.
    Field(String),
    /// Exact vectors within `max_distance` (inclusive) under the
    /// namespace's metric. A candidate is compared with the hits already
    /// selected only.
    NearDuplicate {
        /// Finite and not negative.
        max_distance: f32,
    },
}

/// Maximal marginal relevance: each next hit maximizes
/// `lambda * relevance - (1 - lambda) * similarity to the selected`.
///
/// Relevance is the final score mapped to [0, 1] over the candidates;
/// similarity is cosine of the exact vectors mapped to [0, 1], whatever the
/// namespace's metric. A cap or a fingerprint constrains the choice.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Mmr {
    /// In [0, 1]; `None` is [`DEFAULT_MMR_LAMBDA`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f32>,
}

impl Mmr {
    /// MMR with the default lambda.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`lambda`](Self::lambda).
    #[must_use]
    pub fn lambda(mut self, lambda: Option<f32>) -> Self {
        self.lambda = lambda;
        self
    }
}

/// How far a short page extends its sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Expansion {
    /// The most rounds, each doubling every source's depth. 0 turns
    /// expansion off.
    pub max_rounds: usize,
    /// The most records a source is asked for, and the least `top_k` may be.
    pub max_candidates: usize,
}

impl Expansion {
    /// Up to `max_rounds` rounds, no source deeper than `max_candidates`.
    #[must_use]
    pub const fn new(max_rounds: usize, max_candidates: usize) -> Self {
        Self {
            max_rounds,
            max_candidates,
        }
    }
}

impl Default for Expansion {
    fn default() -> Self {
        Self::new(DEFAULT_EXPANSION_ROUNDS, DEFAULT_EXPANSION_CANDIDATES)
    }
}

/// The bound that stopped expansion before the page was full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Bound {
    /// [`Expansion::max_rounds`] rounds ran.
    Rounds,
    /// The next round would ask a source for more than
    /// [`Expansion::max_candidates`].
    Candidates,
}

/// How many candidates a returned group had in the window.
///
/// This counts the records the sources returned (up to the final depth),
/// not the records in the collection. "And 14 more from this supplier" needs
/// a facet over the whole collection, not this.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GroupCount {
    /// The group's value.
    pub group: serde_json::Value,
    /// Candidates in the window with that value.
    pub candidates: usize,
}

/// Why a candidate did not make the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dropped {
    /// Its group already held `cap` hits.
    GroupFull,
    /// Another hit already had its fingerprint or a near-identical vector.
    Duplicate,
}

/// The ranked candidates after pins, with the exact vectors of the ones MMR
/// and near-duplicates need.
pub(crate) struct Window<'a> {
    pub(crate) hits: &'a [SearchHit],
    /// Keyed by id; a candidate with no entry has similarity one half to
    /// everything and duplicates nothing.
    pub(crate) vectors: &'a HashMap<String, Vec<f32>>,
}

/// The page, how big each returned group was in the window, and what was
/// passed over.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Selection {
    pub(crate) hits: Vec<SearchHit>,
    pub(crate) group_counts: Vec<GroupCount>,
    /// In the order it was found out, each id once.
    pub(crate) dropped: Vec<(String, Dropped)>,
}

/// Whether choosing the page reads the candidates' vectors.
pub(crate) fn needs_vectors(diversity: &Diversity) -> bool {
    diversity.mmr.is_some()
        || matches!(
            diversity.fingerprint,
            Some(Fingerprint::NearDuplicate { .. })
        )
}

/// What a candidate is counted under.
struct Keys {
    /// `None` when the record has no group or each missing one is its own.
    group: Option<String>,
    /// The value to show on the hit; `None` when missing.
    shown: Option<Value>,
    print: Option<String>,
}

struct Candidate<'a> {
    hit: &'a SearchHit,
    keys: Keys,
    vector: Option<&'a [f32]>,
    relevance: f64,
    /// The highest similarity to a selected hit so far.
    nearest: Option<f64>,
    near_duplicate: bool,
    done: bool,
}

fn number_key(n: &serde_json::Number) -> String {
    let value = n.as_f64().unwrap_or(f64::NAN);
    let value = if value == 0.0 { 0.0 } else { value };
    format!("n{:016x}", value.to_bits())
}

fn keys_of(hit: &SearchHit, diversity: &Diversity) -> Keys {
    let attr = |field: &str| {
        hit.attrs
            .as_ref()
            .and_then(|attrs| attrs.get(field))
            .filter(|value| !value.is_null())
    };
    let (group, shown) = match &diversity.group_by {
        None => (None, None),
        Some(group_by) => match attr(&group_by.field) {
            Some(Value::Number(n)) => (Some(number_key(n)), Some(Value::Number(n.clone()))),
            Some(value) => (Some(value.to_string()), Some(value.clone())),
            None if group_by.missing == MissingGroup::Shared => (Some("missing".to_owned()), None),
            None => (None, None),
        },
    };
    let print = match &diversity.fingerprint {
        Some(Fingerprint::Field(field)) => attr(field).and_then(Value::as_str).map(str::to_owned),
        _ => None,
    };
    Keys {
        group,
        shown,
        print,
    }
}

/// Cosine similarity of two vectors mapped to [0, 1]; a zero vector is
/// one half from everything.
fn similarity(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.5;
    }
    let cosine = (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0);
    f64::midpoint(1.0, cosine)
}

/// The window's final scores mapped to [0, 1]: best 1, worst 0, all equal 1.
/// A candidate with no score (a lookup's) takes a place-based value, so the
/// order it came in still counts.
fn relevances(hits: &[SearchHit]) -> Vec<f64> {
    let scores: Vec<Option<f64>> = hits.iter().map(|h| h.score.map(f64::from)).collect();
    if scores.iter().any(Option::is_none) {
        let n = hits.len().max(1) as f64;
        return (0..hits.len()).map(|at| 1.0 - at as f64 / n).collect();
    }
    let finite = || scores.iter().flatten().copied().filter(|s| s.is_finite());
    let lo = finite().fold(f64::INFINITY, f64::min);
    let hi = finite().fold(f64::NEG_INFINITY, f64::max);
    scores
        .iter()
        .flatten()
        .map(|&s| {
            if s == f64::INFINITY {
                1.0
            } else if !s.is_finite() {
                0.0
            } else if hi > lo {
                (s - lo) / (hi - lo)
            } else {
                1.0
            }
        })
        .collect()
}

struct Chosen {
    per_group: HashMap<String, usize>,
    prints: HashSet<String>,
}

/// Choose the page from `window`, after the `pinned` hits that go first
///: greedy by rank, or by MMR's objective, skipping any candidate
/// whose group is full or whose fingerprint is taken.
pub(crate) fn select(
    window: &Window<'_>,
    pinned: &[SearchHit],
    diversity: &Diversity,
    metric: Metric,
    top_k: usize,
) -> Selection {
    let cap = diversity.group_by.as_ref().map_or(usize::MAX, |g| g.cap);
    let lambda = f64::from(
        diversity
            .mmr
            .map(|mmr| mmr.lambda.unwrap_or(DEFAULT_MMR_LAMBDA))
            .unwrap_or(1.0),
    );
    let relevance = relevances(window.hits);
    let mut candidates: Vec<Candidate<'_>> = window
        .hits
        .iter()
        .zip(&relevance)
        .map(|(hit, relevance)| Candidate {
            hit,
            keys: keys_of(hit, diversity),
            vector: window.vectors.get(&hit.id).map(Vec::as_slice),
            relevance: *relevance,
            nearest: None,
            near_duplicate: false,
            done: false,
        })
        .collect();
    let mut chosen = Chosen {
        per_group: HashMap::new(),
        prints: HashSet::new(),
    };
    let mut selection = Selection::default();
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut count_group = |keys: &Keys| {
        if let (Some(key), Some(_)) = (&keys.group, &keys.shown) {
            *counts.entry(key.clone()).or_insert(0) += 1;
        }
    };
    candidates.iter().for_each(|c| count_group(&c.keys));
    let take = |hit: &SearchHit,
                keys: &Keys,
                vector: Option<&[f32]>,
                candidates: &mut [Candidate<'_>],
                chosen: &mut Chosen| {
        if let Some(key) = &keys.group {
            *chosen.per_group.entry(key.clone()).or_insert(0) += 1;
        }
        if let Some(print) = &keys.print {
            chosen.prints.insert(print.clone());
        }
        for other in candidates
            .iter_mut()
            .filter(|c| !c.done && c.hit.id != hit.id)
        {
            if diversity.mmr.is_some() {
                // No vector on either side is no information: half similar.
                let sim = match (other.vector, vector) {
                    (Some(theirs), Some(mine)) => similarity(theirs, mine),
                    _ => 0.5,
                };
                other.nearest = Some(other.nearest.map_or(sim, |n| n.max(sim)));
            }
            if let (Some(theirs), Some(mine), Some(Fingerprint::NearDuplicate { max_distance })) =
                (other.vector, vector, &diversity.fingerprint)
            {
                if crate::dense::distance(metric, theirs, mine) <= *max_distance {
                    other.near_duplicate = true;
                }
            }
        }
    };
    let mut page: Vec<SearchHit> = Vec::with_capacity(top_k);
    let mut page_groups: Vec<Option<String>> = Vec::with_capacity(top_k);
    for pin in pinned.iter().take(top_k) {
        let keys = keys_of(pin, diversity);
        count_group(&keys);
        take(
            pin,
            &keys,
            window.vectors.get(&pin.id).map(Vec::as_slice),
            &mut candidates,
            &mut chosen,
        );
        let mut hit = pin.clone();
        hit.group = keys.shown;
        page_groups.push(keys.group);
        page.push(hit);
    }
    while page.len() < top_k {
        let mut best: Option<usize> = None;
        for at in 0..candidates.len() {
            if candidates[at].done {
                continue;
            }
            let c = &candidates[at];
            let blocked = if c
                .keys
                .group
                .as_ref()
                .is_some_and(|k| chosen.per_group.get(k).copied().unwrap_or(0) >= cap)
            {
                Some(Dropped::GroupFull)
            } else if c.near_duplicate
                || c.keys
                    .print
                    .as_ref()
                    .is_some_and(|p| chosen.prints.contains(p))
            {
                Some(Dropped::Duplicate)
            } else {
                None
            };
            if let Some(reason) = blocked {
                candidates[at].done = true;
                selection
                    .dropped
                    .push((candidates[at].hit.id.clone(), reason));
                continue;
            }
            if diversity.mmr.is_none() {
                best = Some(at);
                break;
            }
            let objective = |c: &Candidate<'_>| {
                lambda * c.relevance - (1.0 - lambda) * c.nearest.unwrap_or(0.0)
            };
            // Equal objectives go to the more relevant, then the smaller id:
            // at lambda 0 the first pick is still the best ranked.
            let better = best.is_none_or(|b| {
                let (mine, theirs) = (&candidates[at], &candidates[b]);
                objective(mine)
                    .total_cmp(&objective(theirs))
                    .then_with(|| mine.relevance.total_cmp(&theirs.relevance))
                    .then_with(|| theirs.hit.id.cmp(&mine.hit.id))
                    .is_gt()
            });
            if better {
                best = Some(at);
            }
        }
        let Some(at) = best else { break };
        candidates[at].done = true;
        let hit = candidates[at].hit;
        let vector = candidates[at].vector;
        let keys = std::mem::replace(
            &mut candidates[at].keys,
            Keys {
                group: None,
                shown: None,
                print: None,
            },
        );
        take(hit, &keys, vector, &mut candidates, &mut chosen);
        let mut hit = hit.clone();
        hit.group = keys.shown;
        page_groups.push(keys.group);
        page.push(hit);
    }
    let mut counted: HashSet<&str> = HashSet::new();
    for (hit, key) in page.iter().zip(&page_groups) {
        let (Some(value), Some(key)) = (&hit.group, key) else {
            continue;
        };
        if counted.insert(key) {
            selection.group_counts.push(GroupCount {
                group: value.clone(),
                candidates: counts.get(key).copied().unwrap_or(0),
            });
        }
    }
    selection.hits = page;
    selection
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    type Item<'a> = (&'a str, f32, Value, &'a [f32]);

    fn window(items: &[Item<'_>]) -> (Vec<SearchHit>, HashMap<String, Vec<f32>>) {
        let hits = items
            .iter()
            .map(|(id, score, attrs, _)| SearchHit {
                id: (*id).to_owned(),
                score: Some(*score),
                sources: Vec::new(),
                attrs: Some(attrs.clone()),
                geo_distance_m: None,
                explanation: None,
                group: None,
            })
            .collect();
        let vectors = items
            .iter()
            .filter(|(_, _, _, v)| !v.is_empty())
            .map(|(id, _, _, v)| ((*id).to_owned(), v.to_vec()))
            .collect();
        (hits, vectors)
    }

    fn run(items: &[Item<'_>], pins: &[&str], diversity: &Diversity, top_k: usize) -> Selection {
        let (hits, vectors) = window(items);
        let pinned: Vec<SearchHit> = pins
            .iter()
            .map(|id| {
                let mut hit = hits
                    .iter()
                    .find(|h| h.id == *id)
                    .cloned()
                    .unwrap_or_else(|| SearchHit {
                        id: (*id).to_owned(),
                        score: None,
                        sources: Vec::new(),
                        attrs: None,
                        geo_distance_m: None,
                        explanation: None,
                        group: None,
                    });
                hit.score = None;
                hit
            })
            .collect();
        let organic: Vec<SearchHit> = hits
            .into_iter()
            .filter(|h| !pins.contains(&h.id.as_str()))
            .collect();
        select(
            &Window {
                hits: &organic,
                vectors: &vectors,
            },
            &pinned,
            diversity,
            Metric::L2,
            top_k,
        )
    }

    fn ids(selection: &Selection) -> Vec<&str> {
        selection.hits.iter().map(|h| h.id.as_str()).collect()
    }

    fn by(supplier: &str) -> Value {
        json!({ "supplier": supplier })
    }

    fn capped(cap: usize) -> Diversity {
        Diversity::new().group_by(GroupBy::new("supplier", cap))
    }

    #[test]
    fn without_mmr_selection_walks_the_ranked_order_and_skips_full_groups() {
        let items: Vec<Item<'_>> = vec![
            ("a1", 5.0, by("A"), &[]),
            ("a2", 4.0, by("A"), &[]),
            ("b1", 3.0, by("B"), &[]),
            ("a3", 2.0, by("A"), &[]),
            ("c1", 1.0, by("C"), &[]),
        ];
        let selection = run(&items, &[], &capped(1), 10);
        assert_eq!(ids(&selection), ["a1", "b1", "c1"]);
        assert_eq!(
            selection.dropped,
            [
                ("a2".to_owned(), Dropped::GroupFull),
                ("a3".to_owned(), Dropped::GroupFull)
            ]
        );
        assert_eq!(selection.hits[0].group, Some(json!("A")));
    }

    #[test]
    fn cap_two_keeps_two_per_group() {
        let items: Vec<Item<'_>> = vec![
            ("a1", 5.0, by("A"), &[]),
            ("a2", 4.0, by("A"), &[]),
            ("a3", 3.0, by("A"), &[]),
            ("b1", 2.0, by("B"), &[]),
        ];
        assert_eq!(ids(&run(&items, &[], &capped(2), 10)), ["a1", "a2", "b1"]);
    }

    #[test]
    fn the_page_stops_at_top_k() {
        let items: Vec<Item<'_>> = vec![
            ("a", 3.0, by("A"), &[]),
            ("b", 2.0, by("B"), &[]),
            ("c", 1.0, by("C"), &[]),
        ];
        assert_eq!(ids(&run(&items, &[], &capped(1), 2)), ["a", "b"]);
    }

    #[test]
    fn a_missing_group_value_is_its_own_group_by_default() {
        let items: Vec<Item<'_>> = vec![
            ("x", 3.0, json!({ "supplier": null }), &[]),
            ("y", 2.0, json!({}), &[]),
            ("z", 1.0, json!({ "other": 1 }), &[]),
        ];
        let selection = run(&items, &[], &capped(1), 10);
        assert_eq!(ids(&selection), ["x", "y", "z"]);
        assert!(selection.hits.iter().all(|h| h.group.is_none()));
        assert!(selection.group_counts.is_empty());
    }

    #[test]
    fn a_missing_group_value_shared_puts_them_in_one_group() {
        let items: Vec<Item<'_>> = vec![
            ("x", 3.0, json!({}), &[]),
            ("y", 2.0, json!({ "supplier": null }), &[]),
            ("a", 1.0, by("A"), &[]),
        ];
        let diversity =
            Diversity::new().group_by(GroupBy::new("supplier", 1).missing(MissingGroup::Shared));
        assert_eq!(ids(&run(&items, &[], &diversity, 10)), ["x", "a"]);
    }

    #[test]
    fn numbers_and_bools_are_groups_and_one_equals_one_point_zero() {
        let items: Vec<Item<'_>> = vec![
            ("a", 3.0, json!({ "supplier": 1 }), &[]),
            ("b", 2.0, json!({ "supplier": 1.0 }), &[]),
            ("c", 1.5, json!({ "supplier": true }), &[]),
            ("d", 1.0, json!({ "supplier": "1" }), &[]),
        ];
        assert_eq!(ids(&run(&items, &[], &capped(1), 10)), ["a", "c", "d"]);
    }

    #[test]
    fn a_duplicate_fingerprint_keeps_the_better_ranked() {
        let items: Vec<Item<'_>> = vec![
            ("a", 3.0, json!({ "hash": "h1" }), &[]),
            ("b", 2.0, json!({ "hash": "h1" }), &[]),
            ("c", 1.0, json!({ "hash": "h2" }), &[]),
            ("d", 0.5, json!({}), &[]),
            ("e", 0.4, json!({}), &[]),
        ];
        let diversity = Diversity::new().fingerprint(Fingerprint::Field("hash".to_owned()));
        let selection = run(&items, &[], &diversity, 10);
        assert_eq!(ids(&selection), ["a", "c", "d", "e"]);
        assert_eq!(selection.dropped, [("b".to_owned(), Dropped::Duplicate)]);
    }

    #[test]
    fn a_near_duplicate_vector_within_max_distance_is_dropped_inclusively() {
        let items: Vec<Item<'_>> = vec![
            ("a", 3.0, json!({}), &[0.0, 0.0]),
            ("b", 2.0, json!({}), &[1.0, 0.0]),
            ("c", 1.0, json!({}), &[3.0, 0.0]),
        ];
        // L2 squared: b is exactly 1.0 from a, c is 9.0.
        let diversity =
            Diversity::new().fingerprint(Fingerprint::NearDuplicate { max_distance: 1.0 });
        let selection = run(&items, &[], &diversity, 10);
        assert_eq!(ids(&selection), ["a", "c"]);
        assert_eq!(selection.dropped, [("b".to_owned(), Dropped::Duplicate)]);
    }

    #[test]
    fn a_candidate_duplicating_a_pin_is_dropped_never_the_pin() {
        let items: Vec<Item<'_>> = vec![
            ("best", 3.0, json!({ "hash": "h1" }), &[]),
            ("pin", 1.0, json!({ "hash": "h1" }), &[]),
        ];
        let diversity = Diversity::new().fingerprint(Fingerprint::Field("hash".to_owned()));
        let selection = run(&items, &["pin"], &diversity, 10);
        assert_eq!(ids(&selection), ["pin"]);
    }

    #[test]
    fn a_candidate_duplicating_a_pin_by_vector_is_dropped() {
        let items: Vec<Item<'_>> = vec![
            ("best", 3.0, json!({}), &[0.0, 0.0]),
            ("pin", 1.0, json!({}), &[0.0, 0.0]),
            ("far", 0.5, json!({}), &[9.0, 9.0]),
        ];
        let diversity =
            Diversity::new().fingerprint(Fingerprint::NearDuplicate { max_distance: 0.0 });
        assert_eq!(ids(&run(&items, &["pin"], &diversity, 10)), ["pin", "far"]);
    }

    #[test]
    fn a_pin_in_a_full_group_is_still_returned() {
        let items: Vec<Item<'_>> = vec![
            ("p1", 1.0, by("A"), &[]),
            ("p2", 1.0, by("A"), &[]),
            ("c", 3.0, by("A"), &[]),
            ("d", 2.0, by("B"), &[]),
        ];
        let selection = run(&items, &["p1", "p2"], &capped(1), 10);
        assert_eq!(ids(&selection), ["p1", "p2", "d"]);
    }

    #[test]
    fn two_pins_with_one_fingerprint_both_return() {
        let items: Vec<Item<'_>> = vec![
            ("p1", 1.0, json!({ "hash": "h" }), &[]),
            ("p2", 1.0, json!({ "hash": "h" }), &[]),
        ];
        let diversity = Diversity::new().fingerprint(Fingerprint::Field("hash".to_owned()));
        assert_eq!(
            ids(&run(&items, &["p1", "p2"], &diversity, 10)),
            ["p1", "p2"]
        );
    }

    #[test]
    fn pins_past_top_k_are_not_returned() {
        let items: Vec<Item<'_>> = vec![
            ("p1", 1.0, by("A"), &[]),
            ("p2", 1.0, by("B"), &[]),
            ("p3", 1.0, by("C"), &[]),
        ];
        assert_eq!(
            ids(&run(&items, &["p1", "p2", "p3"], &capped(1), 2)),
            ["p1", "p2"]
        );
    }

    #[test]
    fn group_counts_count_window_candidates_per_returned_group() {
        let items: Vec<Item<'_>> = vec![
            ("a1", 6.0, by("A"), &[]),
            ("a2", 5.0, by("A"), &[]),
            ("a3", 4.0, by("A"), &[]),
            ("b1", 3.0, by("B"), &[]),
            ("a4", 2.0, by("A"), &[]),
            ("c1", 1.0, by("C"), &[]),
        ];
        let selection = run(&items, &[], &capped(1), 2);
        assert_eq!(ids(&selection), ["a1", "b1"]);
        assert_eq!(
            selection.group_counts,
            [
                GroupCount {
                    group: json!("A"),
                    candidates: 4
                },
                GroupCount {
                    group: json!("B"),
                    candidates: 1
                }
            ]
        );
    }

    fn vectors3() -> Vec<Item<'static>> {
        vec![
            ("a", 1.0, json!({}), &[1.0, 0.0]),
            ("b", 0.9, json!({}), &[1.0, 0.01]),
            ("c", 0.5, json!({}), &[0.0, 1.0]),
        ]
    }

    #[test]
    fn mmr_with_lambda_one_equals_plain_selection() {
        let diversity = Diversity::new().mmr(Mmr::new().lambda(Some(1.0)));
        assert_eq!(ids(&run(&vectors3(), &[], &diversity, 3)), ["a", "b", "c"]);
    }

    #[test]
    fn mmr_prefers_a_less_similar_candidate_at_a_low_lambda() {
        // Relevance a 1, b 0.8, c 0. At lambda 0.3 after a: b scores
        // 0.3 * 0.8 - 0.7 * ~1.0, c scores 0 - 0.7 * 0.5.
        let diversity = Diversity::new().mmr(Mmr::new().lambda(Some(0.3)));
        assert_eq!(ids(&run(&vectors3(), &[], &diversity, 3)), ["a", "c", "b"]);
    }

    #[test]
    fn mmr_still_respects_the_cap() {
        let items: Vec<Item<'_>> = vec![
            ("a", 1.0, by("A"), &[1.0, 0.0]),
            ("b", 0.9, by("A"), &[0.0, 1.0]),
            ("c", 0.5, by("B"), &[1.0, 0.0]),
        ];
        let diversity = capped(1).mmr(Mmr::new().lambda(Some(0.1)));
        assert_eq!(ids(&run(&items, &[], &diversity, 3)), ["a", "c"]);
    }

    #[test]
    fn mmr_ties_break_by_id() {
        let items: Vec<Item<'_>> = vec![
            ("b", 1.0, json!({}), &[1.0, 0.0]),
            ("a", 1.0, json!({}), &[1.0, 0.0]),
        ];
        let diversity = Diversity::new().mmr(Mmr::new());
        assert_eq!(ids(&run(&items, &[], &diversity, 2)), ["a", "b"]);
    }

    #[test]
    fn mmr_on_one_candidate_and_on_equal_scores_does_not_produce_nan() {
        let diversity = Diversity::new().mmr(Mmr::new());
        let one: Vec<Item<'_>> = vec![("a", 2.0, json!({}), &[1.0, 0.0])];
        assert_eq!(ids(&run(&one, &[], &diversity, 5)), ["a"]);
        let equal: Vec<Item<'_>> = vec![
            ("a", 1.0, json!({}), &[1.0, 0.0]),
            ("b", 1.0, json!({}), &[0.0, 1.0]),
        ];
        assert_eq!(ids(&run(&equal, &[], &diversity, 5)), ["a", "b"]);
        assert!(relevances(&window(&equal).0).iter().all(|r| *r == 1.0));
    }

    #[test]
    fn an_infinite_score_does_not_poison_mmr() {
        let items: Vec<Item<'_>> = vec![
            ("a", f32::INFINITY, json!({}), &[1.0, 0.0]),
            ("b", 1.0, json!({}), &[0.0, 1.0]),
            ("c", f32::NEG_INFINITY, json!({}), &[1.0, 1.0]),
        ];
        let relevance = relevances(&window(&items).0);
        // +inf is the best, -inf the worst, and the one finite score is the
        // best of the finite ones.
        assert_eq!(relevance, [1.0, 1.0, 0.0]);
    }

    #[test]
    fn a_zero_vector_has_similarity_one_half_to_everything() {
        assert_eq!(similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.5);
        assert_eq!(similarity(&[1.0, 0.0], &[1.0, 0.0]), 1.0);
        assert_eq!(similarity(&[1.0, 0.0], &[-1.0, 0.0]), 0.0);
        assert_eq!(similarity(&[1.0, 0.0], &[0.0, 1.0]), 0.5);
    }

    #[test]
    fn mmr_is_independent_of_the_namespace_metric() {
        let diversity = Diversity::new().mmr(Mmr::new().lambda(Some(0.3)));
        let items = vectors3();
        let (hits, vectors) = window(&items);
        let order = |metric| {
            let selection = select(
                &Window {
                    hits: &hits,
                    vectors: &vectors,
                },
                &[],
                &diversity,
                metric,
                3,
            );
            selection.hits.into_iter().map(|h| h.id).collect::<Vec<_>>()
        };
        assert_eq!(order(Metric::L2), order(Metric::Cosine));
        assert_eq!(order(Metric::L2), order(Metric::Dot));
    }

    #[test]
    fn a_candidate_with_no_score_keeps_its_place_in_mmr() {
        let mut items = vec![
            ("a", 1.0, json!({}), &[1.0f32, 0.0][..]),
            ("b", 1.0, json!({}), &[1.0, 0.0][..]),
        ];
        items.reverse();
        let (mut hits, vectors) = window(&items);
        hits.iter_mut().for_each(|h| h.score = None);
        let diversity = Diversity::new().mmr(Mmr::new().lambda(Some(1.0)));
        let selection = select(
            &Window {
                hits: &hits,
                vectors: &vectors,
            },
            &[],
            &diversity,
            Metric::L2,
            2,
        );
        let got: Vec<&str> = selection.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(got, ["b", "a"]);
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % n
        }
    }

    /// MMR written the long way: every objective recomputed from scratch at
    /// every step.
    fn naive(
        hits: &[SearchHit],
        vectors: &HashMap<String, Vec<f32>>,
        lambda: f64,
        cap: usize,
        top_k: usize,
    ) -> Vec<String> {
        let relevance = relevances(hits);
        let group = |h: &SearchHit| h.attrs.as_ref().unwrap()["supplier"].to_string();
        let mut picked: Vec<usize> = Vec::new();
        while picked.len() < top_k {
            let mut best: Option<(usize, f64)> = None;
            for (at, hit) in hits.iter().enumerate() {
                if picked.contains(&at) {
                    continue;
                }
                let full = picked
                    .iter()
                    .filter(|p| group(&hits[**p]) == group(hit))
                    .count()
                    >= cap;
                if full {
                    continue;
                }
                let sim = picked
                    .iter()
                    .map(|p| similarity(&vectors[&hit.id], &vectors[&hits[*p].id]))
                    .fold(None, |m: Option<f64>, s| Some(m.map_or(s, |m| m.max(s))))
                    .unwrap_or(0.0);
                let objective = lambda * relevance[at] - (1.0 - lambda) * sim;
                let wins = best.is_none_or(|(b, o)| {
                    objective > o
                        || (objective == o && relevance[at] > relevance[b])
                        || (objective == o && relevance[at] == relevance[b] && hit.id < hits[b].id)
                });
                if wins {
                    best = Some((at, objective));
                }
            }
            let Some((at, _)) = best else { break };
            picked.push(at);
        }
        picked.into_iter().map(|at| hits[at].id.clone()).collect()
    }

    #[test]
    fn mmr_matches_a_naive_reference_on_random_windows() {
        let mut rng = Lcg(7);
        for round in 0..200 {
            let n = 3 + rng.next(30) as usize;
            let mut items: Vec<(String, f32, Value, Vec<f32>)> = (0..n)
                .map(|i| {
                    (
                        format!("d{i:02}"),
                        (rng.next(1000) as f32) / 100.0,
                        json!({ "supplier": format!("s{}", rng.next(5)) }),
                        (0..3)
                            .map(|_| (rng.next(200) as f32 - 100.0) / 50.0)
                            .collect(),
                    )
                })
                .collect();
            items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let borrowed: Vec<Item<'_>> = items
                .iter()
                .map(|(id, score, attrs, v)| (id.as_str(), *score, attrs.clone(), v.as_slice()))
                .collect();
            let (hits, vectors) = window(&borrowed);
            let cap = 1 + rng.next(3) as usize;
            let lambda = [0.0f32, 0.3, 0.7, 1.0][rng.next(4) as usize];
            let top_k = 1 + rng.next(8) as usize;
            let diversity = capped(cap).mmr(Mmr::new().lambda(Some(lambda)));
            let selection = select(
                &Window {
                    hits: &hits,
                    vectors: &vectors,
                },
                &[],
                &diversity,
                Metric::L2,
                top_k,
            );
            let got: Vec<String> = selection.hits.into_iter().map(|h| h.id).collect();
            let want = naive(&hits, &vectors, f64::from(lambda), cap, top_k);
            assert_eq!(
                got, want,
                "round {round}: cap {cap} lambda {lambda} top_k {top_k}"
            );
        }
    }

    #[test]
    fn mmr_with_lambda_zero_still_starts_with_the_most_relevant() {
        let items: Vec<Item<'_>> = vec![
            ("z", 10.0, json!({}), &[1.0, 0.0]),
            ("a", 1.0, json!({}), &[0.0, 1.0]),
        ];
        let diversity = Diversity::new().mmr(Mmr::new().lambda(Some(0.0)));
        assert_eq!(ids(&run(&items, &[], &diversity, 2)), ["z", "a"]);
    }

    #[test]
    fn a_group_written_two_ways_is_one_group_with_one_count() {
        // "a" is dropped as a duplicate of the pin, so the first value seen
        // for the group (1) is not on the page; "b" carries it as 1.0.
        let items: Vec<Item<'_>> = vec![
            ("pin", 0.5, json!({ "supplier": 2, "hash": "h" }), &[]),
            ("a", 3.0, json!({ "supplier": 1, "hash": "h" }), &[]),
            ("b", 2.0, json!({ "supplier": 1.0, "hash": "k" }), &[]),
        ];
        let diversity = capped(2).fingerprint(Fingerprint::Field("hash".to_owned()));
        let selection = run(&items, &["pin"], &diversity, 10);
        assert_eq!(ids(&selection), ["pin", "b"]);
        let counts: Vec<_> = selection
            .group_counts
            .iter()
            .map(|g| (g.group.to_string(), g.candidates))
            .collect();
        assert_eq!(counts, [("2".to_owned(), 1), ("1.0".to_owned(), 2)]);
    }

    #[test]
    fn a_candidate_with_no_vector_is_half_similar_to_everything() {
        // "far" has no vector: it is neither favoured nor held back against
        // "twin", which has the same direction as the first pick.
        let items: Vec<Item<'_>> = vec![
            ("first", 1.0, json!({}), &[1.0, 0.0]),
            ("twin", 0.95, json!({}), &[1.0, 0.0]),
            ("far", 0.8, json!({}), &[]),
        ];
        let diversity = Diversity::new().mmr(Mmr::new().lambda(Some(0.5)));
        // twin: 0.5 * 0.75 - 0.5 * 1.0 = -0.125, far: 0.5 * 0.0 - 0.5 * 0.5 = -0.25.
        assert_eq!(
            ids(&run(&items, &[], &diversity, 3)),
            ["first", "twin", "far"]
        );
        let missing_first: Vec<Item<'_>> = vec![
            ("first", 1.0, json!({}), &[]),
            ("a", 0.9, json!({}), &[1.0, 0.0]),
            ("b", 0.5, json!({}), &[0.0, 1.0]),
        ];
        let selection = run(&missing_first, &[], &diversity, 3);
        assert_eq!(ids(&selection), ["first", "a", "b"]);
    }

    #[test]
    fn needs_vectors_only_for_mmr_and_near_duplicates() {
        assert!(!needs_vectors(&capped(1)));
        assert!(!needs_vectors(
            &Diversity::new().fingerprint(Fingerprint::Field("h".to_owned()))
        ));
        assert!(needs_vectors(&Diversity::new().mmr(Mmr::new())));
        assert!(needs_vectors(
            &Diversity::new().fingerprint(Fingerprint::NearDuplicate { max_distance: 0.1 })
        ));
    }
}
