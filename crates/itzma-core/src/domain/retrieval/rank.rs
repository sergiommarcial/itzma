//! The ranking stages that follow fusion: thresholds on each
//! source's own scale, a base relevance in [0, 1], boosts that add explained
//! terms to it, floors on the base and the whole, and the final order.
//!
//! Everything here is pure: it takes the sources' lists and returns the
//! ordered candidates. Hard eligibility (the filter, a radius) was applied
//! inside the sources, so nothing here can bring an ineligible record back.
//! Sums are `f64`, in a fixed order, and cast to `f32` once.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::Value;

use super::boost::{
    BaseExplain, BaseScore, Boost, Contribution, ContributionInput, Decay, Explanation,
};
use super::fuse::{self, ListedHit, ResolvedFusion, Scored, SourceKind, SourceList};
use super::request::{DEFAULT_RRF_K, SearchHit, SearchRequest, SourceMatch, SourceSpec};
use crate::document::Metric;

/// What the ranking stages take from a request.
pub(crate) struct RankSpec<'a> {
    pub(crate) boosts: &'a [Boost],
    /// The scale boosts are added to; `None` for a request that is not
    /// scored, whose hits keep the plain score of their source or fusion.
    pub(crate) base: Option<BaseScore>,
    pub(crate) min_base: Option<f32>,
    pub(crate) min_final: Option<f32>,
    /// Epoch seconds a freshness boost with no origin measures from.
    pub(crate) now: i64,
    /// Ids a pin names: a candidate among them is kept back, not dropped,
    /// when a floor fails it.
    pub(crate) pinned: &'a BTreeSet<String>,
    pub(crate) explain: bool,
    /// Keep each kept hit's [`Parts`] in [`Ranked::parts`], for a reranker's
    /// feature matrix. Off, nothing extra is allocated.
    pub(crate) keep_parts: bool,
}

/// What the ranking computed for one candidate, as a feature needs it: not
/// the explanation, which is only built on request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Parts {
    /// The fused (or the source's own) score, before the base is taken.
    pub(crate) fused: Option<f32>,
    /// The base relevance, `None` when the request is not scored.
    pub(crate) base: Option<f32>,
    /// One entry per boost, in request order: its term, or `None` for a
    /// record that has no value in the boost's field (not zero).
    pub(crate) contributions: Vec<Option<f32>>,
}

/// The candidates the stages kept and the ones they dropped.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Ranked {
    /// Best first.
    pub(crate) hits: Vec<SearchHit>,
    /// With [`RankSpec::keep_parts`], one per entry of `hits`, in the same
    /// order; empty otherwise.
    pub(crate) parts: Vec<Parts>,
    /// Pinned candidates a floor failed, with everything computed for them.
    pub(crate) held: Vec<SearchHit>,
    /// Ids `min_base` dropped, pinned or not.
    pub(crate) below_base: Vec<String>,
    /// Ids `min_final` dropped, pinned or not.
    pub(crate) below_final: Vec<String>,
}

/// What the source thresholds removed.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Thresholded {
    /// Each removed match: its source and the record's id.
    pub(crate) removed: Vec<(usize, String)>,
    /// For a pinned id, the matches removed, as the source listed them.
    pub(crate) pinned: BTreeMap<String, Vec<SourceMatch>>,
}

/// Each source's threshold: `max_distance` of a dense source, `min_score`
/// of a sparse one.
pub(crate) fn thresholds(sources: &[SourceSpec]) -> Vec<Option<f32>> {
    sources
        .iter()
        .map(|source| match source {
            SourceSpec::Dense(dense) => dense.max_distance,
            SourceSpec::Named(named) => named.max_distance,
            SourceSpec::Similar(similar) => similar.max_distance,
            SourceSpec::Graph(graph) => graph.max_distance,
            SourceSpec::Sparse(sparse) => sparse.min_score,
            SourceSpec::Lookup(_) | SourceSpec::GeoNearest(_) => None,
        })
        .collect()
}

/// Drop from each list the matches its source's threshold fails (equal
/// passes), so ranks are counted on the list that remains.
pub(crate) fn apply_source_thresholds(
    lists: &mut [SourceList],
    thresholds: &[Option<f32>],
    pinned: &BTreeSet<String>,
) -> Thresholded {
    let mut out = Thresholded::default();
    for (source, (list, threshold)) in lists.iter_mut().zip(thresholds).enumerate() {
        let Some(threshold) = *threshold else {
            continue;
        };
        let kind = list.kind;
        let mut rank = 0u32;
        list.hits.retain(|hit| {
            rank += 1;
            let passes = match (kind, hit.raw) {
                (SourceKind::Dense, Some(raw)) => raw <= threshold,
                (SourceKind::Sparse, Some(raw)) => raw >= threshold,
                _ => true,
            };
            if !passes {
                out.removed.push((source, hit.id.clone()));
                if pinned.contains(&hit.id) {
                    out.pinned
                        .entry(hit.id.clone())
                        .or_default()
                        .push(SourceMatch {
                            source,
                            raw: hit.raw,
                            rank,
                            label: None,
                        });
                }
            }
            passes
        });
    }
    out
}

/// The base a request's scores are put on, `None` when it is not scored.
/// A named `base` wins; else one cosine source is `Similarity`, one L2, dot
/// or sparse source `MinMax`, and a fused request (or a lone lookup, which
/// has no score of its own) `Rrf`.
pub(crate) fn resolve_base(request: &SearchRequest, metric: Metric) -> Option<BaseScore> {
    if !request.scored() {
        return None;
    }
    Some(
        request
            .base
            .unwrap_or_else(|| match request.sources.as_slice() {
                _ if request.fused() => BaseScore::Rrf,
                [SourceSpec::Dense(_)] if metric == Metric::Cosine => BaseScore::Similarity,
                [
                    SourceSpec::Dense(_)
                    | SourceSpec::Sparse(_)
                    | SourceSpec::Named(_)
                    | SourceSpec::Similar(_)
                    | SourceSpec::GeoNearest(_),
                ] => BaseScore::MinMax,
                _ => BaseScore::Rrf,
            }),
    )
}

/// The fusion of a request that has several sources or names one, and of
/// a scored lone lookup, which has no score to rank by; `None` for one
/// source taken as it is.
pub(crate) fn resolve_request(request: &SearchRequest) -> Option<ResolvedFusion> {
    if request.fused() {
        Some(fuse::resolve(
            request.fusion.as_ref(),
            request.sources.len(),
        ))
    } else if request.scored() && matches!(request.sources.as_slice(), [SourceSpec::Lookup(_)]) {
        Some(fuse::resolve(None, 1))
    } else {
        None
    }
}

/// Epoch seconds now, for a freshness boost that names no origin.
pub(crate) fn wall_clock_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        })
}

/// Fuse `lists` (`None` is one source's own order), put each candidate on
/// the base scale, add the boosts, apply the floors and order the rest.
pub(crate) fn rank(
    lists: &[SourceList],
    fusion: Option<&ResolvedFusion>,
    spec: &RankSpec<'_>,
) -> Ranked {
    let candidates = match fusion {
        Some(fusion) => fuse::fuse_all(lists, fusion),
        None => lists.first().map(fuse::single_all).unwrap_or_default(),
    };
    let Some(kind) = spec.base else {
        return unscored(candidates, spec);
    };
    let bases = bases(&candidates, kind, fusion);
    let mut ranked = Ranked::default();
    let mut kept: Vec<(f32, SearchHit, Option<Parts>)> = Vec::with_capacity(candidates.len());
    for (candidate, base) in candidates.into_iter().zip(bases) {
        let fused = candidate.score;
        let mut hit = candidate.hit;
        let mut total = base;
        let mut contributions = Vec::with_capacity(spec.boosts.len());
        for boost in spec.boosts {
            let (line, term) = contribution(boost, hit.attrs.as_ref(), spec.now);
            total = total.map(|sum| sum + term);
            contributions.push(line);
        }
        let final_score = total.map(|sum| sum as f32);
        hit.score = final_score;
        let parts = spec.keep_parts.then(|| Parts {
            fused: fused.map(|score| score as f32),
            base: base.map(|b| b as f32),
            contributions: contributions
                .iter()
                .map(|line| (line.input != ContributionInput::Missing).then_some(line.value))
                .collect(),
        });
        if spec.explain {
            hit.explanation = Some(Explanation {
                base: BaseExplain {
                    kind: Some(kind),
                    value: base.map(|b| b as f32),
                },
                contributions,
                final_score,
                reranked: None,
                pinned: false,
            });
        }
        let failed_base = matches!(
            (base, spec.min_base),
            (Some(b), Some(floor)) if b < f64::from(floor)
        );
        let failed_final = !failed_base
            && matches!(
                (total, spec.min_final),
                (Some(t), Some(floor)) if t < f64::from(floor)
            );
        if failed_base {
            ranked.below_base.push(hit.id.clone());
        } else if failed_final {
            ranked.below_final.push(hit.id.clone());
        }
        if !(failed_base || failed_final) {
            kept.push((final_score.unwrap_or(f32::NEG_INFINITY), hit, parts));
        } else if spec.pinned.contains(&hit.id) {
            ranked.held.push(hit);
        }
    }
    // Best rank breaks a tie by the sources that returned the record, as the
    // unscored order does; every other fusion goes by id.
    let by_sources = fusion.is_some_and(|fusion| fusion.best_rank);
    kept.sort_by(|(a, hit_a, _), (b, hit_b, _)| {
        b.total_cmp(a)
            .then_with(|| {
                if by_sources {
                    hit_b.sources.len().cmp(&hit_a.sources.len())
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| hit_a.id.cmp(&hit_b.id))
    });
    for (_, hit, parts) in kept {
        ranked.hits.push(hit);
        ranked.parts.extend(parts);
    }
    ranked
}

/// Put the pinned records first, in pin order, each once and counted in
/// `top_k`, and keep the ranked hits that are left. A pinned record keeps what
/// the ranking computed for it (its place among the hits, or among those a
/// floor held back); one a source threshold removed keeps the matches that
/// were removed, and one no source listed has none; both have no score.
pub(crate) fn split_pins(
    ranked: Ranked,
    pinned: Vec<ListedHit>,
    removed: BTreeMap<String, Vec<SourceMatch>>,
    spec: &RankSpec<'_>,
    top_k: usize,
) -> Placed {
    // Slots, so a pinned hit is taken out without moving the others.
    let mut organic: Vec<Option<SearchHit>> = ranked.hits.into_iter().map(Some).collect();
    let place: HashMap<String, usize> = organic
        .iter()
        .enumerate()
        .filter_map(|(at, hit)| hit.as_ref().map(|h| (h.id.clone(), at)))
        .collect();
    let mut held: HashMap<String, SearchHit> = ranked
        .held
        .into_iter()
        .map(|hit| (hit.id.clone(), hit))
        .collect();
    let mut page = Vec::with_capacity(top_k);
    for pin in pinned.into_iter().take(top_k) {
        let mut hit = if let Some(hit) = place.get(&pin.id).and_then(|at| organic[*at].take()) {
            hit
        } else if let Some(hit) = held.remove(&pin.id) {
            hit
        } else {
            let sources = removed.get(&pin.id).cloned().unwrap_or_default();
            SearchHit {
                id: pin.id.clone(),
                score: None,
                sources,
                attrs: pin.attrs,
                geo_distance_m: None,
                group: None,
                explanation: spec.explain.then(|| Explanation {
                    base: BaseExplain {
                        kind: spec.base,
                        value: None,
                    },
                    contributions: Vec::new(),
                    final_score: None,
                    reranked: None,
                    pinned: false,
                }),
            }
        };
        if let Some(explanation) = &mut hit.explanation {
            explanation.pinned = true;
        }
        page.push(hit);
    }
    Placed {
        pins: page,
        rest: organic.into_iter().flatten().collect(),
    }
}

/// The pinned records and, after them in rank order, every other candidate.
pub(crate) struct Placed {
    /// At most `top_k`, in pin order.
    pub(crate) pins: Vec<SearchHit>,
    pub(crate) rest: Vec<SearchHit>,
}

/// [`split_pins`] cut to one page: the pins, then the best of the rest.
pub(crate) fn place_pins(
    ranked: Ranked,
    pinned: Vec<ListedHit>,
    removed: BTreeMap<String, Vec<SourceMatch>>,
    spec: &RankSpec<'_>,
    top_k: usize,
) -> Vec<SearchHit> {
    let Placed { mut pins, rest } = split_pins(ranked, pinned, removed, spec, top_k);
    let room = top_k.saturating_sub(pins.len());
    pins.extend(rest.into_iter().take(room));
    pins
}

/// A request with no base: the candidates in the order and with the scores
/// fusion gave them, explained as such.
fn unscored(candidates: Vec<Scored>, spec: &RankSpec<'_>) -> Ranked {
    let parts = if spec.keep_parts {
        candidates
            .iter()
            .map(|candidate| Parts {
                fused: candidate.hit.score,
                base: None,
                contributions: Vec::new(),
            })
            .collect()
    } else {
        Vec::new()
    };
    let hits = candidates
        .into_iter()
        .map(|candidate| {
            let mut hit = candidate.hit;
            if spec.explain {
                hit.explanation = Some(Explanation {
                    base: BaseExplain {
                        kind: None,
                        value: hit.score,
                    },
                    contributions: Vec::new(),
                    final_score: hit.score,
                    reranked: None,
                    pinned: false,
                });
            }
            hit
        })
        .collect();
    Ranked {
        hits,
        parts,
        ..Ranked::default()
    }
}

/// Every candidate's base relevance, in candidate order.
fn bases(
    candidates: &[Scored],
    kind: BaseScore,
    fusion: Option<&ResolvedFusion>,
) -> Vec<Option<f64>> {
    match kind {
        // A cosine distance is `-score`, in [0, 2] up to rounding.
        BaseScore::Similarity => candidates
            .iter()
            .map(|c| {
                c.score.map(|s| {
                    if s.is_nan() {
                        0.0
                    } else {
                        (1.0 + s / 2.0).clamp(0.0, 1.0)
                    }
                })
            })
            .collect(),
        BaseScore::MinMax => {
            // The range is over finite scores: an infinite one (finite
            // vectors can overflow `f32`) is the worst or best candidate, not
            // a reason for every base to be NaN.
            let scores = || {
                candidates
                    .iter()
                    .filter_map(|c| c.score)
                    .filter(|s| s.is_finite())
            };
            let low = scores().fold(f64::INFINITY, f64::min);
            let high = scores().fold(f64::NEG_INFINITY, f64::max);
            candidates
                .iter()
                .map(|c| {
                    c.score.map(|s| {
                        if s.is_nan() || s == f64::NEG_INFINITY {
                            0.0
                        } else if s == f64::INFINITY || high <= low {
                            1.0
                        } else {
                            (s - low) / (high - low)
                        }
                    })
                })
                .collect()
        }
        // A best-rank score is `1 / rank`, already in (0, 1].
        BaseScore::Rrf if fusion.is_some_and(|f| f.best_rank) => {
            candidates.iter().map(|c| c.score).collect()
        }
        BaseScore::Rrf => {
            let (k, mut weights) =
                fusion.map_or((DEFAULT_RRF_K, vec![1.0]), |f| (f.k, f.weights.clone()));
            let largest = fuse::sum_terms(&mut weights) / (f64::from(k) + 1.0);
            candidates
                .iter()
                .map(|c| c.score.map(|s| s / largest))
                .collect()
        }
    }
}

/// One boost's term for a record with `attrs`: what to explain and the
/// `f64` that is summed. A record without the boost's value adds 0.
pub(crate) fn contribution(boost: &Boost, attrs: Option<&Value>, now: i64) -> (Contribution, f64) {
    let (label, input, term) = match boost {
        Boost::Match {
            predicate,
            weight,
            label,
        } => {
            let matched = predicate.matches(attrs);
            (
                label.clone().unwrap_or_else(|| "match".to_owned()),
                ContributionInput::Matched(matched),
                if matched { f64::from(*weight) } else { 0.0 },
            )
        }
        Boost::Freshness {
            field,
            origin,
            half_life_secs,
            weight,
            label,
        } => {
            let label = label.clone().unwrap_or_else(|| field.clone());
            match attrs.and_then(|a| a.get(field)).and_then(Value::as_f64) {
                Some(at) => {
                    let age = ((origin.unwrap_or(now) as f64) - at).max(0.0);
                    (
                        label,
                        ContributionInput::AgeSecs(age),
                        f64::from(*weight) * libm::exp2(-age / half_life_secs),
                    )
                }
                None => (label, ContributionInput::Missing, 0.0),
            }
        }
        Boost::Proximity {
            field,
            origin,
            scale_m,
            decay,
            weight,
            label,
        } => {
            let label = label.clone().unwrap_or_else(|| field.clone());
            match crate::document::geo::point_in(attrs, field) {
                Some(point) => {
                    let metres = crate::document::geo::distance_m(*origin, point);
                    (
                        label,
                        ContributionInput::DistanceM(metres),
                        f64::from(*weight) * falloff(*decay, metres / scale_m),
                    )
                }
                None => (label, ContributionInput::Missing, 0.0),
            }
        }
    };
    (
        Contribution {
            label,
            input,
            value: term as f32,
        },
        term,
    )
}

fn falloff(decay: Decay, x: f64) -> f64 {
    match decay {
        Decay::Exponential => libm::exp(-x),
        Decay::Gaussian => libm::exp(-(x * x)),
        Decay::Linear => (1.0 - x).max(0.0),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::document::geo_point::GeoPoint;
    use crate::document::predicate::Predicate;
    use crate::retrieval::fuse::ListedHit;

    const KM_IN_DEGREES: f64 = 1000.0 / 111_194.926_644_558_73;

    fn origin() -> GeoPoint {
        GeoPoint::new(0.0, 0.0).unwrap()
    }

    /// A record `km` north of the origin.
    fn at_km(km: f64) -> serde_json::Value {
        json!({ "place": { "lat": km * KM_IN_DEGREES, "lon": 0.0 }, "stock": true })
    }

    fn listed(id: &str, raw: f32, attrs: serde_json::Value) -> ListedHit {
        ListedHit {
            id: id.to_owned(),
            raw: Some(raw),
            attrs: Some(attrs),
        }
    }

    fn dense(hits: Vec<ListedHit>) -> SourceList {
        SourceList {
            kind: SourceKind::Dense,
            hits,
            truncated: false,
            graph: None,
        }
    }

    fn sparse(hits: Vec<ListedHit>) -> SourceList {
        SourceList {
            kind: SourceKind::Sparse,
            hits,
            truncated: false,
            graph: None,
        }
    }

    fn near(weight: f32) -> Boost {
        Boost::Proximity {
            field: "place".to_owned(),
            origin: origin(),
            scale_m: 10_000.0,
            decay: Decay::Exponential,
            weight,
            label: None,
        }
    }

    fn stocked(weight: f32) -> Boost {
        Boost::Match {
            predicate: Predicate::is_true("stock"),
            weight,
            label: None,
        }
    }

    fn spec<'a>(
        boosts: &'a [Boost],
        base: Option<BaseScore>,
        pinned: &'a BTreeSet<String>,
    ) -> RankSpec<'a> {
        RankSpec {
            boosts,
            base,
            min_base: None,
            min_final: None,
            now: 1_000_000,
            pinned,
            explain: true,
            keep_parts: false,
        }
    }

    fn none() -> BTreeSet<String> {
        BTreeSet::new()
    }

    fn ids(ranked: &Ranked) -> Vec<&str> {
        ranked.hits.iter().map(|h| h.id.as_str()).collect()
    }

    fn rrf2() -> ResolvedFusion {
        ResolvedFusion {
            k: 60,
            weights: vec![1.0, 1.0],
            best_rank: false,
        }
    }

    /// The ADR's fixture: W is similar 0.60 at 1 km, S 0.90 at 30 km.
    fn fixture() -> Vec<SourceList> {
        vec![dense(vec![
            listed("s", 0.2, at_km(30.0)),
            listed("w", 0.8, at_km(1.0)),
        ])]
    }

    #[test]
    fn source_thresholds_cut_a_suffix_and_equal_passes() {
        let mut lists = vec![
            dense(vec![
                listed("a", 0.1, json!({})),
                listed("b", 0.5, json!({})),
                listed("c", 0.9, json!({})),
            ]),
            sparse(vec![
                listed("c", 3.0, json!({})),
                listed("d", 2.0, json!({})),
                listed("e", 1.0, json!({})),
            ]),
        ];
        let pinned: BTreeSet<String> = ["c".to_owned()].into();
        let out = apply_source_thresholds(&mut lists, &[Some(0.5), Some(2.0)], &pinned);
        let left =
            |at: usize| -> Vec<&str> { lists[at].hits.iter().map(|h| h.id.as_str()).collect() };
        assert_eq!(left(0), ["a", "b"], "0.5 passes, 0.9 does not");
        assert_eq!(left(1), ["c", "d"], "2.0 passes, 1.0 does not");
        assert_eq!(out.removed, vec![(0, "c".to_owned()), (1, "e".to_owned())]);
        assert_eq!(
            out.pinned["c"],
            vec![SourceMatch {
                source: 0,
                raw: Some(0.9),
                rank: 3,
                label: None,
            }]
        );
        assert!(!out.pinned.contains_key("e"));
    }

    #[test]
    fn a_record_one_source_dropped_keeps_the_match_of_another() {
        let mut lists = vec![
            dense(vec![listed("a", 0.9, json!({}))]),
            sparse(vec![listed("a", 5.0, json!({}))]),
        ];
        apply_source_thresholds(&mut lists, &[Some(0.5), None], &none());
        let hits = fuse::fuse(&lists, &rrf2(), 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].sources.len(), 1);
        assert_eq!(hits[0].sources[0].source, 1);
    }

    #[test]
    fn similarity_is_one_minus_half_the_distance() {
        let pinned = none();
        let lists = vec![dense(vec![
            listed("a", 0.8, json!({})),
            listed("b", 2.0, json!({})),
        ])];
        let by = spec(&[], Some(BaseScore::Similarity), &pinned);
        let ranked = rank(&lists, None, &by);
        let base = |at: usize| {
            ranked.hits[at]
                .explanation
                .as_ref()
                .unwrap()
                .base
                .value
                .unwrap()
        };
        assert!((base(0) - 0.6).abs() < 1e-6);
        assert_eq!(base(1), 0.0);
        assert_eq!(ranked.hits[0].score, Some(base(0)));
    }

    #[test]
    fn min_max_puts_the_best_at_one_and_the_worst_at_zero() {
        let pinned = none();
        let lists = vec![dense(vec![
            listed("a", 1.0, json!({})),
            listed("b", 2.0, json!({})),
            listed("c", 4.0, json!({})),
        ])];
        let ranked = rank(&lists, None, &spec(&[], Some(BaseScore::MinMax), &pinned));
        let scores: Vec<f32> = ranked.hits.iter().map(|h| h.score.unwrap()).collect();
        assert_eq!(scores, [1.0, (2.0f64 / 3.0) as f32, 0.0]);
    }

    // review focus 4: no NaN from an empty range.
    #[test]
    fn min_max_of_equal_scores_and_of_one_candidate_is_one() {
        let pinned = none();
        let by = spec(&[], Some(BaseScore::MinMax), &pinned);
        let equal = vec![dense(vec![
            listed("a", 1.0, json!({})),
            listed("b", 1.0, json!({})),
        ])];
        let ranked = rank(&equal, None, &by);
        let scores: Vec<_> = ranked.hits.iter().map(|h| h.score).collect();
        assert_eq!(scores, [Some(1.0), Some(1.0)]);
        let one = vec![dense(vec![listed("a", 3.0, json!({}))])];
        assert_eq!(rank(&one, None, &by).hits[0].score, Some(1.0));
    }

    // review: an infinite distance (finite vectors can overflow f32) must not
    // turn every base into NaN.
    #[test]
    fn an_infinite_score_does_not_poison_the_others() {
        let pinned = none();
        let lists = vec![dense(vec![
            listed("a", 1.0, json!({})),
            listed("b", 2.0, json!({})),
            listed("c", f32::INFINITY, json!({})),
        ])];
        let by = spec(&[], Some(BaseScore::MinMax), &pinned);
        let ranked = rank(&lists, None, &by);
        let scores: Vec<(&str, f32)> = ranked
            .hits
            .iter()
            .map(|h| (h.id.as_str(), h.score.unwrap()))
            .collect();
        assert_eq!(scores, [("a", 1.0), ("b", 0.0), ("c", 0.0)]);
        let similar = spec(&[], Some(BaseScore::Similarity), &pinned);
        let ranked = rank(&lists, None, &similar);
        assert!(
            ranked
                .hits
                .iter()
                .all(|h| h.score.is_some_and(f32::is_finite))
        );
        assert_eq!(ranked.hits.last().unwrap().score, Some(0.0));
    }

    #[test]
    fn an_rrf_base_is_one_for_rank_one_in_every_source() {
        let pinned = none();
        let fusion = ResolvedFusion {
            k: 60,
            weights: vec![1.0, 2.0],
            best_rank: false,
        };
        let lists = vec![
            dense(vec![
                listed("a", 0.1, json!({})),
                listed("b", 0.2, json!({})),
            ]),
            sparse(vec![listed("a", 9.0, json!({}))]),
        ];
        let by = spec(&[], Some(BaseScore::Rrf), &pinned);
        let ranked = rank(&lists, Some(&fusion), &by);
        assert_eq!(ranked.hits[0].id, "a");
        assert!((f64::from(ranked.hits[0].score.unwrap()) - 1.0).abs() < 1e-6);
        assert!(ranked.hits[1].score.unwrap() < 1.0);
    }

    #[test]
    fn the_adr_fixture_ranks_the_strong_far_match_first_with_its_own_proximity_line() {
        let pinned = none();
        let boosts = [near(0.1)];
        let by = spec(&boosts, Some(BaseScore::Similarity), &pinned);
        let ranked = rank(&fixture(), None, &by);
        assert_eq!(ids(&ranked), ["s", "w"]);
        let (s, w) = (&ranked.hits[0], &ranked.hits[1]);
        assert!((f64::from(s.score.unwrap()) - (0.9 + 0.1 * libm::exp(-3.0))).abs() < 1e-4);
        assert!((f64::from(w.score.unwrap()) - (0.6 + 0.1 * libm::exp(-0.1))).abs() < 1e-4);
        let explained = s.explanation.as_ref().unwrap();
        assert!((f64::from(explained.base.value.unwrap()) - 0.9).abs() < 1e-6);
        assert_eq!(
            explained.contributions.len(),
            1,
            "one line for the distance"
        );
        let line = &explained.contributions[0];
        assert_eq!(line.label, "place");
        let ContributionInput::DistanceM(metres) = line.input else {
            panic!("{line:?}");
        };
        assert!((metres - 30_000.0).abs() < 1.0, "{metres}");
        assert_eq!(explained.final_score, s.score);
    }

    #[test]
    fn a_large_weight_lets_the_near_weak_match_win() {
        let pinned = none();
        let boosts = [near(2.0)];
        let by = spec(&boosts, Some(BaseScore::Similarity), &pinned);
        assert_eq!(ids(&rank(&fixture(), None, &by)), ["w", "s"]);
    }

    // review focus 2
    #[test]
    fn a_record_with_no_location_is_missing_and_adds_exactly_nothing() {
        let (line, term) = contribution(&near(0.5), Some(&json!({ "stock": true })), 0);
        assert_eq!(line.input, ContributionInput::Missing);
        assert_eq!(term, 0.0);
        assert_eq!(line.value, 0.0);
        let (line, _) = contribution(&near(0.5), Some(&json!({ "place": null })), 0);
        assert_eq!(line.input, ContributionInput::Missing);
        let (line, _) = contribution(&near(0.5), None, 0);
        assert_eq!(line.input, ContributionInput::Missing);
    }

    #[test]
    fn freshness_halves_every_half_life_and_a_future_time_is_new() {
        let fresh = |origin| Boost::Freshness {
            field: "listed".to_owned(),
            origin: Some(origin),
            half_life_secs: 86_400.0,
            weight: 1.0,
            label: Some("new".to_owned()),
        };
        let attrs = json!({ "listed": 1_000_000 });
        let (line, term) = contribution(&fresh(1_000_000), Some(&attrs), 0);
        assert_eq!(line.input, ContributionInput::AgeSecs(0.0));
        assert_eq!((term, line.label.as_str()), (1.0, "new"));
        let (line, term) = contribution(&fresh(1_086_400), Some(&attrs), 0);
        assert_eq!(
            (line.input, term),
            (ContributionInput::AgeSecs(86_400.0), 0.5)
        );
        let (line, term) = contribution(&fresh(900_000), Some(&attrs), 0);
        assert_eq!((line.input, term), (ContributionInput::AgeSecs(0.0), 1.0));
        let (line, term) = contribution(&fresh(5), Some(&json!({ "listed": null })), 0);
        assert_eq!((line.input, term), (ContributionInput::Missing, 0.0));
        let (line, _) = contribution(&fresh(5), Some(&json!({})), 0);
        assert_eq!(line.input, ContributionInput::Missing);
    }

    #[test]
    fn freshness_without_an_origin_measures_from_now() {
        let boost = Boost::Freshness {
            field: "listed".to_owned(),
            origin: None,
            half_life_secs: 100.0,
            weight: 1.0,
            label: None,
        };
        let (line, term) = contribution(&boost, Some(&json!({ "listed": 900 })), 1000);
        assert_eq!((line.input, term), (ContributionInput::AgeSecs(100.0), 0.5));
    }

    /// The same bits on every platform: the boosts go through `libm`, not
    /// the target's own `exp` and `exp2`. These values are what `libm` gives.
    #[test]
    fn the_boost_maths_is_bit_identical_on_every_platform() {
        assert_eq!(
            falloff(Decay::Exponential, 0.1).to_bits(),
            0x3fec_f46d_99d5_2b3a
        );
        assert_eq!(
            falloff(Decay::Exponential, 3.0).to_bits(),
            0x3fa9_7db0_ccce_b0af
        );
        let boost = Boost::Freshness {
            field: "listed".to_owned(),
            origin: Some(0),
            half_life_secs: 3.0,
            weight: 1.0,
            label: None,
        };
        let (_, term) = contribution(&boost, Some(&json!({ "listed": -1 })), 0);
        assert_eq!(term.to_bits(), 0x3fe9_65fe_a53d_6e3d);
    }

    #[test]
    fn the_decays_start_at_one_and_fall() {
        for decay in [Decay::Exponential, Decay::Gaussian, Decay::Linear] {
            assert_eq!(falloff(decay, 0.0), 1.0, "{decay:?}");
            assert!(
                falloff(decay, 1.0) < 1.0 && falloff(decay, 2.0) < falloff(decay, 1.0)
                    || decay == Decay::Linear,
                "{decay:?}"
            );
        }
        assert_eq!(falloff(Decay::Linear, 1.0), 0.0);
        assert_eq!(falloff(Decay::Linear, 2.0), 0.0);
        assert!((falloff(Decay::Exponential, 1.0) - libm::exp(-1.0)).abs() < 1e-15);
        assert!((falloff(Decay::Gaussian, 2.0) - libm::exp(-4.0)).abs() < 1e-15);
    }

    // review focus 4
    #[test]
    fn a_negative_match_weight_buries_a_record_below_the_unboosted_ones() {
        let pinned = none();
        let lists = vec![dense(vec![
            listed("a", 0.0, json!({ "stock": true })),
            listed("b", 0.5, json!({ "stock": false })),
        ])];
        let boosts = [stocked(-5.0)];
        let by = spec(&boosts, Some(BaseScore::MinMax), &pinned);
        let ranked = rank(&lists, None, &by);
        assert_eq!(ids(&ranked), ["b", "a"]);
        let line = &ranked.hits[1].explanation.as_ref().unwrap().contributions[0];
        assert_eq!(line.label, "match");
        assert_eq!(
            (line.input, line.value),
            (ContributionInput::Matched(true), -5.0)
        );
    }

    #[test]
    fn contributions_are_summed_in_the_order_the_boosts_were_given() {
        let pinned = none();
        let lists = vec![dense(vec![listed("a", 0.0, json!({ "stock": true }))])];
        let run = |boosts: &[Boost]| {
            let by = spec(boosts, Some(BaseScore::MinMax), &pinned);
            rank(&lists, None, &by).hits[0].score.unwrap()
        };
        let big = [stocked(1e16), stocked(1.0), stocked(-1e16)];
        let swapped = [stocked(1e16), stocked(-1e16), stocked(1.0)];
        let (first, second) = (run(&big), run(&swapped));
        assert_eq!(first, (1.0f64 + 1e16 + 1.0 - 1e16) as f32);
        assert_eq!(second, (1.0f64 + 1e16 - 1e16 + 1.0) as f32);
        assert_ne!(
            first.to_bits(),
            second.to_bits(),
            "the order must matter here"
        );
    }

    #[test]
    fn min_base_drops_what_a_boost_would_have_rescued_and_min_final_the_rest() {
        let pinned = none();
        let lists = vec![dense(vec![
            listed("good", 0.2, json!({ "stock": false })),
            listed("weak", 1.8, json!({ "stock": true })),
            listed("mid", 1.0, json!({ "stock": false })),
        ])];
        let boosts = [stocked(10.0)];
        let mut by = spec(&boosts, Some(BaseScore::Similarity), &pinned);
        by.min_base = Some(0.3);
        let ranked = rank(&lists, None, &by);
        assert_eq!(ids(&ranked), ["good", "mid"], "a boost cannot rescue weak");
        assert_eq!(ranked.below_base, ["weak"]);
        let mut by = spec(&boosts, Some(BaseScore::Similarity), &pinned);
        by.min_final = Some(0.8);
        let ranked = rank(&lists, None, &by);
        assert_eq!(ids(&ranked), ["weak", "good"]);
        assert_eq!(ranked.below_final, ["mid"]);
    }

    #[test]
    fn a_pinned_candidate_a_floor_failed_is_held_with_what_was_computed() {
        let pinned: BTreeSet<String> = ["weak".to_owned()].into();
        let lists = vec![dense(vec![
            listed("good", 0.2, json!({ "stock": true })),
            listed("weak", 1.8, json!({ "stock": true })),
        ])];
        let boosts = [stocked(0.5)];
        let mut by = spec(&boosts, Some(BaseScore::Similarity), &pinned);
        by.min_base = Some(0.3);
        let ranked = rank(&lists, None, &by);
        assert_eq!(ids(&ranked), ["good"]);
        assert_eq!(ranked.held.len(), 1);
        assert_eq!(ranked.held[0].id, "weak");
        let explained = ranked.held[0].explanation.as_ref().unwrap();
        assert_eq!(explained.contributions.len(), 1);
        assert!(ranked.held[0].score.is_some());
        assert_eq!(ranked.below_base, ["weak"], "the trace still counts it");
    }

    #[test]
    fn equal_final_scores_come_back_in_id_order_whatever_the_list_order() {
        let pinned = none();
        let a = dense(vec![listed("m", 0.1, json!({}))]);
        let b = sparse(vec![listed("k", 5.0, json!({}))]);
        let by = spec(&[], Some(BaseScore::Rrf), &pinned);
        let forward = rank(&[a.clone(), b.clone()], Some(&rrf2()), &by);
        let backward = rank(&[b, a], Some(&rrf2()), &by);
        assert_eq!(ids(&forward), ["k", "m"]);
        assert_eq!(ids(&backward), ["k", "m"]);
        let bits = |r: &Ranked| -> Vec<u32> {
            r.hits.iter().map(|h| h.score.unwrap().to_bits()).collect()
        };
        assert_eq!(bits(&forward), bits(&backward));
    }

    #[test]
    fn an_unscored_request_keeps_the_plain_score_and_says_no_base() {
        let pinned = none();
        let lists = vec![dense(vec![listed("a", 0.5, json!({}))])];
        let ranked = rank(&lists, None, &spec(&[], None, &pinned));
        assert_eq!(ranked.hits[0].score, Some(-0.5));
        let explained = ranked.hits[0].explanation.as_ref().unwrap();
        assert_eq!(explained.base.kind, None);
        assert_eq!(explained.base.value, Some(-0.5));
        assert_eq!(explained.final_score, Some(-0.5));
    }

    #[test]
    fn the_base_defaults_follow_the_sources() {
        use crate::retrieval::request::SparseSource;
        let dense_one = SearchRequest::dense(vec![0.0], 3);
        let boosted = |r: SearchRequest| r.boost(stocked(1.0));
        assert_eq!(resolve_base(&dense_one, Metric::Cosine), None, "not scored");
        let one = boosted(dense_one.clone());
        assert_eq!(
            resolve_base(&one, Metric::Cosine),
            Some(BaseScore::Similarity)
        );
        assert_eq!(resolve_base(&one, Metric::L2), Some(BaseScore::MinMax));
        let alone = boosted(SearchRequest::sparse(vec![(1, 1.0)], 3));
        assert_eq!(
            resolve_base(&alone, Metric::Cosine),
            Some(BaseScore::MinMax)
        );
        let lookup = boosted(SearchRequest::lookup("sku", &["a"], 3));
        assert_eq!(resolve_base(&lookup, Metric::L2), Some(BaseScore::Rrf));
        let two = one
            .clone()
            .source(SourceSpec::Sparse(SparseSource::new(vec![(1, 1.0)])));
        assert_eq!(resolve_base(&two, Metric::Cosine), Some(BaseScore::Rrf));
        let named = one.base(Some(BaseScore::MinMax));
        assert_eq!(
            resolve_base(&named, Metric::Cosine),
            Some(BaseScore::MinMax)
        );
    }
}
