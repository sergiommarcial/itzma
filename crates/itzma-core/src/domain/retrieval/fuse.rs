//! Fusing the lists of several sources into one answer.
//!
//! Every source returns its best eligible records ranked by exact score.
//! Reciprocal rank fusion gives a record `weight / (k + rank)` for each list
//! it is in; ranks only, so lists on different scales (a distance, a dot
//! product) need no normalization. The sums are taken in `f64`, in ascending
//! order of value so the result does not depend on the order the sources were
//! given in, and cast to `f32` once. Ties break by id.

use std::collections::BTreeMap;

use super::request::{Fusion, SearchHit, SourceMatch};

/// What kind of source produced a list, which decides what a hit's score is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceKind {
    Dense,
    Sparse,
    Lookup,
}

/// One record a source returned.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ListedHit {
    pub(crate) id: String,
    /// The source's own value: a distance (dense), a dot product (sparse),
    /// none (lookup).
    pub(crate) raw: Option<f32>,
    pub(crate) attrs: Option<serde_json::Value>,
}

/// One source's records, best first.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SourceList {
    pub(crate) kind: SourceKind,
    pub(crate) hits: Vec<ListedHit>,
    /// The source stopped on its `max_bytes` with more to look at.
    pub(crate) truncated: bool,
    /// What a graph source's walk did and the state of the edges namespace it
    /// read.
    pub(crate) graph: Option<crate::retrieval::GraphTrace>,
}

/// A request's reciprocal rank fusion with its defaults filled in: one weight
/// per source.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedFusion {
    pub(crate) k: u32,
    pub(crate) weights: Vec<f64>,
    /// `Fusion::BestRank`: `k` and `weights` do not apply.
    pub(crate) best_rank: bool,
}

/// The fusion of a fused request (several sources, or `Rrf` named; the request
/// check refuses `Single` over several): `fusion`'s own `k` and weights, else
/// the default `k` and equal weights for `sources` sources.
pub(crate) fn resolve(fusion: Option<&Fusion>, sources: usize) -> ResolvedFusion {
    match fusion {
        Some(Fusion::Rrf { k, weights }) => ResolvedFusion {
            k: *k,
            weights: weights.clone().unwrap_or_else(|| vec![1.0; sources]),
            best_rank: false,
        },
        Some(Fusion::BestRank) => ResolvedFusion {
            k: super::request::DEFAULT_RRF_K,
            weights: vec![1.0; sources],
            best_rank: true,
        },
        _ => ResolvedFusion {
            k: super::request::DEFAULT_RRF_K,
            weights: vec![1.0; sources],
            best_rank: false,
        },
    }
}

/// A fused candidate and the `f64` score its hit's `f32` one was cut from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Scored {
    pub(crate) hit: SearchHit,
    pub(crate) score: Option<f64>,
}

/// The answer of `lists` under `fusion`, at most `top_k` hits, best first.
#[cfg(test)]
pub(crate) fn fuse(lists: &[SourceList], fusion: &ResolvedFusion, top_k: usize) -> Vec<SearchHit> {
    fuse_all(lists, fusion)
        .into_iter()
        .take(top_k)
        .map(|scored| scored.hit)
        .collect()
}

/// Every candidate of `lists` under `fusion`, best first, none cut: what the
/// ranking stages work on.
pub(crate) fn fuse_all(lists: &[SourceList], fusion: &ResolvedFusion) -> Vec<Scored> {
    if fusion.best_rank {
        best_rank(lists)
    } else {
        rrf(lists, fusion.k, &fusion.weights)
    }
}

/// One list's records in its own order and score, without fusion: `-raw`
/// for a dense list, `raw` for a sparse one, none for a lookup.
pub(crate) fn single_all(list: &SourceList) -> Vec<Scored> {
    list.hits
        .iter()
        .enumerate()
        .map(|(at, hit)| {
            let score = hit.raw.map(|raw| match list.kind {
                SourceKind::Dense => -f64::from(raw),
                SourceKind::Sparse | SourceKind::Lookup => f64::from(raw),
            });
            Scored {
                hit: SearchHit {
                    id: hit.id.clone(),
                    score: score.map(|s| s as f32),
                    sources: vec![SourceMatch {
                        source: 0,
                        raw: hit.raw,
                        rank: at as u32 + 1,
                        label: None,
                    }],
                    attrs: hit.attrs.clone(),
                    geo_distance_m: None,
                    explanation: None,
                    group: None,
                },
                score,
            }
        })
        .collect()
}

/// A record being fused: its terms, where it was listed and its attributes.
struct Candidate {
    terms: Vec<f64>,
    sources: Vec<SourceMatch>,
    attrs: Option<serde_json::Value>,
}

/// The sum of `terms`, taken in ascending order so it is the same whatever
/// order the sources came in: addition in `f64` is not associative.
pub(crate) fn sum_terms(terms: &mut [f64]) -> f64 {
    terms.sort_by(f64::total_cmp);
    terms.iter().sum()
}

/// Best-rank fusion: a record's rank is its best rank in any list and its
/// score `1 / rank`, in (0, 1]. Ties go to the record more lists returned,
/// then to the smaller id. No sum is taken, so list order cannot change a bit.
fn best_rank(lists: &[SourceList]) -> Vec<Scored> {
    let mut candidates: BTreeMap<&str, (u32, Candidate)> = BTreeMap::new();
    for (source, list) in lists.iter().enumerate() {
        for (at, hit) in list.hits.iter().enumerate() {
            let rank = at as u32 + 1;
            let (best, candidate) = candidates.entry(hit.id.as_str()).or_insert_with(|| {
                (
                    rank,
                    Candidate {
                        terms: Vec::new(),
                        sources: Vec::new(),
                        attrs: hit.attrs.clone(),
                    },
                )
            });
            *best = (*best).min(rank);
            candidate.sources.push(SourceMatch {
                source,
                raw: hit.raw,
                rank,
                label: None,
            });
        }
    }
    let mut scored: Vec<Scored> = candidates
        .into_iter()
        .map(|(id, (best, candidate))| {
            let score = 1.0 / f64::from(best);
            Scored {
                hit: SearchHit {
                    id: id.to_owned(),
                    score: Some(score as f32),
                    sources: candidate.sources,
                    attrs: candidate.attrs,
                    geo_distance_m: None,
                    explanation: None,
                    group: None,
                },
                score: Some(score),
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        let (a_score, b_score) = (a.hit.score.unwrap_or(0.0), b.hit.score.unwrap_or(0.0));
        b_score
            .total_cmp(&a_score)
            .then_with(|| b.hit.sources.len().cmp(&a.hit.sources.len()))
            .then_with(|| a.hit.id.cmp(&b.hit.id))
    });
    scored
}

fn rrf(lists: &[SourceList], k: u32, weights: &[f64]) -> Vec<Scored> {
    let mut candidates: BTreeMap<&str, Candidate> = BTreeMap::new();
    for (source, list) in lists.iter().enumerate() {
        let weight = weights.get(source).copied().unwrap_or(1.0);
        for (at, hit) in list.hits.iter().enumerate() {
            let rank = at as u32 + 1;
            let candidate = candidates
                .entry(hit.id.as_str())
                .or_insert_with(|| Candidate {
                    terms: Vec::new(),
                    sources: Vec::new(),
                    attrs: hit.attrs.clone(),
                });
            candidate
                .terms
                .push(weight / (f64::from(k) + f64::from(rank)));
            candidate.sources.push(SourceMatch {
                source,
                raw: hit.raw,
                rank,
                label: None,
            });
        }
    }
    let mut scored: Vec<Scored> = candidates
        .into_iter()
        .map(|(id, mut candidate)| {
            let score = sum_terms(&mut candidate.terms);
            Scored {
                hit: SearchHit {
                    id: id.to_owned(),
                    score: Some(score as f32),
                    sources: candidate.sources,
                    attrs: candidate.attrs,
                    geo_distance_m: None,
                    explanation: None,
                    group: None,
                },
                score: Some(score),
            }
        })
        .collect();
    scored.sort_by(|a, b| {
        let (a_score, b_score) = (a.hit.score.unwrap_or(0.0), b.hit.score.unwrap_or(0.0));
        b_score
            .total_cmp(&a_score)
            .then_with(|| a.hit.id.cmp(&b.hit.id))
    });
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(kind: SourceKind, ids: &[(&str, Option<f32>)]) -> SourceList {
        SourceList {
            kind,
            truncated: false,
            graph: None,
            hits: ids
                .iter()
                .map(|(id, raw)| ListedHit {
                    id: (*id).to_owned(),
                    raw: *raw,
                    attrs: Some(serde_json::json!({ "from": *id })),
                })
                .collect(),
        }
    }

    fn rrf_of(k: u32, weights: &[f64]) -> ResolvedFusion {
        ResolvedFusion {
            k,
            weights: weights.to_vec(),
            best_rank: false,
        }
    }

    fn ids(hits: &[SearchHit]) -> Vec<&str> {
        hits.iter().map(|h| h.id.as_str()).collect()
    }

    #[test]
    fn one_list_scores_by_its_ranks_alone_and_is_cut_at_top_k() {
        let dense = list(SourceKind::Dense, &[("a", Some(0.5)), ("b", Some(2.0))]);
        let hits = fuse(&[dense], &rrf_of(60, &[1.0]), 10);
        assert_eq!(ids(&hits), ["a", "b"]);
        assert_eq!(hits[0].score, Some((1.0 / 61.0) as f32));
        assert_eq!(hits[1].sources[0].rank, 2);
        let lookup = list(SourceKind::Lookup, &[("b", None), ("a", None)]);
        let hits = fuse(&[lookup], &rrf_of(60, &[1.0]), 1);
        assert_eq!(ids(&hits), ["b"], "lookup order, cut at top_k");
        assert!(hits[0].sources[0].raw.is_none());
    }

    #[test]
    fn two_lists_add_their_reciprocal_ranks() {
        let dense = list(SourceKind::Dense, &[("a", Some(0.1)), ("b", Some(0.2))]);
        let sparse = list(SourceKind::Sparse, &[("b", Some(9.0)), ("c", Some(1.0))]);
        let hits = fuse(&[dense, sparse], &rrf_of(60, &[1.0, 1.0]), 10);
        // b is rank 2 in the first list and rank 1 in the second.
        assert_eq!(ids(&hits), ["b", "a", "c"]);
        assert_eq!(hits[0].score, Some((1.0 / 62.0 + 1.0 / 61.0) as f32));
        assert_eq!(hits[1].score, Some((1.0 / 61.0) as f32));
        assert_eq!(hits[2].score, Some((1.0 / 62.0) as f32));
        // One hit per id, both matches, in source order, the first listing's attrs.
        assert_eq!(
            hits[0].sources,
            vec![
                SourceMatch {
                    source: 0,
                    raw: Some(0.2),
                    rank: 2,
                    label: None,
                },
                SourceMatch {
                    source: 1,
                    raw: Some(9.0),
                    rank: 1,
                    label: None,
                },
            ]
        );
        assert_eq!(hits[0].attrs, Some(serde_json::json!({ "from": "b" })));
    }

    #[test]
    fn weights_scale_a_term() {
        let a = list(SourceKind::Dense, &[("a", Some(0.1))]);
        let b = list(SourceKind::Sparse, &[("b", Some(1.0))]);
        let hits = fuse(&[a, b], &rrf_of(60, &[1.0, 2.0]), 10);
        assert_eq!(ids(&hits), ["b", "a"]);
        assert_eq!(hits[0].score, Some((2.0 / 61.0) as f32));
    }

    #[test]
    fn equal_scores_come_back_in_id_order_whatever_the_list_order() {
        let first = list(SourceKind::Dense, &[("zed", Some(0.1))]);
        let second = list(SourceKind::Sparse, &[("amy", Some(5.0))]);
        let fusion = rrf_of(60, &[1.0, 1.0]);
        let one = fuse(&[first.clone(), second.clone()], &fusion, 10);
        let other = fuse(&[second, first], &fusion, 10);
        assert_eq!(ids(&one), ["amy", "zed"]);
        assert_eq!(ids(&other), ["amy", "zed"]);
        assert_eq!(one[0].score, other[0].score);
    }

    #[test]
    fn an_empty_list_contributes_nothing_and_keeps_the_others_ranks() {
        let dense = list(SourceKind::Dense, &[("a", Some(0.1)), ("b", Some(0.2))]);
        let empty = list(SourceKind::Sparse, &[]);
        let hits = fuse(&[dense, empty], &rrf_of(60, &[1.0, 1.0]), 10);
        assert_eq!(ids(&hits), ["a", "b"]);
        assert_eq!(hits[0].score, Some((1.0 / 61.0) as f32));
        assert_eq!(hits[1].score, Some((1.0 / 62.0) as f32));
    }

    #[test]
    fn three_sources_give_the_same_bits_in_every_order() {
        let lists = [
            list(
                SourceKind::Dense,
                &[("a", Some(0.1)), ("b", Some(0.2)), ("c", Some(0.3))],
            ),
            list(
                SourceKind::Sparse,
                &[("c", Some(3.0)), ("a", Some(2.0)), ("d", Some(1.0))],
            ),
            list(SourceKind::Lookup, &[("b", None), ("a", None), ("c", None)]),
        ];
        let fusion = rrf_of(7, &[1.0, 0.7, 1.3]);
        let baseline = fuse(&lists, &fusion, 10);
        let by_id = |hits: &[SearchHit]| -> Vec<(String, u32)> {
            hits.iter()
                .map(|h| (h.id.clone(), h.score.unwrap().to_bits()))
                .collect()
        };
        for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let permuted: Vec<SourceList> = order.iter().map(|&i| lists[i].clone()).collect();
            let weights: Vec<f64> = order.iter().map(|&i| [1.0, 0.7, 1.3][i]).collect();
            let got = fuse(&permuted, &rrf_of(7, &weights), 10);
            assert_eq!(by_id(&got), by_id(&baseline), "{order:?}");
        }
    }

    #[test]
    fn a_sum_does_not_depend_on_the_order_of_its_terms() {
        // Taken as given, 1e16 + 1 + 1 is 1e16 (each 1 is lost) and
        // 1 + 1 + 1e16 is 1e16 + 2.
        let (mut up, mut down) = ([1.0, 1.0, 1e16], [1e16, 1.0, 1.0]);
        assert_ne!(down.iter().sum::<f64>(), up.iter().sum::<f64>());
        assert_eq!(sum_terms(&mut up).to_bits(), sum_terms(&mut down).to_bits());
        assert_eq!(sum_terms(&mut [3.0, 1.0, 2.0]), 6.0);
    }

    #[test]
    fn a_random_fusion_matches_a_naive_one() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        for round in 0..200 {
            let sources = 1 + next(4) as usize;
            let lists: Vec<SourceList> = (0..sources)
                .map(|_| {
                    let mut seen = std::collections::BTreeSet::new();
                    let hits: Vec<(String, Option<f32>)> = (0..next(12))
                        .filter_map(|_| {
                            let id = format!("id-{:02}", next(15));
                            seen.insert(id.clone()).then_some((id, Some(0.0)))
                        })
                        .collect();
                    let refs: Vec<(&str, Option<f32>)> =
                        hits.iter().map(|(id, raw)| (id.as_str(), *raw)).collect();
                    list(SourceKind::Dense, &refs)
                })
                .collect();
            let top_k = 1 + next(10) as usize;
            let k = 1 + next(100) as u32;
            let weights = vec![1.0; sources];
            let got = fuse(&lists, &rrf_of(k, &weights), top_k);
            assert!(got.len() <= top_k, "round {round}");
            let mut unique: Vec<&str> = ids(&got);
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), got.len(), "round {round}: ids are unique");
            for pair in got.windows(2) {
                let (a, b) = (pair[0].score.unwrap(), pair[1].score.unwrap());
                assert!(
                    a > b || (a == b && pair[0].id < pair[1].id),
                    "round {round}"
                );
            }
            for hit in &got {
                let naive: f64 = lists
                    .iter()
                    .filter_map(|l| {
                        l.hits
                            .iter()
                            .position(|h| h.id == hit.id)
                            .map(|at| 1.0 / (f64::from(k) + at as f64 + 1.0))
                    })
                    .sum();
                let got_score = f64::from(hit.score.unwrap());
                assert!(
                    (got_score - naive).abs() <= naive * 1e-6,
                    "round {round}: {}",
                    hit.id
                );
            }
        }
    }

    #[test]
    fn the_defaults_fill_in_k_and_equal_weights() {
        assert_eq!(resolve(None, 3), rrf_of(60, &[1.0; 3]));
        assert_eq!(
            resolve(
                Some(&Fusion::Rrf {
                    k: 5,
                    weights: None
                }),
                2
            ),
            rrf_of(5, &[1.0; 2])
        );
        assert_eq!(
            resolve(
                Some(&Fusion::Rrf {
                    k: 5,
                    weights: Some(vec![2.0, 0.5])
                }),
                2
            ),
            rrf_of(5, &[2.0, 0.5])
        );
    }

    fn best(k: u32) -> ResolvedFusion {
        ResolvedFusion {
            k,
            weights: vec![1.0, 1.0],
            best_rank: true,
        }
    }

    #[test]
    fn a_record_in_two_lists_is_ranked_by_its_best_rank_and_keeps_both_matches() {
        let one = list(
            SourceKind::Dense,
            &[("a", Some(0.1)), ("shared", Some(0.2))],
        );
        let two = list(
            SourceKind::Dense,
            &[("shared", Some(0.3)), ("c", Some(0.4))],
        );
        let hits = fuse(&[one, two], &best(60), 10);
        // shared: best rank 1 (in list two) and two lists, so it beats a, which is
        // also rank 1 but in one list.
        assert_eq!(ids(&hits), ["shared", "a", "c"]);
        assert_eq!(hits[0].score, Some(1.0));
        assert_eq!(hits[1].score, Some(1.0));
        assert_eq!(hits[2].score, Some(0.5));
        let seen: Vec<(usize, u32)> = hits[0].sources.iter().map(|m| (m.source, m.rank)).collect();
        assert_eq!(seen, [(0, 2), (1, 1)]);
    }

    #[test]
    fn best_rank_ties_go_to_more_lists_then_id() {
        let one = list(SourceKind::Dense, &[("b", None), ("x", None)]);
        let two = list(SourceKind::Dense, &[("a", None), ("x", None)]);
        let hits = fuse(&[one, two], &best(60), 10);
        // b and a tie at rank 1 with one list each: id order. x is rank 2 twice.
        assert_eq!(ids(&hits), ["a", "b", "x"]);
        let one = list(SourceKind::Dense, &[("z", None)]);
        let two = list(SourceKind::Dense, &[("a", None), ("z", None)]);
        let hits = fuse(&[one, two], &best(60), 10);
        assert_eq!(ids(&hits), ["z", "a"], "z is in two lists, at best rank 1");
    }

    #[test]
    fn best_rank_does_not_depend_on_the_order_of_the_lists() {
        let lists = [
            list(
                SourceKind::Dense,
                &[("a", Some(0.1)), ("b", Some(0.2)), ("c", Some(0.3))],
            ),
            list(
                SourceKind::Sparse,
                &[("c", Some(9.0)), ("a", Some(8.0)), ("d", Some(7.0))],
            ),
            list(SourceKind::Dense, &[("d", Some(0.1)), ("b", Some(0.5))]),
        ];
        let fusion = ResolvedFusion {
            k: 60,
            weights: vec![1.0; 3],
            best_rank: true,
        };
        let forward: Vec<(String, u32)> = fuse(&lists, &fusion, 10)
            .into_iter()
            .map(|h| (h.id, h.score.unwrap().to_bits()))
            .collect();
        let mut reversed = lists.to_vec();
        reversed.reverse();
        let back: Vec<(String, u32)> = fuse(&reversed, &fusion, 10)
            .into_iter()
            .map(|h| (h.id, h.score.unwrap().to_bits()))
            .collect();
        assert_eq!(forward, back);
    }

    #[test]
    fn best_rank_equals_a_naive_reference_on_random_lists() {
        let mut state = 12345u64;
        let mut next = move |n: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        for _ in 0..50 {
            let lists: Vec<SourceList> = (0..1 + next(4))
                .map(|_| {
                    let mut seen = std::collections::BTreeSet::new();
                    let ids: Vec<String> = (0..next(8))
                        .map(|_| format!("id{}", next(10)))
                        .filter(|id| seen.insert(id.clone()))
                        .collect();
                    let hits: Vec<(&str, Option<f32>)> =
                        ids.iter().map(|id| (id.as_str(), None)).collect();
                    list(SourceKind::Lookup, &hits)
                })
                .collect();
            let fusion = ResolvedFusion {
                k: 60,
                weights: vec![1.0; lists.len()],
                best_rank: true,
            };
            let mut naive: Vec<(String, usize, usize)> = Vec::new();
            for list in &lists {
                for (at, hit) in list.hits.iter().enumerate() {
                    match naive.iter_mut().find(|(id, ..)| *id == hit.id) {
                        Some(entry) => {
                            entry.1 = entry.1.min(at + 1);
                            entry.2 += 1;
                        }
                        None => naive.push((hit.id.clone(), at + 1, 1)),
                    }
                }
            }
            naive.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let got: Vec<String> = fuse(&lists, &fusion, usize::MAX)
                .into_iter()
                .map(|h| h.id)
                .collect();
            let want: Vec<String> = naive.into_iter().map(|(id, ..)| id).collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn best_rank_resolves_from_the_request_and_an_empty_list_changes_nothing() {
        assert!(resolve(Some(&Fusion::BestRank), 2).best_rank);
        assert!(!resolve(Some(&Fusion::rrf()), 2).best_rank);
        let one = list(SourceKind::Dense, &[("a", Some(0.1))]);
        let none = list(SourceKind::Sparse, &[]);
        assert_eq!(
            fuse(&[one.clone(), none], &best(60), 5),
            fuse(&[one], &best(60), 5)
        );
    }

    #[test]
    fn fuse_all_is_fuse_before_the_cut() {
        let dense = list(SourceKind::Dense, &[("a", Some(0.1)), ("b", Some(0.2))]);
        let sparse = list(SourceKind::Sparse, &[("b", Some(9.0)), ("c", Some(1.0))]);
        let fusion = rrf_of(60, &[1.0, 1.0]);
        let all = fuse_all(&[dense.clone(), sparse.clone()], &fusion);
        let cut = fuse(&[dense, sparse], &fusion, 2);
        assert_eq!(all.len(), 3);
        let first: Vec<SearchHit> = all.iter().take(2).map(|s| s.hit.clone()).collect();
        assert_eq!(first, cut);
        // The f64 score the f32 one was cut from.
        let top = all[0].score.unwrap();
        assert_eq!(top, 1.0 / 62.0 + 1.0 / 61.0);
        assert_eq!(all[0].hit.score, Some(top as f32));
    }

    #[test]
    fn single_all_keeps_one_lists_order_and_native_scores() {
        let dense = list(SourceKind::Dense, &[("a", Some(0.5)), ("b", Some(2.0))]);
        let all = single_all(&dense);
        assert_eq!(all[0].score, Some(-0.5));
        assert_eq!(all[1].hit.sources[0].rank, 2);
        let sparse = single_all(&list(SourceKind::Sparse, &[("a", Some(3.0))]));
        assert_eq!(sparse[0].hit.score, Some(3.0));
        let lookup = single_all(&list(SourceKind::Lookup, &[("a", None)]));
        assert_eq!(lookup[0].hit.score, None);
        assert_eq!(lookup[0].score, None);
    }
}
