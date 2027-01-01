//! The walk both filter-first sources share: rank the rows an
//! attribute index resolved, then go down the ranking in growing chunks
//! (shadow check, predicate) until `top_k` match and the next row is strictly
//! farther. The dense and the sparse engine differ only in how a row is
//! scored and in the types of their candidates, so the stop rule, the
//! chunking, the predicate stage and the trace live here once.

use std::ops::Range;

use serde_json::Value;

use crate::document::predicate::Predicate;
use crate::document::trace::{BatchRecord, DropReason, Recorder, RowRecord, SourceStop};
use crate::error::Result;
use crate::segment::RangedSegment;

/// The most resolved rows an indexed source scores directly instead of
/// searching its vector index. Measured on a 100,000-row segment
/// of dimension 32 (`attr_index/first/`, 2026-11-24): filter-first was 17%
/// faster at 2,000 rows and 40% slower at 5,000, so the crossover is near
/// 3,000; this is that rounded down to a power of two. Wider vectors make
/// scoring each row dearer and move it down.
pub const FILTER_FIRST_MAX_ROWS: usize = 2_048;

/// Under [`FILTER_FIRST_MAX_ROWS`], a source goes filter-first only when the
/// filter is selective: its resolved rows are at most four times what the
/// cursor proposes first, or at most one in `FILTER_FIRST_SELECTIVITY` of the
/// segment's rows. A filter keeping 10% of a segment finds `top_k` matches
/// in the cursor's first few batches, cheaper than scoring every match.
pub(crate) const FILTER_FIRST_SELECTIVITY: usize = 16;

/// Whether a source of `rows` rows whose filter resolved to `resolved` rows,
/// proposing `first_batch` candidates first, goes filter-first.
pub(crate) fn goes_filter_first(resolved: usize, rows: u64, first_batch: usize) -> bool {
    let selective = resolved <= first_batch.saturating_mul(4)
        || (resolved as u64).saturating_mul(FILTER_FIRST_SELECTIVITY as u64) <= rows;
    resolved <= FILTER_FIRST_MAX_ROWS && selective
}

/// One resolved row with its exact distance (lower is closer).
pub(crate) struct Ranked {
    pub(crate) distance: f32,
    pub(crate) row: u32,
    pub(crate) id: String,
}

/// `rows` ordered by distance, ties by id.
pub(crate) fn rank(mut rows: Vec<Ranked>) -> Vec<Ranked> {
    rows.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then_with(|| a.id.cmp(&b.id))
    });
    rows
}

/// The chunks of a ranking, doubling in size so a near-by answer costs one
/// small fetch and a far one a few large.
pub(crate) struct Walk {
    next: usize,
    chunk: usize,
    top_k: usize,
}

impl Walk {
    pub(crate) fn new(top_k: usize) -> Self {
        Self {
            next: 0,
            chunk: top_k.max(1),
            top_k,
        }
    }

    /// The next range of `ranked` to test, or `None` when there is none
    /// left or `top_k` rows are kept and the next one is strictly farther
    /// than the `top_k`-th (a tie can still win on id). `kth` is the
    /// distance of the `top_k`-th kept row, once there are that many.
    pub(crate) fn next(&mut self, ranked: &[Ranked], kth: Option<f32>) -> Option<Range<usize>> {
        if self.top_k == 0 || self.next >= ranked.len() {
            return None;
        }
        if kth.is_some_and(|kth| ranked[self.next].distance > kth) {
            return None;
        }
        let range = self.next..(self.next + self.chunk).min(ranked.len());
        self.next = range.end;
        self.chunk = self.chunk.saturating_mul(2);
        Some(range)
    }
}

/// Record a row dropped for `reason` when tracing.
pub(crate) fn dropped(traced: &mut Option<Vec<RowRecord>>, id: &str, reason: DropReason) {
    if let Some(traced) = traced {
        traced.push(RowRecord {
            id: id.to_owned(),
            reason: Some(reason),
            distance: None,
        });
    }
}

/// The entries of `chunk` whose `live` flag (from the shadow check) is set;
/// the others are recorded as shadowed.
pub(crate) fn unshadowed_of<'r>(
    chunk: &'r [Ranked],
    live: Vec<bool>,
    traced: &mut Option<Vec<RowRecord>>,
) -> Vec<&'r Ranked> {
    let mut kept = Vec::new();
    for (entry, live) in chunk.iter().zip(live) {
        if live {
            kept.push(entry);
        } else {
            dropped(traced, &entry.id, DropReason::Shadowed);
        }
    }
    kept
}

/// A row that passed the predicate: the position in the `kept` slice, and
/// its attributes when they were fetched to test it.
pub(crate) struct Passed {
    pub(crate) at: usize,
    pub(crate) attrs: Option<Option<Value>>,
}

/// Test `filter` on `kept`, fetching only their attributes and only when
/// there is a filter. Ineligible rows are recorded; passing rows are recorded
/// with their distance.
///
/// # Errors
///
/// The read errors of the attribute fetch.
pub(crate) async fn passing(
    segment: &RangedSegment<'_>,
    filter: Option<&Predicate>,
    kept: &[&Ranked],
    traced: &mut Option<Vec<RowRecord>>,
) -> Result<Vec<Passed>> {
    let attrs = match filter {
        Some(_) => {
            let rows: Vec<u32> = kept.iter().map(|entry| entry.row).collect();
            Some(segment.attrs_of(&rows).await?)
        }
        None => None,
    };
    let mut passed = Vec::with_capacity(kept.len());
    for (at, entry) in kept.iter().enumerate() {
        let fetched = match (&attrs, filter) {
            (Some(fetched), Some(predicate)) => {
                if !predicate.matches(fetched[at].as_ref()) {
                    dropped(traced, &entry.id, DropReason::Ineligible);
                    continue;
                }
                Some(fetched[at].clone())
            }
            _ => None,
        };
        if let Some(traced) = traced {
            traced.push(RowRecord {
                id: entry.id.clone(),
                reason: None,
                distance: Some(entry.distance),
            });
        }
        passed.push(Passed { at, attrs: fetched });
    }
    Ok(passed)
}

/// Hand the walk's rows to the trace: one exhausted batch, since every
/// eligible row was scored.
pub(crate) fn finish(recorder: Option<&Recorder>, at: usize, traced: Option<Vec<RowRecord>>) {
    if let (Some(recorder), Some(rows)) = (recorder, traced) {
        recorder.batch(
            at,
            BatchRecord {
                rows,
                rest_lower_bound: None,
                exhausted: true,
            },
        );
        recorder.stop(at, SourceStop::Exhausted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranked(distances: &[f32]) -> Vec<Ranked> {
        rank(
            distances
                .iter()
                .enumerate()
                .map(|(i, &distance)| Ranked {
                    distance,
                    row: i as u32,
                    id: format!("id-{}", distances.len() - i),
                })
                .collect(),
        )
    }

    #[test]
    fn ties_rank_by_id() {
        let rows = ranked(&[1.0, 1.0, 0.5]);
        let ids: Vec<&str> = rows.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["id-1", "id-2", "id-3"]);
        assert_eq!(rows[0].distance, 0.5);
    }

    #[test]
    fn chunks_double_and_stop_on_a_strictly_farther_row() {
        let rows = ranked(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let mut walk = Walk::new(2);
        assert_eq!(walk.next(&rows, None), Some(0..2));
        assert_eq!(walk.next(&rows, None), Some(2..6));
        assert_eq!(walk.next(&rows, None), Some(6..7));
        assert_eq!(walk.next(&rows, None), None);
        let mut walk = Walk::new(2);
        walk.next(&rows, None);
        // The next row (3.0) is strictly farther than the 2nd kept (2.0).
        assert_eq!(walk.next(&rows, Some(2.0)), None);
        let mut walk = Walk::new(2);
        walk.next(&rows, None);
        // A tie with the k-th is still walked: it can win on id.
        assert_eq!(walk.next(&rows, Some(3.0)), Some(2..6));
    }

    #[test]
    fn no_rows_wanted_walks_nothing() {
        let rows = ranked(&[1.0]);
        assert_eq!(Walk::new(0).next(&rows, None), None);
    }
}
