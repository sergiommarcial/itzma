//! The read budget: a cap on how many bytes one query or one compaction run
//! may read.
//!
//! Every fetch of the run charges the same [`ReadBudget`] before it reads a
//! body. A run that would go over stops with
//! [`ItzmaError::ReadBudgetExceeded`] instead of growing until the process is
//! killed. The count is stored bytes, a stand-in for memory: it does not see
//! the extra weight of attributes once they are decoded.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::error::{ItzmaError, Result};

/// The default read budget of a [`Namespace`](crate::Namespace): 1 GiB.
pub const DEFAULT_READ_BUDGET: u64 = 1 << 30;

/// The ceiling and the running total a budget and its scopes share.
struct Shared {
    max: u64,
    used: AtomicU64,
}

/// A running total of bytes read, with a ceiling.
///
/// A [scope](Self::scoped) is a view of the same ceiling with its own tally and
/// a soft cap: everything it charges also counts against the budget
/// it came from, which still fails hard, while the cap only tells the engine
/// using the scope that it has spent what it was given.
pub(crate) struct ReadBudget {
    shared: Arc<Shared>,
    /// Bytes charged through this budget or a scope of it.
    tally: AtomicU64,
    /// The soft cap of a scope, `None` for a plain budget.
    cap: Option<u64>,
    /// Set by an engine that stopped because the cap was reached.
    truncated: AtomicBool,
}

impl ReadBudget {
    /// A budget of `max` bytes with nothing used.
    pub(crate) fn new(max: u64) -> Self {
        Self {
            shared: Arc::new(Shared {
                max,
                used: AtomicU64::new(0),
            }),
            tally: AtomicU64::new(0),
            cap: None,
            truncated: AtomicBool::new(false),
        }
    }

    /// A scope of this budget that charges the same ceiling and keeps its own
    /// tally against a soft `cap` of bytes.
    pub(crate) fn scoped(&self, cap: u64) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            tally: AtomicU64::new(0),
            cap: Some(cap),
            truncated: AtomicBool::new(false),
        }
    }

    /// One scope of this budget's cap for each of `parts` engine parts of the
    /// source it caps (an indexed segment, a flat run, the tail): none for a
    /// budget with no cap. A part checks its own tally and no other's, so
    /// whether it widens never depends on how far the parts running beside it
    /// have got.
    pub(crate) fn parts(&self, parts: usize) -> Vec<ReadBudget> {
        match self.cap {
            Some(cap) => (0..parts).map(|_| self.scoped(cap)).collect(),
            None => Vec::new(),
        }
    }

    /// Whether this scope has been charged its cap or more. Always false for a
    /// plain budget. The tally counts what was charged, so an engine asks this
    /// between rounds of work, never in the middle of one: which fetches a
    /// round makes then cannot depend on the order they finish in.
    pub(crate) fn cap_reached(&self) -> bool {
        self.cap
            .is_some_and(|cap| self.tally.load(Ordering::Relaxed) >= cap)
    }

    /// Record that an engine stopped on the cap with work left.
    pub(crate) fn mark_truncated(&self) {
        self.truncated.store(true, Ordering::Relaxed);
    }

    /// Whether an engine stopped on this scope's cap.
    pub(crate) fn truncated(&self) -> bool {
        self.truncated.load(Ordering::Relaxed)
    }

    /// A budget that never refuses, for callers that want the whole log.
    pub(crate) fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    /// Start over with nothing used: a scan gives each batch the whole budget.
    /// A fetch is charged to the batch that issued it.
    pub(crate) fn renew(&self) {
        self.shared.used.store(0, Ordering::Relaxed);
        self.tally.store(0, Ordering::Relaxed);
    }

    /// Bytes charged so far.
    #[cfg(test)]
    pub(crate) fn used(&self) -> u64 {
        self.shared.used.load(Ordering::Relaxed)
    }

    /// Bytes charged through this budget or scope.
    #[cfg(test)]
    pub(crate) fn tallied(&self) -> u64 {
        self.tally.load(Ordering::Relaxed)
    }

    /// Atomically reserve `bytes` if the total still fits, without the
    /// "stays counted" stickiness [`charge`](Self::charge) has: on
    /// failure, the budget is left exactly as it was, so a caller can try
    /// a smaller reservation afterward instead of being permanently
    /// blocked by a bigger first attempt. This is what lets the fetch
    /// planner's budget fallback decide between a merged and an
    /// unmerged plan atomically: deciding from a snapshot of the room left
    /// and charging later would leave a window where a concurrent caller
    /// sharing the same budget charges in between, so the snapshot the
    /// decision was made on is already stale by the time it is acted on.
    /// There is no matching `release`: every caller either keeps a
    /// reservation it won or never won one to begin with, so nothing here
    /// ever needs giving back (YAGNI — add the pair back if a caller
    /// actually needs it).
    pub(crate) fn try_reserve(&self, bytes: u64) -> bool {
        let mut before = self.shared.used.load(Ordering::Relaxed);
        loop {
            let after = before.saturating_add(bytes);
            if after > self.shared.max {
                return false;
            }
            match self.shared.used.compare_exchange_weak(
                before,
                after,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.tally.fetch_add(bytes, Ordering::Relaxed);
                    return true;
                }
                Err(actual) => before = actual,
            }
        }
    }

    /// Add `bytes` for the object at `path`.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::ReadBudgetExceeded`] if the total would pass the ceiling.
    /// The bytes stay counted, so every later charge fails too.
    pub(crate) fn charge(&self, path: &str, bytes: u64) -> Result<()> {
        // A manual compare-exchange loop, not `fetch_update` (deprecated in
        // favor of `try_update`, which this crate's MSRV of 1.87 does not
        // have yet): `compare_exchange_weak` has been stable since 1.34, so
        // this works on every supported toolchain without picking a side.
        let mut before = self.shared.used.load(Ordering::Relaxed);
        loop {
            let after = before.saturating_add(bytes);
            match self.shared.used.compare_exchange_weak(
                before,
                after,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => before = actual,
            }
        }
        self.tally.fetch_add(bytes, Ordering::Relaxed);
        let needed = before.saturating_add(bytes);
        if needed > self.shared.max {
            return Err(ItzmaError::ReadBudgetExceeded {
                path: path.to_string(),
                needed,
                max: self.shared.max,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn over(err: ItzmaError) -> (String, u64, u64) {
        match err {
            ItzmaError::ReadBudgetExceeded { path, needed, max } => (path, needed, max),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_scope_charges_the_budget_it_came_from_and_keeps_its_own_tally() {
        let budget = ReadBudget::new(100);
        let one = budget.scoped(50);
        let two = budget.scoped(50);
        one.charge("a", 30).unwrap();
        two.charge("b", 10).unwrap();
        assert_eq!(budget.used(), 40);
        assert_eq!((one.tallied(), two.tallied()), (30, 10));
    }

    #[test]
    fn a_scope_never_refuses_on_its_cap_but_the_budget_still_fails_hard() {
        let budget = ReadBudget::new(100);
        let scope = budget.scoped(10);
        scope.charge("a", 60).unwrap();
        assert!(scope.cap_reached());
        let (_, needed, max) = over(scope.charge("b", 50).unwrap_err());
        assert_eq!((needed, max), (110, 100));
    }

    #[test]
    fn the_cap_is_reached_at_the_cap_and_not_before() {
        let budget = ReadBudget::new(100);
        let scope = budget.scoped(10);
        scope.charge("a", 9).unwrap();
        assert!(!scope.cap_reached());
        assert!(scope.try_reserve(1));
        assert!(scope.cap_reached());
        assert!(!budget.cap_reached(), "a plain budget has no cap");
    }

    #[test]
    fn truncation_is_marked_on_the_scope_alone() {
        let budget = ReadBudget::new(100);
        let scope = budget.scoped(1);
        assert!(!scope.truncated());
        scope.mark_truncated();
        assert!(scope.truncated());
        assert!(!budget.truncated());
    }

    #[test]
    fn the_default_is_one_gib() {
        assert_eq!(DEFAULT_READ_BUDGET, 1024 * 1024 * 1024);
    }

    #[test]
    fn charges_add_up_and_the_total_may_reach_the_ceiling() {
        let budget = ReadBudget::new(10);
        budget.charge("a", 4).unwrap();
        budget.charge("b", 6).unwrap();
    }

    #[test]
    fn one_byte_over_fails_and_names_the_object_and_the_total() {
        let budget = ReadBudget::new(10);
        budget.charge("a", 4).unwrap();
        let (path, needed, max) = over(budget.charge("b", 7).unwrap_err());
        assert_eq!((path.as_str(), needed, max), ("b", 11, 10));
    }

    #[test]
    fn a_refused_charge_stays_counted() {
        let budget = ReadBudget::new(10);
        budget.charge("a", 11).unwrap_err();
        let (_, needed, _) = over(budget.charge("b", 0).unwrap_err());
        assert_eq!(needed, 11);
    }

    #[test]
    fn a_budget_of_zero_allows_nothing_but_nothing() {
        let budget = ReadBudget::new(0);
        budget.charge("a", 0).unwrap();
        budget.charge("a", 1).unwrap_err();
    }

    #[test]
    fn unlimited_never_refuses_and_does_not_wrap() {
        let budget = ReadBudget::unlimited();
        budget.charge("a", u64::MAX).unwrap();
        budget.charge("b", u64::MAX).unwrap();
    }

    #[test]
    fn try_reserve_does_not_stick_on_failure_unlike_charge() {
        let budget = ReadBudget::new(10);
        assert!(!budget.try_reserve(11), "too big to reserve");
        // Unlike `charge`, a failed `try_reserve` leaves the budget exactly
        // as it was — a caller that tried a merged plan and lost can still
        // try a smaller unmerged one afterward.
        assert_eq!(budget.used(), 0);
        assert!(budget.try_reserve(10), "now it fits exactly");
        assert_eq!(budget.used(), 10);
    }

    #[test]
    fn concurrent_try_reserve_never_lets_the_total_exceed_max() {
        // The scenario Finding 3 was about: two sources sharing one budget
        // each see "room" and both try to reserve a merged (expensive)
        // plan at once. At most one of them may win when only one plan's
        // worth of room exists.
        let budget = Arc::new(ReadBudget::new(100));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let budget = Arc::clone(&budget);
                std::thread::spawn(move || budget.try_reserve(60))
            })
            .collect();
        let wins: usize = threads
            .into_iter()
            .map(|t| t.join().unwrap())
            .filter(|&won| won)
            .count();
        assert_eq!(
            wins, 1,
            "only one 60-byte reservation fits in a 100-byte budget"
        );
        assert_eq!(budget.used(), 60);
    }

    #[test]
    fn charges_from_many_threads_add_up() {
        let budget = Arc::new(ReadBudget::new(1000));
        let threads: Vec<_> = (0..10)
            .map(|_| {
                let budget = Arc::clone(&budget);
                std::thread::spawn(move || {
                    for _ in 0..10 {
                        budget.charge("a", 10).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        budget.charge("a", 1).unwrap_err();
    }
}
