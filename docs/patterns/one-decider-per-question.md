# One decider per question

Context: Two callers ask the same thing: a run and a report, a query and a compaction.

Problem: Keep them from drifting apart.

Forces: Copying the rule is quicker today.

Solution: One function answers: `gc::is_dead`, `Layer` and `NewestWins`, `reload_if_moved`.

Consequences: The function sits where both can reach it, which shapes the module map.

code: crates/itzma-core/src/domain/storage/gc.rs

test: crates/itzma-core/tests/inspect.rs::folded_and_merged_segments_show_as_live_and_dead
