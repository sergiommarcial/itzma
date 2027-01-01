# An object is named by what it is

Context: Background work that any process may run, twice or at once.

Problem: Make reruns and races harmless.

Forces: Locks are unreliable across machines.

Solution: Name the object after its inputs (a segment is its WAL range) so its bytes are a function of its name. Write with put-if-absent; an existing object is compared.

Consequences: Encoders must be deterministic.

code: crates/itzma-core/src/domain/storage/compaction/mod.rs

test: crates/itzma-core/tests/compaction.rs::a_rerun_reuses_its_orphan_after_a_streamed_compare
