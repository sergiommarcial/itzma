# Shadow before prune

Context: Newer data hides older, and filters or indexes rule rows out.

Problem: Skipping a ruled-out row can bring back the older row it hid.

Forces: Pruning saves reads.

Solution: A ruled-out row keeps its place in the merge and still shadows.

Consequences: Ids of skipped blocks are still read.

code: crates/itzma-core/src/domain/document/layer.rs

test: crates/itzma-core/tests/filter_first.rs::filter_first_respects_shadowing
