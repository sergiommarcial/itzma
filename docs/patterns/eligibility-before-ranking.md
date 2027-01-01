# Eligibility before ranking

Context: A request filters and ranks.

Problem: A boost, pin or fusion can bring back what a filter removed.

Forces: Ranking code wants to see everything.

Solution: Decide eligibility inside the sources; nothing later adds a record back.

Consequences: Boosts see only what sources returned.

code: crates/itzma-core/src/domain/attribute/eligible.rs

test: crates/itzma-core/tests/filtered_query.rs
