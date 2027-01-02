# Write once, cache forever

Context: Reads of objects that never change.

Problem: Invalidation is where caches go wrong.

Forces: The manifest does change.

Solution: Cache only write-once objects and never the manifest; evict, never invalidate.

Consequences: Staleness is opt-in and bounded elsewhere.

code: crates/itzma-core/src/domain/readpath/cache.rs

test: crates/itzma-core/tests/decoded.rs
