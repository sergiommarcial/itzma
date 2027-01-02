# A sidecar is handled everywhere

Context: A segment has optional files beside `data.bin`.

Problem: A path that forgets one silently drops data.

Forces: Each new sidecar touches many paths.

Solution: Every path that handles one (merge, recover, inspect, gc) handles all of them.

Consequences: Adding a sidecar is a change in all those places, with a test per path.

code: crates/itzma-core/src/domain/storage/segment.rs

test: crates/itzma-core/tests/sidecars.rs::a_merge_carries_every_sidecar_to_the_bytes_of_one_fold
