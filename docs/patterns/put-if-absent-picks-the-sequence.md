# Put-if-absent picks the sequence

Context: Many writers, one bucket, no server.

Problem: Order writes without a coordinator or a lock.

Forces: A coordinator would be a server to run. Object stores give one atomic primitive.

Solution: Create the key of the next sequence number with put-if-absent. A loser lists, jumps past what is taken and tries again, at most 32 times.

Consequences: Contention costs requests. A WAL object can never be deleted, only fenced.

code: crates/itzma-core/src/domain/durability/wal.rs

test: crates/itzma-core/tests/concurrency.rs::concurrent_writers_get_unique_contiguous_seqs
