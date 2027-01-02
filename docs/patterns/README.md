# Pattern language

Decisions that recur, each with the code and test that show it. `make patterns` checks those lines.

| Pattern | Problem |
|---|---|
| [Put-if-absent picks the sequence](put-if-absent-picks-the-sequence.md) | Order writes without a coordinator or a lock. |
| [An object is named by what it is](named-by-what-it-is.md) | Make reruns and races harmless. |
| [One decider per question](one-decider-per-question.md) | Keep them from drifting apart. |
| [Shadow before prune](shadow-before-prune.md) | Skipping a ruled-out row can bring back the older row it hid. |
| [A sidecar is handled everywhere](sidecar-family.md) | A path that forgets one silently drops data. |
| [Eligibility before ranking](eligibility-before-ranking.md) | A boost, pin or fusion can bring back what a filter removed. |
| [Write once, cache forever](write-once-cache-forever.md) | Invalidation is where caches go wrong. |
