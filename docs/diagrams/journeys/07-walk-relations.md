# Follow relations to find passages

A GraphRAG builder. Edges are records in a namespace of their own.

```mermaid
sequenceDiagram
  actor Dev
  participant N as Chunk namespace
  participant E as Edge namespace
  Dev->>N: search(graph source, filter)
  loop one or two hops
    N->>E: lookup edges of the frontier
  end
  N->>N: rank chunks linked to visited entities
  N-->>Dev: hits and truncated sources
```
