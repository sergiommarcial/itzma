# Load in bulk and read everything out

A data engineer.

```mermaid
sequenceDiagram
  actor Eng as Data engineer
  participant N as Namespace
  participant S as Object store
  Eng->>N: upsert_stream(batches)
  loop each chunk
    N->>S: put-if-absent wal/seq
  end
  Eng->>N: compact
  N->>S: write segment, then swap the manifest
  Eng->>N: scan_splits(n)
  Eng->>N: scan(range)
  N-->>Eng: batches
```
