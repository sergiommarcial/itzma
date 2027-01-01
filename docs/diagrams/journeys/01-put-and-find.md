# Put documents in and find them

An application developer.

```mermaid
sequenceDiagram
  actor Dev as Developer
  participant N as Namespace
  participant S as Object store
  Dev->>N: create(schema)
  N->>S: put-if-absent schema.json and manifest
  Dev->>N: upsert(documents)
  N->>S: put-if-absent wal/seq
  alt another writer took the seq
    N->>S: list, jump past, retry
  end
  N-->>Dev: seq, durable
  Dev->>N: search(request)
  N->>S: get manifest, list the WAL tail
  N->>S: read indexes, segments
  N-->>Dev: hits and a snapshot
  Dev->>N: search(cursor)
  N-->>Dev: next page of the same snapshot
```
