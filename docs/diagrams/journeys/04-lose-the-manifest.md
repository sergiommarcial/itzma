# Get a namespace back

An operator whose manifest is gone or damaged.

```mermaid
sequenceDiagram
  actor Op as Operator
  participant N as Namespace
  participant S as Object store
  Op->>N: inspect
  N-->>Op: problems, nothing written
  Op->>N: recover
  N->>S: read schema.json, list segments and wal
  alt a chain covers every seq
    N->>S: put-if-absent manifest
    N-->>Op: handle and report
  else a hole remains
    N-->>Op: Unrecoverable, nothing written
  end
```
