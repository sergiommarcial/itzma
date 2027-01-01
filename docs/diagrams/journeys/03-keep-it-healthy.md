# Keep it fast, cheap and healthy

An operator. The library starts no task: the operator owns the loop.

```mermaid
sequenceDiagram
  actor Op as Operator loop
  participant L as Lease
  participant N as Namespace
  participant S as Object store
  Op->>L: tick
  L-->>Op: Leader or Follower
  alt Leader
    Op->>N: maintain
    N->>S: compact if the tail is long, swap manifest
    N->>S: gc deletes dead segments older than min_age
    N-->>Op: report
    Op->>N: index
  end
```
