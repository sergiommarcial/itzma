# Context: Storage lifecycle

Supporting. Turns the log into immutable segments and later removes what nothing names.

Directory: `crates/itzma-core/src/domain/storage/`.

Words: segment, sidecar, compaction, merge, live, dead, orphan, garbage collection, recovery ([glossary](../../glossary.md)).

## Rules it guards

- A segment is immutable, its bytes a function of its name ([pattern](../../patterns/named-by-what-it-is.md)).
- Compaction never deletes; `gc::is_dead` decides ([pattern](../../patterns/one-decider-per-question.md)).
- Recovery never overwrites a manifest.

## Neighbours

```mermaid
flowchart LR
  storage[Storage lifecycle] --> document[Document]
  storage[Storage lifecycle] --> durability[Durability]
  dense[Dense vector] --> storage[Storage lifecycle]
  sparse[Sparse vector] --> storage[Storage lifecycle]
  attribute[Attribute] --> storage[Storage lifecycle]
  graphs[Graph] --> storage[Storage lifecycle]
  search[Search] --> storage[Storage lifecycle]
```

It judges a block against a predicate from zone maps and typed columns (`segment/prune/`). It reads and writes every segment section without naming one, and declares the index object names.

## Data

```mermaid
erDiagram
  SEGMENT ||--|| DATA_BIN : has
  SEGMENT ||--o{ SECTION : "one object per concept"
  SEGMENT ||--|| GENERATION_MARK : has
```

## States

One segment:

```mermaid
stateDiagram-v2
  [*] --> Orphan: put-if-absent
  Orphan --> Live: manifest publishes it
  Live --> Superseded: a merge replaces it
  Superseded --> Dead: nothing names it
  Orphan --> Dead: below the fold point
  Dead --> [*]: gc after min_age
```
