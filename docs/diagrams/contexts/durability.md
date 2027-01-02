# Context: Durability

Supporting. Makes writes durable and keeps the one mutable fact of a namespace: what is live.

Directory: `crates/itzma-core/src/domain/durability/`.

Words: write batch, sequence number, WAL tail, fence, manifest, gate, lease ([glossary](../../glossary.md)).

## Rules it guards

- Put-if-absent picks the sequence ([pattern](../../patterns/put-if-absent-picks-the-sequence.md)).
- WAL objects are never deleted, only fenced.
- The manifest changes only by conditional update; format levels only rise.
- `schema.json` is written once.

## Neighbours

```mermaid
flowchart LR
  durability[Durability] --> document[Document]
  storage[Storage lifecycle] --> durability[Durability]
  dense[Dense vector] --> durability[Durability]
  sparse[Sparse vector] --> durability[Durability]
  attribute[Attribute] --> durability[Durability]
  graphs[Graph] --> durability[Durability]
  search[Search] --> durability[Durability]
```

It encodes the value types Document holds.

## Data

```mermaid
erDiagram
  NAMESPACE ||--|| SCHEMA_OBJECT : "schema.json"
  NAMESPACE ||--|| MANIFEST : current
  NAMESPACE ||--o{ WAL_OBJECT : "wal/seq"
  NAMESPACE ||--o| LEASE : maintenance
```

## States

One WAL key:

```mermaid
stateDiagram-v2
  [*] --> Free
  Free --> Written: put-if-absent wins
  Written --> Folded: the fold point passes it
  Folded --> Fenced: gc
  Fenced --> [*]
```
