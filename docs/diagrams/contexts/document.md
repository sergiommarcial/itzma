# Context: Document

Core, and the shared kernel. The thing that has identity, and the values it carries. Every other context speaks in its words.

Directory: `crates/itzma-core/src/domain/document/`.

Words: document, id, upsert, delete, tombstone, layer, payload, chunk, snapshot ([glossary](../../glossary.md)).

## Rules it guards

- A layer never holds an id both as a document and as a tombstone.
- Newest wins, decided in one place (`Layer::overlay`, `NewestWins`).
- A payload is opaque and read only when asked for.

## Neighbours

```mermaid
flowchart LR
  durability[Durability] --> document[Document]
  storage[Storage lifecycle] --> document[Document]
  dense[Dense vector] --> document[Document]
  sparse[Sparse vector] --> document[Document]
  attribute[Attribute] --> document[Document]
  graphs[Graph] --> document[Document]
  search[Search] --> document[Document]
```

It declares the segment section and provides the `payload.bin` one. It holds the types others share (the predicate, the geo point and its distances, a hit, the trace records a source writes): stored values (vector, sparse vector, attribute value), candidate list, cost observer.

## Data

```mermaid
erDiagram
  DOCUMENT ||--o| VECTOR : has
  DOCUMENT ||--o{ NAMED_VECTOR : has
  DOCUMENT ||--o| SPARSE_VECTOR : may_have
  DOCUMENT ||--o{ ATTRIBUTE_VALUE : has
  DOCUMENT ||--o| PAYLOAD : may_have
  LAYER ||--o{ DOCUMENT : holds
  LAYER ||--o{ TOMBSTONE : holds
```

## States

One id inside a layer:

```mermaid
stateDiagram-v2
  [*] --> Absent
  Absent --> Live: upsert
  Live --> Live: upsert
  Live --> Tombstoned: delete
  Absent --> Tombstoned: delete
  Tombstoned --> Live: upsert
  Tombstoned --> Absent: drop_tombstones at the start of the log
```
