# Context: Attribute

Core. Typed fields of a document: what may be asked about them, and how to ask without reading everything.

Directory: `crates/itzma-core/src/domain/attribute/`. The predicate and the geo maths are shared words
and live in Document; zone maps and judging a block are how a segment reads, in
Storage (`segment/prune/`).

Words: attribute schema, predicate, attribute index, zone map, facet, geo point, eligibility ([glossary](../../glossary.md)).

## Rules it guards

- A schema is declared once and never changes.
- Comparison with null is false and `Not` flips it.
- Pruning narrows what is read and never decides an answer.
- Eligibility is decided before ranking and never undone ([pattern](../../patterns/eligibility-before-ranking.md)).

## Neighbours

```mermaid
flowchart LR
  attribute[Attribute] --> document[Document]
  attribute[Attribute] --> durability[Durability]
  attribute[Attribute] --> storage[Storage lifecycle]
  dense[Dense vector] --> attribute[Attribute]
  sparse[Sparse vector] --> attribute[Attribute]
  graphs[Graph] --> attribute[Attribute]
  search[Search] --> attribute[Attribute]
```

It provides the lookup and nearest candidate sources and the eligibility test.

## Data

```mermaid
erDiagram
  SCHEMA ||--o{ ATTRIBUTE_FIELD : declares
  SEGMENT ||--o{ ATTRIBUTE_COLUMN : "inside data.bin"
  ATTRIBUTE_COLUMN ||--o| ZONE_ENTRY : "summarised by"
  SEGMENT ||--o| ATTRIBUTE_INDEX : may_have
```

## States

What a predicate says of one block:

```mermaid
stateDiagram-v2
  [*] --> Unread
  Unread --> Never: zone rules it out
  Unread --> Always: zone proves it
  Unread --> Maybe
  Maybe --> Evaluated: read its columns
```
