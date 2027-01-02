# Context: Dense vector

Core. Dense vectors: how near two are, and how to find the near ones without comparing all.

Directory: `crates/itzma-core/src/domain/dense/`. `mod.rs` is the one entry; `index`
(IVF with SQ8, HNSW), `indexer`, `kernels`, `named`, `quant`, `query` and
`search` are private.

Words: vector, dimension, metric, distance, SQ8, IVF, HNSW, index generation, named vector, rerank ([glossary](../../glossary.md)).

## Rules it guards

- Lower distance is closer; bit-identical on every platform.
- An index is derived, never byte-compared; a damaged one is `CorruptIndex`, never a flat scan.
- A generation is never reused.
- A record without a named field is never its candidate but still shadows.

## Neighbours

```mermaid
flowchart LR
  dense[Dense vector] --> document[Document]
  dense[Dense vector] --> durability[Durability]
  dense[Dense vector] --> storage[Storage lifecycle]
  dense[Dense vector] --> attribute[Attribute]
  search[Search] --> dense[Dense vector]
```

It provides the `vec-<field>.bin` segment section and the dense, named and similar candidate sources. It answers in Document's `Hit` and records into its `Recorder`.

## Data

```mermaid
erDiagram
  SEGMENT ||--o{ DENSE_INDEX : "derived from"
  SEGMENT ||--o{ VEC_FIELD_BIN : "one per named field"
  MANIFEST ||--o{ DENSE_INDEX : lists
```

## States

One index object:

```mermaid
stateDiagram-v2
  [*] --> Staged: put-if-absent at a new generation
  Staged --> Published: manifest lists it
  Staged --> Orphan: publish lost or run stopped
  Published --> Unlisted: newer generation or segment retired
  Orphan --> [*]: gc
  Unlisted --> [*]: gc
```
