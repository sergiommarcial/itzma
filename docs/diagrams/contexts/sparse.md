# Context: Sparse vector

Core. Sparse vectors: terms and weights, scored exactly by dot product.

Directory: `crates/itzma-core/src/domain/sparse/`. `mod.rs` is the one entry and holds
the `sparse.bin` format; `index`, `indexer` and `query` are private.

Words: sparse vector, term, posting, inverted index ([glossary](../../glossary.md)).

## Rules it guards

- The score is exact; a row's terms are summed in ascending term id.
- A merge must read the sidecar or silently drops data.
- Version 1 segments cannot be read by row and are read flat.

## Neighbours

```mermaid
flowchart LR
  sparse[Sparse vector] --> document[Document]
  sparse[Sparse vector] --> durability[Durability]
  sparse[Sparse vector] --> storage[Storage lifecycle]
  sparse[Sparse vector] --> attribute[Attribute]
  search[Search] --> sparse[Sparse vector]
```

It provides the `sparse.bin` segment section and the sparse candidate source. It answers in Document's `Hit` and records into its `Recorder`.

## Data

```mermaid
erDiagram
  SEGMENT ||--o| SPARSE_BIN : may_have
  SPARSE_BIN ||--o| SPARSE_INDEX : "derived into"
  MANIFEST ||--o{ SPARSE_INDEX : lists
```

## States

A segment's sparse data:

```mermaid
stateDiagram-v2
  [*] --> Flat: sidecar written
  Flat --> Indexed: index_sparse publishes
  Indexed --> Flat: segment replaced by a merge
```
