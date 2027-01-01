# Context: Graph

Core, the thinnest. Following relations: edges are documents, and a walk chooses which documents to rank.

Directory: `crates/itzma-core/src/domain/graph/`. The request's words (`GraphSource`, `EdgeSpec`,
`Seeds`, `Direction`) are Search's (`retrieval/graph_spec.rs`).

Words: edge, seed, hop, frontier, fan-out ([glossary](../../glossary.md)).

## Rules it guards

- A hop reads edges with `lookup`, never `filter`.
- A cut walk is reported, and no hidden id is named.
- At most two hops and 64 seeds.

## Neighbours

```mermaid
flowchart LR
  graphs[Graph] --> document[Document]
  graphs[Graph] --> durability[Durability]
  graphs[Graph] --> storage[Storage lifecycle]
  graphs[Graph] --> attribute[Attribute]
  graphs[Graph] --> dense[Dense vector]
  graphs[Graph] --> search[Search]
```

It provides the walk behind the graph source.

## Data

```mermaid
erDiagram
  EDGE_DOCUMENT }o--|| ENTITY : src
  EDGE_DOCUMENT }o--|| ENTITY : dst
  CHUNK_DOCUMENT }o--o{ ENTITY : link
```

## States

One walk:

```mermaid
stateDiagram-v2
  [*] --> Seeded
  Seeded --> Hop1
  Hop1 --> Hop2: depth 2
  Hop1 --> Ranking
  Hop2 --> Ranking
  Ranking --> [*]
```
