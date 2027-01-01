# Context: Search

Core. One request, several sources, one ordered answer.

Directory: `crates/itzma-core/src/domain/retrieval/`.

Words: search, source, fusion, boost, pin, diversity, cursor, context assembly, rerank, filter, scan ([glossary](../../glossary.md)).

## Rules it guards

- The order of stages is fixed; ties break by id.
- A row ruled out still shadows ([pattern](../../patterns/shadow-before-prune.md)).
- What a caller may not see is not named.
- A missing object reloads the manifest before it counts as damage.

## Neighbours

```mermaid
flowchart LR
  search[Search] --> document[Document]
  search[Search] --> durability[Durability]
  search[Search] --> storage[Storage lifecycle]
  search[Search] --> dense[Dense vector]
  search[Search] --> sparse[Sparse vector]
  search[Search] --> attribute[Attribute]
  graphs[Graph] --> search[Search]
```

## Data

```mermaid
erDiagram
  SEARCH_REQUEST ||--|{ SOURCE_SPEC : ranks_from
  SEARCH_RESPONSE ||--o{ SEARCH_HIT : returns
  SEARCH_RESPONSE ||--|| SNAPSHOT : "answered at"
```

## States

One attempt:

```mermaid
stateDiagram-v2
  [*] --> Planned
  Planned --> Gathering
  Gathering --> Planned: object gone, reload and replan
  Gathering --> Finishing
  Finishing --> Gathering: short page, twice the depth
  Finishing --> Answered
  Gathering --> Failed: damage or over budget
  Answered --> [*]
```
