# Diagrams

Every diagram of itzma lives here, as Mermaid in Markdown. `make diagrams-check` keeps this folder true.

| Question | Diagram |
|---|---|
| Which context may use which | [Context map](contexts/overview.md) |
| What one context holds | the files below |
| What a person goes through | [Journeys](journeys/README.md) |
| Where data comes from, rests and goes | [Data flows](dataflow/README.md) |

| Context | Holds |
|---|---|
| [Document](contexts/document.md) | identity, values, newest-wins |
| [Dense vector](contexts/dense.md) | dense vectors and their indexes |
| [Sparse vector](contexts/sparse.md) | sparse vectors |
| [Attribute](contexts/attribute.md) | typed fields, filters, geo |
| [Graph](contexts/graphs.md) | edges and walks |
| [Search](contexts/search.md) | the search pipeline |
| [Durability](contexts/durability.md) | WAL, manifest, history |
| [Storage lifecycle](contexts/storage.md) | segments, compaction, gc |
| [Read path](contexts/readpath.md) | budget, fetch planning, caches (supporting) |
| [Shared kernel](contexts/kernel.md) | the error type |
| [Infrastructure](contexts/infra.md) | CPU lanes, buffers (not a subdomain) |

## Keeping it true

A change to a context's data, states, entry or neighbours changes its file in the same task. One idea per diagram. Draw states from the code. Mermaid only.
