# Context map

Contexts are domain concepts. An arrow means "uses the public entry of". No cycles. This is the target, declared in [contexts.toml](../../architecture/contexts.toml); the [import graph](../../architecture/import-graph.md) says how far the code is from it.

```mermaid
flowchart BT
  document[Document]
  durability[Durability]
  storage[Storage lifecycle]
  dense[Dense vector]
  sparse[Sparse vector]
  attribute[Attribute]
  graphs[Graph]
  search[Search]

  durability --> document
  storage --> document
  storage --> durability
  dense --> document
  dense --> durability
  dense --> storage
  dense --> attribute
  sparse --> document
  sparse --> durability
  sparse --> storage
  sparse --> attribute
  attribute --> document
  attribute --> durability
  attribute --> storage
  graphs --> document
  graphs --> durability
  graphs --> storage
  graphs --> attribute
  graphs --> dense
  graphs --> search
  search --> document
  search --> durability
  search --> storage
  search --> dense
  search --> sparse
  search --> attribute
```

| Kind | Contexts |
|---|---|
| Core | [Document](document.md), [Dense vector](dense.md), [Sparse vector](sparse.md), [Attribute](attribute.md), [Graph](graphs.md), [Search](search.md) |
| Shared | [Shared kernel](kernel.md) |
| Not a subdomain | [Infrastructure](infra.md) |

Read path, the shared kernel and infrastructure may be used by any context and use none, so no arrows are drawn to them.

Layers are directories: `src/domain/`, `src/application/`, `src/infrastructure/`.

## The edge

The application layer (`src/application/`), the Python bridge and the store adapters are not contexts. The handle holds state and wires the ports; it holds no business rule.

```mermaid
flowchart TB
  app[Application and py-itzma] --> facade[Namespace handle]
  facade --> ctx[Contexts]
  ctx --> store[(Object store)]
  adapters[GCS, Azure, AWS adapters] -. provide .-> store
```
