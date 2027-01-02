# Journeys

What a person goes through, from their side. Calls are `Namespace` methods.

## The developer's way through

```mermaid
journey
  title First use of itzma
  section Start
    Create a namespace: 4: Developer
    Declare attributes and vector fields: 3: Developer
  section Use
    Write documents: 5: Developer
    Search and page: 4: Developer
  section Keep it up
    Schedule maintenance: 2: Operator
    Build indexes: 2: Operator
```

The low scores are a guess, not a measurement: maintenance and indexing are calls
someone must remember, since the library starts no task.

| Journey | Who |
|---|---|
| [Put documents in and find them](01-put-and-find.md) | An application developer |
| [Load in bulk and read everything out](02-load-in-bulk.md) | A data engineer |
| [Keep it fast, cheap and healthy](03-keep-it-healthy.md) | An operator |
| [Get a namespace back](04-lose-the-manifest.md) | An operator whose manifest is gone or damaged |
| [Follow relations to find passages](07-walk-relations.md) | A GraphRAG builder |
