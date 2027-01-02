# Data flows

itzma is a library: it has no server, so data moves between the application's process and the application's bucket.

## Level 0

```mermaid
flowchart LR
  dev[Application] -->|documents, queries| itzma[itzma in the application process]
  itzma -->|hits, records| dev
  itzma <-->|objects| bucket[(Namespace bucket)]
```

## Level 1

```mermaid
flowchart TB
  app[Application] -->|write| dur[Durability]
  dur --> wal[(wal and manifest)]
  storage[Storage lifecycle] -->|reads tail| wal
  storage --> seg[(segments)]
  concepts[Dense, Sparse, Attribute] -->|derive| idx[(indexes)]
  concepts --> seg
  app -->|query| search[Search]
  search --> concepts
```

## A document, end to end

```mermaid
flowchart LR
  doc[Document] --> batch[WAL object] --> fold[Segment and sidecars] --> index[Index objects] --> hit[Hit]
  batch --> tail[Folded tail in the handle] --> hit
```
