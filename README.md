<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.png">
  <img alt="ITZMA: vector search on object storage" src=".github/assets/banner-dark.png" width="100%">
</picture>

[![CI](https://github.com/sergiommarcial/itzma/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sergiommarcial/itzma/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/itzma-core.svg)](https://crates.io/crates/itzma-core)
[![docs.rs](https://img.shields.io/docsrs/itzma-core)](https://docs.rs/itzma-core)
[![PyPI](https://img.shields.io/pypi/v/itzma.svg)](https://pypi.org/project/itzma/)
[![Python versions](https://img.shields.io/pypi/pyversions/itzma.svg)](https://pypi.org/project/itzma/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

# ITZMA

Itzma is vector retrieval on top of object storage, written in Rust, with Python bindings. Vectors are stored as plain objects in a bucket. There is no server between the caller and the data: any process that can reach the bucket can write, and any process can query. Correctness rests on two things the object store already does, put-if-absent and conditional update.

It is a library that runs in your process. Open a namespace, and S3 (or a local directory, or memory) holds the data.

Documentation and guides are at [itzma.dev](https://itzma.dev).

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Concepts](#concepts)
- [Writing](#writing)
- [Querying](#querying)
- [Filtering](#filtering)
- [Indexing](#indexing)
- [Compaction, garbage collection and maintenance](#compaction-garbage-collection-and-maintenance)
- [Caching and read budgets](#caching-and-read-budgets)
- [Looking inside a namespace](#looking-inside-a-namespace)
- [Guarantees](#guarantees)
- [Storage layout and formats](#storage-layout-and-formats)
- [Errors](#errors)
- [Storage backends](#storage-backends)
- [Limits](#limits)
- [Develop](#develop)

## What it does

- Namespaces with a fixed dimension and metric (L2, cosine, dot product).
- Dense vector search, exact or through an index: HNSW (the default) or SQ8 with clustered partitions.
- Sparse vectors of (term id, weight) pairs beside the dense one. Sparse queries are exact, and the inverted index is optional.
- Typed attributes declared at create. Filter on them alone, or use them to narrow a vector query.
- Record payloads: up to 1 MiB of opaque bytes beside a record, kept apart from its vector and attributes and read only when asked.
- Context assembly: the neighbouring chunks of each hit, merged into windows per parent document and cut to a budget.
- Batch search: many requests on one snapshot, sharing their reads, with a soft byte cap per source.
- Named vector fields: up to eight more vectors per record, each with its own dimension and metric, searched and indexed on its own.
- Paging with cursors: the next page of a search, on the state the first page read.
- Facets: counts of an attribute's values, over every eligible record, the window the sources returned, or the page.
- Similar items: the records nearest to one already stored.
- Nearest-first geographic search: the eligible records closest to a point, exact.
- Reranking: hand the best candidates and a table of named features to a model of your own, which can only reorder them.
- Graph retrieval: walk one or two hops over edge records you keep as records, then return the chunks that mention what the walk reached.
- Upserts and deletes go in batches, and many writers can send them at once. Idempotency keys are optional.
- S3 (and anything else `object_store` supports), local disk and in-memory stores.
- Compaction, garbage collection and manifest recovery.
- A RAM and NVMe read cache and a cache of decoded structures.
- Rust and Python APIs; NumPy and Arrow input in Python.
- A read-only health report and a byte budget on every read.

## Quick start

Rust: add `itzma-core` from crates.io. Python: `pip install itzma` (wheels for macOS and Linux, Python 3.10 and later; see [py-itzma](py-itzma/README.md)). This example uses the in-memory store.

> [!WARNING]
> **Deprecation:** Python 3.10 is deprecated and 0.10.0 will drop it. 0.9.x is the last series that runs on 3.10; move to Python 3.11 or later. On 3.10 there is no fixed `pyarrow` (26.0.1, for a flaw in its Brotli decoder).

```toml
[dependencies]
itzma-core = "0.9"
object_store = "0.14"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
serde_json = "1"
```

```rust
use std::sync::Arc;

use itzma_core::{AttrSchema, AttrType, Document, Metric, Namespace, Schema};
use object_store::memory::InMemory;

#[tokio::main]
async fn main() -> itzma_core::Result<()> {
    let store = Arc::new(InMemory::new());

    // Dimension, metric and the type of every attribute are fixed for the life
    // of the namespace.
    let schema = Schema::new(3, Metric::Cosine)
        .with_attrs(AttrSchema::new().field("title", AttrType::Text));
    let ns = Namespace::create(store.clone(), "articles", schema).await?;

    // One call is one atomic write. It returns the sequence number.
    let seq = ns
        .upsert(vec![
            Document {
                id: "intro".into(),
                vector: vec![0.9, 0.1, 0.0],
                attrs: Some(serde_json::json!({ "title": "Introduction" })),
                sparse: None,
                payload: None,
                named: Default::default(),
            },
            Document {
                id: "faq".into(),
                vector: vec![0.0, 1.0, 0.2],
                attrs: None,
                sparse: None,
                payload: None,
                named: Default::default(),
            },
        ])
        .await?;
    assert_eq!(seq, 1);

    // Closest first. Lower distance means closer, for every metric.
    let hits = ns.query(&[1.0, 0.0, 0.0], 2).await?;
    assert_eq!(hits[0].id, "intro");

    ns.delete(vec!["faq".into()]).await?;

    // Another handle, possibly in another process, sees the same data.
    let other = Namespace::open(store, "articles").await?;
    assert_eq!(other.query(&[0.0, 1.0, 0.0], 5).await?.len(), 1);
    Ok(())
}
```

The same in Python (build it with `make py-dev`, see [py-itzma/README.md](py-itzma/README.md)):

```python
import itzma
from itzma import attr

store = itzma.Store("memory://")  # or "file:///var/lib/itzma", "s3://bucket/prefix"
schema = itzma.Schema(dim=3, metric=itzma.Metric.COSINE, attrs={"year": itzma.AttrType.NUMBER})
ns = itzma.Namespace.create(store, "articles", schema)

ns.upsert([
    {"id": "intro", "vector": [0.9, 0.1, 0.0], "attrs": {"year": 2024}},
    {"id": "faq", "vector": [0.0, 1.0, 0.2], "attrs": {"year": 2021}},
])
hits = ns.query([1.0, 0.0, 0.0], top_k=2, filter=attr("year") >= 2022)
print(hits.ids, hits.distances)
```

Writes also take NumPy arrays (`ids=`, `vectors=`, `attrs=`) and Arrow, Polars or DuckDB tables.

## Concepts

**Namespace.** A collection of documents that share a schema. On storage it is a key prefix, `<id>/`. Ids match `[a-z0-9_-]{1,64}`. A namespace is created explicitly with `Namespace::create`, since its dimension and metric must be declared first.

**Document.** An `id` (any string of 1 to 512 bytes), a `vector`, optional `attrs`, a JSON object whose fields the schema declares, and an optional `payload` of up to 1 MiB. Upserting an existing id replaces the whole document.

**Schema.** `{ dim, metric, attrs }`. Every vector written or queried must have exactly `dim` finite components; under cosine an all-zero vector is refused too. The schema lives in the manifest and again in `schema.json`, which is written once and never changed, so losing the manifest does not lose it.

**WAL entry.** One `upsert` or `delete` call becomes one entry in the write-ahead log, committed as a whole. Entries are numbered 1, 2, 3, and so on.

**Manifest.** The one object that is ever overwritten. It holds the schema, the live segments, how far the WAL has been folded into them, and which segments have an index.

**Segment.** An immutable object holding the live documents and deletions of a range of WAL entries, named by that range. A query reads the segments plus the WAL entries not folded yet (the tail).

**Handle.** A `Namespace` value holds the store, the id, the schema and a few hints. It holds no lock, so any number of handles, in one process or many, can work on one namespace.

## Writing

`upsert(docs)` and `delete(ids)` validate everything first, so one bad document refuses the whole call with nothing written. Then the batch is written as one object with put-if-absent at the next sequence number. If another writer took that number, the writer looks past it and tries again, up to 32 times (`WriteContention`). There is no coordinator, lock or leader.

A batch is one object and is refused above 64 MiB uncompressed (`BatchTooLarge`). Split bigger loads into several batches; each is atomic, the whole is not.

> [!IMPORTANT]
> A write that fails after the request was sent may or may not have landed. A plain retry can append it twice, which is harmless for the end state of upserts and deletes but can overwrite a newer write to the same id. For loads that must land once, use the keyed forms, `upsert_keyed` and `delete_keyed`, with a `WriteKey`: `WriteKey::new(key)` on the first attempt, `WriteKey::retry(key, from)` on a retry, which looks for the key from sequence `from` on and returns the original's sequence number if it finds it.

```rust
use std::sync::Arc;

use itzma_core::{Document, ItzmaError, Metric, Namespace, Schema, WriteKey};
use object_store::memory::InMemory;

#[tokio::main]
async fn main() -> itzma_core::Result<()> {
    let ns = Namespace::create(Arc::new(InMemory::new()), "loads", Schema::new(2, Metric::L2)).await?;
    let doc = |id: &str| Document {
        id: id.into(),
        vector: vec![1.0, 0.0],
        attrs: None,
        sparse: None,
        payload: None,
        named: Default::default(),
    };

    let seq = ns.upsert_keyed(&WriteKey::new("job-7/batch-1"), vec![doc("a")]).await?;

    // The same batch again, after a lost acknowledgement: no second write,
    // and the original's sequence number comes back.
    let again = ns.upsert_keyed(&WriteKey::retry("job-7/batch-1", seq), vec![doc("a")]).await?;
    assert_eq!(again, seq);

    // A key names one batch. Reusing it for another is refused, even when the
    // two batches are the same size.
    let reused = ns.upsert_keyed(&WriteKey::retry("job-7/batch-1", seq), vec![doc("b")]).await;
    assert!(matches!(reused, Err(ItzmaError::KeyConflict { .. })));
    Ok(())
}
```

Columnar input: `upsert_columns` takes a `DocColumns` (ids, a row-major `f32` matrix, typed attribute columns) as one batch, and `upsert_stream` takes a stream of them, cut into objects of about `StreamOptions::target_bytes` and written in order. A failed stream reports how much landed. The Python bridge uses these for Arrow input.

## Querying

`query(vector, top_k)` returns up to `top_k` hits, closest first, each with its id, distance and attributes. `query_with` takes `QueryOptions`:

- `rerank` (default `Some(4)`): an index proposes `rerank * top_k` candidates, which are then rescored against their exact vectors. `None` proposes every row.
- `nprobe` (default `None`, chosen from the index): how many SQ8 partitions to read, or under HNSW a multiplier on how wide the graph search is.
- `exact` (default `false`): skip indexes and scan every live document.
- `filter`: a `Predicate` the hits must match.

Each segment with an index proposes candidates through it; segments without one and the WAL tail are scanned. A candidate that a newer segment or the tail overwrote or deleted is dropped, the survivors are reranked on exact vectors, and the closest `top_k` across all sources win. The answer never carries an approximate distance.

Distances: L2 is squared Euclidean, cosine is `1 - cos`, dot product is negated, so lower is closer for all three. Distances are comparable only within one query.

## Search with snapshots and tracing

Use `Namespace::search(&SearchRequest)` in Rust or `Namespace.search` in Python
to search dense, sparse, or exact lookup sources with an optional filter. Every response
carries the manifest generation and the last WAL sequence it read. Ties break
by ID. Exhaustive search reads every live record within the handle's budget
and gives you a reference answer for comparison with indexed search.

```python
from itzma import Dense

response = ns.search(Dense(vector), top_k=10, exhaustive=True, trace="counts")
print(response.snapshot, response.trace)
```

Use `trace="ids"` to include a bounded list of candidate IDs alongside the
counts. `AsyncNamespace.search` takes the same arguments.

## Hybrid search

Search can combine up to eight sources on a single snapshot. By default,
several sources use reciprocal rank fusion with `k = 60` and equal
weights. Each source contributes up to its depth. The default depth is
the greater of twice `top_k` and 20. Fused hits show their overall score
and each contributing source's rank and raw value.

```python
from itzma import Dense, Sparse

response = ns.search([Dense(vector), Sparse({7: 1.0})], top_k=10)
print(response.hits[0].sources)
```

## Ranking controls

Search can reject candidates using a dense source's maximum distance or a
sparse source's minimum score. Ranking can apply a base relevance floor,
attribute, freshness, and proximity boosts, and a final score floor. Set
`explain=True` in Python to see how the hit's score was produced. Supply
`now` to reproduce freshness calculations.

Pins place eligible records first by ID or indexed lookup. They count
toward `top_k`, and the search filter still applies to each pin.

## Diversity and expansion

Diversity can cap hits per attribute value, deduplicate by a stored
fingerprint or exact-vector distance, or use maximal marginal relevance
(MMR) to balance relevance and similarity to selected hits. Pins are
selected first and count toward these constraints.

When diversity leaves a page short, the search can double source depths
within the same snapshot and read budget. The response reports expansion
rounds, group counts, and the bound that stopped a short page.

## Reranking

`SearchRequest::rerank_with(RerankSpec)` (`rerank=Rerank(model, ...)` in Python)
hands the best `window` candidates (100 by default, at most 1,000, at least
`top_k`) to a model of yours, once the sources, fusion, boosts and floors have
run and before pins and diversity. The model is a `Reranker`: it names the
`features` it wants and returns one finite score per candidate, in the order it
was given. It cannot add, drop or swap a record. The engine orders the window by
score, then id, and what is past the window keeps its place.

A feature is a string: `source_raw:<n>` and `source_rank:<n>` (what source `n`
gave the record), `fused_score`, `base_relevance`, `boost:<label>` (a labelled
boost's term), `geo_distance` and `attr:<field>`. A value a record does not have
reaches the model as missing, never as 0. The spec can also ask for chosen
attributes or each candidate's payload, and gives a `query_text` for a model
that reads text. `LinearReranker` is a weighted sum you fit yourself, with a rule
for each feature's missing values. With weight 1 on `base_relevance` and every
boost it reproduces the boosted order.

```python
class ByRating:
    features = ["source_raw:0", "attr:rating"]

    def rerank(self, batch):
        return batch.values @ [-0.5, 1.0]  # one row per candidate, one column per feature

hits = ns.search(Dense(query), 10, rerank=Rerank(ByRating(), window=50, attrs=["rating"])).hits
```

A model that fails, or returns a wrong length or a value that is not finite,
makes the request `RerankFailed` and returns nothing; `OnError::Fallback`
(`on_error="fallback"`) keeps the boosted order instead, and
`SearchResponse::rerank` says which happened, with the model's name, the window
and how many candidates it scored. The model must give the same answer for the
same batch: an expansion round and a cursor page each call it again, and a
cursor refuses another model or window. A request without `rerank` runs as it
always did.

A model sees only what it is handed, so reading more costs more. The example
`rerank_cost` runs 20 queries over 50,000 records with a rating and a text of
about 250 bytes each. A model over the distance alone changed nothing and read what the
plain search read, 48.4 MB in 60 requests. One that weighed the ratings read the
same, because the scan had the attributes already, and lifted the mean NDCG@10
against the dataset's grades from 0.39 to 0.82. Handing it the 50 best texts
too took 764 requests and 53.1 MB.

## Record lookup and geographic filters

`get` returns live records by ID in the order requested. `lookup` finds live
records by a string or string-set field declared as indexed. Lookup results
follow the requested value order, then ID. Both return a snapshot and a list
of missing IDs or values. Request vectors, sparse vectors, or a subset of
attributes when needed. The asynchronous Python handle exposes the same
methods.

A geographic field is declared as `geo_point`. Filter it by a radius in
metres or by an inclusive latitude–longitude box. A box whose west edge is
greater than its east edge crosses the antimeridian. A missing point never
matches those filters. Search can also report each hit's distance from a
separate origin.

> [!NOTE]
> Geographic points are experimental. They require WAL gate level 12.
> WAL objects keep versions 2–5, and typed segment format 3 stores points
> in column tag 5.

## Record payloads

A record can carry a payload: up to 1 MiB of opaque bytes, usually the text a
vector was made from. It is not an attribute, so a filter never sees it and a
ranking never reads it. A write with a payload needs WAL gate level 13, which
new namespaces include; older ones need `upgrade_wal_format(13)`.

A fold or merge writes the payloads of a segment to their own object,
`payload.bin`, in blocks of 256 rows compressed with ZSTD, and the manifest
lists the segments that have one in `payload_segments`. A `get` reads a
payload only when asked (`GetOptions::payload(true)`, or `payload=True` in
Python), fetches the directory once and then only the blocks of the records
returned, and charges every request to the read budget before reading it. An
empty payload is a payload and no payload is none: `Some(b"")` comes back as
empty bytes, and a record without one comes back with none.

The newest write decides, as for every other field: an update without a
payload hides the older one. A segment the manifest lists with a payload whose
`payload.bin` is gone is not read as "no payloads". The read is retried on a
fresh manifest, or fails with `CorruptSegment` if the object is really lost,
and `inspect` reports it. In Python, rows take a `payload` key, columns take
`payloads=`, and an Arrow table takes a binary `payload` column.

## Context assembly

A chunked corpus stores a long document as many records, one per chunk, with
ids that end in a separator and a zero-padded position, such as `doc-17#0004`.
Declare that convention at create (`Schema::with_chunks(ChunkIds::new('#', 4))`,
or `chunks=ChunkIds("#", 4)` in Python) and a search can return the chunks
around each hit.

`SearchRequest::assembly` (`assembly=` in Python) takes a `window`, the chunks
to add on each side of a hit, up to 32. The response's `context` holds one entry
per parent document in the order of its best hit, each with ordered windows of
neighbouring chunks and, when asked, the parent's own record. A chunk comes with
its attributes and payload unless `hydrate` says otherwise, and a `budget` caps
the bytes of payload or the sum of a numeric attribute: matches are placed by
rank, then neighbours nearest first, each whole or not at all.

Everything added passes the request's filter. A neighbour the filter excludes,
one that does not exist and one that does not fit the budget each end their
window and are never named, in the response or in the trace, so the shape of a
window never tells what was left out. Parents can come from the same namespace
or from another one. Assembly never changes which hits are on the page, their
order or their scores.

## Batch search

`Namespace::search_batch` (`search_batch` in Python, which takes `SearchQuery`
objects) runs up to 256 requests on one snapshot: one manifest and one WAL tail,
so every response carries the same `snapshot` and a write that lands while the
batch runs is seen by none of them. Members run side by side and an identical
fetch (the same object and byte range) goes to the store once. Each member is
still charged for what it reads, so sharing saves requests, not budget, and a
member that fails has its own error while the others finish. A stale read in any
member moves the whole batch to a newer snapshot together.

Two options on a source belong with it. `label` names a source, and every
`SourceMatch` and trace entry from it carries the label. `max_bytes` is a soft
cap on what one source may read: it is checked where the source is about to
widen its search, so a round can pass it, and the response lists the capped
sources in `truncated_sources`. A request with a cap is ranked and never
exhaustive. `Fusion::BestRank` scores a record by `1 / best rank` over the
sources that returned it.

## Named vector fields

A record has one vector. A schema can declare up to eight more, each with its
own dimension and metric: `Schema::with_vector_field("title", VectorField::new(384,
Metric::Cosine))`, or `Schema(vector_fields={"title": VectorField(...)})` in
Python. A document sets them in `named`, and a record may leave any field out.
Writing one needs WAL gate level 14, which new namespaces start at.

Each field with a vector in a segment has its own object, `vec-<field>.bin`,
that holds the present rows only and opens with one suffix read. The manifest
lists, for every field, the segments that have one in `named_segments`, and a
listed object that is gone is a stale read, never "no vectors". `index` takes a
`field` and builds `vindex-<field>-<n>.bin` over that field's rows
(`IndexOptions::field`, `index(field=...)`).

A `Named` source searches one field with the field's own dimension and metric.
A record without the field is never a candidate, but it still hides an older
version of itself that had one. The source takes the same options as a dense
source and fuses with the others like any. A named source is always ranked: an
`exhaustive` request with one is refused. A batch written through Arrow takes a
struct column `named` with one list of floats per field, null for a record
without it.

## Paging with cursors

A search response carries `next` when a full page came back. Pass it, with the
same request, as `cursor` to get the following page. The cursor names the state
the first page read: the manifest generation and the WAL tail. itzma keeps no
history, so it works only while that state is current. Any write, delete,
compaction or index build ends it with `CursorExpired` (`itzma.CursorExpired` in
Python, carrying the generation), and the caller starts again from the first
page. A namespace that takes writes all the time pages badly for that reason;
`scan` is the tool for a full export.

A page is the request run `positions + top_k` deep with the first `positions`
hits dropped, so ties, pins and diversity behave as in one large request. The
cursor holds a SHA-256 digest of the request (the cursor itself, the trace level
and `top_k` aside), so a different request is `InvalidQuery`, and so is a
cursor whose last hit has changed. A cursor names at most 10,000 positions, and
a damaged or forged one is refused before anything is read. A fused request with
default depths can move its boundary between pages; that is refused, not
answered wrongly.

## Facets

`SearchRequest::facets` takes up to eight `FacetSpec`s, and the response's
`facets` returns one `FacetResult` for each. A facet counts the values of a
declared attribute (`bool`, `number`, `string`, `set<string>`, `set<number>`),
returns the `limit` most frequent (at most 1,000, ties by value), and reports
`null` (the value is null), `missing` (the record has no such field) and `other`
(values past the limit) apart, so the numbers add up. A number field takes
`ranges`, ascending bucket edges. Every result states its scope, so a count is
never read as a count of something larger:

- `Eligible`: every live record that passes the request's filter. Exact. It scans the eligible records' attributes, never their vectors, once per search, within the read budget (`ReadBudgetExceeded` otherwise). On segment format 3 it loads only the facet's column and the filter's; on format 2 it reads attributes whole. The cost grows with the namespace and no attribute index shortens it yet.
- `Candidates`: the window the sources returned, before diversity. Cheap, and not a count over the collection.
- `Page`: the returned hits.

A request that asks only for facets sets `top_k` to 0. The facets are not part of
a cursor's digest, and a page's facets count what that page's request counted.

## Similar items

`SourceSpec::Similar` (`Similar` in Python) returns the records nearest to one
already stored: the seed's vector is read with `get` at the request's snapshot
and ranked like a dense source, or by a named vector field with `field`. The seed
is never returned. A seed that is missing, fails the filter or lacks the field
gives an empty source. It takes the dense source's options and fuses with the
others. An `exhaustive` request with one is refused for now.

## Nearest-first geographic search

`SourceSpec::GeoNearest` (`GeoNearest` in Python, `SearchRequest::geo_nearest`)
returns the eligible records whose `geo_point` field is closest to an origin,
ordered by distance in metres and then id. The answer is exact and an `exhaustive`
request returns the same one. A record without a valid point is never a
candidate, and a radius is still the `GeoRadius` filter. It fuses, pages by
cursor and takes a filter like any other source.

On segment format 3 every block of a segment keeps a bounding box of its points,
and the search reads blocks nearest first, stopping when the next block cannot
hold anything closer than the best found. How many blocks it can skip depends on
how much a record's id says about where it is, since a segment keeps ids in
order. On 200,000 points the median search read about 0.4 MB in 21 requests when
ids led with a Morton code, and about 8.4 MB in 1,569 requests when they were
hashes. There is no spatial index; the example `geo_sweep` runs the comparison.

## Graph retrieval

Similarity finds the chunks nearest a question, which are often all about the
same entity. When the answer sits one or two links away (what a company's
subsidiaries released, say), `SourceSpec::Graph` (`Graph` in Python,
`SearchRequest::graph`) walks edges and then ranks the records they lead to.

Edges are ordinary records in a namespace of their own: a dimension-1 vector of
`[0.0]` under L2, indexed `src` and `dst` string attributes, a `rel` string and a
`weight` number (the field names are options). The searched namespace holds
chunks with an indexed `set<string>` attribute, `link`, naming the entities each
one mentions. The source takes seeds, an entity list, `Nearest` (the entities
namespace's records nearest the query vector) or `FromSource` (the entities named
by another source's best hits, so a dense search can start the walk), up to 64.
Each hop follows `Out`, `In` or `Both` edges, optionally of some relations only,
and keeps the `fan_out` heaviest new entities (50 by default, at most 200;
weight first, then id). A cut is listed in the response's `truncated_sources`.
The chunks that name a visited entity are ranked by the query vector under the
request's filter, and the source fuses, pages and takes a `diversity` like any
other. Ranking by similarity alone lets the seed's own chunks fill the list, so
a group cap on `diversity` is how neighbours reach the top.

`EdgeSpec::filter` limits which edges a hop may cross, before the cut. A client
that keeps every version of a fact as its own record can ask what was true at
one time with a predicate over `since` and `until` attributes; itzma only indexes
the edges, and the client rechecks what comes back.

A hop reads edges with `lookup`, so its cost follows the edges it matches, not
the size of the namespace. The walk reads the edges at their own state, named in
`graph_snapshot`, and a cursor pages on it. The response and the trace never name
an entity the walk skipped. An `exhaustive` request scans the edges and returns
the same answer. The example `graph_cost` (dataset `graph-walk`) runs the
comparison and writes what each way reads.

## Filtering

Attribute fields are declared at create, each with a type: `Bool`, `Number`, `Text`, `TextSet` or `NumberSet`. Writes are checked against the schema: an undeclared field is `UnknownAttr`, a wrong type `AttrTypeMismatch`. `null` is allowed for any field.

`Predicate` is a typed tree: `And`, `Or`, `Not`, null and boolean tests, number comparisons, `In` lists and ranges, text comparisons, and set tests (`Contains`, `ContainsAny`, `ContainsAll`, `IsEmpty`). A comparison against a null or missing field is false, and `Not` flips it.

`Namespace::filter(&predicate, &FilterOptions)` returns matching rows in id order, a page at a time (`limit` 1 to 10,000, default 100; pass the returned `next` as `after` for the next page). It reads no vectors. Paging is not a snapshot.

A filter on `query_with` is applied after shadowing, and a source short of matches is asked again for more, so the answer is the true filtered top `top_k`, short only when fewer documents match.

On segment format 3 each block carries a zone map, so a filter skips the attributes of blocks whose range cannot match. On the synthetic `block-verdicts` data (20,000 rows, a filter matching 100), the prices in order were read in 85 requests and about 414 KB, the same prices shuffled in 211 requests and about 710 KB, since every shuffled block spans the whole range. Skipped blocks still have their ids read.

## Scanning

`Namespace::scan(ScanOptions)` reads the whole namespace in id order as a stream of batches. It loads the manifest once, folds the WAL tail once and opens every live segment once, then hands out batches from one merge it keeps between them, so each block is read once however many batches there are. Paging `filter` starts again at every page.

`ScanOptions` has a `filter`, the `columns` each batch carries (`Columns`: vectors, sparse vectors and `AttrColumns::None`, `All` or `Fields`; ids always), `batch_rows` (1 to 65,536, default 8,192), `after` and `until` (ids, `until` included) and a `limit`. A batch holds its vectors as one `Matrix`, and the read budget is renewed for every slice of up to 1,024 rows a batch draws, so a namespace bigger than the budget can be scanned, though one batch whose vectors need more than the budget fails: lower `batch_rows`.

A scan is not a snapshot. If a segment it is reading is collected under it, it reloads the manifest and carries on after the last id it handed out, so later rows can come from a newer state than earlier ones, and no id appears twice. Work advances only while the stream is polled and dropping the stream stops it. It reads through the store the handle was opened with, never the cache, so a bulk read does not push out what queries keep warm.

`Namespace::scan_splits(n)` returns up to `n` id ranges of about equal weight, from the segment directories and no data reads, to scan at the same time: pass each to `ScanOptions::range`. In Python, `Namespace.scan(...)` returns a `ScanReader` of Arrow record batches (`pyarrow` and Polars read it through the Arrow C stream interface, and `to_arrow()` and `to_polars()` collect it), reading `parallel` ranges at once, and `AsyncNamespace.scan` gives an `AsyncScanReader` for `async for`.

On the synthetic `public-scan` data (3,000 rows, segment format 2, pages of 100), reading every row by paging `filter` made 177 requests and read about 2.5 MB; one scan made 5 requests and read about 0.2 MB. A scan reads every row whatever its filter, so it does not skip blocks the way a filtered page can: it pays when you want most of the namespace, and paging is cheaper for a few rows.

## Attribute indexes

A field can be declared indexed at create: `AttrSchema::new().indexed_field("sku", AttrType::Text)` in Rust, `Schema(..., indexed=frozenset({"sku"}))` in Python. The choice is made once and cannot change. `Namespace::index_attrs(&IndexAttrsOptions)` then builds one object per segment (`attr-idx-<n>.bin`): for each indexed field, a sorted table from value to the rows that hold it, with set fields indexed by element. Neither `compact` nor `maintain` builds it, so schedule `index_attrs` after them. `rebuild: true` builds again over existing ones.

`filter`, `query_with` and `query_sparse` read the index only when their predicate touches an indexed field, to skip the attribute reads of rows that cannot match. It narrows what is fetched and never decides an answer: every candidate still runs through the whole predicate, and a row the index rules out keeps its place in the merge, so a newer copy of an id still hides an older one that matched.

It pays when a filter matches few rows. On the synthetic `attr-indexes` data (2,000 rows, segment format 2), a filter matching one row read about 40% of the bytes it read without the index. A filter matching a tenth of the rows, or a wide price range, read more, since the index object costs a request and its bytes on top of the attribute blocks. Measure on your own data before building it for a broad field.

A namespace created with an indexed field cannot be opened by itzma 0.3 or earlier, which refuses that schema. A namespace with none opens everywhere, and an older build ignores the manifest's `attr_indexes` entry and drops it on its next manifest write; the index is derived, so that costs a rebuild.

## Indexing

`Namespace::index(&IndexOptions)` builds an index for each live segment with at least `min_rows` rows (default 4,096) that has none yet, and publishes it in the manifest. Neither `compact` nor `maintain` builds indexes, so schedule `index` after them (the Python maintainer can run it for you). `IndexOptions::kind` picks the kind; a namespace can hold both, and a rebuild can switch one segment's kind.

**HNSW** (`IndexKind::Hnsw`, the default) is a graph over one-byte-per-dimension codes. A query fetches a segment's whole index object in one request, then walks the graph out of those bytes, so it is cheap once the object is warm in a cache and costs one larger read cold. It takes longer to build than SQ8. At 32 segments it gave recall@10 of 0.987 on SIFT1M and 0.984 on GloVe-25.

**SQ8** (`IndexKind::Sq8`) stores each vector as one byte per dimension and reads only the partitions a query probes, which suits uncached reads. Segments of 100,000 rows or more are clustered into about `sqrt(rows)` partitions (`IndexOptions::nlist` overrides), and a query reads about `2 * sqrt(nlist)` of them by default. On SIFT1M and GloVe-25 the defaults gave recall@10 of 0.99 or more. `rebuild: true` builds again over existing indexes. An index needs `segment_format` 2 or above.

## Sparse vectors

A document can carry a sparse vector beside its dense one: `Document::sparse`, a list of `(term id, weight)` pairs, optional per document, nothing declared per namespace. Term ids must not repeat and weights must be finite; at most 65,535 terms per document.

`Namespace::query_sparse(&terms, top_k, &SparseQueryOptions)` is exact and standalone: the score is the dot product, `Hit.distance` its negation, ties broken by id. It takes a `filter` like `query_with`. Shadowing across segments and the tail works as for dense queries.

`Namespace::index_sparse(&IndexSparseOptions)` builds an inverted index per segment (`sparse-idx-<n>.bin`), so a query reads only its own terms' postings instead of every sparse vector. The answer is the same with or without it.

A batch with a sparse vector is written as WAL version 4 (5 with a key), which needs the namespace at WAL level 5. An older namespace below level 5 needs `upgrade_wal_format(5)`.

## Compaction, garbage collection and maintenance

**`compact`** folds the WAL tail into a new segment and publishes it with one conditional manifest update. When there are more than `max_segments` (default 8) live segments, or one is at `max_segment_bytes` (default 128 MiB), it merges instead, into size-capped segments, streaming the inputs. A segment's bytes depend only on its WAL range, so a rerun after a crash writes the same object, and racing compactors cannot publish different answers. Compaction never deletes anything.

**Large segments.** A segment (or its `sparse.bin`) over 64 MiB is not sent as one PUT. It goes up in parts of 8 MiB, four at a time, to `segments/<id>/staging-<nonce>.bin`, then is copied to its key with put-if-absent (`CopyMode::Create`), so the byte compare and the race between two compactors work exactly as above. The staging object is deleted afterwards, and one a stopped run leaves is collected by `gc` once it is older than `min_age`. A merge whose output is expected over that size also writes its sections to spill files in an `itzma-<pid>` directory under the system temp directory as they fill, so it holds a few parts instead of its whole output. `Namespace::with_upload_options(UploadOptions)` changes the threshold, the part size (at least 5 MiB), the parts in flight and the spill directory. On a store that cannot copy with put-if-absent, an object up to `fallback_max` (256 MiB) is written with one PUT instead and a larger one fails. The Azure adapter copies by reading the staging object back and writing it in one request, so on Azure a streamed segment is held whole while it is copied.

> [!TIP]
> A multipart upload that never completed does not show in a listing, so give the bucket a lifecycle rule that aborts incomplete multipart uploads after a day.

**`gc`** deletes segments that a merge or a later fold replaced, once they and their replacement are at least `min_age` old (default 24 hours), so readers still holding an old manifest have time to finish. With `fence_wal: true` it also replaces folded WAL objects with 8-byte fences, which keep put-if-absent working at their keys. WAL objects are never deleted. `dry_run` reports what it would do.

**`maintain`** is the one call to schedule (from cron, a loop, a worker): it compacts when the tail is long enough (64 objects, 64 MiB, or an optional age) or there are too many segments, then runs `gc`. The library starts no background task itself; the Python bridge has an optional maintainer.

**`recover`** writes a new manifest for a namespace that lost its own, from `schema.json`, the segment names and the WAL. It refuses if a manifest exists, and stops with `Unrecoverable` and the keys to restore if a range has no readable copy. It does not restore indexes; run `index` and `index_sparse` again.

**Format levels.** The manifest records the newest WAL and segment formats the namespace may hold. A build that reads less refuses the namespace before touching it. `upgrade_wal_format(level)` and `upgrade_segment_format(level)` raise a level, one way. New namespaces start at WAL level 14 and segment level 2; `upgrade_segment_format(3)` turns on the typed attribute columns of segment format 3. On those segments a filter skips blocks whose zone maps rule it out, evaluates the rest on the columns it names, and reads a row's attributes only if the row matches; the answer is the same as on segment format 2.

## Caching and read budgets

**Read cache.** `CacheStore` wraps any store with a RAM tier and an optional NVMe tier, keyed by object and byte range. Give it to a handle with `Namespace::with_cache`; only queries read through it. The manifest is never cached, so a query always sees the latest writes. Objects are immutable once written, so there is no invalidation, only eviction.

**Alignment.** `FetchPolicy::align` rounds block reads out to a grid (64 KiB by default) so neighbouring reads share one cached window. It applies only behind a cache; with none, reads are exact, since nothing would share the extra bytes. On the synthetic `align-behind-cache` data (20,000 rows, a filter matching 20), reads with and without `align` were the same 413,672 bytes uncached; behind a cache the default fetched 474,436 from the origin against 413,672 with `align(1)`, the difference being what later reads share.

> [!CAUTION]
> With no `NvmeOptions::owner` set, nothing stops two stores that share a cache directory from answering each other's reads.

**One directory, one store.** Entries on disk are named by object path and byte range, so two stores that hold a namespace of one name and share a cache directory would answer each other's reads. Set `NvmeOptions::owner` to a name for the store (the same in every process that opens it) and the directory keeps it in `.itzma-cache-owner`: a directory with no owner yet has its entries cleared first, since nothing says whose they are, and one that another owner claimed is refused when the `CacheStore` is built. The Python package names the store from its URL, endpoint and account for you, and a `memory://` store is its own owner. On the synthetic `cache-owner` data, with no owner store B's top 10 held ten of store A's ids; with owners the directory refused store B.

**Staleness.** By default every query loads the manifest and lists the WAL, so it sees every write that landed before it. `Namespace::with_staleness(max_age)` lets a handle reuse its last view for up to `max_age`: a young view costs no request at all, and queries that arrive while it refreshes share one refresh. The handle's own writes are always visible; other writers' show up within `max_age`. Keep it far below `gc`'s `min_age`. In Python, `staleness=` on `open` and `create`.

**Decoded cache.** `DecodedCache` keeps parsed structures (segment directories, blocks, index heads and partitions, whole small segments) so a warm query skips decoding. Share one between handles with `Namespace::with_decoded_cache`. Default 256 MiB.

**Read budget.** Every query attempt, and each unit of a compaction, may read at most a byte budget (`DEFAULT_READ_BUDGET`, 1 GiB, or `Namespace::with_read_budget`). Past it the call fails with `ReadBudgetExceeded` before anything is written. An indexed segment is charged only for what it fetches, so a namespace bigger than the budget can still be queried once its large segments are indexed.

**IO gate.** `GatedStore` wraps a store and admits reads only while the requests and bytes in flight stay under its limits, so nested fan-outs and several queries in one process cannot open an unbounded number of GETs, and maintenance gets its own, smaller gate. It is off unless you build one. Put it under the cache, so a hit takes no permit:

```rust,ignore
use std::sync::Arc;
use itzma_core::{CacheOptions, CacheStore, GateOptions, GatedStore, Namespace};

let queries = Arc::new(GatedStore::new(s3.clone(), GateOptions::default())?);
let maintenance = Arc::new(GatedStore::new(s3, GateOptions::maintenance())?);
let cache = CacheStore::new(queries, CacheOptions::default())?;
let ns = Namespace::open(maintenance, "docs").await?.with_cache(Arc::new(cache));
```

Only reads are gated; writes, deletes and listings are not. The defaults (64 MiB and 256 requests for queries, 16 MiB for maintenance) are starting points, not measurements under real latency. In Python, `itzma.Store(url, gate=itzma.Gate())`.

`configure_cpu` sizes the two thread pools CPU work runs on (queries on every core, maintenance on a quarter), once, before the first call that uses them.

## Looking inside a namespace

`inspect::report(store, id)` lists what a namespace holds (manifest, segments, indexes, WAL, fences) and what looks wrong, without changing anything. Damage is a line in the report; only a failing store is an error.

The `dump` example prints that report for a namespace on local disk and exits 1 if it found a problem:

```bash
cargo run --example dump -- <namespace> --dir <path>
```

## Guarantees

- **Durability.** Once `upsert` or `delete` returns, the write is in the object store.
- **Read your writes.** A query that starts after a write returned sees it, from any handle or process.
- **Atomic batches.** Readers see all of a batch or none.
- **Consistent prefix.** Readers see entries 1 through n, never a later entry without an earlier one.
- **Total order.** Concurrent writers get distinct sequence numbers; the higher one wins for the same id.
- **No lost manifest updates.** Every manifest change is a compare-and-swap, retried on fresh contents up to 32 times.
- **Compaction is invisible.** A query returns the same documents before, during and after a compaction, including when a compactor is killed or two race.
- **No partial writes on bad input.** Validation runs before any storage call.

Not guaranteed: exactly-once for plain writes (see [Writing](#writing)), and keyed writes do not stop two submits of one key running at the same time.

## Storage layout and formats

```text
<namespace>/
  schema.json                         dimension, metric, attribute types; written once
  manifest/current.json               live segments, fold point, indexes, format levels
  wal/00000000000000000001.json       one object per batch (binary despite the name)
  segments/<lo>-<hi>/data.bin         a segment, named by the WAL range it covers
  segments/<lo>-<hi>/index-<n>.bin    its dense index (HNSW or SQ8), generation n
  segments/<lo>-<hi>/sparse.bin       its sparse vectors, only if a document has one
  segments/<lo>-<hi>/payload.bin      its record payloads, only if a document has one
  segments/<lo>-<hi>/vec-<field>.bin  its vectors of a named field, only if a document has one
  segments/<lo>-<hi>/vindex-<field>-<n>.bin its index over a named field, generation n
  segments/<lo>-<hi>/sparse-idx-<n>.bin its sparse inverted index, generation n
  segments/<lo>-<hi>/attr-idx-<n>.bin  its attribute index, generation n
  segments/<lo>-<hi>/generation       the highest index generation ever used
  segments/<lo>-<hi>/staging-<nonce>.bin a large segment's upload in progress, deleted after its copy
  gc/fenced-through                   a hint for gc, only with fence_wal
```

`schema.json` and the manifest are JSON. Everything else is binary and starts with a four-byte magic:

| Object | Magic | Versions |
|---|---|---|
| WAL batch | `ITZW` | 2, or 3 with an idempotency key; 4 and 5 add a sparse column; 6 adds a flags byte, a payload column and a named vector column; ZSTD-compressed when smaller |
| WAL fence | `ITZF` | 4 |
| Segment | `ITZS`, ending in `ITZE` | 2 (block-addressable, Bloom filter); 3 adds typed attribute columns and zone maps |
| Sparse vectors (`sparse.bin`) | `ITZS` | 1 |
| Record payloads (`payload.bin`) | `ITZY` | 1 |
| Named vectors (`vec-<field>.bin`) | `ITZV` | 1 |
| Index (`index-<n>.bin`, `vindex-<field>-<n>.bin`) | `ITZI` | 1, kind 1 (SQ8) or 2 (HNSW) |
| Sparse index | `ITZP` | 1 |
| Attribute index | `ITZT` | 1 |

A reader refuses any version or kind it does not know. The one exception is an unknown index kind: that segment is scanned flat, as if it had no index.

## Errors

Every fallible call returns `itzma_core::Result<T>` with `ItzmaError`, which is `#[non_exhaustive]`. The library does not panic on bad input. The ones a caller usually handles:

| Variant | When |
|---|---|
| `NamespaceExists`, `NamespaceNotFound` | `create` on a taken id, `open` on a missing one |
| `DimensionMismatch`, `InvalidVector` | a vector of the wrong length, non-finite, or zero under cosine |
| `UnknownAttr`, `AttrTypeMismatch`, `InvalidAttrs` | attributes or a predicate that do not fit the schema |
| `InvalidQuery`, `InvalidId`, `InvalidKey`, `InvalidColumns`, `InvalidConfig` | bad arguments, refused before any storage call |
| `BatchTooLarge` | a batch over 64 MiB |
| `WriteContention`, `ManifestContention` | 32 lost races in a row; nothing was written |
| `KeyConflict` | a keyed retry found its key on a different batch |
| `ReadBudgetExceeded` | a read past the handle's budget |
| `CursorExpired` | a cursor's snapshot is no longer current; start again from the first page |
| `RerankFailed` | the reranker failed or answered anything but one finite score per candidate; use `OnError::Fallback` to keep the boosted order |
| `WalFormatTooNew`, `SegmentFormatTooNew` | the namespace is at a level this build does not read; upgrade the build |
| `WalFormatTooOld`, `SegmentFormatTooOld` | the call needs a higher level; run the matching `upgrade_*` |
| `CorruptWal`, `CorruptSegment`, `CorruptIndex`, `CorruptSparseIndex`, `CorruptManifest` | an object is damaged or does not match; a query never falls back to a flat scan over a damaged index |
| `ManifestExists`, `Unrecoverable` | from `recover` |
| `Storage` | the backend failed |

## Storage backends

Anything that implements `object_store::ObjectStore` works: S3, GCS, Azure, local disk, memory. Itzma needs put-if-absent (writes, create) and conditional update (every manifest change: compaction, indexing, format upgrades). `InMemory` and S3 have both.

> [!WARNING]
> `LocalFileSystem` has no conditional update, so on local disk you can create, write and query, but `compact`, `index` and the upgrades fail with a storage error.

The tests run against MinIO as well (`make test-s3`), which checks that conditional writes really are atomic under concurrent writers.

### Cloud adapters on the official SDKs

Three crates in this repository wrap the vendors' own Rust SDKs as an `ObjectStore`, for when you want the SDK's credentials, retries, timeouts and endpoints rather than `object_store`'s clients:

| Crate | Store | Build it from your client | Or from settings | Rust |
|---|---|---|---|---|
| `itzma-store-gcs` | Google Cloud Storage | `GcsStore::new(storage, control, bucket)` | `GcsStore::connect(bucket, GcsOptions)` | 1.91 |
| `itzma-store-azure` | Azure Blob Storage | `AzureStore::new(container_client)` | `AzureStore::connect(account, container, AzureOptions)` | 1.88 |
| `itzma-store-aws` | Amazon S3 and compatibles | `S3Store::new(client, bucket)` | `S3Store::connect(bucket, S3Options)` | 1.94.1 |

Without options, GCS uses Google's default credentials (Workload Identity on GKE and Cloud Run), Azure a managed identity, and S3 the AWS SDK's default chain. Put-if-absent and the manifest's conditional update map to each service's own condition (GCS generations, Azure and S3 ETags), so a lost race is always reported as one. They are released with `itzma-core`, at the same version:

```toml
itzma-store-gcs = "0.9"
```

Every write through the S3 and Azure adapters carries a checksum of its body, so the service refuses one that was damaged on the way. S3 gets a SHA-256 with each PUT and each multipart part (and `complete` lists them); Azure gets a Content-MD5 with each Put Blob and each staged block. The check costs one hash of the body on your side and no request. With a custom endpoint the S3 SDK sends checksums only when an operation requires one, which is why the adapter computes it itself.

A store counts as supported when it passes the conformance suite in `crates/itzma-store` (`itzma_store::conformance_tests!`). Each adapter runs it in CI against an emulator: storage-testbench for GCS, Azurite for Azure, MinIO for S3 (`make test-gcs`, `make test-azure`, `make test-aws`). The Python package builds on these adapters for `gs://`, `az://` and `s3://`.

## Limits

- A query without an index, or with `exact: true`, reads every live vector of the unindexed segments, bounded by the read budget.
- A clustered index is approximate unless `nprobe` reaches its partition count; recall is measured on SIFT1M and GloVe-25 only.
- In Rust, compaction and indexing are explicit and the library starts no task. `Namespace::maintenance_lease` lets the processes sharing a namespace agree on one maintainer; `crates/itzma-core/examples/maintenance_loop.rs` is a loop built on it. In Python, `open` and `create` start that loop unless you pass `maintenance=None`.
- Filtering without a vector scans ids and attributes until a page is full.
- A cursor works only while the namespace is unchanged, and names at most 10,000 positions.
- An `Eligible` facet scans every eligible record's attributes on each search.
- An exhaustive search of a similar source is not built yet.
- A graph walk takes at most two hops, 64 seeds, 16 relation types and a fan-out of 200 per hop. Its cursor works only while the edges are unchanged, and it has no purge cascade: delete the edges as records.
- A rerank window holds at most 1,000 candidates and is called again for each expansion round and cursor page. A model is a callback of yours: itzma does not ship one that learns.
- One batch is one object, at most 64 MiB.
- A payload is at most 1 MiB.
- A batch search holds at most 256 requests, and a schema at most 8 named vector fields.
- An exhaustive search of a named vector source is not built yet.
- A context window reaches at most 32 chunks on each side of a hit.
- WAL objects are never deleted; fencing them is opt-in.
- Attribute fields cannot be added after create.

## Develop

`make help` lists the targets.

```bash
make install-tools    # once: cargo-deny and cargo-machete
make test             # unit, integration and doctests, each benchmark once
make test-fast TESTS="query filter"   # library unit tests plus the named files
make test-s3          # the tests against MinIO (needs docker)
make lint             # fmt, clippy, rustdoc, cargo-deny, cargo-machete
make boundaries       # imports against the context map (Python 3.11+)
make diagrams-check   # diagrams and links against that map
make py               # the Python bridge's checks (needs uv)
make ci               # what CI runs on stable
make bench            # timings, in-memory store
```

Requires Rust 1.87 or newer (edition 2024).

`itzma-core` is laid out by domain. [docs/diagrams](docs/diagrams/README.md)
shows the contexts and what each one holds, and [the glossary](docs/glossary.md)
defines the words.

## Releases

The crate and the Python package share one version and are released together. Changes go under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) as they land. To release, run `python3 scripts/release.py prepare patch|minor|major|X.Y.Z` on a branch. It bumps the version everywhere (the crates, their exact pins, `Cargo.lock`) and turns `[Unreleased]` into that version's notes. Merge that as a pull request, then tag the merge commit `vX.Y.Z` and push the tag. The tag starts **Publish**, which runs the full CI on the tag, builds the wheels and the sdist, publishes `itzma-core`, `itzma-store` and the three store adapters to crates.io and `itzma` to PyPI, and creates the GitHub Release. The **Release** workflow does the bump, commit and tag in one step from the Actions tab, but it pushes to `main` directly, so it only works where branch rules allow that. A failed Publish can be run again for the same tag; steps already done are skipped. `make package` builds the crate and the sdist locally without publishing.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems privately, as described in [SECURITY.md](SECURITY.md).

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
