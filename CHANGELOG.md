# Changelog

All notable changes to itzma are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). The Rust crate (`itzma-core`) and
the Python package (`itzma`) share one version and are released together.

Add entries under `[Unreleased]` as changes land; the Release workflow turns
that section into the version's notes.

## [Unreleased]

### Deprecated

- Python 3.10. 0.10.0 will need Python 3.11 or later, and 0.9.x is the last
  series that runs on 3.10.

## [0.9.0] - 2027-01-01

### Changed

- The source of `itzma-core` is laid out by domain: `domain/`, one directory
  per context, `application/` and `infrastructure/`. Diagrams of the contexts,
  recurring patterns and a glossary are in [docs/](docs/diagrams/README.md).

### Added

- A few items can now also be reached through the module that owns them:
  `retrieval::filter`, `retrieval::scan`, `document::columns`,
  `document::layer`, and `IndexSparseOptions`, `IndexSparseReport` and
  `SparseQueryOptions` under `sparse`.
- `manifest::SEGMENT_FORMAT_VERSION` and `manifest::DEFAULT_SEGMENT_FORMAT`,
  the same values as `segment::FORMAT_VERSION` and `segment::DEFAULT_FORMAT`.

### Compatibility

- Every earlier public path still works. On-disk formats and the Python API
  are unchanged.

## [0.8.0] - 2026-12-24

### Changed

- The crates, the Python package and their READMEs link to https://itzma.dev.

### Added

- Graph retrieval. `SourceSpec::Graph` (`Graph(...)` in Python) walks one or
  two hops over edge records kept in a namespace of their own, then ranks the
  chunks that name an entity the walk reached, under the request's filter. An
  edge record has indexed `src` and `dst`, a `rel`, a `weight` and a one-number
  vector; a chunk has an indexed `set<string>` field naming the entities it
  mentions. Seeds are entity ids, the entities nearest a vector
  (`NearestSeeds`), or those named by another source's best hits
  (`SeedsFromSource`), up to 64. A walk follows out, in or both edges, can be
  limited to up to 16 relations, and keeps at most `fan_out` edges per hop
  (50 by default, 200 at most), heaviest first and then by id. A cut is
  reported in `truncated_sources` and never stops diversity expansion. An
  `EdgeSpec` filter runs on a hop's edges before the cut, so a record that
  keeps every version of a fact can be walked as of a time.
- A graph source fuses with dense, sparse and lookup sources, works as a batch
  member and pages by cursor. An exhaustive request scans the edges instead of
  using the index, and answers the same. The response carries `graph_snapshot`,
  and a trace has a `GraphTrace` with counts only, so no hidden id is named.
- The `graph-walk` dataset in `scripts/synthetic.py`, the charted example
  `graph_cost` and a `graph/` bench group.

### Compatibility

- No format change: the WAL gate stays at level 14 and the segment formats are
  unchanged, so a namespace written by this version opens in 0.7.0.
- A graph cursor works only while the edges are unchanged. Any write or merge
  on the edge namespace ends it with `CursorExpired`.
- There is no purge cascade. Delete a record's edges as records.

## [0.7.0] - 2026-12-23

### Added

- Cursors. A search response carries `next` when a full page came back, and
  `SearchRequest::cursor` (`cursor=` in Python) takes it with the same request
  to get the following page. itzma keeps no history, so a cursor works only
  while the namespace is unchanged: any write, delete, compaction or index
  build ends it with `ItzmaError::CursorExpired` (`itzma.CursorExpired`,
  carrying the generation). A cursor holds a SHA-256 digest of its request, so a
  different request is `InvalidQuery`, and it names at most 10,000 positions.
- Facets. `SearchRequest::facets` (`facets=[Facet(...)]` in Python) takes up to
  eight facets and returns one `FacetResult` for each: the `limit` most frequent
  values of an attribute, with `null`, `missing` and `other` counted apart. Each
  result states its scope, `Eligible` (every live record that passes the
  filter, by one scan of attributes), `Candidates` (the window the sources
  returned) or `Page` (the returned hits). A number field takes bucket edges.
  On segment format 3 an `Eligible` facet loads only its own column and the
  filter's.
- Similar items. `SourceSpec::Similar` (`Similar` in Python) returns the
  records nearest to one already stored, by its default vector or a named
  vector field, with the seed left out. An exhaustive request with it is
  refused for now.
- Nearest-first geographic search. `SourceSpec::GeoNearest`
  (`SearchRequest::geo_nearest`, `GeoNearest` in Python) returns the eligible
  records closest to a point, exactly, by distance in metres and then id. On
  segment format 3 it reads blocks nearest first by the bounding box each
  block already stores and stops when the next block cannot hold anything
  closer. It fuses with other sources, pages by cursor and matches the
  exhaustive search.
- Reranking. `SearchRequest::rerank` hands the top `window` candidates (100 by
  default, at most 1,000) of the boosted order to a model of yours, a
  `Reranker`, as a matrix of named features: source scores and ranks, the fused
  score, the base relevance, labelled boosts (`boost:<label>`), the distance to
  a point and chosen attributes. The model returns one finite score per row and
  nothing else, so it cannot add, drop or swap a record: the engine orders by
  score then id, and pins and diversity run after it. A missing value reaches
  the model as missing, never as zero. `OnError::Fallback` keeps the boosted
  order and says so in `SearchResponse::rerank`; otherwise a failing model is
  `ItzmaError::RerankFailed`. `LinearReranker` is a weighted sum with a rule
  for each feature's missing values, fitted by you. A request without `rerank`
  runs exactly as before. Expansion rounds and cursor pages each call the
  model, and a cursor refuses another model or window. In Python,
  `rerank=Rerank(model, window=..., on_error=...)` takes an object with
  `features` and a `rerank` method, sync or `async`, on `search` and on each
  `SearchQuery` of `search_batch`; a failure is `itzma.RerankFailed`.
- Three examples that chart bytes and requests: `facet_cost` (an eligible facet
  on segment format 3 against format 2), `geo_sweep` (nearest-first search
  under five id schemes) and `rerank_cost` (a rerank window over distances,
  ratings and texts). `rerank_eval` compares tuned boosts with a fitted linear
  model on graded queries.

### Compatibility

- No format changes. WAL gate level 14 and the segment formats are the same, so
  a namespace written by 0.7.0 opens in 0.6.x. The new request fields and
  sources need 0.7.0 to be asked.
- `SourceSpec`, `Stage` and `ItzmaError` are `#[non_exhaustive]`, so the new
  variants (`Similar`, `GeoNearest`, a facet stage, `CursorExpired`,
  `RerankFailed`, a rerank stage) do not break a `match` that has a wildcard
  arm.

## [0.6.0] - 2026-12-22

### Added

- Record payloads. A document can carry up to 1 MiB of opaque bytes
  (`Document::payload`, a `payload` key in Python rows, `payloads=` on columns
  and a binary `payload` column in Arrow). A fold or merge writes them to
  `payload.bin` (magic `ITZY`) in blocks of 256 rows, and `get` reads them only
  when asked (`GetOptions::payload`, `payload=True`). The manifest lists the
  segments that have one in `payload_segments`; a listed `payload.bin` that is
  gone is retried on a fresh manifest, or `CorruptSegment` if it is really
  lost. Needs WAL gate level 13.
- Context assembly. A schema can declare a chunk id convention
  (`Schema::with_chunks`, `chunks=ChunkIds(...)`), and `SearchRequest::assembly`
  returns the chunks around each hit, grouped by parent document, merged into
  windows and cut to a budget. Everything added passes the request's filter, and
  a chunk that is hidden, missing or over budget is never named.
- Batch search. `Namespace::search_batch` (`search_batch` with `SearchQuery` in
  Python) runs up to 256 requests on one snapshot and sends an identical fetch
  to the store once. A source takes a `label` and a soft `max_bytes` cap (the
  response lists the capped sources in `truncated_sources`), and
  `Fusion::BestRank` scores a record by `1 / best rank`.
- Named vector fields. A schema can declare up to eight more vector fields
  with their own dimension and metric (`Schema::with_vector_field`,
  `Schema(vector_fields=...)`), a document sets them in `named`, and a `Named`
  source searches one. Each field has its own sidecar `vec-<field>.bin` (magic
  `ITZV`) and an optional index `vindex-<field>-<n>.bin` built with
  `IndexOptions::field` (`index(field=...)`). The manifest lists them in
  `named_segments` and `named_indexes`. An Arrow batch takes a `named` struct
  column. An exhaustive search of a named source is refused. Needs WAL gate
  level 14 and schema format 4.
- `record-payloads`, `chunked-documents`, `batch-queries` and `named-vectors`
  synthetic datasets, each read by a test, and a golden digest for context,
  batch and named answers.
- `make clean-all` removes what a checkout and its tests leave on a machine:
  the build output, the Python environment and caches, generated demo data,
  this project's containers, volumes and images, and its temporary files.
  `DRY=1` only reports, `make clean-repo`, `clean-docker`, `clean-session` and
  `clean-check` run one part, and the shared caches go only with
  `CONFIRM=1`. It never touches tracked files or other projects' containers.

### Changed

- New namespaces start at WAL gate level 14, one more than before.
  `upgrade_wal_format` raises an older namespace.
- A version 6 WAL object carries a flags byte and a payload column, a named
  vector column or both. There is no other column in it.

### Compatibility

- A namespace created by 0.6.0 starts at WAL level 14, so 0.5.x refuses it
  with `WalFormatTooNew`. A namespace upgraded to level 13 or 14 is refused the
  same way. A namespace that stays at level 12 or below, and a schema with no
  named vector fields, opens in every release.

## [0.5.0] - 2026-12-12

### Added

- `Namespace::search` and its Python equivalent return ranked hits and a
  snapshot for a dense or sparse source. Exhaustive mode scans live records
  within the read budget, and an optional trace reports candidate decisions.

- Selective indexed filters can rank the matching rows first. Call
  `get` by ID or `lookup` by indexed string or string-set value for exact
  retrieval with a snapshot.
- Experimental geographic points, radius and bounding-box filters, and
  per-hit distance from an origin. Geographic namespaces use WAL gate 12
  and typed segment column tag 5.

- Hybrid search combines dense, sparse, and lookup sources by reciprocal
  rank fusion. Each source shares one snapshot and read budget, and each
  hit reports its score and contributing ranks.

- Ranking adds source thresholds, base and final score floors, attribute,
  freshness and proximity boosts, pins, and optional score explanations.
  Geographic and boost calculations use the pinned `libm` implementation.

- Search can cap groups, drop near-duplicates or equal fingerprints, and
  apply maximal marginal relevance. Bounded expansion refills short pages
  on the same snapshot and read budget.

## [0.4.0] - 2026-12-02

### Added

- `align-behind-cache` and `block-verdicts` synthetic datasets, with `align`
  and `block_verdicts` examples that count requests and bytes at the object
  store and write `demo-results.json`. The first reads one selective filter
  with and without a cache and with `align` at its default and at 1; the second
  reads the same prices in order and shuffled on segment format 3. No library
  change: both behaviours shipped in 0.3.1.
- Attribute indexes. A field declared with `indexed_field` (Python:
  `Schema(indexed=...)`) gets an index per segment, built by
  `Namespace::index_attrs` (`index_attrs()` in Python), that `filter`,
  `query_with` and `query_sparse` read to skip the attribute reads of rows that
  cannot match. The answer is the same with or without it. It helps when a
  filter matches few rows and costs extra reads when it matches many. New
  object `attr-idx-<n>.bin` (magic `ITZT`), `GcReport` and `inspect` fields for
  it, and `ItzmaError::CorruptAttrIndex`. No format level changes.
- `attr-indexes` synthetic dataset and an `attr_index` example that counts
  requests and bytes with and without the index and writes `demo-results.json`.
- Streamed segment uploads. A segment or `sparse.bin` over
  `UploadOptions::stream_above` (64 MiB) goes up in parts to a staging key and
  is copied to its key with put-if-absent, instead of being one PUT, and a
  merge's sections spill to files, so a merge holds a few parts instead of its
  whole output. `Namespace::with_upload_options` sets the threshold, part size
  (at least 5 MiB), parts in flight, fallback and spill directory. `gc` removes
  a staging object a stopped run left (`GcReport::staging_deleted`,
  `staging_too_young`, in Python too) and `inspect` reports it. Needs a store
  that copies with put-if-absent; on one that does not, an object up to
  `fallback_max` (256 MiB) is one PUT. The Python package uses the defaults.
- `streamed-uploads` synthetic dataset and a `streamed_upload` example that
  loads the same rows with one PUT per segment and streamed, and checks the
  segment bytes are identical and no staging object is left.
- Public `scan`. `Namespace::scan(ScanOptions)` reads the namespace in id
  order as a stream of batches (ids, vectors, sparse vectors and attributes as
  asked, `filter`, `after`, `until`, `limit`), from one open of every segment
  instead of one per page, and `Namespace::scan_splits(n)` cuts the id space
  into ranges to scan at the same time. New `Matrix` export. In Python,
  `Namespace.scan` and `AsyncNamespace.scan` return Arrow record batches
  (`ScanReader`, `AsyncScanReader`) that pyarrow and Polars read directly. No
  format changes.
- `public-scan` synthetic dataset and a `scan` example that reads the same rows
  by paging `filter` and by one scan, checks the answers agree and that ranges
  from `scan_splits` cover every row once, and writes `demo-results.json`.
- Cache owner. `NvmeOptions::owner` names the store an NVMe cache directory
  serves and writes it to `.itzma-cache-owner`; a directory claimed by another
  store is refused when `CacheStore::new` runs, and one with no owner has its
  entries cleared first. Without an owner nothing changes. The Python package
  sets it from the store's URL, endpoint and account.
- `cache-owner` synthetic dataset and a `cache_owner` example that reads one
  store's cache entries as another's without an owner, shows the refusal with
  one, and writes `demo-results.json`.
- S3 and Azure upload checksums. `itzma-store-aws` sends the body's SHA-256
  with every PUT and every multipart part, creates multipart uploads with
  SHA-256 as their algorithm and lists each part's checksum in `complete`.
  `itzma-store-azure` sends a Content-MD5 with every Put Blob and staged block
  through a new `ContentMd5Policy`, which `AzureStore::connect` installs (a
  container client built by hand adds it to its `per_call_policies`). A body
  damaged on the way is refused instead of stored. The S3 adapter now depends
  directly on `sha2` and `aws-smithy-types`, the Azure adapter on `md-5`. Run
  against MinIO and Azurite, where a body damaged in flight is refused; over
  plain HTTP MinIO's signed payload hash catches it first, so the S3 header's
  own check is not exercised live; unit tests pin that it is sent.

### Compatibility

- A namespace created with an indexed field cannot be opened by 0.3.x, which
  refuses an object-form field in `schema.json`. A namespace with no indexed
  field is unchanged and opens in every release.

## [0.3.1] - 2026-11-28

### Fixed

- An indexed sparse query summed a row's terms in a `HashMap`'s order, which
  changes from run to run, so float rounding could move a score by a bit
  between two identical queries and differ from the flat path. Terms are now
  summed in ascending term id.
- A write key reused for a different batch of the same size was taken for a
  retry, and the second batch was silently dropped. The bodies are now
  compared when the lengths agree, and a different batch is `KeyConflict`.
- A merge sized its groups by `data.bin` alone, so segments with heavy sparse
  vectors, or many read in windows, could make a group whose read charge went
  past the read budget that `CompactionOptions::validate` had accepted. Groups
  are now sized by what each segment charges (both objects and the ranged
  open's guesses) and split to fit.
- `FetchPolicy::align` rounded every small block read out to its grid even
  when no cache sat under the handle, so each block fetched a window nobody
  shared. In a test on 20,000 documents, a `filter` read about 1.9 times the
  bytes it needed. A `Namespace` now applies `align` only after `with_cache`;
  without a cache, reads are exact.

### Changed

- An HNSW query that has to widen its search now resumes its walk of the
  graph where it stopped, instead of starting a fresh search with a bigger
  `ef`. The rows returned are those a fresh search for that many returns,
  apart from nodes at exactly the same distance, which may be expanded in a
  different order. Not measured on a real store yet.
- On segment format 3 (`upgrade_segment_format(3)`), `filter` and filtered
  `query_with` and `query_sparse` use what the segment already stores. A block
  whose zone map rules the predicate out is read for its ids only, a block the
  zone map cannot decide is evaluated on the columns the predicate names, and
  only the rows that match have their attributes read. A top-level `And` runs
  its most selective conjunct first. Answers are the same, and segment format
  2 is unchanged. New namespaces still start at segment format 2.

## [0.3.0] - 2026-11-27

### Security

- The lockfile now pins `url` 2.5.9, which fixes a stack overflow in
  `Url::origin()` on deeply nested `blob:` URLs (RUSTSEC-2026-0592). `url`
  comes in through `object_store`.

### Added

- `Namespace::maintenance_lease` and `MaintenanceLease`, so the processes
  sharing a namespace can agree on one maintainer. The lease is one object,
  `<namespace>/maintenance/lease.json`, renewed every 15 seconds by default
  and taken over by another process after 60 seconds of silence. It saves
  work and decides nothing about correctness: two maintainers at once were
  always safe. `examples/maintenance_loop.rs` shows a Rust loop on it.
- `itzma.Maintenance`, the settings for the Python loop, and
  `ns.maintainer`, with a `role` of `"leader"` or `"follower"`.
- `Namespace::with_staleness(max_age)`, and `staleness=` on `open` and
  `create` in Python: queries on the handle reuse its last view of the
  manifest and the WAL tail for up to `max_age`, so a warm query sends no
  request for either, and queries waiting on a refresh share one. The
  handle's own writes are always visible. Off by default; queries stay
  strict unless a handle opts in.
- `GatedStore` and `GateOptions`, an opt-in store wrapper that admits reads
  only while the requests and bytes in flight stay under its limits, with a
  smaller `GateOptions::maintenance()` for compaction and index builds.
  Writes, deletes and listings are not gated. In Python,
  `Store(url, gate=itzma.Gate())` builds a query gate and a maintenance gate
  shared by every namespace opened from that store. The default limits are
  starting points, not measurements. `make test-gated` runs the read-path
  tests under a one-request, one-byte gate, and CI runs it on stable.

### Changed

- `Namespace.open` and `create` in Python (sync and async) now start a leased
  maintenance loop by default, which compacts, indexes and collects every
  minute while it holds the lease. The first run comes a minute after it
  takes the lease, so a short script never pays for one. Pass
  `maintenance=None` to turn it off, for instance when `maintain` already
  runs from cron. On a `file://` store the loop logs one warning and stops.
  `start_maintenance` still takes no lease and replaces the automatic loop.

### Fixed

- The Python maintenance loop now counts a panicked run as a failed one and
  ignores a run that was aborted by stopping the loop. A leased loop also
  clears its leader role when it ends, so `ns.maintainer.role` no longer
  reports a stopped loop as the leader.

## [0.2.1] - 2026-11-15

### Security

- The lockfile now pins `serde_with` 3.21.0, which the Google Cloud SDK pulls
  in for `itzma-store-gcs` and the Python wheels. Older versions panic when
  serializing an empty entry through `KeyValueMap` (GHSA-7gcf-g7xr-8hxj).

## [0.2.0] - 2026-11-04

### Added

- `gs://` and `az://` stores in Python, and three Rust crates that wrap the
  vendors' official SDKs as an `ObjectStore`: `itzma-store-gcs`,
  `itzma-store-azure` and `itzma-store-aws`, published to crates.io with
  `itzma-core` at the same version.
- `itzma-store`, a conformance suite that checks an `ObjectStore` does what
  itzma relies on (put-if-absent, conditional update, `NotFound` for a gone
  object, ranges, listings, copies, multipart uploads), for anyone writing a
  store of their own. Every adapter runs it in CI against an emulator.

### Changed

- Python `s3://` stores now go through the AWS SDK. With `env=True` (the
  default) they also read `~/.aws` profiles and web identity, not only `AWS_*`
  variables, and the region falls back to `us-east-1` without asking the
  instance metadata service.
- Building the Python extension from source needs Rust 1.94.1. `itzma-core`
  stays on 1.87.

## [0.1.0] - 2026-11-01

### Added

- First release. Namespaces with a fixed dimension and metric (L2, cosine,
  dot product) on any `object_store` backend: S3 and compatibles, local disk,
  memory.
- Dense vector search, exact or through an index: HNSW (the default) or SQ8
  with clustered partitions.
- Sparse vectors beside the dense one, with an exact sparse query and an
  optional inverted index.
- Typed attributes declared at create, and filtering on them alone or
  narrowing a vector query.
- Batched upserts and deletes, safe with many concurrent writers, with
  optional idempotency keys.
- Compaction, garbage collection, manifest recovery and a read-only health
  report.
- A RAM and NVMe read cache, a cache of decoded structures, and per-read byte
  budgets.
- Python bindings (`pip install itzma`) with NumPy and Arrow input, sync and
  async APIs.

