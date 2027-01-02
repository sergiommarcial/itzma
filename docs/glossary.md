# Glossary

Terms used in the README and the code, for readers who know programming but not object storage or vector search. Entries are grouped, then alphabetical. Where a term has a fuller explanation, the entry points to it.

Each entry names the context that owns the word. "Store" marks words about the object store, clouds and tooling, which no context owns; "Architecture" marks words about the layout itself. Words with several meanings are listed in [One word, several meanings](#one-word-several-meanings).

- [One word, several meanings](#one-word-several-meanings)
- [Storage](#storage)
- [itzma core](#itzma-core)
- [Search](#search)
- [Formats](#formats)

## One word, several meanings

| Word | Meanings |
|---|---|
| Source | what a search ranks from (`SourceSpec`); one segment or the tail inside a query (`dense/query.rs`); where a request's cost is counted (`SourceLabel`); parents for context (`ParentSource`) |
| Snapshot | the state a search answered from, public (`retrieval::Snapshot`); the manifest and tail a handle keeps (`view::Snapshot`) |
| Window | context window of chunks; rerank window of candidates; a byte or row window in a reader (`DocWindow`, `WindowAttrs`) |
| Bound | the shared top-k bound; which limit stopped diversity (`diversity::Bound`); bounded reads; bounded staleness |
| Budget | `ReadBudget`, bytes read; context `Budget`, what fits in the answer |
| Context | retrieval context (chunks, `SearchRequest::assembly`); a bounded context of the code ([map](diagrams/contexts/overview.md)) |
| Layer | newest-wins state (`layer::Layer`); HNSW graph layer; domain, application and infrastructure layers |
| Record | a live document as returned (`retrieval::Record`) |
| Cursor | candidate cursor inside an index; page cursor of a search |
| Gate | manifest format gate; IO admission gate |
| Generation | index generation per segment; manifest generation |

## Storage

**Adapter.** *(Store)* A crate that makes a vendor's official storage SDK look like an `object_store::ObjectStore`, so itzma can run on it: `itzma-store-gcs` for Google Cloud Storage. The caller builds the SDK client and hands it over.

**Azurite.** *(Store)* Microsoft's emulator for Azure Storage. `make azure-up` runs its blob service for the Azure adapter's tests.

**Bucket.** *(Store)* The top-level container in an object store. Everything itzma writes lives under keys in one bucket.

**Compare-and-swap (CAS).** *(Store)* Change a value only if it is still what you last read, otherwise fail and let the caller look again. It is how two writers can update one object without overwriting each other. itzma does it on the manifest with a conditional update. Also called compare-and-set.

**Conditional update.** *(Store)* An object-store write that only succeeds if the object still has the version you read (`PutMode::Update` in the `object_store` crate). This is the building block for CAS. `LocalFileSystem` does not support it, `InMemory` and S3 do.

**Conformance suite.** *(Store)* The checks in `crates/itzma-store` that every store itzma runs on has to pass: put-if-absent races, conditional updates, ranged reads, `NotFound` for missing objects, listings, copy-if-not-exists and multipart uploads. It is what "itzma supports this store" means, and each new store adapter runs the same checks.

**ETag.** *(Store)* An opaque tag the store attaches to an object, which changes whenever the object does. A conditional update sends the ETag it read, and the store refuses the write if it no longer matches. In the code it travels inside `UpdateVersion`.

**Key and prefix.** *(Store)* An object store has no directories. An object is found by its key, a string like `articles/wal/00000000000000000001.json`. A prefix is the start of a key in whole path segments, and listing a prefix returns every key below it: `articles` finds `articles/wal/...` but not `articles-old/...`. A itzma namespace is one prefix.

**Object store.** *(Store)* A service that stores whole objects (byte blobs) under keys, such as Amazon S3, Google Cloud Storage or Azure Blob Storage. Objects cannot be edited in place, only written whole or deleted. It is cheap, durable and effectively unlimited, and each request is slow compared with a local disk.

**Orphan.** *(Durability)* A segment object that exists in the bucket but that no manifest lists, usually because a compaction died before publishing. It does nothing until a manifest names it, and a later run reuses it after checking its bytes.

**Put-if-absent.** *(Store)* Write an object only if nothing exists at that key yet (`PutMode::Create`). The store does the check atomically, so when two writers race for one key, exactly one wins. itzma uses it to hand out WAL sequence numbers without a coordinator.

**S3 and MinIO.** *(Store)* S3 is Amazon's object store, and its API is the de facto standard. MinIO is an open-source server that speaks the same API, which is what `make test-s3` runs against, so the tests check real S3-style conditional writes.

**SAS token.** *(Store)* A shared access signature: a signed query string that grants access to an Azure storage account, container or blob until it expires. Anyone holding it has that access, so it's treated as a secret. The Azure adapter's tests sign one from Azurite's published development key.

**storage-testbench.** *(Store)* Google's emulator for Cloud Storage, built to test its own client libraries. It serves the JSON API over HTTP and gRPC, and `make gcs-up` runs it for the GCS adapter's tests.

**Strong consistency.** *(Store)* After a write returns, every later read and listing sees it. S3-class stores give this for objects and for listings, and itzma's read-your-writes guarantee depends on it.

## itzma core

**At-least-once.** *(Durability)* A guarantee that a write happens one or more times, never zero. If a put succeeds but the reply is lost, the caller retries and the batch lands twice. Harmless for upserts, except that a replay can overwrite a newer write from someone else.

**Atomic batch.** *(Durability)* One `upsert` or `delete` call becomes one WAL entry, so readers see all of it or none of it.

**Base and delta.** *(Storage lifecycle)* Two kinds of segment. A base starts at WAL entry 1 and holds everything up to its end, with no tombstones because there is nothing older to hide. A delta covers a later range and may hold tombstones.

**Compaction.** *(Storage lifecycle)* Turning the recent WAL entries into a segment so that queries read one big object instead of many small ones. It is explicit (`Namespace::compact`) and never deletes anything.

**Dead segment.** *(Storage lifecycle)* A segment that is not live, whose last WAL seq is at or below `wal_folded_through`, and that is not `1-<wal_folded_through>`. Nothing can make it live again, so `gc` may delete it once it is old enough.

**Document.** *(Document)* An id, a vector, optional attributes (a JSON object typed by the attribute schema) and an optional sparse vector. The id is the identity, so upserting an existing id replaces the whole document.

**Fence.** *(Durability)* An 8-byte marker, the magic `ITZF` and a version, that replaces an old WAL object at the same key. The object's bytes are freed, but put-if-absent still refuses a write at that seq, so a writer with a stale hint cannot slip a write into the folded range where no reader would look. `Namespace::gc` writes them when asked (`fence_wal`), for objects at or below the fold point. After fencing, the segments are the only copy of that data. It needs WAL format level 4.

**Fold and merge.** *(Storage lifecycle)* The two things compaction does. Folding turns the WAL tail into one new delta segment. Merging rewrites every segment plus the tail into a single base, and happens when there would be more than `max_segments`.

**Garbage collection (GC).** *(Storage lifecycle)* Deleting data nothing needs any more. `Namespace::gc` deletes dead segments that are old enough. Folded WAL entries are kept unless `gc` is asked to replace them with fences, because deleting them would break the sequencing.

**Generation.** *(Dense vector)* The manifest's publish number: 1 at `create`, one more at every swap from `wal_format` level 7. A generation names exactly which segments and index generations were current.

**Handle.** *(Document)* A `Namespace` value: the store, the namespace id, the schema and a sequence hint. It holds no lock and no cached data, so any number of handles, in any number of processes, can work on one namespace.

**Idempotency key.** *(Durability)* A name the caller gives a write, kept in the header of its WAL object, so that retrying the write does not append the batch twice. A retry says which seq to search from, reads the headers from there, and returns the original's seq if it finds the key.

**Idempotent.** *(Durability)* Doing it twice has the same result as doing it once. Upserting the same document twice leaves one document, which is why replaying a load is safe. A delete replayed after a newer upsert of the same id is not harmless, which is what an idempotency key is for.

**Layer.** *(Document)* The net effect of applying operations in order: the live documents plus the tombstones. Queries and compaction both build state through one `Layer` type, so what a query returns and what a compaction writes cannot drift apart.

**Live segments.** *(Storage lifecycle)* The segments the manifest currently lists, oldest first. Their WAL ranges are contiguous, and the last one ends at `wal_folded_through`.

**Manifest.** *(Durability)* One small JSON object per namespace, `manifest/current.json`. It holds the schema, the live segments and `wal_folded_through`. It is the only object that is ever overwritten, and only by a compare-and-swap.

**Maintenance.** *(Durability)* `Namespace::maintain`, one call that runs `compact` if the WAL tail is long enough (or there are too many segments) and then `gc`, and reports what it did. The caller schedules it, and the library starts no background task.

**Ranged read.** *(Read path)* Fetching part of an object (a byte range, or a suffix) instead of all of it. Segment format 2 is laid out so that a query can read a few blocks or rows of a segment this way, and the read budget is charged what is fetched.

**Recovery (of a manifest).** *(Storage lifecycle)* `Namespace::recover` rebuilds a lost manifest from `schema.json`, the names of the segments and a listing of the WAL, and writes it with put-if-absent. It never overwrites a manifest, and if a range of the log has no readable copy (a damaged segment whose WAL objects are fenced, or a missing WAL object) it stops and names the objects to restore.

**Manifest gate.** *(Durability)* A `wal_format` number in the manifest, the newest WAL object format the namespace may contain. Every operation loads the manifest first, and a build that reads an older format refuses the namespace with `WalFormatTooNew` before it touches the WAL. It is how a later WAL format can roll out without old builds misreading the log. Both halves are built: the refusing check, and `Namespace::upgrade_wal_format`, which raises a namespace's level, one way. A second number, `segment_format`, does the same for segments (`SegmentFormatTooNew`, `Namespace::upgrade_segment_format`).

**`min_age`.** *(Storage lifecycle)* The age a dead segment, and the live segment that replaced it, must reach before `gc` deletes it. The same rule covers an index object no manifest names, and the index that replaced it. Default 24 hours. It gives slow readers time to finish and gives an operator a window to notice a mistake.

**Namespace.** *(Document)* An isolated collection of documents that share a schema, stored under one key prefix. Created explicitly with a fixed dimension and metric.

**Read budget.** *(Read path)* The most bytes one query or compaction run may read, 1 GiB by default and set per handle with `with_read_budget`. Every segment and WAL object is charged against it before its body is read, and a run that would go over stops with `ReadBudgetExceeded`. It counts stored bytes as a stand-in for memory.

**Schema.** *(Attribute)* `{ dim, metric }`, fixed when a namespace is created. Every stored vector and every query vector must match it. It is kept in the manifest and also in `schema.json`, an object written once and never changed, so losing the manifest does not lose it.

**Segment.** *(Storage lifecycle)* An immutable binary object holding the net effect of a range of WAL entries. It is named by that range (`<lo>-<hi>`), so its bytes depend only on the range.

**Sequence number (seq) and hint.** *(Durability)* WAL entries are numbered 1, 2, 3 and so on, and the number is part of the key. A handle keeps a hint, its guess at the next free number. A stale hint is only ever too low, so the worst case is one wasted put and one listing.

**Tombstone.** *(Document)* A record in a delta segment that says "this id was deleted in my range". It hides the document in an older segment.

**Upsert.** *(Document)* Insert a document, or replace it if the id already exists. There is no separate insert and update.

**Write-ahead log (WAL).** *(Durability)* The log of writes, one immutable object per batch, numbered by sequence number. A write is durable once its object exists. Everything else, segments included, is derived from it. itzma's WAL is a set of objects in the bucket, not a file.

**WAL entry.** *(Durability)* The decoded contents of one WAL object: the list of operations in one batch. In the code, `WalEntry`.

**WAL tail.** *(Durability)* The WAL entries after `wal_folded_through`, the ones no segment covers yet. Every query reads them, so a long tail makes queries slow until a compaction folds it.

**`wal_folded_through`.** *(Durability)* The highest WAL sequence number already compacted into a segment. It is a field in the manifest.

**Arrow PyCapsule interface.** *(Store)* A small standard for handing Arrow data between Python libraries without copying: an object exposes `__arrow_c_stream__` (or `__arrow_c_array__`) and the receiver reads the columns through the C data interface. pyarrow, Polars and DuckDB all speak it, so the Python bridge accepts their tables with no dependency on any of them.

**GIL (global interpreter lock).** *(Store)* The lock that lets only one thread run Python code at a time in CPython. The Python bridge releases it for every call that waits on the store, so other Python threads keep running meanwhile.

**maturin.** *(Store)* The build tool that compiles a PyO3 crate into a Python extension module and installs it. `make py-dev` runs `maturin develop` to build `itzma._itzma` into `py-itzma/.venv`.

**Scan.** *(Search)* Reading a whole namespace in id order as a stream of batches, with the vectors, attributes and sparse vectors asked for: `Namespace::scan`. It loads the manifest and folds the WAL tail once and keeps one k-way merge over every source between batches, so nothing is reopened per batch. The read budget is renewed for every slice of up to 1,024 rows a batch draws, so a namespace of any size can be scanned. Nothing is read ahead inside the core; the Python bridge's driver does that, see range scan. It is not a snapshot: when a segment is collected under it, it reloads the manifest and carries on after the last id it handed out. `filter` shares its merge.

**Compute pool.** *(Infrastructure)* Threads that run CPU-heavy work (scans, decoding, index builds) so it does not hold up the threads that wait on the object store. itzma keeps two, one per lane, built on first use in each process. Work too small to be worth handing over runs where it is.

**Lane.** *(Infrastructure)* Which compute pool a piece of work goes to: the query lane (every core) for queries, filters and scans, or the maintenance lane (a quarter of the cores) for compaction, index builds and recovery, so a build cannot take the cores queries need.

**Sidecar.** *(Storage lifecycle)* An optional object beside a segment's `data.bin`, row for row: `sparse.bin`, `payload.bin`, `vec-<field>.bin`. Every path that handles one handles all of them.

## Search

**Approximate nearest neighbor (ANN).** *(Dense vector)* A search that finds vectors close to the query without checking every one, trading a little accuracy for a lot of speed. itzma builds HNSW indexes by default, and SQ8 ones when asked.

**Dimension.** *(Dense vector)* The number of components in a vector, such as 768. Fixed per namespace.

**Distance metric.** *(Dense vector)* How closeness is measured. itzma supports L2 (squared Euclidean distance), cosine (`1 - cos`, so it compares direction and ignores length) and dot (the negated inner product). For all three, lower means closer.

**Embedding.** *(Dense vector)* A vector of floats produced by a model from some content such as text or an image, so that similar content gives nearby vectors. Retrieval means finding the stored embeddings nearest to a query embedding.

**Flat scan.** *(Dense vector)* Computing the distance from the query to every stored vector and keeping the best few. Also called brute force. It is exact, and its cost grows with the number of documents. `query_with(exact: true)` always does this, and so does a namespace with nothing indexed.

**Trace.** *(Search)* What a search reports about its candidates when asked: per source, how many it proposed and why each one it dropped left (shadowed, ineligible, pruned), why the source stopped, and what the page cut.

**Recall.** *(Search)* For an approximate search, the fraction of the true nearest neighbors that it returns. A flat scan has recall 1.0.

**Exhaustive reference.** *(Search)* `Namespace::search` with `exhaustive` (a graph source too: its edges are scanned with `filter` and cut by arithmetic of its own): the answer every live record of the snapshot gives, read through the scan merge with no index of any kind, so a bug in an index or the query engine cannot hide in it. The oracle approximate paths are measured against.

**Snapshot.** *(Document)* The manifest generation and WAL seq a search read, carried on every response.

**Payload.** *(Document)* Up to 1 MiB of opaque bytes stored with a record (usually chunk text), kept in a `payload.bin` sidecar beside the segment and read only by a `get` that asks for them (`GetOptions::payload`), never to filter or rank. Needs `wal_format` level 13.

**Chunk ids.** *(Document)* The id convention a namespace declares at `create` (`ChunkIds`: a separator and a width) that makes records chunks of a parent document: `doc-17#0004` is chunk 4 of `doc-17` with `#` and width 4. Positions are zero-padded, so a parent's chunks sort together and neighbours are found by computed ids.

**Context window (assembly).** *(Search)* A run of adjacent chunks of one parent document around the chunks a search matched, merged when they touch, filtered like everything else and fitted to a budget, returned in `SearchResponse::context` (`SearchRequest::assembly`). A chunk that is restricted, missing or over the budget ends a window and leaves no marker.

**Sparse vector.** *(Sparse vector)* A document's list of (term id, weight) pairs, the form learned-sparse models such as SPLADE and BM25 weights produce, kept beside its dense vector in `Document::sparse`. Two sparse vectors are compared by the dot product over the term ids they share, which is exact, so a sparse query has no rerank step. `Namespace::index_sparse` builds an inverted index over a segment's sparse vectors and `Namespace::query_sparse` searches them.

**Inverted index.** *(Sparse vector)* A map from each term to the list of documents that contain it, with their weights (a postings list). A sparse query reads only the lists of its own terms instead of every document.

**Attribute schema.** *(Attribute)* The type of every attribute field a namespace's documents may carry: `bool`, `number`, `string`, `set<string>` or `set<number>`. It is declared at `create` and never changes, and every write is checked against it. A namespace made before typed attributes has none and stays free-form.

**Attribute index.** *(Attribute)* A per-segment derived object, `attr-idx-<gen>.bin`, mapping one indexed field's values to the rows that hold them, built by `Namespace::index_attrs`. A field is marked indexed at `create` (SQL's table index, for one or two attribute fields expected to carry most of a workload's filtering). It only prunes: `filter`, `query_with` and `query_sparse` use it to skip fetching a segment's non-matching rows, but a row it cannot resolve, or a segment with no index, still gets the same answer through the unindexed path.

**Predicate.** *(Attribute)* A condition over a document's attributes, built as a typed tree (`Predicate`) and checked against the attribute schema before any read. Logic is two-valued: a comparison against a missing field is false and `Not` flips it.

**Post-filter.** *(Attribute)* A filter applied to candidates after an engine has proposed them, as opposed to narrowing the search first. A vector query with a filter proposes rows, drops the shadowed ones, tests the predicate on the rest, and widens the search while it is short of `top_k` matches.

**IVF (inverted file).** *(Dense vector)* An index that groups vectors into clusters (partitions) and searches only the clusters nearest the query. itzma's SQ8 index can be built this way: a seeded k-means at `Namespace::index`, and a query that reads only the few nearest partitions.

**k-means.** *(Dense vector)* A clustering method: pick k centres, assign every vector to its nearest, move each centre to the mean of its vectors, repeat. itzma seeds it with k-means++ and runs a fixed few rounds on a sample, so the result is roughly balanced and repeatable for one input, not perfect.

**nlist.** *(Dense vector)* How many partitions (clusters) an index has. `IndexOptions::nlist`, automatic by default: one below 100,000 rows and about the square root of the rows above that.

**nprobe.** *(Dense vector)* How many partitions a query reads. `QueryOptions::nprobe`, where `None` lets the index choose (twice the square root of `nlist` for SQ8). More partitions means better recall and more bytes read; all of them is the exact scan of the codes. For HNSW it means something else, a multiplier on the search width.

**Filter-only query.** *(Search)* `Namespace::filter`: the documents whose attributes match a predicate, in id order, a page at a time, with no vector involved. It reads ids and attributes and never the vectors, so its cost is linear in what it scans.

**Top-k.** *(Search)* The `k` closest results to a query, closest first.

**Kernel.** *(Dense vector)* The innermost loop of a query, the arithmetic done once per row, such as one distance. `dense/kernels.rs` holds itzma's.

**Auto-vectorization.** *(Dense vector)* The compiler turning a loop into instructions that work on several numbers at once (NEON on ARM, SSE or AVX on x86), when the loop is written so it can. itzma's kernels rely on it instead of hand-written intrinsics, so they stay free of `unsafe`.

**Prepared query.** *(Dense vector)* A query with its per-dimension terms computed once (`Sq8Codec::prepare`, giving a `quant::Sq8Query`), for comparing with many SQ8 codes at one multiply-add per dimension.

**Rerank.** *(Dense vector)* Re-scoring a shortlist found with approximate (quantized) distances against the exact vectors, then keeping the best `k`. It wins back most of the recall that quantization gave up. `QueryOptions::rerank` sets the shortlist's size as a multiple of `k`; `None` reranks every row, which makes the answer exact.

**Segment view.** *(Storage lifecycle)* A version 2 or 3 segment held for a flat scan: its ids in one buffer, its vectors as one decoded matrix, its attributes parsed only when a filter or a hit reads them. An unindexed segment costs about its own bytes this way, with no object per document.

**Survivor bitmap.** *(Attribute)* One bit per row of a segment in a run of unindexed segments: set when no newer segment of the run holds the row's id as a document or a tombstone. Computed in one merge pass over the run's sorted ids (`layer::survivors`), the same answer overlaying the segments would give.

**Shadowing.** *(Document)* A newer segment, or the WAL tail, that holds a document or a tombstone for an id makes every older copy of that id stale. `query_with`'s indexed engine checks each candidate for it against every newer source before reranking.

**Vector.** *(Dense vector)* A list of `f32` numbers. Here, always a fixed-length embedding.

**Filter-first.** *(Attribute)* Scoring a segment's few eligible rows directly, found through an attribute index, instead of asking the vector index for candidates and filtering them.

**Haversine distance.** *(Attribute)* The great-circle distance between two points on a sphere, computed from their latitudes and longitudes. itzma's radius filter, returned distance and proximity boost all use one fixed version of it.

**Antimeridian.** *(Attribute)* The 180° line of longitude. A map box that crosses it has a western edge greater than its eastern one.

**Lookup.** *(Attribute)* Finding records by the exact value of an indexed string field (a SKU, an alias in a set), newest version first, as `Namespace::lookup` or as a `search` source whose hits have no distance.

**Geo point.** *(Attribute)* An experimental `geo_point` attribute: `{"lat": ..., "lon": ...}` in degrees, filtered by a radius (`GeoRadius`) or a map box (`GeoBox`), edges included; a record without one matches neither.

**Batch search.** *(Search)* Several search requests answered in one call, `Namespace::search_batch`, on one snapshot, so every response carries the same `Snapshot` and answers are comparable. Each request equals what it returns alone at that snapshot. Members share identical object reads, each keeps its own budget, trace and retrieval record, and a failing request gets its own error. Not the same as one request with several sources.

**Best-rank fusion.** *(Search)* `Fusion::BestRank`: a record's rank is its best rank in any source and its score is `1 / rank`. Ties go to the record more sources returned, then to the smaller id. Suits several phrasings of one question, where summing reciprocal ranks (RRF) would reward a record for being found twice.

**Source cap.** *(Search)* `max_bytes` on a dense or sparse source: how much each part of the source (an indexed segment, a flat run, the tail) may read within the request's budget. It is soft. Once a source has read its cap it stops widening, the request still answers, and the response lists the source in `truncated_sources`. It is checked only where a source is about to read more, so it can be passed by one round of reads, and a decoded-cache hit lowers what counts against it. The request's own read budget still fails hard.

**Source label.** *(Search)* A name a request gives a source (`label`), carried on every `SourceMatch` and trace entry it produces, so provenance reads "question" and "rephrased" rather than 0 and 1. Labels in one request must differ.

**Hybrid search.** *(Search)* Searching with a dense and a sparse vector together and combining the two ranked lists into one.

**Base relevance.** *(Search)* A candidate's score put on a known scale, 0 to 1, before boosts are added: `Similarity` (cosine distance, absolute), `MinMax` (relative to the query's candidates) or `Rrf` (the fused score over its largest possible value).

**Explanation.** *(Search)* What a hit can carry to say where its score came from: the base, one line per boost with what it was computed from (a distance in metres, an age, or "missing"), the final score and whether a pin placed it.

**MMR (maximal marginal relevance).** *(Search)* Choosing each next result by its relevance minus its cosine similarity to the results already chosen (`lambda` 0.7 by default), so a page is not ten versions of one thing. Caps and fingerprints still hold.

**Content fingerprint.** *(Search)* A value (usually a hash the application computes) that is equal for records holding the same content, so a page shows that content once; or exact vectors within a stated distance (a near-duplicate).

**Group cap.** *(Search)* At most `cap` hits per value of a field (a supplier, a parent document). A record with no value is its own group unless the request puts them together.

**Expansion.** *(Search)* When a cap or a fingerprint leaves a page short, the sources are asked again at twice the depth, in bounded rounds, on the same snapshot; the answer is the same request at the final depth, and the response says which bound stopped it.

**RRF (reciprocal rank fusion).** *(Search)* Combining ranked lists by giving each record the sum of `1 / (k + rank)` over the lists it appears in. Uses ranks only, so the lists' scores need not be comparable.

**Eligibility.** *(Attribute)* Whether a record passes the request's hard rules (its predicate, including a radius or a map box). Decided before anything ranks, applied to every candidate source, and never undone by a boost, pin or reranker.

**Boost.** *(Search)* An explained amount added to a record's relevance for a reason other than similarity: matching a rule (`Match`), being recent (`Freshness`), being close (`Proximity`). It is added to the base relevance and reaches only records a source returned.

**Feature.** *(Search)* One named input column a reranker declares, computed by the engine from what the pipeline already has: a source's raw score or rank, the fused score, the base relevance, a labelled boost's contribution, the geographic distance or a numeric attribute (`source_raw:1`, `boost:near`, `attr:price`). A value a record does not have is missing, never 0.

**Rerank window.** *(Search)* The top candidates after boosts and floors that a reranker scores (default 100, at most 1,000, never fewer than the page). Records below it keep their boosted order after the reranked ones.

**Pin.** *(Search)* A record placed first on purpose, usually the exact match for a SKU the user typed. Only an eligible record can be pinned; a pin counts toward `top_k` and skips every threshold.

**Named vector.** *(Dense vector)* A second (or third) dense vector on a record, declared by name at `create` with its own dimension and metric, such as a title embedding beside the body's. A segment keeps each field's vectors in a sidecar of its own (`vec-<field>.bin`, only the rows that have one) and a field can be indexed (`vindex-<field>-<gen>.bin`). A `Named` source searches one field; a record without a vector for it is never a candidate. Needs `wal_format` 14.

**Reranker.** *(Search)* A model the application supplies that rescores a request's candidates (learning-to-rank over features, or a text model over payloads). It can reorder candidates, never add one.

**Graph seeds from another source.** *(Graph)* `Seeds::FromSource { source, k }`: the entities named by the best `k` hits of another source of the same request start the walk. The graph source waits for that source's list.

**Graph source.** *(Graph)* A `SourceSpec::Graph` of `search`: a bounded walk over edge records from seed entities, then the chunks that mention what the walk reached, ranked against the query vector by the one dense engine. Experimental. The edges are ordinary records in a namespace of their own (`src`, `dst`, `rel`, `weight`), read with `lookup` at a state of their own that the response names (`graph_snapshot`).

**Hop.** *(Graph)* One step of a graph walk: two `lookup` calls on the edge records, one on `src` and one on `dst` of the frontier. At most 2 hops per source (`MAX_HOPS`).

**Frontier.** *(Graph)* The entities a walk reached in its last hop, whose edges the next hop reads. A hop's new entities are cut to the fan-out before they join it.

**Fan-out.** *(Graph)* How many new entities a graph walk keeps per hop (default 50, at most 200), the heaviest edge weight first and then the smallest id. A cut is reported in `truncated_sources`.

**Seed.** *(Graph)* An entity a graph walk starts from: ids the request names, or the entities nearest the query vector (`Seeds::Nearest`).

**Edge filter.** *(Graph)* `EdgeSpec.filter`, a `Predicate` evaluated on each edge row a hop's `lookup` returns, before the frontier cut. It lets a client that stores valid and transaction time as numeric attributes (`v_s`, `v_e`, `x_s`, `x_e`, a missing bound is unknown) ask a historical question. It adds no request to a hop.

**Bridge chunk.** *(Graph)* In the graph spike, a chunk that mentions a neighbour of the seed entity in another community and not the seed entity itself: the multi-hop case a graph source exists for. Query similarity alone ranks these behind same-community chunks; a group cap on the community lifts them.

## Formats

**Block.** *(Storage lifecycle)* A run of up to 256 rows stored as one unit inside a version 2 segment: a row count, offsets, then the bytes. It decodes without any other block, so a reader can fetch one block for one id instead of the whole section.

**Bloom filter.** *(Storage lifecycle)* A small bit array that answers "could this key be in the set?" with either "no, definitely not" or "maybe". It never misses a real member, and a "maybe" is confirmed with a real lookup. Every version 2 segment carries one over its ids and tombstones, so an indexed query's shadow check can skip most requests for a newer copy of an id, at the cost of one wasted request on a false positive, never a wrong answer.

**Byte-split.** *(Storage lifecycle)* Storing the first byte of every float together, then the second byte of every float, and so on, instead of one whole float after another. The bytes at the same position look alike, so a compressor does better on them. Version 2 WAL objects do this for vectors.

**Columnar attributes.** *(Attribute)* Segment format 3's way of storing a typed namespace's attributes: per 256-row block, one typed column per declared field (numbers, strings, booleans, sets) with bitmaps for a row with no attributes, an absent field and an explicit `null`, instead of one JSON object per row. Rows are rebuilt exactly as written. Opt-in with `upgrade_segment_format(3)`; filters do not read the columns directly yet.

**Columnar.** *(Storage lifecycle)* Storing each field of many records together (all ids, then all vectors, then all attributes) instead of one whole record at a time. It compresses better and lets a reader skip columns it does not need.

**Footer directory.** *(Storage lifecycle)* The table at the end of a version 2 segment that says where each block, the vector matrix and the Bloom filter start, and the first id of every block. The last 20 bytes (the trailer) say where the directory is, so a reader that has only the end of the object can find everything else.

**`format_version`.** *(Storage lifecycle)* A number in every stored object saying how it is encoded. A reader that meets a version it does not know fails with `UnsupportedFormat` instead of guessing. The manifest is at 1, segments at 1 or 2 (2 has blocks, a Bloom filter and a footer directory), and WAL objects at 2, or 3 when the batch carries an idempotency key (version 1 WAL objects, which are JSON, are still read).

**Little-endian.** *(Storage lifecycle)* Writing a multi-byte number with its least significant byte first. Every integer in itzma's binary formats is little-endian.

**Magic bytes.** *(Storage lifecycle)* A fixed tag at the start of a binary object that says what it is: `ITZW` for a WAL object, `ITZS` for a segment. A reader checks it before trusting anything else.

**ZSTD.** *(Storage lifecycle)* A general-purpose compression algorithm (Zstandard). itzma compresses version 2 WAL objects with it at level 1, and keeps the compressed form only when it is smaller.

**Index object.** *(Dense vector)* A structure derived from one segment's data object, stored beside it as `segments/<id>/ivf-<generation>.bin`, that a query searches before it reads any exact vector. It opens with a 36-byte prefix that says which kind of index it is (`sq8` today) and which segment it was built for, so one that does not fit its segment is refused. It does nothing until the manifest's `indexes` map names it, so a build that stopped before publishing leaves an inert orphan, and a segment with no index is read whole as before. Any valid index of a segment is correct, so nothing compares two builds byte for byte. Built and published by `Namespace::index`, searched by `Namespace::query_with`.

**Index generation.** *(Dense vector)* The number in an index object's name. A rebuild writes generation `n + 1` beside generation `n` instead of overwriting it, so a reader that still uses `n` is not disturbed, and `gc` deletes `n` once both are old enough. A number is never used twice for one segment, even after `gc` collected it: the segment's generation mark (`segments/<id>/generation`) remembers the highest one ever claimed.

**SQ8 (8-bit scalar quantization).** *(Dense vector)* Each number of a vector stored as one byte, scaled per dimension between that dimension's minimum and maximum. Four times smaller than `f32`, and the distance to a stored vector is approximate, which is why an indexed query reranks a shortlist against the exact vectors. Built as the first kind of index object (`sq8`), written by `Namespace::index` and searched by `Namespace::query_with`.

**Decoded structure.** *(Read path)* What a reader makes of an object's bytes before it can use them: a parsed index head with its centroids as floats, an SQ8 partition, a segment's directory, its Bloom filter, a block of ids or attributes, a sparse index's term directory, a whole segment decoded for the flat path. Each is a pure function of an immutable object, so it can be kept and shared.

**Decoded-structure cache.** *(Read path)* A cache of decoded structures, keyed by the store, the object's path and which structure, shared by any handles given it with `Namespace::with_decoded_cache`. A warm query parses nothing it parsed before and reads only the manifest, the WAL listing, and what it never cached (the exact vectors of its rerank shortlist, sparse postings). A hit is not charged to the read budget.

**Incremental tail (tail view).** *(Search)* The folded WAL tail a handle keeps between queries and extends with new WAL objects only, instead of every query fetching, decoding and folding it again. A compaction that moves `wal_folded_through` makes the handle rebuild it.

**Bounded staleness.** *(Search)* An opt-in per namespace handle (`Namespace::with_staleness`): queries may use a manifest and a WAL view up to a chosen age, so a warm query needs no request at all, while the handle's own writes are always visible.

**Columnar batch.** *(Document)* A batch of upserts held as columns (`DocColumns`): ids as one buffer, vectors as one matrix, one typed column per attribute, so an Arrow table reaches the WAL without a document per row.

**Streaming merge.** *(Storage lifecycle)* A merge that reads its sorted input segments a window at a time and writes the output as it goes, through one encoder (`SegmentWriter`) that the whole-layer path also uses, instead of decoding every input whole. A merge holds about one output segment in memory, and each merge group gets a read budget of its own, so a namespace bigger than the budget can still merge.

**Staging object.** *(Durability)* `segments/<id>/staging-<nonce>.bin`: a segment over 64 MiB uploaded in parts under that name, then copied to its real key with put-if-absent and deleted, since a multipart upload cannot be put-if-absent itself. `gc` deletes one a stopped run left once it is `min_age` old, and `inspect` lists them.

**Spill file.** *(Durability)* A file on local disk where a large merge writes each section of its output as the section fills, so the merge holds about one chunk per section in memory instead of the whole segment; read back a part at a time for the upload and deleted when the merge ends.

**Read-ahead window.** *(Storage lifecycle)* How much of one input a streaming merge fetches at a time: whole 256-row blocks of ids, attributes and vectors up to `MERGE_WINDOW` (8 MiB), at least one block. A segment of 1 MiB or less is read whole instead.

**Range scan.** *(Search)* A scan limited to the ids after one id and up to another (`ScanOptions::after` and `until`, the upper bound included). `Namespace::scan_splits(n)` cuts a namespace into up to `n` contiguous ranges of about equal rows, which can be read at once and joined in order.

**Scan read-ahead.** *(Search)* Batches a range of a scan produces while the consumer is still busy with an earlier one: the Python bridge runs each range as a task that fills a channel of `read_ahead` slots, so a scan holds at most `parallel * (read_ahead + 1) + 1` batches: each range's channel, the batch each range is converting or waiting to queue, and the one the caller holds. The merge's windows, one per segment a range reaches, come on top. Not the same as the merge's read-ahead window.

**Streaming scan.** *(Search)* Reading a whole namespace, or the part a filter selects, as a stream of batches over one manifest. Built in the core (`Namespace::scan`) and in the Python bridge (`Namespace.scan`).

**Streaming ingest.** *(Durability)* Writing an Arrow stream of any size in bounded memory, a chunk at a time, encoded from columns while the previous chunk uploads, one upload in flight (`Namespace::upsert_stream`).

**Admission gate.** *(Read path)* A limit on how many requests, and how many bytes, may be in flight to the object store at once, so nested fan-outs cannot pile up and compaction cannot take the reads queries need. A store wrapper, `GatedStore`, that sits under the cache; built and opt-in, with a query gate and a smaller maintenance gate.

**Search cursor.** *(Search)* The `next` of a response: an opaque string naming the snapshot the walk began on, a digest of the request, how many positions were already returned and the last hit. Passed back with the same request it gives the following page of that snapshot, whatever was written since. A changed request or a forged cursor is `InvalidQuery`; a snapshot that is gone is `CursorExpired`. itzma keeps no history, so a cursor works only while the namespace is unchanged and any write, compaction or index build ends it.

**Facet.** *(Attribute)* A count of records per value of a field, always with a stated scope: `Eligible`, `Candidates` or `Page`.

**Facet scope.** *(Attribute)* What a facet's counts are over, always stated on the result: `eligible` (every live record passing the filter, exact), `candidates` (the window the sources returned) or `page` (the returned hits).

**Similar source.** *(Search)* A source of the records like a stored one: the seed's own vector, read at the request's snapshot, searched as a dense or named source, with the seed left out.

**Nearest-first search.** *(Attribute)* The `GeoNearest` source: the eligible records physically closest to a point, exactly, with no embedding involved. It keeps one best-first queue over the blocks of every segment by a lower bound on their distance (from the per-block box of a format 3 segment), reads the closest first and stops when the next bound is beyond the `depth`-th best distance, so the list equals measuring every live record. A segment without zone boxes is read whole. Fusable like any source, with `raw` in metres.
