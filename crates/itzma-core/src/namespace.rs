//! The [`Namespace`] handle: the public entry point for reading and writing.
//!
//! A namespace is an isolated collection of documents that share one schema.
//! On object storage it is just a key prefix, `<id>/`, holding a manifest and a
//! WAL (see [`manifest`] and [`wal`]). A handle itself holds nothing but the
//! schema and a sequence hint, so any number of handles, in any number of
//! processes, can point at the same namespace — the exception is
//! [`Namespace::with_cache`], which opts the query path into reusing a
//! caller-supplied [`CacheStore`](crate::CacheStore) across calls; the
//! manifest is never cached, so this changes nothing about write-then-query
//! visibility.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::future::Future;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures::StreamExt;
use object_store::ObjectStore;

use crate::attr_index;
use crate::attr_indexer::{self, IndexAttrsOptions, IndexAttrsReport};
use crate::budget::{DEFAULT_READ_BUDGET, ReadBudget};
use crate::columns::DocColumns;
use crate::compaction::{self, Compaction, CompactionOptions};
use crate::decoded::{DecodedCache, DecodedRef};
use crate::document;
use crate::document::{Document, Schema, SparseVector, WalOp};
use crate::error::{ItzmaError, Result};
use crate::fetch::FetchPolicy;
use crate::filter::{self, FilterOptions, FilterPage};
use crate::gc::{self, GcOptions, GcReport};
use crate::index;
use crate::indexer::{self, IndexOptions, IndexReport, MIN_SEGMENT_FORMAT, Outcome};
use crate::layer::Layer;
use crate::lease::{LeaseOptions, MaintenanceLease};
use crate::maintain::{self, MaintenanceOptions, MaintenanceReport};
use crate::manifest::{self, Manifest};
use crate::predicate::Predicate;
use crate::put::{UploadOptions, Uploader};
use crate::query::{self, Builtin, QueryOptions};
use crate::recover::{self, RecoverReport};
use crate::retrieval::batch::{self, MAX_BATCH};
use crate::retrieval::context::{self, Budget, ContextAssembly, ParentContext, ParentSource};
use crate::retrieval::diversity::{self, Bound};
use crate::retrieval::facet::{self, Counter, FacetScope, FacetSpec};
use crate::retrieval::finish::{self, Finished, Gathered, Pinned};
use crate::retrieval::fuse::{ListedHit, SourceKind, SourceList};
use crate::retrieval::get::{self, GetOptions, GetResult, LookupOptions, Record};
use crate::retrieval::rank;
use crate::retrieval::rerank::{self, RerankBatch};
use crate::retrieval::tally_store::{PathTally, TallyStore};
use crate::retrieval::trace::Recorder;
use crate::retrieval::{Boost, Pin};
use crate::retrieval::{
    SearchHit, SearchRequest, SearchResponse, Snapshot, SourceMatch, SourceSpec, TraceLevel,
    exhaustive, trace,
};
use crate::scan::{self, AttrColumns, ScanOptions, ScanRange, ScanStream};
use crate::schema_object;
use crate::search::Hit;
use crate::segment;
use crate::sparse_index;
use crate::sparse_indexer::{self, IndexSparseOptions, IndexSparseReport};
use crate::sparse_query::{self, SparseQueryOptions};
use crate::stream::{self, StreamError, StreamOptions, StreamReport};
use crate::view;
use crate::wal::{self, WriteKey};
use crate::wal_codec;

/// A handle to one namespace on an object store.
///
/// Get one with [`Namespace::create`] (new namespace) or [`Namespace::open`]
/// (existing). Handles are cheap: they hold the store, the id, the schema and
/// a sequence hint. Methods take `&self`, so a handle can be shared across
/// tasks, and separate handles on the same namespace are safe to use
/// concurrently. Writers are sequenced by the object store, not by the
/// handle.
///
/// # Consistency
///
/// - A write is durable once `upsert` or `delete` returns.
/// - A `query` that starts after a write returned sees that write, even from a
///   different handle or process (read-your-writes).
/// - Readers see a consistent prefix of the log: all of a batch or none of it,
///   and never a later batch without an earlier one.
/// - Two writers racing get distinct seqs and are ordered by seq. If both
///   touch the same id, the higher seq wins.
///
/// # Examples
///
/// ```
/// # #[tokio::main]
/// # async fn main() -> itzma_core::Result<()> {
/// use std::sync::Arc;
///
/// use itzma_core::{Document, Metric, Namespace, Schema};
/// use object_store::memory::InMemory;
///
/// let store = Arc::new(InMemory::new());
/// let ns = Namespace::create(store, "docs", Schema::new(2, Metric::L2)).await?;
///
/// ns.upsert(vec![
///     Document { id: "near".into(), vector: vec![1.0, 0.0], attrs: None, sparse: None, payload: None, named: Default::default() },
///     Document { id: "far".into(), vector: vec![9.0, 9.0], attrs: None, sparse: None, payload: None, named: Default::default() },
/// ])
/// .await?;
///
/// let hits = ns.query(&[0.0, 0.0], 1).await?;
/// assert_eq!(hits[0].id, "near");
/// # Ok(())
/// # }
/// ```
pub struct Namespace {
    store: Arc<dyn ObjectStore>,
    /// The store the query path reads segment, index, and WAL-tail bytes
    /// through. Defaults to the same value as `store` — set it with
    /// [`with_cache`](Self::with_cache) to let repeated queries reuse a
    /// [`CacheStore`](crate::CacheStore). The manifest is never read through
    /// this field; every manifest load always uses `store`, so write-then-
    /// query visibility is unaffected either way (see `with_cache`'s doc).
    query_store: Arc<dyn ObjectStore>,
    id: String,
    schema: Schema,
    /// Where the next append starts probing. A stale hint costs one extra
    /// listing on collision, never correctness.
    next_seq: AtomicU64,
    /// The namespace's `wal_format` as this handle last saw it. Only keyed
    /// writes look at it, and it only ever goes up.
    wal_level: AtomicU32,
    /// The most bytes one query or one compaction run may read.
    read_budget: u64,
    /// How ranged reads turn "these pieces of this object" into requests.
    /// Defaults to [`FetchPolicy::object_store`]; set it with
    /// [`with_fetch_policy`](Self::with_fetch_policy).
    fetch_policy: FetchPolicy,
    /// What the readers use: `fetch_policy`, with its `align` dropped while no
    /// cache sits under `query_store`, since widening a read only pays when a
    /// later read can hit the widened key (see `refresh_read_policy`).
    read_policy: FetchPolicy,
    /// Whether [`with_cache`](Self::with_cache) was called.
    cached: bool,
    /// How segments are written: large ones in parts through a staging key.
    /// Set with [`with_upload_options`](Self::with_upload_options).
    upload: Uploader,
    /// Parsed structures kept between queries, set with
    /// [`with_decoded_cache`](Self::with_decoded_cache).
    decoded_cache: Option<Arc<DecodedCache>>,
    /// The last manifest and folded WAL tail the query path read.
    views: view::Views,
}

/// Ids become key prefixes, so they are restricted to characters that cannot
/// introduce a `/` or otherwise collide with another namespace's keys.
pub(crate) fn validate_id(id: &str) -> Result<()> {
    let ok = (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-');
    if ok {
        Ok(())
    } else {
        Err(ItzmaError::InvalidNamespaceId(id.to_string()))
    }
}

/// How many times `query` reads against a manifest before it gives up, when
/// the segments it needs keep vanishing because the manifest keeps moving.
const MAX_READ_ATTEMPTS: u32 = 3;

impl Namespace {
    /// Create a new, empty namespace and return a handle to it.
    ///
    /// Writes the manifest with put-if-absent. If several callers race to
    /// create the same id, exactly one succeeds. The schema is fixed from this
    /// point on, and is written a second time to `schema.json`, an object that
    /// is never changed, so losing the manifest does not lose it.
    ///
    /// The manifest is written first and decides whether the namespace exists.
    /// If the call fails after that, before the schema object is written, the
    /// namespace exists: `open` it, which writes the object. A create that
    /// finds a schema object for the id holding a different schema is refused
    /// with [`ItzmaError::NamespaceExists`] and writes nothing.
    ///
    /// Creation is explicit, unlike the implicit create-on-first-write,
    /// because the dimension and metric have to be declared up front.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidNamespaceId`] unless `id` matches
    ///   `[a-z0-9_-]{1,64}`.
    /// - [`ItzmaError::InvalidSchema`] if `schema.dim == 0`, or the attribute
    ///   schema has more than 256 fields, a field name outside
    ///   `[A-Za-z0-9_]{1,64}`, or is free-form, or its chunk id convention
    ///   breaks a rule of [`ChunkIds::validate`](crate::ChunkIds::validate), or
    ///   its named vector fields break a rule of
    ///   [`Schema::check_vector_fields`](crate::Schema::check_vector_fields).
    /// - [`ItzmaError::NamespaceExists`] if the id is taken.
    /// - [`ItzmaError::UnsupportedFormat`] or [`ItzmaError::Serde`] if the id
    ///   has a schema object this build cannot read.
    /// - [`ItzmaError::Storage`] for any backend failure.
    pub async fn create(store: Arc<dyn ObjectStore>, id: &str, schema: Schema) -> Result<Self> {
        validate_id(id)?;
        if schema.dim == 0 {
            return Err(ItzmaError::InvalidSchema("dim must be at least 1"));
        }
        schema.attrs.check_declaration()?;
        if let Some(chunks) = &schema.chunks {
            chunks.validate()?;
        }
        schema.check_vector_fields()?;
        if let Some(existing) = schema_object::read(&*store, id).await? {
            if existing != schema {
                return Err(ItzmaError::NamespaceExists(id.to_string()));
            }
        }
        let manifest = Manifest::new(schema.clone());
        manifest::create(&*store, id, &manifest).await?;
        schema_object::write(&*store, id, &schema).await?;
        Ok(Self::from_manifest(store, id, &manifest))
    }

    /// Open an existing namespace and return a handle to it.
    ///
    /// Reads the manifest to learn the schema and where the WAL resumes. The
    /// handle keeps no other state from this read: each later `query` loads
    /// the manifest again.
    ///
    /// Then it reads `schema.json` and checks it holds the manifest's schema.
    /// If the object is missing, `open` writes it from the manifest, which
    /// finishes a create that stopped between its two writes and covers a
    /// namespace made before the object existed. That makes `open`
    /// a write, once, for such a namespace, so it needs write access then.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidNamespaceId`] for a malformed id.
    /// - [`ItzmaError::NamespaceNotFound`] if no such namespace exists.
    /// - [`ItzmaError::CorruptManifest`] if `schema.json` holds a different
    ///   schema from the manifest. Nothing is changed.
    /// - [`ItzmaError::UnsupportedFormat`] if the manifest was written by an
    ///   incompatible version.
    /// - [`ItzmaError::WalFormatTooNew`] if a newer build raised the
    ///   namespace's WAL format past what this build reads. Every
    ///   method that loads the manifest returns it too.
    /// - [`ItzmaError::Serde`] / [`ItzmaError::Storage`] on a corrupt object
    ///   or backend failure.
    pub async fn open(store: Arc<dyn ObjectStore>, id: &str) -> Result<Self> {
        validate_id(id)?;
        let (manifest, _version) = manifest::load(&*store, id).await?;
        // A namespace with no attribute schema comes from a format this
        // build does not read.
        if manifest.schema.attrs.is_free_form() {
            return Err(ItzmaError::UnsupportedFormat { version: 1 });
        }
        // The rules `create` checks hold for what another writer stored too:
        // a field name outside them would flow into object keys.
        manifest.schema.check_vector_fields().map_err(|_| {
            ItzmaError::CorruptManifest(format!(
                "namespace {id}: the named vector fields break the rules `create` checks"
            ))
        })?;
        schema_object::ensure(&*store, id, &manifest.schema).await?;
        Ok(Self::from_manifest(store, id, &manifest))
    }

    /// Write a new manifest for a namespace that has lost its own, and return a
    /// handle to it.
    ///
    /// The schema comes from `schema.json`. The live segments are a chain from
    /// seq 1 built from the segment names, taking at each step the segment that
    /// reaches furthest and decodes, and the WAL past its end is left as the
    /// tail. A segment that is missing or does not decode only shortens the
    /// chain: the WAL from there on is read instead, and the next
    /// [`compact`](Self::compact) rebuilds the segment. The new manifest carries
    /// the newest WAL format level this build writes, and as segment level the
    /// newest version any segment object of the namespace was written in, or
    /// [`segment::DEFAULT_FORMAT`] if that is higher (a raise with no segment
    /// written since leaves no trace, so it comes back at the default). A build
    /// that reads less refuses the namespace. Recovering asserts that every
    /// build that touches it reads what this one does. Writers are not held up,
    /// since they never read the manifest.
    ///
    /// Only the manifest is written, and only with put-if-absent. WAL objects,
    /// segments and `schema.json` are read and left as they are, and a segment
    /// the chain does not use is not deleted (that is [`gc`](Self::gc)'s job).
    /// Segments are checked by decoding them one at a time, under the default
    /// read budget, so a run reads every live segment once.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidNamespaceId`] for a malformed id.
    /// - [`ItzmaError::ManifestExists`] if the namespace has a manifest, or
    ///   another recovery wrote one first. Nothing is changed.
    /// - [`ItzmaError::Unrecoverable`] if `schema.json` is missing, or a range
    ///   of seqs has no readable copy (no segment that decodes covers it, and
    ///   its WAL objects are missing or fenced). The error names what to restore
    ///   from a replica, a versioned bucket or a backup, and a rerun can
    ///   succeed once it is back. Nothing is written.
    /// - [`ItzmaError::UnsupportedFormat`] if a segment is of a format this
    ///   build does not read. That is a newer build's data, not damage, so the
    ///   run stops and does not skip it.
    /// - [`ItzmaError::ReadBudgetExceeded`] if a single segment is over the
    ///   default read budget.
    /// - [`ItzmaError::Storage`] for any backend failure.
    pub async fn recover(store: Arc<dyn ObjectStore>, id: &str) -> Result<(Self, RecoverReport)> {
        validate_id(id)?;
        let (manifest, report) = recover::rebuild(&*store, id).await?;
        Ok((Self::from_manifest(store, id, &manifest), report))
    }

    /// Everything `upsert` and `upsert_keyed` check about one document before
    /// any storage call: the id, the vector, the sparse vector and the
    /// attributes.
    fn validate_doc(&self, doc: &Document) -> Result<()> {
        doc.validate_id()?;
        self.schema.validate(&doc.vector)?;
        doc.validate_sparse()?;
        doc.validate_payload()?;
        doc.validate_named(&self.schema)?;
        self.schema.attrs.validate(doc.attrs.as_ref())
    }

    /// Build a handle from a loaded manifest, seeding the sequence hint just
    /// past the folded prefix.
    fn from_manifest(store: Arc<dyn ObjectStore>, id: &str, manifest: &Manifest) -> Self {
        Self {
            query_store: store.clone(),
            store,
            id: id.to_string(),
            schema: manifest.schema.clone(),
            next_seq: AtomicU64::new(manifest.wal_folded_through + 1),
            wal_level: AtomicU32::new(manifest.wal_format),
            read_budget: DEFAULT_READ_BUDGET,
            fetch_policy: FetchPolicy::object_store(),
            read_policy: FetchPolicy::object_store().align(1),
            cached: false,
            upload: Uploader::default(),
            decoded_cache: None,
            views: view::Views::new(),
        }
    }

    /// Set the most bytes one [`query`](Self::query) or one
    /// [`compact`](Self::compact) run may read, and return the handle. The
    /// default is [`DEFAULT_READ_BUDGET`], 1 GiB. The budget belongs to this
    /// handle: it is not stored, and another handle on the same namespace
    /// keeps its own.
    ///
    /// Every segment and WAL object a run reads is counted before its body
    /// is, and a run that would go over stops with
    /// [`ItzmaError::ReadBudgetExceeded`] and writes nothing. The count is
    /// stored bytes (a compressed WAL object counts as its uncompressed
    /// size), a proxy for memory that does not see the extra weight of
    /// attributes once decoded. Since a query or a merge holds every live
    /// document in memory, this is also the largest namespace either can
    /// handle.
    pub fn with_read_budget(mut self, bytes: u64) -> Self {
        self.read_budget = bytes;
        self
    }

    /// Let the query path (`query`, `query_with`) read segment, index, and WAL-
    /// tail bytes through `cached` instead of the store this handle was opened
    /// with, and return the handle. Pass a [`CacheStore`](crate::CacheStore)
    /// wrapping the same backing store to let repeated queries reuse warm
    /// RAM/NVMe bytes instead of re-fetching from the object store every time.
    ///
    /// The manifest is never affected: every query still loads it fresh from
    /// the store this handle was opened with, on every call, so a write is
    /// visible to the very next query exactly as it is without this method —
    /// `cached` only ever serves segment, index, and WAL-tail reads. Compaction,
    /// GC, index builds, and `inspect` are also unaffected; they always use the
    /// store this handle was opened with, never `cached`. The manifest is
    /// excluded so a write is always visible to the next query.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use itzma_core::{CacheOptions, CacheStore, Namespace, Schema, Metric};
    /// use object_store::memory::InMemory;
    ///
    /// # #[tokio::main]
    /// # async fn main() {
    /// let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store.clone(), "docs", Schema::new(4, Metric::L2))
    ///     .await
    ///     .unwrap();
    /// let cache = CacheStore::new(store, CacheOptions::default()).unwrap();
    /// let ns = ns.with_cache(Arc::new(cache));
    /// # let _ = ns;
    /// # }
    /// ```
    pub fn with_cache(mut self, cached: Arc<dyn ObjectStore>) -> Self {
        self.query_store = cached;
        self.cached = true;
        self.refresh_read_policy();
        self
    }

    /// Set `read_policy` from `fetch_policy` and whether a cache is attached.
    /// [`FetchPolicy::align`] rounds reads out so nearby ones share a cache
    /// key; with no cache each small block read just fetches a window the
    /// next block fetches again.
    fn refresh_read_policy(&mut self) {
        self.read_policy = if self.cached {
            self.fetch_policy
        } else {
            self.fetch_policy.align(1)
        };
    }

    /// Keep what the query path parses (index heads and partitions, segment
    /// directories, Bloom filters, id, attribute and tombstone blocks, sparse
    /// term directories, and whole segments the flat path decodes) in `cache`
    /// between queries, and return the handle.
    ///
    /// A structure found in the cache is neither fetched nor charged to the
    /// read budget, so a warm query can read nothing from the store but the
    /// manifest and the WAL listing (the handle keeps its folded tail itself).
    /// One cache can be
    /// shared by many handles, on one store or several. Compaction, GC, index
    /// builds, `inspect` and `recover` never use it.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use itzma_core::{DecodedCache, DecodedCacheOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// let cache = DecodedCache::new(DecodedCacheOptions::default());
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(4, Metric::L2))
    ///     .await?
    ///     .with_decoded_cache(cache);
    /// let hits = ns.query(&[0.0; 4], 10).await?;
    /// assert!(hits.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn with_decoded_cache(mut self, cache: Arc<DecodedCache>) -> Self {
        self.decoded_cache = Some(cache);
        self
    }

    /// Let queries on this handle use a manifest and a WAL tail up to
    /// `max_age` old, and return the handle.
    ///
    /// Within `max_age` of the last refresh a query sends no request for
    /// either; with a [`DecodedCache`] warm too, it can run with no store call
    /// at all. The first query after `max_age` refreshes both (one manifest
    /// GET, then a listing of the WAL past what the handle already folded),
    /// and queries that arrive meanwhile wait for that one refresh.
    ///
    /// What a query sees: every write this handle made, whatever `max_age` is
    /// (upserts, deletes and keyed writes alike), and every write another
    /// writer made before the last refresh, which is at most `max_age` before
    /// the query began. Without this call a handle is strict: every query
    /// loads the manifest and lists the WAL, and sees every write that landed
    /// before it did. A `max_age` of zero is the same as strict. A very small
    /// one makes queries take turns on the refresh, which is slower than
    /// strict, so pick one well above a manifest round trip.
    ///
    /// Keep `max_age` far below the `min_age` of any [`gc`](Self::gc) run on
    /// this namespace (24 hours by default). A longer bound is still correct,
    /// since a query that meets a segment `gc` removed reloads the manifest
    /// and tries again, but it pays for that miss. The handle cannot check
    /// this, since `min_age` belongs to each `gc` call.
    ///
    /// Only [`query`](Self::query), [`query_with`](Self::query_with),
    /// [`query_sparse`](Self::query_sparse) and [`filter`](Self::filter) use
    /// the cached view. Writes, [`compact`](Self::compact), the index builds,
    /// `gc` and [`maintain`](Self::maintain) always load the manifest.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use std::time::Duration;
    /// use itzma_core::{Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(1, Metric::L2))
    ///     .await?
    ///     .with_staleness(Duration::from_secs(1));
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![0.0], attrs: None, sparse: None, payload: None, named: Default::default() }])
    ///     .await?;
    /// // The handle's own write is visible at once.
    /// assert_eq!(ns.query(&[0.0], 1).await?[0].id, "a");
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn with_staleness(mut self, max_age: Duration) -> Self {
        self.views.set_staleness(Some(max_age));
        self
    }

    /// The decoded cache bound to the query store, if the handle has one.
    fn decoded(&self) -> Option<DecodedRef> {
        self.decoded_cache
            .as_ref()
            .map(|cache| cache.handle(&self.query_store))
    }

    /// Set how ranged reads turn wanted byte ranges into requests,
    /// and return the handle. The default, [`FetchPolicy::object_store`], is
    /// tuned for S3 and similar stores; pass [`FetchPolicy::local`] for an
    /// `InMemory` or `LocalFileSystem` store, where a request costs about as
    /// much as the bytes it reads.
    ///
    /// [`align`](FetchPolicy::align) takes effect only once
    /// [`with_cache`](Self::with_cache) has attached a cache: without one a
    /// widened read cannot be shared, and the extra bytes are pure cost.
    pub fn with_fetch_policy(mut self, policy: FetchPolicy) -> Self {
        self.fetch_policy = policy;
        self.refresh_read_policy();
        self
    }

    /// Set how this handle's compactions, merges and purges write segments
    /// and return the handle: an object over
    /// [`UploadOptions::stream_above`] goes up in parts through a staging key
    /// and a conditional copy, which needs a store that supports
    /// `CopyMode::Create` (see [`UploadOptions`]).
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidConfig`] for options
    /// [`UploadOptions::validate`] refuses.
    pub fn with_upload_options(mut self, options: UploadOptions) -> Result<Self> {
        options.validate()?;
        self.upload = Uploader::new(options);
        Ok(self)
    }

    /// The namespace id this handle was created or opened with.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The schema this namespace was created with. Read from the manifest at
    /// `create` or `open` time; it never changes afterwards.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// Insert documents, replacing any that already have the same id.
    ///
    /// The whole slice is committed as one WAL entry, so it becomes visible
    /// atomically: readers see all of it or none of it. Every vector is
    /// checked against the schema first, and one bad document rejects the
    /// entire call with nothing written.
    ///
    /// If the same id appears twice in `docs`, the later one wins. Returns the
    /// WAL sequence number the batch was committed at.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::EmptyBatch`] if `docs` is empty.
    /// - [`ItzmaError::InvalidId`] if a document's `id` is empty or longer than
    ///   [`document::MAX_ID_BYTES`].
    /// - [`ItzmaError::DimensionMismatch`] / [`ItzmaError::InvalidVector`] for
    ///   a bad vector (see [`Schema::validate`]).
    /// - [`ItzmaError::UnknownAttr`], [`ItzmaError::AttrTypeMismatch`] and
    ///   [`ItzmaError::InvalidAttrs`] if a document's `attrs` break the
    ///   namespace's attribute schema. One bad document rejects the
    ///   whole batch. A namespace made before typed attributes checks nothing.
    /// - [`ItzmaError::WriteContention`] if 32 sequence numbers in a row were
    ///   taken by other writers. Nothing was written; retrying is safe.
    /// - [`ItzmaError::Storage`] for any backend failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    ///
    /// let doc = |v: f32| Document { id: "a".into(), vector: vec![v], attrs: None, sparse: None, payload: None, named: Default::default() };
    /// assert_eq!(ns.upsert(vec![doc(1.0)]).await?, 1);
    /// assert_eq!(ns.upsert(vec![doc(5.0)]).await?, 2); // replaces "a"
    ///
    /// let hits = ns.query(&[5.0], 10).await?;
    /// assert_eq!(hits.len(), 1);
    /// assert_eq!(hits[0].distance, 0.0);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn upsert(&self, docs: Vec<Document>) -> Result<u64> {
        for doc in &docs {
            self.validate_doc(doc)?;
        }
        self.append(docs.into_iter().map(WalOp::Upsert).collect())
            .await
    }

    /// Remove documents by id.
    ///
    /// Like `upsert`, the whole call is one atomic WAL entry. Ids that do not
    /// exist are ignored, so deleting is idempotent. Returns the WAL sequence
    /// number the batch was committed at.
    ///
    /// The documents are hidden from queries immediately, but their bytes are
    /// not erased. They stay in the WAL until [`gc`](Self::gc) fences its
    /// objects, which is off unless asked for, and in any segment that
    /// holds them until that segment is superseded and collected.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::EmptyBatch`] if `ids` is empty.
    /// - [`ItzmaError::InvalidId`] if an id is empty or longer than
    ///   [`document::MAX_ID_BYTES`].
    /// - [`ItzmaError::WriteContention`] / [`ItzmaError::Storage`] as for
    ///   [`upsert`](Self::upsert).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    ///
    /// ns.delete(vec!["a".into()]).await?;
    /// assert!(ns.query(&[1.0], 10).await?.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn delete(&self, ids: Vec<String>) -> Result<u64> {
        for id in &ids {
            document::validate_id(id)?;
        }
        self.append(ids.into_iter().map(WalOp::Delete).collect())
            .await
    }

    /// Insert documents under an idempotency key, so that retrying the call
    /// does not write the batch twice.
    ///
    /// Behaves like [`upsert`](Self::upsert), and the batch is committed as one
    /// WAL entry. What is different is the key, in `write`: a first attempt is
    /// [`WriteKey::new`], and a call that may repeat an earlier one is
    /// [`WriteKey::retry`], which looks for the key in the WAL objects from a
    /// seq the caller names before it writes anything. A found key returns the
    /// seq of the original and writes nothing. The rules, and what they do not
    /// cover, are on [`WriteKey`].
    ///
    /// The namespace must be at WAL level 3, which every namespace created by
    /// this build is. One created by an older build has to be raised first with
    /// [`upgrade_wal_format`](Self::upgrade_wal_format). A handle reads the
    /// manifest for the level once, and only if it does not already know the
    /// level is high enough. Unkeyed writes never read it.
    ///
    /// # Errors
    ///
    /// As for [`upsert`](Self::upsert), plus:
    ///
    /// - [`ItzmaError::InvalidKey`] unless the key is 1 to 128 bytes.
    /// - [`ItzmaError::WalFormatTooOld`] if the namespace is below level 3.
    /// - [`ItzmaError::KeyConflict`] if the key was used for a batch of a
    ///   different size.
    /// - [`ItzmaError::WalFormatTooNew`] if the manifest read for the level
    ///   shows a format this build cannot read.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema, WriteKey};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let batch = || vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }];
    ///
    /// let seq = ns.upsert_keyed(&WriteKey::new("load-7/batch-1"), batch()).await?;
    ///
    /// // The acknowledgement never arrived, so the caller tries again from
    /// // the last seq it saw committed (here nothing, so 1).
    /// let retry = WriteKey::retry("load-7/batch-1", 1);
    /// assert_eq!(ns.upsert_keyed(&retry, batch()).await?, seq);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn upsert_keyed(&self, write: &WriteKey, docs: Vec<Document>) -> Result<u64> {
        for doc in &docs {
            self.validate_doc(doc)?;
        }
        self.append_keyed(write, docs.into_iter().map(WalOp::Upsert).collect())
            .await
    }

    /// Insert a columnar batch, one row a document: the same WAL
    /// object, byte for byte, that [`upsert`](Self::upsert) writes for the
    /// same documents, without building them. The batch is checked with
    /// [`DocColumns::validate`] first, and one bad row rejects the whole call
    /// with nothing written.
    ///
    /// # Errors
    ///
    /// The errors of [`upsert`](Self::upsert). An input with one defect gets
    /// exactly `upsert`'s error; with several, the first one reported can
    /// differ (see [`DocColumns::validate`]). A batch with a sparse column
    /// needs WAL level 5 ([`ItzmaError::WalFormatTooOld`]).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{DocColumns, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(2, Metric::L2)).await?;
    /// // Ids "a" and "b", vectors [1, 0] and [0, 1].
    /// let batch = DocColumns::new(b"ab".to_vec(), vec![0, 1, 2], vec![1.0, 0.0, 0.0, 1.0], 2)?;
    /// assert_eq!(ns.upsert_columns(&batch).await?, 1);
    /// assert_eq!(ns.query(&[1.0, 0.0], 1).await?[0].id, "a");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn upsert_columns(&self, cols: &DocColumns) -> Result<u64> {
        cols.validate(&self.schema)?;
        let bytes = wal_codec::encode_columns(cols, wal::MAX_BODY_BYTES)?;
        self.append_bytes(bytes, cols.extras()).await
    }

    /// Load a stream of columnar batches in bounded memory.
    ///
    /// The input is cut into chunks of about
    /// [`StreamOptions::target_bytes`] of encoded body, wherever its own
    /// batches happen to end, so the same rows always make the same chunks.
    /// Each chunk is checked as [`upsert_columns`](Self::upsert_columns)
    /// checks a batch and encoded on the compute pool while the previous one
    /// is being written; exactly one PUT is in flight, so the chunks land in
    /// order and a crash can never leave a hole between them. At most
    /// [`StreamOptions::depth`] encoded chunks wait for the writer, so memory
    /// is about `(depth + 2) * target_bytes` however long the input is.
    ///
    /// Each chunk is its own WAL object, made visible on its own: a reader
    /// can see the first chunks of a load before the rest.
    ///
    /// The batches of one stream must have the same columns: the same `dim`,
    /// the same attribute names, each attribute column of the same kind (an
    /// all-null [`AttrColumn::Null`](crate::AttrColumn::Null) fits any kind; a number column cannot
    /// switch between integers and floats from one batch to the next, which
    /// `upsert` of documents would allow), and all a sparse column or none.
    /// Otherwise the stream stops with [`ItzmaError::InvalidColumns`].
    ///
    /// # Errors
    ///
    /// A [`StreamError`]: the error, and in
    /// [`landed`](StreamError::landed) what was written before it, whole and
    /// in order. Chunks the encoder had already queued when a later chunk
    /// failed its check are written first. The errors are those of
    /// `upsert_columns`, plus an error from the input itself,
    /// [`ItzmaError::EmptyBatch`] for an input with no rows, and
    /// [`ItzmaError::InvalidConfig`] for bad options (before the input is
    /// polled). To resume an unkeyed load, feed the input again from row
    /// [`landed.rows`](StreamReport::rows).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{DocColumns, Metric, Namespace, Schema, StreamOptions};
    /// use object_store::memory::InMemory;
    ///
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(1, Metric::L2)).await?;
    /// let batches = vec![
    ///     DocColumns::new(b"a".to_vec(), vec![0, 1], vec![1.0], 1),
    ///     DocColumns::new(b"b".to_vec(), vec![0, 1], vec![2.0], 1),
    /// ];
    /// let report = ns
    ///     .upsert_stream(futures::stream::iter(batches), &StreamOptions::default())
    ///     .await
    ///     .map_err(|e| e.error)?;
    /// assert_eq!((report.rows, report.objects), (2, 1));
    /// # Ok(())
    /// # }
    /// ```
    pub async fn upsert_stream<S>(
        &self,
        input: S,
        options: &StreamOptions,
    ) -> std::result::Result<StreamReport, StreamError>
    where
        S: futures::Stream<Item = Result<DocColumns>> + Send,
    {
        stream::run(self, input, options, None).await
    }

    /// [`upsert_stream`](Self::upsert_stream) under an idempotency key: chunk
    /// `n` is written under `<key>#<n>`, so the key can be at most 107 bytes
    /// (room for `#` and any chunk number). Those chunk keys share the key
    /// space of [`upsert_keyed`](Self::upsert_keyed): do not give a plain
    /// keyed write a key of the form `<stream key>#<number>`, or the two can
    /// be taken for each other.
    /// A retry with [`WriteKey::retry`] and the same input and
    /// `target_bytes` cuts the same chunks, finds the ones that landed by
    /// their keys and writes only the rest, however the input is
    /// batched the second time. Its `search_from` must be at or before the
    /// first chunk the first attempt may have written: the failed attempt's
    /// [`landed.first_seq`](StreamReport::first_seq), or, when that is `None`
    /// (nothing was acknowledged, though the first put may have landed), the
    /// namespace's next seq before the first attempt. The search reads the
    /// headers from there once; each later chunk is looked for only past the
    /// one before it.
    ///
    /// # Errors
    ///
    /// Those of `upsert_stream` and [`upsert_keyed`](Self::upsert_keyed);
    /// [`ItzmaError::InvalidKey`] for a key over 107 bytes, before the input
    /// is polled.
    pub async fn upsert_stream_keyed<S>(
        &self,
        write: &WriteKey,
        input: S,
        options: &StreamOptions,
    ) -> std::result::Result<StreamReport, StreamError>
    where
        S: futures::Stream<Item = Result<DocColumns>> + Send,
    {
        stream::run(self, input, options, Some(write)).await
    }

    /// [`upsert_columns`](Self::upsert_columns) under an idempotency key, with
    /// the rules of [`upsert_keyed`](Self::upsert_keyed).
    ///
    /// # Errors
    ///
    /// Those of `upsert_columns` and `upsert_keyed`.
    pub async fn upsert_columns_keyed(&self, write: &WriteKey, cols: &DocColumns) -> Result<u64> {
        write.validate()?;
        cols.validate(&self.schema)?;
        let object = wal_codec::encode_columns_keyed(cols, wal::MAX_BODY_BYTES, &write.key)?;
        self.append_bytes_keyed(write, object, cols.extras()).await
    }

    /// Remove documents by id under an idempotency key. The keyed form of
    /// [`delete`](Self::delete), with the rules and errors of
    /// [`upsert_keyed`](Self::upsert_keyed).
    ///
    /// A delete is where a replay does the most harm, since it can undo a
    /// newer upsert of the same id. With a key, the retry finds the delete
    /// already in the log and leaves it alone.
    pub async fn delete_keyed(&self, write: &WriteKey, ids: Vec<String>) -> Result<u64> {
        for id in &ids {
            document::validate_id(id)?;
        }
        self.append_keyed(write, ids.into_iter().map(WalOp::Delete).collect())
            .await
    }

    /// Raise the namespace's WAL format to at least `level`, so that writes
    /// which need it are allowed.
    ///
    /// One compare-and-swap on the manifest. It only goes up: a level at or
    /// below the current one changes nothing and writes nothing, and two
    /// callers racing both succeed. Level 3 is what [`upsert_keyed`](Self::upsert_keyed)
    /// needs, level 4 is what [`gc`](Self::gc) needs to fence WAL objects, and
    /// level 5 is what a sparse-carrying [`upsert`](Self::upsert) or
    /// [`upsert_keyed`](Self::upsert_keyed) needs (WAL object
    /// versions 4 and 5). A namespace created by this build starts at 5.
    ///
    /// **Raise it only once every build that reads or compacts this namespace
    /// reads the new format** (version 3 for level 3, fences for level 4, and
    /// versions 4/5's sparse column for level 5). From the next manifest read, a build that does not is
    /// refused with [`ItzmaError::WalFormatTooNew`] (the gate), which is what
    /// keeps it away, but it cannot be undone: there is no way to lower the
    /// level. Writers that already hold a handle keep writing what they wrote,
    /// which stays readable.
    ///
    /// Needs conditional update on the store, which `LocalFileSystem` does not
    /// implement.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::WalFormatTooNew`] if `level` is above what this build
    ///   reads ([`wal::FORMAT_VERSION`]).
    /// - [`ItzmaError::ManifestContention`] after 32 lost rounds.
    /// - Anything [`manifest::load`] can return.
    pub async fn upgrade_wal_format(&self, level: u32) -> Result<()> {
        wal::check_level(level)?;
        manifest::update_if(&*self.store, &self.id, |m| {
            if m.wal_format >= level {
                return false;
            }
            m.wal_format = level;
            true
        })
        .await?;
        // Raised by this call or already there: either way the level is at
        // least this.
        self.wal_level.fetch_max(level, Ordering::Relaxed);
        Ok(())
    }

    /// Raise the namespace's segment format to at least `level`, so that
    /// compaction writes segments in that version.
    ///
    /// One compare-and-swap on the manifest. It only goes up: a level at or
    /// below the current one changes nothing and writes nothing, and two
    /// callers racing both succeed. Level 2 is the block-addressable layout.
    /// Level 3 stores a typed namespace's attributes as columns with
    /// a zone map per block, and a free-form namespace's as level 2 does. A
    /// namespace created by this build starts at
    /// [`segment::DEFAULT_FORMAT`], and one made before the levels existed is
    /// at 1 and stays there until this is called.
    ///
    /// Nothing is rewritten. The segments already there keep their version, and
    /// each later fold or merge writes the new one, so a namespace can hold
    /// both. **Raise it only once every build that reads or compacts this
    /// namespace reads the new version.** From the next manifest read, a build
    /// that does not is refused with [`ItzmaError::SegmentFormatTooNew`] (the
    /// gate), but the raise cannot be undone: there is no way to lower the
    /// level.
    ///
    /// A compaction that stopped after writing a segment at the old level and
    /// is rerun after the raise builds different bytes for the same key, and
    /// [`compact`](Self::compact) reports [`ItzmaError::CorruptSegment`] rather
    /// than publish over it. Nothing is published. Delete that
    /// orphan segment object (it is listed as an orphan by
    /// [`inspect::report`](crate::inspect::report)) and rerun.
    ///
    /// Needs conditional update on the store, which `LocalFileSystem` does not
    /// implement.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::SegmentFormatTooNew`] if `level` is above what this
    ///   build reads ([`segment::FORMAT_VERSION`]).
    /// - [`ItzmaError::ManifestContention`] after 32 lost rounds.
    /// - Anything [`manifest::load`] can return.
    pub async fn upgrade_segment_format(&self, level: u32) -> Result<()> {
        if level > segment::FORMAT_VERSION {
            return Err(ItzmaError::SegmentFormatTooNew {
                found: level,
                supported: segment::FORMAT_VERSION,
            });
        }
        manifest::update_if(&*self.store, &self.id, |m| {
            if m.segment_format >= level {
                return false;
            }
            m.segment_format = level;
            true
        })
        .await?;
        Ok(())
    }

    /// Fold the un-compacted WAL into a segment, or merge segments when there
    /// are too many, and publish the result.
    ///
    /// What happens depends on the state:
    ///
    /// - WAL tail empty and at most `max_segments` segments: nothing to do.
    /// - Adding one more segment would exceed `max_segments`: every segment
    ///   and the tail are merged into one base segment.
    /// - Otherwise: the tail becomes a new segment beside the existing ones.
    ///
    /// The segment is written with put-if-absent, then listed in the manifest
    /// by one compare-and-swap. Writers are never blocked and never see the
    /// manifest change. Queries running during a compaction are unaffected.
    /// Any process may call this, as often as it likes, concurrently: racing
    /// compactors build the same object, one wins the swap, and the rest get
    /// [`Compaction::Superseded`]. A run that crashes before publishing leaves
    /// an orphan segment that the next run verifies against the bytes it
    /// builds and reuses. An orphan that differs makes `compact` fail with
    /// [`ItzmaError::CorruptSegment`] and publish nothing.
    ///
    /// The swap also drops the manifest's index entries (see
    /// [`index`](Self::index)) of any segment the run retires, so a merge clears
    /// them, a fold keeps them, and the segment written starts without one.
    ///
    /// Compaction never deletes anything: not the WAL objects that were
    /// folded, not superseded segments, not orphans. Superseded segments and
    /// dead orphans are removed by a separate call to [`gc`](Self::gc), and
    /// folded WAL objects are kept until that call fences them. If a
    /// segment the run needs disappears, or a WAL object it reads has become a
    /// fence, because a compaction and a garbage collection ran after it
    /// loaded the manifest, the run reloads the manifest and returns
    /// [`Compaction::Superseded`].
    ///
    /// Publishing needs conditional update on the store, which
    /// `LocalFileSystem` does not implement. There a run fails at the publish
    /// step with a storage error after writing its segment.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::ManifestContention`] after 32 lost publish rounds.
    /// - [`ItzmaError::CorruptManifest`] / [`ItzmaError::CorruptSegment`] if
    ///   the manifest or a segment it lists is damaged.
    /// - [`ItzmaError::CorruptSegment`] also when an object already sits at
    ///   the new segment's key with different bytes.
    /// - [`ItzmaError::WalGap`] if the log has a hole.
    /// - [`ItzmaError::InvalidConfig`] when a merge is due and
    ///   `options.max_segment_bytes` is above the handle's read budget, before
    ///   any segment is read or anything written. A fold does not need the
    ///   check, so a handle with a small query budget still folds.
    /// - [`ItzmaError::ReadBudgetExceeded`] if the tail, or one merge group,
    ///   is more than the read budget: the tail and each group get a budget
    ///   of their own, so a namespace bigger than the budget still
    ///   merges. Nothing is published; groups written before the refused one
    ///   stay as orphans that a rerun reuses or `gc` collects.
    /// - [`ItzmaError::DimensionMismatch`] if a WAL document's vector does not
    ///   match the schema (only possible for a hand-edited WAL).
    /// - [`ItzmaError::UnsupportedFormat`], [`ItzmaError::Serde`] or
    ///   [`ItzmaError::Storage`] for unreadable objects or backend failures.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Compaction, CompactionOptions, Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    ///
    /// let options = CompactionOptions::default();
    /// let outcome = ns.compact(&options).await?;
    /// assert!(matches!(outcome, Compaction::Published { folded_through: 1, .. }));
    /// assert_eq!(ns.query(&[1.0], 1).await?[0].id, "a");
    ///
    /// // Nothing new has been written, so there is nothing to fold.
    /// assert_eq!(ns.compact(&options).await?, Compaction::Nothing);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn compact(&self, options: &CompactionOptions) -> Result<Compaction> {
        let manifest = self.load_manifest().await?;
        let outcome = compaction::run(
            &*self.store,
            &self.id,
            self.schema.clone(),
            manifest.clone(),
            options,
            self.read_budget,
            &self.read_policy,
            &self.upload,
        )
        .await;
        match outcome {
            // A segment this run needed is gone, or a WAL object it read is now
            // a fence. If the manifest has moved, a merge or a fold and a
            // garbage collection ran after this run planned, which is the same
            // as losing any other race.
            Err(err) if is_stale_read(&err) => {
                self.reload_if_moved(&manifest, err).await?;
                Ok(Compaction::Superseded)
            }
            other => other,
        }
    }

    /// Build and publish an index for each live segment that has none.
    /// An index lets a query search a segment without reading it whole
    /// (see [`query`](Self::query)); a segment with no index is read whole, as it
    /// always was, so a namespace never has to be indexed.
    ///
    /// Segments are taken one at a time. For each one that is version 2 and has
    /// at least [`IndexOptions::min_rows`] documents, the data object is read
    /// (under a read budget of its own, so a namespace is not limited by the sum
    /// of its segments, but one segment must fit in it), the index object
    /// `segments/<id>/index-<generation>.bin` is written
    /// with put-if-absent, and one
    /// manifest compare-and-swap lists it. Until that swap the object is an
    /// orphan that changes nothing, and a run that stops there leaves one that the
    /// next run checks and reuses. Any valid index of the segment is accepted, so
    /// two indexers racing on the same segment both succeed and one is counted as
    /// [`already_indexed`](IndexReport::already_indexed).
    ///
    /// A fold or merge (`compact`) never indexes: it leaves the segment it writes
    /// without one, and a merge also drops the entries of the segments it retires.
    /// Call `index` again afterwards. [`IndexOptions::rebuild`] writes generation
    /// `n + 1` for a segment that already has generation `n`, and the old object
    /// is left for [`gc`](Self::gc), which removes index objects that no manifest
    /// names once they are `min_age` old.
    ///
    /// Needs conditional update on the store, like `compact`.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::SegmentFormatTooOld`] if the namespace is below segment
    ///   format 2. Nothing is touched.
    /// - [`ItzmaError::ReadBudgetExceeded`] if one segment is bigger than the
    ///   read budget.
    /// - [`ItzmaError::CorruptSegment`] if a segment is damaged. A segment a
    ///   compaction and a garbage collection removed after this call loaded the
    ///   manifest is counted as [`superseded`](IndexReport::superseded) instead.
    /// - [`ItzmaError::CorruptIndex`] if an object already sits at the new
    ///   index's key and does not fit the segment. Delete it and rerun.
    /// - [`ItzmaError::ManifestContention`] after 32 lost publish rounds.
    /// - Anything [`manifest::load`] can return.
    ///
    /// A failure part way leaves the segments before it indexed. Call again to
    /// finish.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{CompactionOptions, Document, IndexOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(2, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0, 0.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    /// ns.compact(&CompactionOptions::default()).await?;
    ///
    /// // One document is under the default minimum, so nothing is indexed.
    /// let report = ns.index(&IndexOptions::default()).await?;
    /// assert_eq!((report.indexed, report.skipped_small), (0, 1));
    ///
    /// // A minimum of zero indexes it.
    /// let report = ns.index(&IndexOptions::default().min_rows(0)).await?;
    /// assert_eq!(report.indexed, 1);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn index(&self, options: &IndexOptions) -> Result<IndexReport> {
        options.validate()?;
        let field = match &options.field {
            Some(name) => Some((
                name.as_str(),
                *self
                    .schema
                    .vector_fields
                    .get(name)
                    .ok_or(ItzmaError::InvalidQuery("no such named vector field"))?,
            )),
            None => None,
        };
        let manifest = self.load_manifest().await?;
        if manifest.segment_format < MIN_SEGMENT_FORMAT {
            return Err(ItzmaError::SegmentFormatTooOld {
                have: manifest.segment_format,
                need: MIN_SEGMENT_FORMAT,
            });
        }
        let mut report = IndexReport::default();
        for id in &manifest.live_segments {
            let outcome = match field {
                None => {
                    indexer::index_segment(
                        &*self.store,
                        &self.id,
                        self.schema.dim,
                        self.schema.metric,
                        id,
                        manifest.indexes.get(id),
                        options,
                        self.read_budget,
                        &self.read_policy,
                    )
                    .await
                }
                Some((name, vector_field)) => {
                    indexer::index_named_segment(
                        &*self.store,
                        &self.id,
                        name,
                        vector_field,
                        id,
                        manifest.named_indexes.get(name).and_then(|by| by.get(id)),
                        manifest
                            .named_segments
                            .get(name)
                            .is_some_and(|segments| segments.contains(id)),
                        options,
                        self.read_budget,
                        &self.read_policy,
                    )
                    .await
                }
            };
            let outcome = match outcome {
                // The segment is gone because a merge and a collection ran
                // after the manifest was loaded. If the manifest has not
                // moved, it is really missing and that is the error.
                Err(err) if is_stale_read(&err) => {
                    self.reload_if_moved(&manifest, err).await?;
                    Outcome::Superseded
                }
                other => other?,
            };
            report.record(outcome);
        }
        Ok(report)
    }

    /// Build and publish a sparse inverted index for each live segment that
    /// has a `sparse.bin` and no sparse index yet. A segment with
    /// no sparse documents has no `sparse.bin` and is skipped — there is
    /// nothing to index. A segment with a sparse sidecar and no index is
    /// still searchable by [`query_sparse`](Self::query_sparse), read whole;
    /// the index only lets a query fetch the postings of its own terms
    /// instead.
    ///
    /// Mirrors [`index`](Self::index)'s shape: one segment at a time, an
    /// object written with put-if-absent, one manifest compare-and-swap.
    /// [`IndexSparseOptions::rebuild`] writes generation `n + 1` for a
    /// segment that already has generation `n`; the old object is left for
    /// [`gc`](Self::gc), which removes sparse index objects no manifest names
    /// once they are `min_age` old. A fold or merge (`compact`) never builds
    /// one, and a merge drops the entries of the segments it retires.
    ///
    /// Needs conditional update on the store, like `compact`.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::CorruptSegment`] if a `sparse.bin` is damaged. A
    ///   segment a compaction and a garbage collection removed after this
    ///   call loaded the manifest is counted as
    ///   [`superseded`](IndexSparseReport::superseded) instead.
    /// - [`ItzmaError::CorruptSparseIndex`] if an object already sits at the
    ///   new index's key and does not fit the segment. Delete it and rerun.
    /// - [`ItzmaError::ReadBudgetExceeded`] if one `sparse.bin` is bigger
    ///   than the read budget.
    /// - [`ItzmaError::ManifestContention`] after 32 lost publish rounds.
    /// - Anything [`manifest::load`] can return.
    ///
    /// A failure part way leaves the segments before it indexed. Call again
    /// to finish.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{CompactionOptions, Document, IndexSparseOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document {
    ///     id: "a".into(),
    ///     vector: vec![1.0],
    ///     attrs: None,
    ///     sparse: Some(vec![(7, 0.5)]),
    ///     payload: None,
    ///     named: Default::default(),
    /// }])
    /// .await?;
    /// ns.compact(&CompactionOptions::default()).await?;
    ///
    /// let report = ns.index_sparse(&IndexSparseOptions::default()).await?;
    /// assert_eq!(report.indexed, 1);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn index_sparse(&self, options: &IndexSparseOptions) -> Result<IndexSparseReport> {
        let manifest = self.load_manifest().await?;
        let mut report = IndexSparseReport::default();
        for id in &manifest.live_segments {
            let outcome = sparse_indexer::index_segment(
                &*self.store,
                &self.id,
                id,
                manifest.sparse_indexes.get(id),
                options,
                self.read_budget,
                &self.read_policy,
            )
            .await;
            let outcome = match outcome {
                // The segment is gone because a merge and a collection ran
                // after the manifest was loaded. If the manifest has not
                // moved, it is really missing and that is the error.
                Err(err) if is_stale_read(&err) => {
                    self.reload_if_moved(&manifest, err).await?;
                    sparse_indexer::Outcome::Superseded
                }
                other => other?,
            };
            report.record(outcome);
        }
        Ok(report)
    }

    /// Build and publish the attribute index of every live segment, for
    /// every field the schema marks indexed
    /// ([`AttrSchema::indexed_field`](crate::AttrSchema::indexed_field)).
    ///
    /// A namespace with no indexed field costs one manifest load and
    /// nothing else: every segment is `skipped_no_indexed_fields` before any
    /// other storage call. Compaction never builds this index and neither does
    /// [`maintain`](Self::maintain); call this explicitly. It is only as
    /// fresh as its last call, like the dense and sparse indexes.
    ///
    /// # Errors
    ///
    /// Whatever reading a segment gives, and the errors of a manifest
    /// update.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{
    ///     AttrSchema, AttrType, CompactionOptions, Document, IndexAttrsOptions, Metric,
    ///     Namespace, Schema,
    /// };
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let schema = Schema::new(1, Metric::L2)
    ///     .with_attrs(AttrSchema::new().indexed_field("price", AttrType::Number));
    /// let ns = Namespace::create(store, "docs", schema).await?;
    /// ns.upsert(vec![Document {
    ///     id: "a".into(),
    ///     vector: vec![1.0],
    ///     attrs: Some(serde_json::json!({"price": 9.0})),
    ///     sparse: None,
    ///     payload: None,
    ///     named: Default::default(),
    /// }])
    /// .await?;
    /// ns.compact(&CompactionOptions::default()).await?;
    ///
    /// let report = ns.index_attrs(&IndexAttrsOptions::default()).await?;
    /// assert_eq!(report.indexed, 1);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn index_attrs(&self, options: &IndexAttrsOptions) -> Result<IndexAttrsReport> {
        let manifest = self.load_manifest().await?;
        let mut report = IndexAttrsReport::default();
        for id in &manifest.live_segments {
            let outcome = attr_indexer::index_segment(
                &*self.store,
                &self.id,
                self.schema.dim,
                &self.schema.attrs,
                id,
                manifest.attr_indexes.get(id),
                options,
                self.read_budget,
                &self.read_policy,
            )
            .await;
            let outcome = match outcome {
                Err(err) if is_stale_read(&err) => {
                    self.reload_if_moved(&manifest, err).await?;
                    attr_indexer::Outcome::Superseded
                }
                other => other?,
            };
            report.record(outcome);
        }
        Ok(report)
    }

    /// Delete the segments that a merge or a later fold has superseded, and
    /// the orphans that can no longer be reused (phase A). With
    /// [`GcOptions::fence_wal`] it also replaces folded WAL objects with fences
    /// (phase B).
    ///
    /// A segment is dead when it is not in the manifest, its last seq is at or
    /// below `wal_folded_through`, and it is not `1-<wal_folded_through>` (the
    /// id a merge over an empty tail would produce and reuse). Only dead
    /// segments are deleted, and only when both they and the live segment that
    /// replaced them are at least [`GcOptions::min_age`] old. Live segments,
    /// orphans past the fold point and the manifest are never touched. With
    /// [`GcOptions::dry_run`] nothing is deleted or fenced.
    ///
    /// **Fencing** is off unless asked for. A fence is an 8-byte object that
    /// takes the place of a WAL object at the same key, so put-if-absent still
    /// refuses a writer whose hint is stale, and the bytes of the old batch are
    /// gone. An object is fenced when its seq is at or below
    /// `wal_folded_through`, and both it and the live segment that holds its seq
    /// are at least `min_age` old. **After that the segments are the only copy of
    /// what those objects held.** A damaged segment can no longer be rebuilt from
    /// the WAL, and neither can a manifest reset to fold nothing. The namespace
    /// must be at WAL format level 4 (see
    /// [`upgrade_wal_format`](Self::upgrade_wal_format)), and every build that
    /// reads it must know fences, which the gate enforces. A fence has no
    /// idempotency key, so a keyed retry can find its original only until the
    /// object is fenced, at least `min_age` after the write.
    ///
    /// GC is a separate call because deleting has its own cost and failures,
    /// and nothing hosts a background job yet. It reads the manifest and never
    /// writes it, so it needs no conditional update and also works on
    /// `LocalFileSystem`. It may run at any time, from any number of processes
    /// at once, beside writers, compactors and queries. A query that loaded
    /// the manifest before a merge and reads after GC reloads and finishes on
    /// the new one, and so does a compaction (see [`query`](Self::query) and
    /// [`compact`](Self::compact)). That covers a fence in the tail as well as a
    /// missing segment. Roll out readers with that behavior before running GC.
    /// A fencing run lists the WAL only past a small hint object,
    /// `gc/fenced-through`, that it keeps up to date, so the listing
    /// does not grow with the fenced part of the log.
    ///
    /// Inside a live segment's directory it also deletes index objects
    /// that the manifest does not name: an older generation that a
    /// rebuild replaced, or an orphan of a build that never published. Such an
    /// object goes once it and the index that replaced it are `min_age` old (an
    /// orphan with no replacement needs only its own age). The index the
    /// manifest names is never deleted.
    ///
    /// GC deletes segments, so a document's old bytes stay in the store until
    /// the segments that held them are collected, and in the WAL until its
    /// objects are fenced.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::CorruptManifest`] if the manifest's segment list breaks
    ///   its invariant.
    /// - [`ItzmaError::WalFormatTooOld`] if `fence_wal` is set and the namespace
    ///   is below level 4. Nothing is changed.
    /// - [`ItzmaError::UnsupportedFormat`], [`ItzmaError::Serde`] or
    ///   [`ItzmaError::Storage`] for an unreadable manifest or a backend
    ///   failure. A failure part way leaves some dead segments deleted and
    ///   others not, and some objects fenced and others whole; rerunning
    ///   finishes the job.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    /// use std::time::Duration;
    ///
    /// use itzma_core::{CompactionOptions, Document, GcOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str| Document { id: id.into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() };
    ///
    /// // Two folds, then a merge that replaces both segments.
    /// let tight = CompactionOptions { max_segments: 1, max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES };
    /// ns.upsert(vec![doc("a")]).await?;
    /// ns.compact(&tight).await?;
    /// ns.upsert(vec![doc("b")]).await?;
    /// ns.compact(&tight).await?;
    ///
    /// // The default keeps anything younger than a day.
    /// assert_eq!(ns.gc(&GcOptions::default()).await?.segments_deleted, 0);
    ///
    /// let now = GcOptions { min_age: Duration::ZERO, ..GcOptions::default() };
    /// assert_eq!(ns.gc(&now).await?.segments_deleted, 1);
    /// assert_eq!(ns.query(&[1.0], 10).await?.len(), 2);
    ///
    /// // The WAL is only touched when asked. Both objects are folded now.
    /// assert_eq!(ns.gc(&now).await?.wal_objects_fenced, 0);
    /// let fencing = GcOptions { fence_wal: true, ..now };
    /// assert_eq!(ns.gc(&fencing).await?.wal_objects_fenced, 2);
    /// assert_eq!(ns.query(&[1.0], 10).await?.len(), 2);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn gc(&self, options: &GcOptions) -> Result<GcReport> {
        let manifest = self.load_manifest().await?;
        gc::run(&*self.store, &self.id, &manifest, options).await
    }

    /// Compact if the WAL tail is long enough, then collect, and report what
    /// happened. The caller decides when to call it, from a cron job
    /// or a loop. The library starts no task of its own.
    ///
    /// It lists the WAL tail past `wal_folded_through` (sizes and write times,
    /// no GETs) and runs [`compact`](Self::compact) with
    /// [`MaintenanceOptions::compaction`] if the tail is not empty and any
    /// [`CompactTrigger`](crate::CompactTrigger) threshold is crossed, or if
    /// there are more live segments than `max_segments`. Then, if
    /// [`MaintenanceOptions::gc`] is set, it runs [`gc`](Self::gc), which
    /// happens whether or not a compaction was due. The compaction goes first,
    /// so the segments it replaced are candidates at once.
    ///
    /// It is safe from any number of processes at once, because `compact` and
    /// `gc` are. A compaction that another process won reports
    /// [`Compaction::Superseded`]. A call that stopped part way is finished by
    /// calling it again. It reads the manifest twice, since `compact` loads its
    /// own.
    ///
    /// # Errors
    ///
    /// Those of [`compact`](Self::compact) and [`gc`](Self::gc), including
    /// [`ItzmaError::WalFormatTooNew`] and [`ItzmaError::WalFormatTooOld`]
    /// (`fence_wal` below level 4). A failure in the compaction stops the call
    /// before the collection.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{CompactTrigger, Compaction, Document, MaintenanceOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str| Document { id: id.into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() };
    ///
    /// // Fold once the tail has two objects.
    /// let options = MaintenanceOptions {
    ///     compact_when: CompactTrigger { tail_objects: 2, ..CompactTrigger::default() },
    ///     ..MaintenanceOptions::default()
    /// };
    ///
    /// ns.upsert(vec![doc("a")]).await?;
    /// assert_eq!(ns.maintain(&options).await?.compaction, None);
    ///
    /// ns.upsert(vec![doc("b")]).await?;
    /// let report = ns.maintain(&options).await?;
    /// assert_eq!(report.tail_objects, 2);
    /// assert!(matches!(report.compaction, Some(Compaction::Published { folded_through: 2, .. })));
    /// # Ok(())
    /// # }
    /// ```
    pub async fn maintain(&self, options: &MaintenanceOptions) -> Result<MaintenanceReport> {
        let manifest = self.load_manifest().await?;
        let objects =
            gc::list_wal_after(&*self.store, &self.id, manifest.wal_folded_through).await?;
        let tail = maintain::Tail::of(&objects);
        let compaction = if maintain::due(
            &options.compact_when,
            tail,
            manifest.live_segments.len(),
            options.compaction.max_segments,
            gc::now_millis(),
        ) {
            Some(self.compact(&options.compaction).await?)
        } else {
            None
        };
        let gc = match &options.gc {
            Some(gc_options) => Some(self.gc(gc_options).await?),
            None => None,
        };
        Ok(MaintenanceReport {
            tail_objects: tail.objects,
            tail_bytes: tail.bytes,
            compaction,
            gc,
        })
    }

    /// A maintenance lease on this namespace, for a loop that should maintain
    /// only while no other process does. Nothing is read or written
    /// until the first [`tick`](MaintenanceLease::tick). Each call gives a new
    /// holder, so two leases from one handle compete like two processes.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidConfig`] if `renew` is zero or `ttl` is less than
    /// twice `renew`.
    pub fn maintenance_lease(&self, options: LeaseOptions) -> Result<MaintenanceLease> {
        MaintenanceLease::new(Arc::clone(&self.store), &self.id, options)
    }

    /// Commit ops through [`wal::append`], then advance the hint past the seq
    /// that was won. `fetch_max` keeps the hint from moving backwards when
    /// several tasks share a handle. A batch that carries a sparse vector
    /// needs the namespace at [`wal::SPARSE_FORMAT_VERSION`] first,
    /// checked before anything is written; a plain batch never reads the
    /// level.
    async fn append(&self, ops: Vec<WalOp>) -> Result<u64> {
        self.ensure_extras(extras_of(&ops)).await?;
        let hint = self.next_seq.load(Ordering::Relaxed);
        let seq = wal::append(&*self.store, &self.id, hint, ops).await?;
        self.next_seq.fetch_max(seq + 1, Ordering::Relaxed);
        Ok(seq)
    }

    /// Commit an object `wal_codec` already encoded, with [`append`]'s level
    /// check (`extras`: the columns the object has) and hint bookkeeping.
    pub(crate) async fn append_bytes(
        &self,
        bytes: bytes::Bytes,
        extras: wal_codec::Extras,
    ) -> Result<u64> {
        self.ensure_extras(extras).await?;
        let hint = self.next_seq.load(Ordering::Relaxed);
        let seq = wal::put_encoded(&*self.store, &self.id, hint, bytes).await?;
        self.next_seq.fetch_max(seq + 1, Ordering::Relaxed);
        Ok(seq)
    }

    /// [`append_bytes`](Self::append_bytes) for a keyed object, with
    /// [`append_keyed`](Self::append_keyed)'s checks.
    pub(crate) async fn append_bytes_keyed(
        &self,
        write: &WriteKey,
        object: wal_codec::Keyed,
        extras: wal_codec::Extras,
    ) -> Result<u64> {
        write.validate()?;
        self.ensure_wal_level(wal::KEYED_FORMAT_VERSION).await?;
        self.ensure_extras(extras).await?;
        let hint = self.next_seq.load(Ordering::Relaxed);
        let seq = wal::put_encoded_keyed(&*self.store, &self.id, hint, write, object).await?;
        self.next_seq.fetch_max(seq + 1, Ordering::Relaxed);
        Ok(seq)
    }

    /// Commit ops under a key through [`wal::append_keyed`], after checking the
    /// key and the namespace's level (and, for a sparse-carrying batch, the
    /// sparse level too).
    async fn append_keyed(&self, write: &WriteKey, ops: Vec<WalOp>) -> Result<u64> {
        write.validate()?;
        if ops.is_empty() {
            return Err(ItzmaError::EmptyBatch);
        }
        self.ensure_wal_level(wal::KEYED_FORMAT_VERSION).await?;
        self.ensure_extras(extras_of(&ops)).await?;
        let hint = self.next_seq.load(Ordering::Relaxed);
        let seq = wal::append_keyed(&*self.store, &self.id, hint, write, ops).await?;
        self.next_seq.fetch_max(seq + 1, Ordering::Relaxed);
        Ok(seq)
    }

    /// Check the levels a batch's extra columns need: sparse, payload and
    /// named vectors. A plain batch reads nothing.
    async fn ensure_extras(&self, extras: wal_codec::Extras) -> Result<()> {
        if extras.sparse {
            self.ensure_wal_level(wal::SPARSE_FORMAT_VERSION).await?;
        }
        if extras.payload {
            self.ensure_wal_level(wal::PAYLOAD_FORMAT_VERSION).await?;
        }
        if extras.named {
            self.ensure_wal_level(wal::NAMED_VECTORS_FORMAT_VERSION)
                .await?;
        }
        Ok(())
    }

    /// Check that the namespace's WAL format is at least `need`. A handle
    /// that already knows it is does not read anything. Otherwise the manifest
    /// is read once, because another process may have raised the level since
    /// this handle opened.
    async fn ensure_wal_level(&self, need: u32) -> Result<()> {
        if self.wal_level.load(Ordering::Relaxed) >= need {
            return Ok(());
        }
        let (manifest, _version) = manifest::load(&*self.store, &self.id).await?;
        self.wal_level
            .fetch_max(manifest.wal_format, Ordering::Relaxed);
        if manifest.wal_format >= need {
            Ok(())
        } else {
            Err(ItzmaError::WalFormatTooOld {
                have: manifest.wal_format,
                need,
            })
        }
    }

    /// Find the `top_k` documents closest to `vector`, closest first.
    ///
    /// Steps:
    ///
    /// 1. Validate `vector` against the schema.
    /// 2. Load the manifest (one GET, no cache) and check that its segment
    ///    list is contiguous and ends at `wal_folded_through`.
    /// 3. In parallel, fetch and decode the live segments (16 at a time) and
    ///    read the WAL entries after `wal_folded_through`, checking they are
    ///    contiguous. Each entry is folded into a layer of its own as it
    ///    arrives. Every object is charged to the read budget before its body
    ///    is read.
    /// 4. Scan each source for its closest documents and drop any that a
    ///    newer source holds as a document or a tombstone, so the last op on
    ///    an id wins, including deletes.
    /// 5. Keep the best `top_k` across sources (as [`crate::search::flat_top_k`]
    ///    would over the replayed documents).
    ///
    /// The metric comes from the schema. Distances follow the "lower is closer"
    /// convention documented on [`crate::search::distance`], and ties break by id.
    /// If fewer than `top_k` documents exist, all of them are returned; if
    /// `top_k` is 0 the result is empty.
    ///
    /// A query started after a compaction published sees the same documents as
    /// one started before it. A query racing a compaction works from the
    /// manifest it loaded. If garbage collection has since deleted a segment
    /// that manifest lists, the query loads the manifest again and reads
    /// against the new one, three attempts in all. A segment that is missing
    /// from an unchanged manifest is damage, and the query fails.
    ///
    /// # Cost
    ///
    /// Every call fetches all live segments and the un-compacted WAL tail and
    /// scans every document, so cost is O(live documents) plus one request
    /// per segment and per tail entry. Run [`compact`](Self::compact) to keep
    /// the tail short. Caching and indexes are what remove the rest.
    ///
    /// A query holds every live document in memory, so it reads at most the
    /// handle's read budget (see [`with_read_budget`](Self::with_read_budget)).
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::DimensionMismatch`] / [`ItzmaError::InvalidVector`] for
    ///   a bad query vector.
    /// - [`ItzmaError::CorruptManifest`] if the segment list breaks its
    ///   invariant.
    /// - [`ItzmaError::CorruptSegment`] if a listed segment is missing from
    ///   the current manifest, damaged, or has the wrong dimension.
    /// - [`ItzmaError::WalGap`] if the log has a hole.
    /// - [`ItzmaError::ReadBudgetExceeded`] if the live segments and the tail
    ///   add up to more than the read budget.
    /// - [`ItzmaError::UnsupportedFormat`], [`ItzmaError::Serde`] or
    ///   [`ItzmaError::Storage`] for unreadable objects or backend failures.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{AttrSchema, AttrType, Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let schema = Schema::new(2, Metric::Cosine)
    ///     .with_attrs(AttrSchema::new().field("label", AttrType::Text));
    /// let ns = Namespace::create(store, "docs", schema).await?;
    /// let doc = |id: &str, v: [f32; 2]| Document {
    ///     id: id.into(),
    ///     vector: v.to_vec(),
    ///     attrs: Some(serde_json::json!({ "label": id })),
    ///     sparse: None,
    ///     payload: None,
    ///     named: Default::default(),
    /// };
    /// ns.upsert(vec![doc("east", [1.0, 0.0]), doc("north", [0.0, 1.0])]).await?;
    ///
    /// let hits = ns.query(&[2.0, 0.1], 2).await?;
    /// assert_eq!(hits[0].id, "east");
    /// assert_eq!(hits[0].attrs, Some(serde_json::json!({ "label": "east" })));
    /// assert!(hits[0].distance < hits[1].distance);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn query(&self, vector: &[f32], top_k: usize) -> Result<Vec<Hit>> {
        self.query_with(vector, top_k, &QueryOptions::default())
            .await
    }

    /// [`query`](Self::query) with [`QueryOptions`]: how many candidates an
    /// index proposes per hit wanted ([`QueryOptions::rerank`]), how many of its
    /// partitions to search ([`QueryOptions::nprobe`]), and whether to ignore
    /// indexes and scan flat ([`QueryOptions::exact`]).
    ///
    /// [`QueryOptions::filter`] keeps only documents whose attributes match a
    /// [`Predicate`]. It is checked against the attribute schema
    /// before any read: an undeclared field is [`ItzmaError::UnknownAttr`], an
    /// operator that does not fit its field is [`ItzmaError::AttrTypeMismatch`],
    /// and a namespace with no attribute schema refuses it with
    /// [`ItzmaError::InvalidQuery`]. The answer is the closest `top_k` live
    /// documents that match, and has fewer only when fewer match. The newest
    /// version of an id is the one tested. A selective filter widens the search
    /// until it has enough matches or has read every row, bounded by the read
    /// budget.
    ///
    /// With no live segment holding an index this build can search (an empty
    /// namespace, one whose segments are not indexed, or `exact: true`), this is
    /// exactly the flat scan `query` has always done, and the options change
    /// nothing else.
    ///
    /// Otherwise a live segment with an index is read through it: its algorithm
    /// proposes `rerank * top_k` candidate rows by approximate distance (every
    /// row if `rerank` is `None`, which makes the answer equal the flat scan's),
    /// each is checked against every newer source (a segment or the WAL tail)
    /// and dropped if one holds it as a document or a tombstone, and what
    /// survives is rescored against its exact vector. A segment left short of
    /// `top_k` live candidates by shadowing is asked again for more before the
    /// next source is read. Segments without an index, and the WAL tail, are
    /// read whole and scanned flat, like today. The merge across sources keeps
    /// the closest `top_k` by exact distance, and only then are their attributes
    /// fetched.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidQuery`] for a `rerank` or `nprobe` of zero.
    /// - Everything [`query`](Self::query) can return.
    /// - [`ItzmaError::CorruptIndex`] for a damaged index, or one that proposed
    ///   a row past its segment. Never falls back to a flat scan; retry with
    ///   `exact: true`, or `index` with `rebuild` to replace it.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, QueryOptions, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    ///
    /// let exact = QueryOptions::default().exact(true);
    /// assert_eq!(ns.query(&[0.0], 1).await?, ns.query_with(&[0.0], 1, &exact).await?);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn query_with(
        &self,
        vector: &[f32],
        top_k: usize,
        options: &QueryOptions,
    ) -> Result<Vec<Hit>> {
        self.schema.validate(vector)?;
        options.validate()?;
        self.check_filter(&options.filter)?;
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempt = 1;
        loop {
            let outcome = self
                .query_once(
                    None,
                    vector,
                    top_k,
                    options,
                    &SearchRead::new(self, &plan, &budget, None),
                    self.views.tail(&self.reader(&budget), &plan),
                )
                .await;
            match outcome {
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempt += 1;
                }
                done => return done,
            }
        }
    }

    /// One attempt at a query against `manifest`, through the engine in
    /// `query.rs` (which reads every segment flat for `exact` or a namespace
    /// with no index it can search).
    async fn query_once(
        &self,
        field: Option<(&str, crate::document::VectorField)>,
        vector: &[f32],
        top_k: usize,
        options: &QueryOptions,
        read: &SearchRead<'_>,
        tail: impl std::future::Future<Output = Result<Arc<Layer>>>,
    ) -> Result<Vec<Hit>> {
        let decoded = self.decoded();
        // A named field is compared by its own dimension and metric, and
        // `data.bin` is still read with the default vector's.
        let (name, dim, metric) = match field {
            Some((name, f)) => (Some(name), f.dim, f.metric),
            None => (None, self.schema.dim, self.schema.metric),
        };
        let q = query::Query {
            store: read.store,
            namespace: &self.id,
            dim,
            metric,
            field: name,
            seg_dim: self.schema.dim,
            vector,
            top_k,
            options,
            budget: read.budget,
            policy: &self.read_policy,
            registry: &Builtin,
            decoded: decoded.as_ref(),
            attrs: &self.schema.attrs,
            trace: read.recorder,
        };
        query::run(&q, read.manifest, tail).await
    }

    /// Find the `top_k` documents whose sparse vectors score highest against
    /// `query`, best first.
    ///
    /// `query` is a set of `(term id, weight)` pairs in the same vocabulary the
    /// documents' [`sparse`](Document::sparse) vectors use. A document's score
    /// is the dot product over the terms it shares with the query, an exact
    /// sum with no approximation, so there is no rerank step and nothing to
    /// tune. A document that shares no term with the query, or has no sparse
    /// vector, is never a hit. A term repeated in `query` counts as the sum of
    /// its weights.
    ///
    /// Hits are [`Hit`]s like [`query`](Self::query)'s, and follow the same
    /// convention: `distance` is lower for a closer match, so it is the score
    /// negated. Ties break by id.
    ///
    /// [`SparseQueryOptions::filter`] keeps only documents whose attributes
    /// match a [`Predicate`], with the same checks and meaning as
    /// [`QueryOptions::filter`].
    ///
    /// Shadowing works as it does for [`query_with`](Self::query_with): the
    /// newest version of an id decides, so an overwrite or a delete hides the
    /// older document's sparse vector. A segment with a sparse index
    /// ([`index_sparse`](Self::index_sparse)) is read in pieces, fetching only
    /// the postings of the query's own terms. Every other segment, and the WAL
    /// tail, is read whole and scored directly, so an unindexed namespace
    /// gives the same answer, only at a higher cost. Reads go through the
    /// handle's cache if [`with_cache`](Self::with_cache) set one, and are
    /// bounded by the read budget.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidQuery`] for a `top_k` of zero, an empty `query`
    ///   or a non-finite weight in it, before any storage call.
    /// - [`ItzmaError::CorruptSegment`] for a damaged `sparse.bin`.
    /// - [`ItzmaError::CorruptSparseIndex`] for a damaged sparse index, or one
    ///   that named a row past its segment. A query never falls back to a flat
    ///   scan over one; [`index_sparse`](Self::index_sparse) with `rebuild`
    ///   replaces it.
    /// - [`ItzmaError::ReadBudgetExceeded`] and the other errors of
    ///   [`query`](Self::query).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema, SparseQueryOptions};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str, terms: Vec<(u32, f32)>| Document {
    ///     id: id.into(),
    ///     vector: vec![0.0],
    ///     attrs: None,
    ///     sparse: Some(terms),
    ///     payload: None,
    ///     named: Default::default(),
    /// };
    /// ns.upsert(vec![doc("cats", vec![(1, 2.0), (2, 1.0)]), doc("dogs", vec![(3, 2.0)])]).await?;
    ///
    /// let hits = ns.query_sparse(&vec![(1, 1.0), (2, 1.0)], 5, &SparseQueryOptions::default()).await?;
    /// assert_eq!(hits.len(), 1);
    /// assert_eq!(hits[0].id, "cats");
    /// assert_eq!(hits[0].distance, -3.0);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn query_sparse(
        &self,
        query: &SparseVector,
        top_k: usize,
        options: &SparseQueryOptions,
    ) -> Result<Vec<Hit>> {
        sparse_query::validate(query, top_k)?;
        self.check_filter(&options.filter)?;
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempt = 1;
        loop {
            let read = SearchRead::new(self, &plan, &budget, None);
            match self
                .sparse_once(
                    query,
                    top_k,
                    options,
                    &read,
                    self.views.tail(&self.reader(&budget), &plan),
                )
                .await
            {
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempt += 1;
                }
                done => return done,
            }
        }
    }

    async fn sparse_once(
        &self,
        query: &SparseVector,
        top_k: usize,
        options: &SparseQueryOptions,
        read: &SearchRead<'_>,
        tail: impl std::future::Future<Output = Result<Arc<Layer>>>,
    ) -> Result<Vec<Hit>> {
        let decoded = self.decoded();
        let q = sparse_query::Query {
            store: read.store,
            namespace: &self.id,
            dim: self.schema.dim,
            query,
            top_k,
            filter: options.filter.as_ref(),
            budget: read.budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            attrs: &self.schema.attrs,
            trace: read.recorder,
        };
        sparse_query::run(&q, read.manifest, tail).await
    }

    /// Search one dense or sparse source and report the state that answered.
    ///
    /// The exhaustive mode scans every live record within the read budget.
    /// Optional tracing reports how the search handled candidates.
    ///
    /// # Errors
    ///
    /// Input validation errors and errors reading the namespace, including
    /// [`ItzmaError::ReadBudgetExceeded`]. A request with a cursor fails with
    /// [`ItzmaError::CursorExpired`] when the namespace has changed since the
    /// cursor was made (a write, a compaction or an index build), since there
    /// is no history to read the old state from.
    ///
    /// ```
    /// # async fn example(ns: &itzma_core::Namespace) -> itzma_core::Result<()> {
    /// use itzma_core::SearchRequest;
    /// let response = ns.search(&SearchRequest::dense(vec![0.0], 1)).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn search(&self, request: &SearchRequest) -> Result<SearchResponse> {
        request.check(&self.schema)?;
        let (resume, inner) = match crate::retrieval::cursor::open(request)? {
            Some((resume, inner)) => (Some(resume), Some(inner)),
            None => (None, None),
        };
        let mut response = self
            .search_checked(inner.as_ref().unwrap_or(request))
            .await?;
        request.stamp_labels(&mut response);
        crate::retrieval::cursor::close(request, resume, &mut response)?;
        if !request.facets.is_empty() {
            let counted = std::mem::take(&mut response.facets);
            response.facets = facet::assemble(&request.facets, counted, &response.hits);
        }
        Ok(response)
    }

    async fn search_checked(&self, request: &SearchRequest) -> Result<SearchResponse> {
        request.check(&self.schema)?;
        if request
            .sources
            .iter()
            .any(|source| matches!(source, SourceSpec::Named(_)))
        {
            // A namespace below the named vector level cannot hold the
            // sidecars; refuse before reading anything.
            self.ensure_wal_level(wal::NAMED_VECTORS_FORMAT_VERSION)
                .await?;
        }
        if request.fused() || request.ranked() {
            return self.search_hybrid(request).await;
        }
        let [source] = request.sources.as_slice() else {
            return Err(ItzmaError::InvalidQuery("search takes one source"));
        };
        if let SourceSpec::Lookup(lookup) = source {
            return self.search_lookup(request, lookup).await;
        }
        let tracing = (request.trace != TraceLevel::Off).then(|| {
            let paths = Arc::new(PathTally::default());
            let store = TallyStore::new(Arc::clone(&self.query_store), Arc::clone(&paths));
            (paths, store, Recorder::new(request.trace))
        });
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempts = 1;
        let (hits, snapshot) = loop {
            if let Some((paths, _, _)) = &tracing {
                paths.reset();
            }
            let traced = tracing
                .as_ref()
                .map(|(_, store, recorder)| (store as &dyn ObjectStore, recorder));
            let read = SearchRead::new(self, &plan, &budget, traced);
            let mut reader = self.reader(&budget);
            reader.query_store = read.store;
            let seq = AtomicU64::new(0);
            let tail = async {
                let state = self.views.tail_state(&reader, &plan).await?;
                seq.store(state.last_seq, Ordering::Relaxed);
                Ok::<_, ItzmaError>(state.layer.clone())
            };
            let result = if request.top_k == 0 {
                tail.await.map(|_| Vec::new())
            } else {
                self.search_once(request, source, &read, tail).await
            };
            match result {
                Err(err) if is_stale_read(&err) && attempts < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempts += 1;
                }
                result => {
                    break (
                        result?,
                        Snapshot {
                            generation: plan.manifest.generation,
                            seq: seq.load(Ordering::Relaxed),
                        },
                    );
                }
            }
        };
        let trace = tracing.map(|(paths, _, recorder)| {
            recorder.finish(request.top_k, &hits, snapshot, attempts, &paths, &self.id)
        });
        let sparse = matches!(source, SourceSpec::Sparse(_));
        let mut hits: Vec<SearchHit> = hits
            .into_iter()
            .enumerate()
            .map(|(at, hit)| SearchHit::of_engine_hit(hit, at as u32 + 1, sparse))
            .collect();
        if let Some(geo) = &request.geo_distance {
            hits.iter_mut().for_each(|hit| hit.measure(geo));
        }
        Ok(SearchResponse {
            hits,
            snapshot,
            trace,
            now: None,
            group_counts: Vec::new(),
            truncated: None,
            rounds: 0,
            context: Vec::new(),
            parent_snapshot: None,
            graph_snapshot: None,
            truncated_sources: Vec::new(),
            next: None,
            facets: Vec::new(),
            rerank: None,
        })
    }

    /// Run several searches on one snapshot, sharing their reads.
    ///
    /// Every request is answered as [`search`](Self::search) would answer it
    /// on the state the batch starts from: one manifest and one WAL tail, so
    /// every response carries the same [`Snapshot`]. A write
    /// that lands while the batch runs is not seen by any member. Members run
    /// concurrently and identical fetches (the same object and range) go to
    /// the store once; each member's own read budget and trace stay its own.
    ///
    /// The result has one entry per request, in order. A request that is
    /// invalid, or fails for any reason, gets its own `Err` and the others
    /// still run.
    ///
    /// # Errors
    ///
    /// The whole call fails, before any read, for an empty batch or one over
    /// [`MAX_BATCH`] requests, and on a failed manifest read.
    ///
    /// # Example
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema, SearchRequest};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str, x: f32| Document { id: id.into(), vector: vec![x], attrs: None, sparse: None, payload: None, named: Default::default() };
    /// ns.upsert(vec![doc("a", 1.0), doc("b", 3.0)]).await?;
    ///
    /// let answers = ns
    ///     .search_batch(&[
    ///         SearchRequest::dense(vec![0.0], 1),
    ///         SearchRequest::dense(vec![4.0], 1),
    ///     ])
    ///     .await?;
    /// assert_eq!(answers[0].as_ref().unwrap().hits[0].id, "a");
    /// assert_eq!(answers[1].as_ref().unwrap().hits[0].id, "b");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn search_batch(
        &self,
        requests: &[SearchRequest],
    ) -> Result<Vec<Result<SearchResponse>>> {
        if requests.is_empty() {
            return Err(ItzmaError::InvalidQuery("a batch needs a request"));
        }
        if requests.len() > MAX_BATCH {
            return Err(ItzmaError::InvalidQuery(
                "a batch holds at most 256 requests",
            ));
        }
        let mut results: Vec<Option<Result<SearchResponse>>> =
            requests.iter().map(|_| None).collect();
        let mut attempt = 1;
        // The plan and the tail are read under a budget of their own, renewed
        // for each attempt as a single search renews its.
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        loop {
            let views = match self.views.tail_state(&self.reader(&budget), &plan).await {
                Ok(tail) => view::Views::pinned_to(&plan, tail),
                // A fence or a missing object under the manifest just
                // loaded: the batch was behind. Plan again, or fail with
                // it when the manifest has not moved.
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    match self.views.moved(&self.reader(&budget), &plan).await? {
                        Some(fresh) => {
                            plan = fresh;
                            attempt += 1;
                            continue;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            };
            let fork = self.batch_fork(views);
            let ran: Vec<(usize, Result<SearchResponse>)> =
                futures::stream::iter(0..requests.len())
                    .map(|at| {
                        let fork = &fork;
                        async move { (at, fork.search(&requests[at]).await) }
                    })
                    .buffer_unordered(batch::BATCH_PARALLEL)
                    .collect()
                    .await;
            for (at, result) in ran {
                results[at] = Some(result);
            }
            let stale = results
                .iter()
                .flatten()
                .any(|r| r.as_ref().is_err_and(is_stale_read));
            if !stale || attempt >= MAX_READ_ATTEMPTS {
                break;
            }
            // A stale read in any member moves the whole batch together; an
            // unchanged manifest means the object really is missing.
            budget = ReadBudget::new(self.read_budget);
            match self.views.moved(&self.reader(&budget), &plan).await? {
                Some(fresh) => plan = fresh,
                None => break,
            }
            attempt += 1;
        }
        Ok(results.into_iter().flatten().collect())
    }

    /// A handle for one attempt of a batch: this one's settings, the views
    /// the batch pinned, and a store that shares identical reads.
    fn batch_fork(&self, views: view::Views) -> Namespace {
        Namespace {
            store: Arc::clone(&self.store),
            query_store: Arc::new(batch::BatchStore::new(Arc::clone(&self.query_store))),
            id: self.id.clone(),
            schema: self.schema.clone(),
            // Nothing written by this handle is read through the fork's own
            // hint: the pinned tail is the state the batch answers from.
            next_seq: AtomicU64::new(1),
            wal_level: AtomicU32::new(self.wal_level.load(Ordering::Relaxed)),
            read_budget: self.read_budget,
            fetch_policy: self.fetch_policy,
            read_policy: self.read_policy,
            cached: self.cached,
            upload: Uploader::default(),
            decoded_cache: self.decoded_cache.clone(),
            views,
        }
    }

    /// A `search` whose source is a lookup: the lookup's records in its
    /// order, the request's filter applied to them like to any source, cut
    /// at `top_k`. `exhaustive` changes nothing: a lookup is exact already.
    async fn search_lookup(
        &self,
        request: &SearchRequest,
        lookup: &crate::retrieval::LookupSource,
    ) -> Result<SearchResponse> {
        let values: Vec<&str> = lookup.values.iter().map(String::as_str).collect();
        let counted = (request.trace != TraceLevel::Off).then(|| {
            let paths = Arc::new(PathTally::default());
            (
                TallyStore::new(Arc::clone(&self.query_store), paths.clone()),
                paths,
            )
        });
        let traced = counted
            .as_ref()
            .map(|(store, paths)| (store as &dyn ObjectStore, &**paths));
        let (got, attempts) = self
            .lookup_attempts(&lookup.field, &values, &LookupOptions::default(), traced)
            .await?;
        let mut rows = Vec::new();
        let mut hits = Vec::new();
        for record in got.records {
            let eligible = request
                .filter
                .as_ref()
                .is_none_or(|p| p.matches(record.attrs.as_ref()));
            rows.push(crate::retrieval::trace::RowRecord {
                id: record.id.clone(),
                reason: (!eligible).then_some(crate::retrieval::DropReason::Ineligible),
                distance: None,
            });
            if eligible && hits.len() < request.top_k {
                let mut hit = SearchHit {
                    id: record.id,
                    score: None,
                    sources: vec![SourceMatch {
                        source: 0,
                        raw: None,
                        rank: hits.len() as u32 + 1,
                        label: None,
                    }],
                    attrs: record.attrs,
                    geo_distance_m: None,
                    explanation: None,
                    group: None,
                };
                if let Some(geo) = &request.geo_distance {
                    hit.measure(geo);
                }
                hits.push(hit);
            }
        }
        let trace = (request.trace != TraceLevel::Off).then(|| {
            let recorder = Recorder::new(request.trace);
            recorder.begin(
                vec![crate::retrieval::SourceLabel::Lookup {
                    field: lookup.field.clone(),
                }],
                false,
            );
            recorder.batch(
                0,
                crate::retrieval::trace::BatchRecord {
                    rows,
                    rest_lower_bound: None,
                    exhausted: true,
                },
            );
            // The page's cut is by position; the trace's page stage reads
            // only the ids and the count.
            let page: Vec<Hit> = hits
                .iter()
                .map(|hit| Hit {
                    id: hit.id.clone(),
                    distance: 0.0,
                    attrs: None,
                })
                .collect();
            recorder.finish(
                request.top_k,
                &page,
                got.snapshot,
                attempts,
                counted
                    .as_ref()
                    .map_or(&PathTally::default(), |(_, paths)| &**paths),
                &self.id,
            )
        });
        Ok(SearchResponse {
            hits,
            snapshot: got.snapshot,
            trace,
            now: None,
            group_counts: Vec::new(),
            truncated: None,
            rounds: 0,
            context: Vec::new(),
            parent_snapshot: None,
            graph_snapshot: None,
            truncated_sources: Vec::new(),
            next: None,
            facets: Vec::new(),
            rerank: None,
        })
    }

    /// A `search` of several sources, or of one under reciprocal rank
    /// fusion: every source on one snapshot, one budget and the
    /// request's filter, each returning its best records, fused.
    async fn search_hybrid(&self, request: &SearchRequest) -> Result<SearchResponse> {
        // A traced request gives each engine its own recorder and counting
        // store, so two sources reading one segment do not count each
        // other's requests. The exhaustive pass is one engine for every
        // scorer; each lookup is its own.
        let plan = trace_slots(request);
        let owners: Vec<(Recorder, Counted)> = if request.trace == TraceLevel::Off {
            Vec::new()
        } else {
            plan.iter()
                .map(|_| {
                    (
                        Recorder::new(request.trace),
                        Counted::over(&self.query_store),
                    )
                })
                .collect()
        };
        let tracings: Vec<Tracing<'_>> = if owners.is_empty() {
            Vec::new()
        } else {
            (0..request.sources.len())
                .map(|at| {
                    let slot = plan.iter().position(|slot| slot.contains(&at)).unwrap_or(0);
                    let (recorder, counted) = &owners[slot];
                    Tracing {
                        recorder,
                        store: &*counted.store,
                        paths: &counted.paths,
                    }
                })
                .collect()
        };
        let tracing = (!tracings.is_empty()).then_some(tracings.as_slice());
        // Read once, before any attempt, so a replan measures from the same time.
        let now = request.now.unwrap_or_else(rank::wall_clock_secs);
        let (mut gathered, snapshot, attempts) =
            self.hybrid_attempts(request, now, tracing).await?;
        let finished = match gathered.finished.take() {
            Some(finished) => finished,
            None => finish::finish(request, self.schema.metric, now, &gathered),
        };
        let Finished {
            mut hits,
            group_counts,
            cut_lists,
            mut rank_trace,
            rerank,
        } = finished;
        rank_trace.eligible = gathered.eligible.as_ref().map(|e| (e.live, e.in_scope));
        let facets = facet::counted(&request.facets, gathered.eligible.take(), &cut_lists);
        rank_trace.expansions = (1..=gathered.rounds)
            .map(|round| {
                let total = |round| {
                    (0..request.sources.len())
                        .map(|at| request.depth_in_round(at, round) as u64)
                        .sum::<u64>()
                };
                (total(round - 1), total(round))
            })
            .collect();
        let (rounds, bound) = (gathered.rounds, gathered.bound);
        let (context, parent_snapshot) = match gathered.context.take() {
            Some(built) => {
                rank_trace.context = Some(trace::ContextRecord {
                    placed: built.placed as u64,
                    dropped: built
                        .dropped
                        .into_iter()
                        .map(|(id, why)| {
                            let reason = match why {
                                // Hidden and absent are one reason to the trace.
                                context::Dropped::Restricted | context::Dropped::Missing => {
                                    trace::DropReason::Missing
                                }
                                context::Dropped::OverBudget => trace::DropReason::OverBudget,
                            };
                            (id, reason)
                        })
                        .collect(),
                });
                (built.parents, built.parent_snapshot)
            }
            None => (Vec::new(), None),
        };
        let Gathered { lists, .. } = gathered;
        let walks: Vec<(usize, trace::GraphTrace)> = lists
            .iter()
            .enumerate()
            .filter_map(|(at, list)| list.graph.map(|walk| (at, walk)))
            .collect();
        let graph_snapshot = walks.first().map(|(_, walk)| walk.snapshot);
        let truncated_sources: Vec<usize> = lists
            .iter()
            .enumerate()
            .filter_map(|(at, list)| {
                // A cut walk is reported, but it does not stop the engine's
                // own search of the chunks going deeper.
                let cut = list.graph.is_some_and(|walk| walk.cut > 0);
                (list.truncated || cut).then_some(at)
            })
            .collect();
        // The request as its last round ran it, for the trace's replay.
        let deeper = request.at_round(rounds);
        if let Some(geo) = &request.geo_distance {
            hits.iter_mut().for_each(|hit| hit.measure(geo));
        }
        let trace = (!owners.is_empty()).then(|| {
            let parts = owners
                .into_iter()
                .zip(&plan)
                .map(|((recorder, counted), served)| {
                    // The engine's own list, for the replay's final bound.
                    let (top_k, engine_hits) = match served.as_slice() {
                        [at] if !request.exhaustive && *at < lists.len() => {
                            (deeper.depth_of(*at), engine_hits(&lists[*at]))
                        }
                        _ => (request.top_k, Vec::new()),
                    };
                    recorder.finish_sources(
                        top_k,
                        &engine_hits,
                        &counted.paths,
                        &self.id,
                        &|recorded| served.get(recorded).or(served.last()).copied().unwrap_or(0),
                    )
                })
                .collect();
            trace::hybrid_trace(
                request.trace,
                parts,
                &cut_lists,
                &walks,
                &hits,
                &rank_trace,
                (snapshot, attempts),
            )
        });
        Ok(SearchResponse {
            hits,
            snapshot,
            trace,
            now: request.boosts.iter().any(Boost::uses_now).then_some(now),
            group_counts,
            truncated: bound,
            rounds,
            context,
            parent_snapshot,
            graph_snapshot,
            truncated_sources,
            next: None,
            facets,
            rerank,
        })
    }

    async fn hybrid_attempts(
        &self,
        request: &SearchRequest,
        now: i64,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<(Gathered, Snapshot, u32)> {
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempt = 1;
        loop {
            tracings
                .into_iter()
                .flatten()
                .for_each(|trace| trace.paths.reset());
            let mut reader = self.reader(&budget);
            if let Some(first) = tracings.and_then(<[Tracing<'_>]>::first) {
                reader.query_store = first.store;
            }
            let seq = AtomicU64::new(0);
            let tail = SharedTail::new(|| async {
                let state = self.views.tail_state(&reader, &plan).await?;
                seq.store(state.last_seq, Ordering::Relaxed);
                Ok(state.layer.clone())
            });
            let outcome = if request.top_k == 0 && !request.has_eligible_facets() {
                tail.get().await.map(|_| Gathered::default())
            } else {
                self.hybrid_rounds(request, now, &plan.manifest, &tail, &budget, tracings)
                    .await
            };
            match outcome {
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempt += 1;
                }
                done => {
                    return Ok((
                        done?,
                        Snapshot {
                            generation: plan.manifest.generation,
                            seq: seq.load(Ordering::Relaxed),
                        },
                        attempt,
                    ));
                }
            }
        }
    }

    /// The attempt's rounds, and beside them the one pass over every eligible
    /// record when a facet asks for it, on the same manifest, tail and
    /// budget. The pass runs once per attempt, never once per round.
    async fn hybrid_rounds<F, Fut>(
        &self,
        request: &SearchRequest,
        now: i64,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Gathered>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let gather = async {
            if request.top_k == 0 {
                return Ok(Gathered::default());
            }
            self.gather_rounds(request, now, manifest, tail, budget, tracings)
                .await
        };
        let (mut gathered, eligible) = futures::try_join!(
            gather,
            self.eligible_facets(request, manifest, tail, budget)
        )?;
        gathered.eligible = eligible;
        Ok(gathered)
    }

    /// Count every live record that passes the request's filter into each
    /// `Eligible` facet: the scan merge at the attempt's snapshot, reading no
    /// vector, charged to the request's one budget. The read cost grows with
    /// the namespace, since there is no attribute-index shortcut.
    async fn eligible_facets<F, Fut>(
        &self,
        request: &SearchRequest,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
    ) -> Result<Option<facet::Eligible>>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let specs: Vec<&FacetSpec> = request
            .facets
            .iter()
            .filter(|facet| facet.scope == FacetScope::Eligible)
            .collect();
        if specs.is_empty() {
            return Ok(None);
        }
        let everything = Predicate::And(Vec::new());
        let fields: Vec<String> = specs.iter().map(|spec| spec.field.clone()).collect();
        let decoded = self.decoded();
        let scan = filter::Scan {
            store: &*self.query_store,
            namespace: &self.id,
            dim: self.schema.dim,
            predicate: request.filter.as_ref().unwrap_or(&everything),
            limit: usize::MAX,
            after: None,
            budget,
            policy: &self.read_policy,
            attr_indexes: &manifest.attr_indexes,
            attrs: &self.schema.attrs,
            decoded: decoded.as_ref(),
            project: Some(&fields),
        };
        let mut counters: Vec<Counter<'_>> = specs.into_iter().map(Counter::new).collect();
        let counted = filter::count(&scan, manifest, tail.get(), |attrs| {
            counters.iter_mut().for_each(|counter| counter.add(attrs));
        })
        .await?;
        Ok(Some(facet::Eligible {
            results: counters.into_iter().map(Counter::finish).collect(),
            live: counted.live,
            in_scope: counted.eligible,
        }))
    }

    /// The attempt's rounds: the sources and pins once, and when the
    /// diversity stage leaves the page short and a source could say more, again
    /// at twice the depth, on the same manifest, tail and budget. The lists
    /// come back from the last round, so the result is the request at that
    /// depth.
    async fn gather_rounds<F, Fut>(
        &self,
        request: &SearchRequest,
        now: i64,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Gathered>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        // One scope per capped source, kept across rounds: a source's
        // `max_bytes` is for the whole request, not for each round.
        let scopes: Vec<Option<ReadBudget>> = request
            .sources
            .iter()
            .map(|source| source.max_bytes().map(|cap| budget.scoped(cap)))
            .collect();
        // A graph source's seeds and walk depend on the attempt's state only,
        // so a later round reuses the first one's.
        let walks: Vec<WalkMemo> = request
            .sources
            .iter()
            .map(|_| WalkMemo::default())
            .collect();
        let mut round = 0u32;
        loop {
            if round > 0 {
                tracings.into_iter().flatten().for_each(|t| t.paths.reset());
            }
            let deeper = request.at_round(round);
            let mut gathered = self
                .hybrid_once(&deeper, manifest, tail, budget, (&scopes, &walks), tracings)
                .await?;
            gathered.rounds = round;
            let Some(diversity) = &request.diversity else {
                return self
                    .attach_context(request, now, manifest, tail, budget, tracings, gathered)
                    .await;
            };
            if request.top_k == 0 {
                return Ok(gathered);
            }
            let finished = self
                .finish_attempt(request, now, &gathered, manifest, tail, budget, tracings)
                .await?;
            // `None` goes on to another round, `Some` stops with that bound.
            let stop = if finished.hits.len() >= request.top_k {
                Some(None)
            } else {
                // A source whose list is shorter than its depth has said
                // everything it has, and one whose last row is already past
                // its own threshold cannot pass it deeper down.
                let open: Vec<usize> = (0..request.sources.len())
                    .filter(|&at| {
                        gathered.lists[at].hits.len() >= request.depth_in_round(at, round)
                            && !gathered.lists[at].truncated
                            && !request.sources[at].past_threshold(&gathered.lists[at])
                    })
                    .collect();
                let grows = open.iter().any(|&at| {
                    request.depth_in_round(at, round + 1) > request.depth_in_round(at, round)
                });
                if open.is_empty() {
                    Some(None)
                } else if round as usize >= diversity.expansion.max_rounds {
                    Some(Some(Bound::Rounds))
                } else if !grows {
                    Some(Some(Bound::Candidates))
                } else {
                    None
                }
            };
            if let Some(bound) = stop {
                gathered.bound = bound;
                gathered.finished = Some(finished);
                return self
                    .attach_context(request, now, manifest, tail, budget, tracings, gathered)
                    .await;
            }
            round += 1;
        }
    }

    /// One attempt: every source at once against `manifest` and the one
    /// folded `tail`, charging one `budget`.
    async fn hybrid_once<F, Fut>(
        &self,
        request: &SearchRequest,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        (scopes, walks): (&[Option<ReadBudget>], &[WalkMemo]),
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Gathered>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let lists = async {
            if request.exhaustive {
                return self
                    .exhaustive_lists(request, manifest, tail, budget, tracings)
                    .await;
            }
            // Sources run together, except a graph source whose seeds come
            // from another: it waits for that source's list.
            let waits = |at: usize| request.waits_on(at).is_some();
            let ready =
                futures::future::try_join_all((0..request.sources.len()).map(|at| async move {
                    if waits(at) {
                        return Ok::<_, ItzmaError>(None);
                    }
                    self.source_once(
                        request,
                        at,
                        manifest,
                        tail.get(),
                        scopes[at].as_ref().unwrap_or(budget),
                        tracings.map(|t| &t[at]),
                        &walks[at],
                        None,
                    )
                    .await
                    .map(Some)
                }))
                .await?;
            let mut lists = ready;
            for at in 0..request.sources.len() {
                if let Some(from) = request.waits_on(at) {
                    let seeds = seeds_from_list(request, at, lists[from].as_ref());
                    lists[at] = Some(
                        self.source_once(
                            request,
                            at,
                            manifest,
                            tail.get(),
                            scopes[at].as_ref().unwrap_or(budget),
                            tracings.map(|t| &t[at]),
                            &walks[at],
                            Some(&seeds),
                        )
                        .await?,
                    );
                }
            }
            Ok(lists.into_iter().flatten().collect())
        };
        let pins = self.pins_once(
            request,
            manifest,
            tail,
            budget,
            tracings.and_then(<[Tracing<'_>]>::first),
        );
        let (lists, pins) = futures::try_join!(lists, pins)?;
        let vectors = match &request.diversity {
            Some(diversity) if diversity::needs_vectors(diversity) => {
                self.candidate_vectors(
                    &lists,
                    &pins,
                    manifest,
                    tail,
                    budget,
                    tracings.and_then(<[Tracing<'_>]>::first),
                )
                .await?
            }
            _ => HashMap::new(),
        };
        Ok(Gathered {
            lists,
            pins,
            vectors,
            ..Gathered::default()
        })
    }

    /// Build the request's context from the page, if it asked for one, on the
    /// attempt's own manifest and tail and its one budget. The page
    /// is ranked here when expansion did not already do it, so the context is
    /// built around exactly the hits the response returns.
    #[allow(clippy::too_many_arguments)] // the attempt's manifest, tail, budget and tracing
    async fn attach_context<F, Fut>(
        &self,
        request: &SearchRequest,
        now: i64,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
        mut gathered: Gathered,
    ) -> Result<Gathered>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let assembly = request.assembly.as_ref();
        if (assembly.is_none() && request.rerank.is_none()) || request.top_k == 0 {
            return Ok(gathered);
        }
        let finished = match gathered.finished.take() {
            Some(finished) => finished,
            None => {
                self.finish_attempt(request, now, &gathered, manifest, tail, budget, tracings)
                    .await?
            }
        };
        if let Some(assembly) = assembly {
            let built = self
                .context_once(
                    request,
                    assembly,
                    finished.hits.get(request.skip..).unwrap_or_default(),
                    manifest,
                    tail,
                    budget,
                    tracings.and_then(<[Tracing<'_>]>::first),
                )
                .await?;
            gathered.context = Some(built);
        }
        gathered.finished = Some(finished);
        Ok(gathered)
    }

    /// [`finish::finish`] with the request's model in the middle: rank, hand
    /// the top of the boosted order to the model, apply what it returned, then
    /// place pins and the page. It runs on the attempt's own manifest and tail
    /// so a projected attribute or payload is read from the same snapshot, and
    /// its payload bytes are charged to the attempt's one budget. A request
    /// with no model is [`finish::finish`] unchanged.
    #[allow(clippy::too_many_arguments)] // the attempt's manifest, tail, budget and tracing
    async fn finish_attempt<F, Fut>(
        &self,
        request: &SearchRequest,
        now: i64,
        gathered: &Gathered,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Finished>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let metric = self.schema.metric;
        let Some((spec, model)) = request
            .rerank
            .as_ref()
            .and_then(|spec| spec.handle().map(|model| (spec, model)))
            .filter(|_| request.top_k > 0)
        else {
            return Ok(finish::finish(request, metric, now, gathered));
        };
        let mut staged = finish::rank_stage(request, metric, now, gathered, true);
        let window = spec.window.min(staged.ranked.hits.len());
        if let Some(geo) = &request.geo_distance {
            staged
                .ranked
                .hits
                .iter_mut()
                .take(window)
                .for_each(|hit| hit.measure(geo));
        }
        let planned = rerank::plan_batch(&staged.ranked, model.features(), &request.boosts, window);
        let hits = &staged.ranked.hits[..planned.window];
        let attrs = (!spec.attrs.is_empty()).then(|| rerank::project_attrs(hits, &spec.attrs));
        let payloads = if spec.payloads {
            let options = GetOptions {
                attrs: AttrColumns::None,
                vectors: false,
                payload: true,
                ..GetOptions::default()
            };
            let decoded = self.decoded();
            let open = get::GetOpen {
                store: tracings
                    .and_then(<[Tracing<'_>]>::first)
                    .map_or(&*self.query_store, |t| t.store),
                namespace: &self.id,
                dim: self.schema.dim,
                budget,
                policy: &self.read_policy,
                decoded: decoded.as_ref(),
                options: &options,
            };
            let ids: BTreeSet<String> = planned.ids.iter().cloned().collect();
            let mut found =
                get::run_wanted(&open, manifest, tail.get(), &get::Wanted::Ids(&ids)).await?;
            Some(
                planned
                    .ids
                    .iter()
                    .map(|id| match found.remove(id) {
                        Some(get::Found::Doc(record)) => record.payload,
                        _ => None,
                    })
                    .collect(),
            )
        } else {
            None
        };
        let batch = RerankBatch {
            query: rerank::query_of(request, now, spec.query_text.as_deref()),
            ids: planned.ids,
            features: planned.features,
            attrs,
            payloads,
        };
        let matrix = tracings.is_some().then(|| trace::RerankMatrix {
            features: model.features().iter().map(ToString::to_string).collect(),
            ids: batch.ids.clone(),
            values: (0..batch.features.rows())
                .map(|row| batch.features.row(row).unwrap_or_default().to_vec())
                .collect(),
        });
        let answer = model.rerank(&batch).await;
        let (report, failure) = rerank::settle(
            &mut staged.ranked,
            model.name(),
            planned.window,
            spec.window,
            answer,
            spec.on_error,
        )?;
        staged.rank_trace.rerank = Some(trace::RerankRecord {
            scored: report.scored as u64,
            failure,
            matrix,
        });
        let mut finished = finish::place_stage(request, metric, now, gathered, staged);
        finished.rerank = Some(report);
        Ok(finished)
    }

    /// The context around `hits`: group by parent, expand, fetch what the
    /// windows want in one planned read, keep what the request's filter lets
    /// through, fill the budget, cut the windows and attach the parents.
    #[allow(clippy::too_many_arguments)] // the attempt's manifest, tail, budget and tracing
    async fn context_once<F, Fut>(
        &self,
        request: &SearchRequest,
        assembly: &ContextAssembly,
        hits: &[SearchHit],
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
    ) -> Result<context::Built>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let chunks = self.schema.chunks.as_ref();
        let page: Vec<context::PageHit> = hits
            .iter()
            .enumerate()
            .map(|(at, hit)| context::PageHit {
                id: hit.id.clone(),
                rank: at as u32 + 1,
                score: hit.score.unwrap_or(0.0),
            })
            .collect();
        let plan = context::plan(&page, chunks, assembly.window);
        let matched: HashSet<&str> = plan
            .parents
            .iter()
            .flat_map(|parent| parent.matched.values().map(|(id, _)| id.as_str()))
            .collect();
        let same_parents: BTreeSet<String> = if assembly.parents == ParentSource::SameNamespace {
            plan.parents
                .iter()
                .filter(|parent| parent.chunked)
                .map(|parent| parent.parent_id.clone())
                .collect()
        } else {
            BTreeSet::new()
        };
        // Everything this namespace holds that the context needs, read once:
        // the page's own chunks, their neighbours and the parents' records.
        let mut ids: BTreeSet<String> = context::wanted_ids(&plan, chunks).into_iter().collect();
        ids.extend(matched.iter().map(|id| (*id).to_owned()));
        ids.extend(same_parents.iter().cloned());
        let limits = assembly
            .budget
            .as_ref()
            .map(Budget::limits)
            .unwrap_or_default();
        let units_field = assembly
            .budget
            .as_ref()
            .and_then(|budget| budget.max_units.as_ref())
            .map(|units| units.field.as_str());
        // Attributes are read in full when the filter or the unit budget
        // needs them, whatever the response carries; payload bytes when they
        // are returned or counted.
        let need_attrs = request.filter.is_some()
            || units_field.is_some()
            || assembly.hydrate.attrs != AttrColumns::None;
        let options = GetOptions {
            attrs: if need_attrs {
                AttrColumns::All
            } else {
                AttrColumns::None
            },
            vectors: assembly.hydrate.vectors,
            payload: assembly.hydrate.payload || limits.bytes.is_some(),
            ..GetOptions::default()
        };
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: tracing.map_or(&*self.query_store, |t| t.store),
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let found = get::run_wanted(&open, manifest, tail.get(), &get::Wanted::Ids(&ids)).await?;
        let passes = |attrs: Option<&serde_json::Value>| {
            request
                .filter
                .as_ref()
                .is_none_or(|filter| filter.matches(attrs))
        };
        let mut fetched: HashMap<String, context::Fetched> = HashMap::new();
        let mut same_records: HashMap<String, Record> = HashMap::new();
        for (id, found) in found {
            match found {
                get::Found::Missing => {
                    fetched.insert(id, context::Fetched::Missing);
                }
                get::Found::Doc(record) => {
                    let is_match = matched.contains(id.as_str());
                    // A record can be both: a hit that is the parent of
                    // another hit's chunks is its own context and their
                    // parent record.
                    if same_parents.contains(&id) && passes(record.attrs.as_ref()) {
                        same_records.insert(
                            id.clone(),
                            context::parent_record(record.clone(), &assembly.hydrate),
                        );
                    }
                    if is_match {
                        // A hit is eligible by construction.
                        fetched.insert(
                            id,
                            context::Fetched::Admitted(context::chunk_info(
                                record,
                                &assembly.hydrate,
                                units_field,
                            )),
                        );
                    } else {
                        // A neighbour has to pass the filter. A record that is
                        // only a parent is never looked up as a chunk, so its
                        // entry here costs nothing.
                        let entry = if passes(record.attrs.as_ref()) {
                            context::Fetched::Admitted(context::chunk_info(
                                record,
                                &assembly.hydrate,
                                units_field,
                            ))
                        } else {
                            context::Fetched::Restricted
                        };
                        fetched.insert(id, entry);
                    }
                }
            }
        }
        let assembled = context::assemble(&plan, chunks, &fetched, limits);

        let mut parent_snapshot = None;
        let mut other_records: HashMap<String, Record> = HashMap::new();
        if assembly.parents == ParentSource::Namespace {
            if let Some(handle) = &assembly.parent_namespace {
                let wanted: Vec<&str> = assembled
                    .parents
                    .iter()
                    .filter(|parent| parent.chunked)
                    .map(|parent| parent.parent_id.as_str())
                    .collect();
                if !wanted.is_empty() {
                    // Its own handle's read budget bounds the read.
                    let options = GetOptions {
                        attrs: AttrColumns::All,
                        vectors: assembly.hydrate.vectors,
                        payload: assembly.hydrate.payload,
                        ..GetOptions::default()
                    };
                    let got = handle.0.get(&wanted, &options).await?;
                    parent_snapshot = Some(got.snapshot);
                    other_records = got
                        .records
                        .into_iter()
                        .filter(|record| passes(record.attrs.as_ref()))
                        .map(|record| {
                            (
                                record.id.clone(),
                                context::parent_record(record, &assembly.hydrate),
                            )
                        })
                        .collect();
                }
            }
        }
        let parents = assembled
            .parents
            .into_iter()
            .map(|parent| {
                let record = if parent.chunked {
                    same_records
                        .remove(&parent.parent_id)
                        .or_else(|| other_records.remove(&parent.parent_id))
                } else {
                    None
                };
                ParentContext {
                    parent_id: parent.parent_id,
                    parent: record,
                    best_rank: parent.best_rank,
                    windows: parent.windows,
                }
            })
            .collect();
        Ok(context::Built {
            parents,
            parent_snapshot,
            placed: assembled.placed,
            dropped: assembled.dropped,
        })
    }

    /// The exact vectors of every record the lists and pins hold, read once
    /// on the attempt's manifest and tail (MMR and near-duplicates compare
    /// them; a sparse or lookup candidate has none from its source).
    async fn candidate_vectors<F, Fut>(
        &self,
        lists: &[SourceList],
        pins: &Pinned,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
    ) -> Result<HashMap<String, Vec<f32>>>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let wanted: BTreeSet<String> = lists
            .iter()
            .flat_map(|list| list.hits.iter().map(|hit| hit.id.clone()))
            .chain(pins.found.iter().map(|hit| hit.id.clone()))
            .collect();
        if wanted.is_empty() {
            return Ok(HashMap::new());
        }
        let options = GetOptions {
            attrs: crate::scan::AttrColumns::None,
            vectors: true,
            ..GetOptions::default()
        };
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: tracing.map_or(&*self.query_store, |t| t.store),
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let found =
            get::run_wanted(&open, manifest, tail.get(), &get::Wanted::Ids(&wanted)).await?;
        Ok(found
            .into_iter()
            .filter_map(|(id, found)| match found {
                get::Found::Doc(record) => record.vector.map(|vector| (id, vector)),
                get::Found::Missing => None,
            })
            .collect())
    }

    /// The records the request's pins name, on the attempt's manifest and
    /// tail: each eligible one once, in pin order (a lookup's in value
    /// order, then id), the filter applied like to any source. Nothing is
    /// read for a page of no hits.
    async fn pins_once<F, Fut>(
        &self,
        request: &SearchRequest,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
    ) -> Result<Pinned>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let mut pinned = Pinned::default();
        if request.pins.is_empty() {
            return Ok(pinned);
        }
        let options = GetOptions::default();
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: tracing.map_or(&*self.query_store, |t| t.store),
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        // Ids already placed or refused, and lookup values already missed:
        // a value is not an id, so they are kept apart.
        let mut named = BTreeSet::new();
        let mut missed = BTreeSet::new();
        for pin in &request.pins {
            let (records, missing) = match pin {
                Pin::Ids(ids) => {
                    let wanted: BTreeSet<String> = ids.iter().cloned().collect();
                    let mut found =
                        get::run_wanted(&open, manifest, tail.get(), &get::Wanted::Ids(&wanted))
                            .await?;
                    let mut records = Vec::new();
                    let mut missing = Vec::new();
                    for id in ids {
                        match found.get(id) {
                            Some(get::Found::Doc(_)) => {
                                if let Some(get::Found::Doc(record)) = found.remove(id) {
                                    records.push(record);
                                }
                            }
                            // Named twice: the first mention took it.
                            None => {}
                            Some(get::Found::Missing) => missing.push(id.clone()),
                        }
                    }
                    (records, missing)
                }
                Pin::Lookup { field, values } => {
                    let values: Vec<&str> = values.iter().map(String::as_str).collect();
                    let found = get::run_wanted(
                        &open,
                        manifest,
                        tail.get(),
                        &get::Wanted::Lookup {
                            field,
                            values: &values,
                        },
                    )
                    .await?;
                    get::lookup_answer(found, field, &values, &crate::scan::AttrColumns::All)
                }
            };
            for id in missing {
                let seen = match pin {
                    Pin::Ids(_) => named.insert(id.clone()),
                    Pin::Lookup { .. } => missed.insert(id.clone()),
                };
                if seen {
                    pinned.missing.push(id);
                }
            }
            for record in records {
                if !named.insert(record.id.clone()) {
                    continue;
                }
                let eligible = request
                    .filter
                    .as_ref()
                    .is_none_or(|p| p.matches(record.attrs.as_ref()));
                if eligible {
                    pinned.found.push(ListedHit {
                        id: record.id,
                        raw: None,
                        attrs: record.attrs,
                    });
                } else {
                    pinned.ineligible.push(record.id);
                }
            }
        }
        Ok(pinned)
    }

    /// Source `at` of `request`: its best `source_depth` eligible records,
    /// ranked by exact score.
    #[allow(clippy::too_many_arguments)]
    async fn source_once(
        &self,
        request: &SearchRequest,
        at: usize,
        manifest: &Manifest,
        tail: impl Future<Output = Result<Arc<Layer>>>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
        walk: &WalkMemo,
        seeds: Option<&[String]>,
    ) -> Result<SourceList> {
        let read = SearchRead {
            manifest,
            budget,
            store: tracing.map_or(&*self.query_store, |trace| trace.store),
            recorder: tracing.map(|trace| trace.recorder),
        };
        match &request.sources[at] {
            SourceSpec::Graph(graph) => {
                self.graph_once(request, at, graph, &read, tail, tracing, (walk, seeds))
                    .await
            }
            SourceSpec::Dense(dense) => {
                let depth = request.depth_of(at);
                let options = QueryOptions::default()
                    .rerank(dense.rerank)
                    .nprobe(dense.nprobe)
                    .exact(dense.exact)
                    .filter(request.filter.clone());
                let hits = self
                    .query_once(None, &dense.vector, depth, &options, &read, tail)
                    .await?;
                Ok(SourceList {
                    graph: None,
                    kind: SourceKind::Dense,
                    truncated: budget.truncated(),
                    hits: hits
                        .into_iter()
                        .map(|hit| ListedHit {
                            id: hit.id,
                            raw: Some(hit.distance),
                            attrs: hit.attrs,
                        })
                        .collect(),
                })
            }
            SourceSpec::Named(named) => {
                let depth = request.depth_of(at);
                let options = QueryOptions::default()
                    .rerank(named.rerank)
                    .nprobe(named.nprobe)
                    .exact(named.exact)
                    .filter(request.filter.clone());
                let field = self.vector_field(&named.field)?;
                let hits = self
                    .query_once(
                        Some((named.field.as_str(), field)),
                        &named.vector,
                        depth,
                        &options,
                        &read,
                        tail,
                    )
                    .await?;
                Ok(SourceList {
                    graph: None,
                    kind: SourceKind::Dense,
                    truncated: budget.truncated(),
                    hits: hits
                        .into_iter()
                        .map(|hit| ListedHit {
                            id: hit.id,
                            raw: Some(hit.distance),
                            attrs: hit.attrs,
                        })
                        .collect(),
                })
            }
            SourceSpec::Sparse(sparse) => {
                let depth = request.depth_of(at);
                let options = SparseQueryOptions::default().filter(request.filter.clone());
                let hits = self
                    .sparse_once(&sparse.vector, depth, &options, &read, tail)
                    .await?;
                Ok(SourceList {
                    graph: None,
                    kind: SourceKind::Sparse,
                    truncated: budget.truncated(),
                    // The engine's distance is the negated dot product.
                    hits: hits
                        .into_iter()
                        .map(|hit| ListedHit {
                            id: hit.id,
                            raw: Some(-hit.distance),
                            attrs: hit.attrs,
                        })
                        .collect(),
                })
            }
            SourceSpec::Similar(similar) => {
                self.similar_once(request, at, similar, &read, tail).await
            }
            SourceSpec::GeoNearest(nearest) => {
                let depth = request.depth_of(at);
                let hits = self
                    .nearest_once(nearest, depth, request, &read, tail)
                    .await?;
                Ok(SourceList {
                    graph: None,
                    kind: SourceKind::Dense,
                    truncated: false,
                    hits,
                })
            }
            SourceSpec::Lookup(lookup) => self.lookup_once(request, at, lookup, &read, tail).await,
        }
    }

    /// A similar source's seed vector as of `read`'s manifest and `tail`: the
    /// default vector, or the named `field`'s. `None` when the seed is
    /// missing, fails the request's filter or has no such vector.
    async fn seed_vector(
        &self,
        request: &SearchRequest,
        similar: &crate::retrieval::SimilarSource,
        field: Option<(&str, crate::document::VectorField)>,
        read: &SearchRead<'_>,
        tail: &Arc<Layer>,
    ) -> Result<Option<Vec<f32>>> {
        let options = GetOptions {
            vectors: field.is_none(),
            named: field.map(|(name, f)| (name.to_owned(), f.dim)),
            ..GetOptions::default()
        };
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: read.store,
            namespace: &self.id,
            dim: self.schema.dim,
            budget: read.budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let ids = BTreeSet::from([similar.id.clone()]);
        let mut found = get::run_wanted(
            &open,
            read.manifest,
            std::future::ready(Ok(tail.clone())),
            &get::Wanted::Ids(&ids),
        )
        .await?;
        Ok(match found.remove(&similar.id) {
            Some(get::Found::Doc(seed))
                if request
                    .filter
                    .as_ref()
                    .is_none_or(|p| p.matches(seed.attrs.as_ref())) =>
            {
                if field.is_some() {
                    seed.named
                } else {
                    seed.vector
                }
            }
            _ => None,
        })
    }

    /// A similar source's records against `manifest` and `tail`: the seed's
    /// vector read there, then its nearest eligible neighbours with the seed
    /// left out. The engine is asked for one more than `depth`, so dropping
    /// the seed still leaves `depth` others.
    async fn similar_once(
        &self,
        request: &SearchRequest,
        at: usize,
        similar: &crate::retrieval::SimilarSource,
        read: &SearchRead<'_>,
        tail: impl Future<Output = Result<Arc<Layer>>>,
    ) -> Result<SourceList> {
        let depth = request.depth_of(at);
        let field = match &similar.field {
            Some(name) => Some((name.as_str(), self.vector_field(name)?)),
            None => None,
        };
        let tail = tail.await?;
        let Some(vector) = self
            .seed_vector(request, similar, field, read, &tail)
            .await?
        else {
            if let Some(recorder) = read.recorder {
                recorder.begin(
                    vec![crate::retrieval::SourceLabel::Seed {
                        id: similar.id.clone(),
                    }],
                    false,
                );
                recorder.stop(0, crate::retrieval::SourceStop::SeedMissing);
            }
            return Ok(SourceList {
                graph: None,
                kind: SourceKind::Dense,
                truncated: read.budget.truncated(),
                hits: Vec::new(),
            });
        };
        let options = QueryOptions::default()
            .rerank(similar.rerank)
            .nprobe(similar.nprobe)
            .exact(similar.exact)
            .filter(request.filter.clone());
        let hits = self
            .query_once(
                field,
                &vector,
                depth.saturating_add(1),
                &options,
                read,
                std::future::ready(Ok(tail)),
            )
            .await?;
        Ok(SourceList {
            graph: None,
            kind: SourceKind::Dense,
            truncated: read.budget.truncated(),
            hits: hits
                .into_iter()
                .filter(|hit| hit.id != similar.id)
                .take(depth)
                .map(|hit| ListedHit {
                    id: hit.id,
                    raw: Some(hit.distance),
                    attrs: hit.attrs,
                })
                .collect(),
        })
    }

    /// A graph source's records against `read`'s manifest and `tail`: the
    /// seeds, a walk over the edges namespace on one state of its own, and
    /// then the one dense engine over the records that name what the walk
    /// reached, under the request's own filter.
    #[allow(clippy::too_many_arguments)]
    async fn graph_once(
        &self,
        request: &SearchRequest,
        at: usize,
        graph: &crate::retrieval::GraphSource,
        read: &SearchRead<'_>,
        tail: impl Future<Output = Result<Arc<Layer>>>,
        tracing: Option<&Tracing<'_>>,
        (memo, given): (&WalkMemo, Option<&[String]>),
    ) -> Result<SourceList> {
        let depth = request.depth_of(at);
        let kept = memo
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        // A later round reuses the walk unless another source's deeper list
        // changed the seeds.
        let (walked, run) = match kept {
            Some((seeds, walked, run)) if seeds.as_deref() == given => (walked, run),
            _ => {
                let done = self
                    .graph_walk(graph, read.budget, (tracing.is_some(), false), given)
                    .await?;
                *memo.0.lock().unwrap_or_else(PoisonError::into_inner) =
                    Some((given.map(<[String]>::to_vec), done.0.clone(), done.1));
                done
            }
        };
        let run = Some(run);
        if walked.visited.is_empty() {
            return Ok(SourceList {
                kind: SourceKind::Dense,
                truncated: false,
                graph: run,
                hits: Vec::new(),
            });
        }
        let options = QueryOptions::default()
            .rerank(graph.rerank)
            .nprobe(graph.nprobe)
            .filter(Some(reached_filter(request, graph, &walked)));
        let hits = self
            .query_once(None, &graph.vector, depth, &options, read, tail)
            .await?;
        Ok(SourceList {
            kind: SourceKind::Dense,
            truncated: read.budget.truncated(),
            graph: run,
            hits: hits
                .into_iter()
                .map(|hit| ListedHit {
                    id: hit.id,
                    raw: Some(hit.distance),
                    attrs: hit.attrs,
                })
                .collect(),
        })
    }

    /// A graph source's seeds and walk: the seeds as the request names them
    /// or as the entities namespace ranks them, then the walk over the edges
    /// on one state of their own.
    async fn graph_walk(
        &self,
        graph: &crate::retrieval::GraphSource,
        budget: &ReadBudget,
        (traced, scan): (bool, bool),
        given: Option<&[String]>,
    ) -> Result<(
        crate::retrieval::graph::Walked,
        crate::retrieval::GraphTrace,
    )> {
        use crate::retrieval::Seeds;
        let Some(edges) = graph.edges.namespace.as_ref() else {
            return Err(ItzmaError::InvalidQuery(
                "a graph source needs an edges namespace handle",
            ));
        };
        let seeds: Vec<String> = match &graph.seeds {
            Seeds::Ids(ids) => ids.clone(),
            Seeds::FromSource { .. } => {
                given
                    .map(<[String]>::to_vec)
                    .ok_or(ItzmaError::InvalidQuery(
                        "a graph source's seeds wait for another source",
                    ))?
            }
            Seeds::Nearest { k } => {
                let Some(entities) = graph.entities.as_ref() else {
                    return Err(ItzmaError::InvalidQuery(
                        "nearest seeds need an entities namespace handle",
                    ));
                };
                entities
                    .0
                    .query_with(&graph.vector, *k, &QueryOptions::default().exact(scan))
                    .await?
                    .into_iter()
                    .map(|hit| hit.id)
                    .collect()
            }
        };
        // The walk reads the edges namespace's store, not the chunks', so a
        // traced request counts it on a store of its own.
        let counted = traced.then(|| Counted::over(&edges.0.query_store));
        let walked = edges
            .0
            .walk_edges(graph, &seeds, budget, counted.as_ref(), scan)
            .await?;
        let (requests, bytes) = counted
            .as_ref()
            .map_or((0, 0), |counted| counted.paths.under(""));
        let run = crate::retrieval::GraphTrace {
            hops: walked.hops,
            edges_read: walked.edges_read as u64,
            cut: walked.cut as u64,
            snapshot: walked.snapshot,
            requests,
            bytes,
        };
        Ok((walked, run))
    }

    /// The entities `graph`'s walk reaches from `seeds` over this namespace's
    /// edge records, on one state of it. A stale read replans this walk alone;
    /// the state it ended on is in the answer. A cursor page that finds the
    /// edges at another state than its first page did is
    /// [`CursorExpired`](ItzmaError::CursorExpired): there is no history to
    /// read the old state back from.
    async fn walk_edges(
        &self,
        graph: &crate::retrieval::GraphSource,
        seeds: &[String],
        budget: &ReadBudget,
        counted: Option<&Counted>,
        scan: bool,
    ) -> Result<crate::retrieval::graph::Walked> {
        let store: &dyn ObjectStore = counted.map_or(&*self.query_store, |c| &*c.store);
        let mut plan = self.views.plan(&self.reader(budget)).await?;
        let mut attempts = 1;
        loop {
            if let Some(counted) = counted {
                counted.paths.reset();
            }
            let mut reader = self.reader(budget);
            reader.query_store = store;
            let seq = AtomicU64::new(0);
            let tail = SharedTail::new(|| async {
                let state = self.views.tail_state(&reader, &plan).await?;
                seq.store(state.last_seq, Ordering::Relaxed);
                Ok::<_, ItzmaError>(state.layer.clone())
            });
            match self
                .walk_state(graph, seeds, &plan.manifest, &tail, budget, (store, scan))
                .await
            {
                Err(err) if is_stale_read(&err) && attempts < MAX_READ_ATTEMPTS => {
                    plan = self.views.replan(&self.reader(budget), &plan, err).await?;
                    attempts += 1;
                }
                Ok(mut walked) => {
                    walked.snapshot = Snapshot {
                        generation: plan.manifest.generation,
                        seq: seq.load(Ordering::Relaxed),
                    };
                    match graph.edges_at {
                        Some(first) if first != walked.snapshot => {
                            return Err(ItzmaError::CursorExpired {
                                generation: first.generation,
                            });
                        }
                        _ => return Ok(walked),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// One pass of [`walk_edges`](Self::walk_edges) against one manifest and
    /// tail: each hop is a `lookup` on `src` and one on `dst` (one of them
    /// for a direction), run together. Never a `filter`, which reads every id
    /// block of the namespace, except for the exhaustive reference, which
    /// scans on purpose (`scan`).
    async fn walk_state<F, Fut>(
        &self,
        graph: &crate::retrieval::GraphSource,
        seeds: &[String],
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        (store, scan): (&dyn ObjectStore, bool),
    ) -> Result<crate::retrieval::graph::Walked>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        if scan {
            return self
                .scan_walk(graph, seeds, manifest, tail, budget, store)
                .await;
        }
        use crate::retrieval::Direction;
        use crate::retrieval::graph::{EdgeRow, Walked, next_frontier};
        let spec = &graph.edges;
        let options = GetOptions::default().attrs(scan::AttrColumns::All);
        let decoded = self.decoded();
        let open = get::GetOpen {
            store,
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let mut visited: BTreeSet<String> = seeds.iter().cloned().collect();
        let mut frontier: Vec<String> = visited.iter().cloned().collect();
        let (mut edges_read, mut cut, mut hops) = (0, 0, 0);
        for _ in 0..graph.hops {
            if frontier.is_empty() {
                break;
            }
            hops += 1;
            let values: Vec<&str> = frontier.iter().map(String::as_str).collect();
            let outgoing = graph.direction != Direction::In;
            let incoming = graph.direction != Direction::Out;
            let (out, inn) = futures::try_join!(
                self.edge_lookup(&open, manifest, tail, &spec.src, &values, outgoing),
                self.edge_lookup(&open, manifest, tail, &spec.dst, &values, incoming),
            )?;
            // An edge with both ends in the frontier comes back from both.
            let mut rows: BTreeMap<String, EdgeRow> = BTreeMap::new();
            for (id, attrs) in out.into_iter().chain(inn) {
                if spec
                    .filter
                    .as_ref()
                    .is_some_and(|f| !f.matches(Some(&attrs)))
                {
                    continue;
                }
                if let Some(row) = EdgeRow::from_attrs(&attrs, spec) {
                    rows.insert(id, row);
                }
            }
            edges_read += rows.len();
            let rows: Vec<EdgeRow> = rows.into_values().collect();
            let step = next_frontier(
                &rows,
                &frontier,
                &visited,
                graph.direction,
                graph.rel.as_deref(),
                graph.fan_out,
            );
            cut += step.cut;
            visited.extend(step.found.iter().cloned());
            frontier = step.found;
        }
        Ok(Walked {
            visited: visited.into_iter().collect(),
            hops,
            edges_read,
            cut,
            snapshot: Snapshot::default(),
        })
    }

    /// The live edge records holding one of `values` in `field`, as
    /// `(id, attributes)`; none when `wanted` is false.
    async fn edge_lookup<F, Fut>(
        &self,
        open: &get::GetOpen<'_>,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        field: &str,
        values: &[&str],
        wanted: bool,
    ) -> Result<Vec<(String, serde_json::Value)>>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        if !wanted {
            return Ok(Vec::new());
        }
        get::check_lookup(&self.schema.attrs, field, values)?;
        let found = get::run_wanted(
            open,
            manifest,
            tail.get(),
            &get::Wanted::Lookup { field, values },
        )
        .await?;
        let (records, _missing) = get::lookup_answer(found, field, values, &scan::AttrColumns::All);
        Ok(records
            .into_iter()
            .map(|record| (record.id, record.attrs.unwrap_or_default()))
            .collect())
    }

    /// A nearest-first geo source's records against `read`'s manifest and
    /// `tail`: the `depth` eligible records nearest the origin, with their
    /// distance in metres as `raw`.
    async fn nearest_once(
        &self,
        nearest: &crate::retrieval::GeoNearestSource,
        depth: usize,
        request: &SearchRequest,
        read: &SearchRead<'_>,
        tail: impl Future<Output = Result<Arc<Layer>>>,
    ) -> Result<Vec<ListedHit>> {
        let tail = tail.await?;
        let options = GetOptions::default();
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: read.store,
            namespace: &self.id,
            dim: self.schema.dim,
            budget: read.budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let query = crate::retrieval::nearest::Query {
            field: &nearest.field,
            origin: nearest.origin,
            depth,
            filter: request.filter.as_ref(),
        };
        let outcome = crate::retrieval::nearest::run(&open, read.manifest, tail, &query).await?;
        if let Some(recorder) = read.recorder {
            recorder.begin(
                vec![crate::retrieval::SourceLabel::Nearest {
                    field: nearest.field.clone(),
                }],
                false,
            );
            recorder.batch(
                0,
                crate::retrieval::trace::BatchRecord {
                    rows: outcome.rows,
                    rest_lower_bound: None,
                    exhausted: !outcome.pruned,
                },
            );
            recorder.stop(
                0,
                if outcome.pruned {
                    crate::retrieval::SourceStop::Bound
                } else {
                    crate::retrieval::SourceStop::Exhausted
                },
            );
        }
        Ok(outcome
            .hits
            .into_iter()
            .map(|hit| ListedHit {
                id: hit.id,
                // Metres as `f32`: the list's order is by the exact `f64`.
                raw: Some(hit.distance_m as f32),
                attrs: hit.attrs,
            })
            .collect())
    }

    /// A lookup source's records against `manifest` and `tail`: the request's
    /// filter applied, cut at `depth`, in lookup order.
    async fn lookup_once(
        &self,
        request: &SearchRequest,
        at: usize,
        lookup: &crate::retrieval::LookupSource,
        read: &SearchRead<'_>,
        tail: impl Future<Output = Result<Arc<Layer>>>,
    ) -> Result<SourceList> {
        let depth = request.depth_of(at);
        let options = GetOptions::default();
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: read.store,
            namespace: &self.id,
            dim: self.schema.dim,
            budget: read.budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let values: Vec<&str> = lookup.values.iter().map(String::as_str).collect();
        let wanted = get::Wanted::Lookup {
            field: &lookup.field,
            values: &values,
        };
        let found = get::run_wanted(&open, read.manifest, tail, &wanted).await?;
        let (records, _missing) = get::lookup_answer(
            found,
            &lookup.field,
            &values,
            &crate::scan::AttrColumns::All,
        );
        let mut hits = Vec::new();
        let mut rows = Vec::new();
        for record in records {
            if hits.len() >= depth {
                break;
            }
            let eligible = request
                .filter
                .as_ref()
                .is_none_or(|p| p.matches(record.attrs.as_ref()));
            rows.push(crate::retrieval::trace::RowRecord {
                id: record.id.clone(),
                reason: (!eligible).then_some(crate::retrieval::DropReason::Ineligible),
                distance: None,
            });
            if eligible {
                hits.push(ListedHit {
                    id: record.id,
                    raw: None,
                    attrs: record.attrs,
                });
            }
        }
        if let Some(recorder) = read.recorder {
            recorder.begin(
                vec![crate::retrieval::SourceLabel::Lookup {
                    field: lookup.field.clone(),
                }],
                false,
            );
            recorder.batch(
                0,
                crate::retrieval::trace::BatchRecord {
                    rows,
                    rest_lower_bound: None,
                    exhausted: true,
                },
            );
        }
        Ok(SourceList {
            graph: None,
            kind: SourceKind::Lookup,
            truncated: false,
            hits,
        })
    }

    /// The lists of an exhaustive hybrid search against `manifest` and the
    /// one folded `tail`: one pass over the namespace scores every dense and
    /// sparse source, and the lookup sources run on the same state.
    async fn exhaustive_lists<F, Fut>(
        &self,
        request: &SearchRequest,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Vec<SourceList>>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let mut scorers = Vec::new();
        let mut depths = Vec::new();
        for (at, source) in request.sources.iter().enumerate() {
            let (scorer, depth) = match source {
                SourceSpec::Dense(_) => (Some(self.scorer_of(source)?), request.depth_of(at)),
                SourceSpec::Sparse(_) => (Some(self.scorer_of(source)?), request.depth_of(at)),
                SourceSpec::Lookup(_) => (None, 0),
                SourceSpec::Named(_) | SourceSpec::Similar(_) => (Some(self.scorer_of(source)?), 0),
                SourceSpec::GeoNearest(_) => (Some(self.scorer_of(source)?), request.depth_of(at)),
                // A graph source scans on its own, in `graph_exhaustive`.
                SourceSpec::Graph(_) => (None, 0),
            };
            if let Some(scorer) = scorer {
                scorers.push(scorer);
                depths.push(depth);
            }
        }
        let with_sparse = scorers
            .iter()
            .any(|scorer| matches!(**scorer, exhaustive::Scorer::Sparse(_)));
        // Every scorer shares one pass, so one recorder: the first scorer
        // source's tracing is the pass's.
        let pass_tracing = tracings.and_then(|t| {
            request
                .sources
                .iter()
                .position(|source| !matches!(source, SourceSpec::Lookup(_) | SourceSpec::Graph(_)))
                .map(|at| &t[at])
        });
        let open = self.exhaustive_open(manifest, budget, with_sparse, pass_tracing);
        let passes = async {
            if scorers.is_empty() {
                return Ok(Vec::new());
            }
            exhaustive::run(
                &open,
                manifest,
                tail.get(),
                request.filter.clone(),
                &scorers,
                &depths,
                pass_tracing.map(|t| t.recorder),
            )
            .await
        };
        let lookups = futures::future::try_join_all(request.sources.iter().enumerate().map(
            |(at, source)| async move {
                match source {
                    SourceSpec::Lookup(_) => self
                        .source_once(
                            request,
                            at,
                            manifest,
                            tail.get(),
                            budget,
                            tracings.map(|t| &t[at]),
                            &WalkMemo::default(),
                            None,
                        )
                        .await
                        .map(Some),
                    SourceSpec::Graph(graph) if request.waits_on(at).is_none() => self
                        .graph_exhaustive(
                            request,
                            at,
                            graph,
                            manifest,
                            tail.get(),
                            budget,
                            tracings.map(|t| &t[at]),
                            None,
                        )
                        .await
                        .map(Some),
                    _ => Ok(None),
                }
            },
        ));
        let (mut ranked, lookups) = futures::try_join!(passes, lookups)?;
        ranked.reverse();
        let mut lists = Vec::with_capacity(request.sources.len());
        for (source, lookup) in request.sources.iter().zip(lookups) {
            lists.push(match (source, lookup) {
                (_, Some(list)) => list,
                // Answered below, once the source it waits for has its list.
                (SourceSpec::Graph(_), None) => SourceList {
                    kind: SourceKind::Dense,
                    truncated: false,
                    graph: None,
                    hits: Vec::new(),
                },
                (source, None) => {
                    let hits = ranked.pop().unwrap_or_default();
                    let sparse = matches!(source, SourceSpec::Sparse(_));
                    SourceList {
                        graph: None,
                        kind: if sparse {
                            SourceKind::Sparse
                        } else {
                            SourceKind::Dense
                        },
                        truncated: false,
                        hits: hits
                            .into_iter()
                            .map(|hit| ListedHit {
                                id: hit.id,
                                // The scorer's distance: negated for a sparse source.
                                raw: Some(if sparse { -hit.distance } else { hit.distance }),
                                attrs: hit.attrs,
                            })
                            .collect(),
                    }
                }
            });
        }
        for at in 0..request.sources.len() {
            let (Some(from), SourceSpec::Graph(graph)) =
                (request.waits_on(at), &request.sources[at])
            else {
                continue;
            };
            let seeds = seeds_from_list(request, at, lists.get(from));
            lists[at] = self
                .graph_exhaustive(
                    request,
                    at,
                    graph,
                    manifest,
                    tail.get(),
                    budget,
                    tracings.map(|t| &t[at]),
                    Some(&seeds),
                )
                .await?;
        }
        Ok(lists)
    }

    /// What an exhaustive pass reads: every live segment and the tail
    /// through one forward merge, no index and no cache.
    fn exhaustive_open<'a>(
        &'a self,
        manifest: &'a Manifest,
        budget: &'a ReadBudget,
        with_sparse: bool,
        tracing: Option<&'a Tracing<'a>>,
    ) -> scan::merge::Open<'a> {
        scan::merge::Open {
            store: tracing.map_or(&*self.query_store, |t| t.store),
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            attr_indexes: &manifest.attr_indexes,
            attrs: &self.schema.attrs,
            decoded: None,
            predicate: None,
            after: None,
            until: None,
            project: None,
            mode: scan::merge::Mode::Forward {
                window_bytes: scan::merge::window_bytes(
                    self.read_budget,
                    manifest.live_segments.len() + 1,
                ),
            },
            with_sparse,
        }
    }

    /// A graph source as an exhaustive search answers it: the seeds by an
    /// exact scan, the walk by `filter` scans of the edges with arithmetic of
    /// its own (`retrieval::graph_scan`), and every record naming a reached
    /// entity scored with no index. The reference the engine is checked
    /// against.
    #[allow(clippy::too_many_arguments)]
    async fn graph_exhaustive(
        &self,
        request: &SearchRequest,
        at: usize,
        graph: &crate::retrieval::GraphSource,
        manifest: &Manifest,
        tail: impl Future<Output = Result<Arc<Layer>>>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
        given: Option<&[String]>,
    ) -> Result<SourceList> {
        let (walked, run) = self
            .graph_walk(graph, budget, (tracing.is_some(), true), given)
            .await?;
        let run = Some(run);
        let mut hits = Vec::new();
        if !walked.visited.is_empty() {
            let scorer = Arc::new(exhaustive::Scorer::Dense {
                metric: self.schema.metric,
                vector: graph.vector.as_slice().into(),
            });
            let open = self.exhaustive_open(manifest, budget, false, tracing);
            let mut lists = exhaustive::run(
                &open,
                manifest,
                tail,
                Some(reached_filter(request, graph, &walked)),
                std::slice::from_ref(&scorer),
                &[request.depth_of(at)],
                tracing.map(|t| t.recorder),
            )
            .await?;
            hits = lists.pop().unwrap_or_default();
        }
        Ok(SourceList {
            kind: SourceKind::Dense,
            truncated: false,
            graph: run,
            hits: hits
                .into_iter()
                .map(|hit| ListedHit {
                    id: hit.id,
                    raw: Some(hit.distance),
                    attrs: hit.attrs,
                })
                .collect(),
        })
    }

    /// The declared named vector field `name`.
    fn vector_field(&self, name: &str) -> Result<crate::document::VectorField> {
        self.schema
            .vector_fields
            .get(name)
            .copied()
            .ok_or(ItzmaError::InvalidVector("unknown named vector field"))
    }

    /// How an exhaustive search scores a dense or sparse `source`.
    fn scorer_of(&self, source: &SourceSpec) -> Result<Arc<exhaustive::Scorer>> {
        Ok(Arc::new(match source {
            SourceSpec::Dense(dense) => exhaustive::Scorer::Dense {
                metric: self.schema.metric,
                vector: dense.vector.as_slice().into(),
            },
            SourceSpec::Sparse(sparse) => {
                exhaustive::Scorer::Sparse(Arc::new(sparse_query::weights_of(&sparse.vector)))
            }
            // A lookup source is answered, exactly, by `search_lookup` or
            // `lookup_once`, never by a scan.
            SourceSpec::Lookup(_) => {
                return Err(ItzmaError::InvalidQuery(
                    "a lookup source has no exhaustive scan",
                ));
            }
            SourceSpec::Named(_) => {
                return Err(ItzmaError::InvalidQuery(
                    "an exhaustive search of a named vector source is not built yet",
                ));
            }
            SourceSpec::Similar(_) => {
                return Err(ItzmaError::InvalidQuery(
                    "an exhaustive search of a similar source is not built yet",
                ));
            }
            SourceSpec::GeoNearest(nearest) => exhaustive::Scorer::Geo {
                field: nearest.field.clone(),
                origin: nearest.origin,
            },
            SourceSpec::Graph(_) => {
                return Err(ItzmaError::InvalidQuery(
                    "a graph source has no exhaustive scan",
                ));
            }
        }))
    }

    async fn search_once(
        &self,
        request: &SearchRequest,
        source: &SourceSpec,
        read: &SearchRead<'_>,
        tail: impl std::future::Future<Output = Result<Arc<Layer>>>,
    ) -> Result<Vec<Hit>> {
        if request.exhaustive {
            let scorer = Arc::new(match source {
                SourceSpec::Dense(source) => exhaustive::Scorer::Dense {
                    metric: self.schema.metric,
                    vector: source.vector.clone().into(),
                },
                SourceSpec::Sparse(source) => {
                    exhaustive::Scorer::Sparse(Arc::new(sparse_query::weights_of(&source.vector)))
                }
                SourceSpec::Lookup(_) => {
                    return Err(ItzmaError::InvalidQuery("lookup is already exact"));
                }
                SourceSpec::Named(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "an exhaustive search of a named vector source is not built yet",
                    ));
                }
                SourceSpec::Similar(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "an exhaustive search of a similar source is not built yet",
                    ));
                }
                SourceSpec::GeoNearest(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "this source runs through a hybrid search",
                    ));
                }
                SourceSpec::Graph(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "this source runs through a hybrid search",
                    ));
                }
            });
            let open = scan::merge::Open {
                store: read.store,
                namespace: &self.id,
                dim: self.schema.dim,
                budget: read.budget,
                policy: &self.read_policy,
                attr_indexes: &read.manifest.attr_indexes,
                attrs: &self.schema.attrs,
                decoded: None,
                predicate: None,
                after: None,
                until: None,
                project: None,
                mode: scan::merge::Mode::Forward {
                    window_bytes: scan::merge::window_bytes(
                        self.read_budget,
                        read.manifest.live_segments.len() + 1,
                    ),
                },
                with_sparse: matches!(*scorer, exhaustive::Scorer::Sparse(_)),
            };
            return exhaustive::run(
                &open,
                read.manifest,
                tail,
                request.filter.clone(),
                &[scorer],
                &[request.top_k],
                read.recorder,
            )
            .await
            .map(|mut lists| lists.pop().unwrap_or_default());
        }
        match source {
            SourceSpec::Dense(source) => {
                let options = QueryOptions::default()
                    .rerank(source.rerank)
                    .nprobe(source.nprobe)
                    .exact(source.exact)
                    .filter(request.filter.clone());
                self.query_once(None, &source.vector, request.top_k, &options, read, tail)
                    .await
            }
            SourceSpec::Sparse(source) => {
                let options = SparseQueryOptions::default().filter(request.filter.clone());
                self.sparse_once(&source.vector, request.top_k, &options, read, tail)
                    .await
            }
            SourceSpec::Lookup(_)
            | SourceSpec::Named(_)
            | SourceSpec::Similar(_)
            | SourceSpec::GeoNearest(_)
            | SourceSpec::Graph(_) => Err(ItzmaError::InvalidQuery(
                "this source runs through a hybrid search",
            )),
        }
    }

    /// The live records with these ids, newest version first, at one
    /// snapshot.
    ///
    /// Each id is looked up newest source first: the WAL tail, then the live
    /// segments from newest to oldest, through each segment's Bloom filter
    /// and one id block, stopping at the first source that holds it as a
    /// document (returned) or a tombstone (missing). Records come back in the
    /// order asked; an id asked twice comes back twice.
    ///
    /// # Errors
    ///
    /// Before any read: [`ItzmaError::InvalidQuery`] for more than
    /// [`MAX_GET_IDS`](crate::MAX_GET_IDS) ids or for projected fields on a
    /// namespace with no attribute schema, [`ItzmaError::InvalidId`] for an
    /// id a write would refuse, [`ItzmaError::UnknownAttr`] for a projected
    /// field the schema does not declare. Then the read errors of a query.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, GetOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    /// let got = ns.get(&["a", "b"], &GetOptions::default()).await?;
    /// assert_eq!(got.records[0].id, "a");
    /// assert_eq!(got.missing, ["b"]);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get(&self, ids: &[&str], options: &GetOptions) -> Result<GetResult> {
        get::check_ids(ids)?;
        scan::check_projection(&options.attrs, &self.schema.attrs)?;
        let wanted = ids.iter().map(|&id| id.to_owned()).collect::<BTreeSet<_>>();
        let attempt = self
            .get_attempts(&get::Wanted::Ids(&wanted), options, None)
            .await?;
        let mut records = Vec::new();
        let mut missing = Vec::new();
        for &id in ids {
            match attempt.found.get(id) {
                Some(get::Found::Doc(record)) => records.push(record.clone()),
                _ => missing.push(id.to_owned()),
            }
        }
        Ok(GetResult {
            records,
            missing,
            snapshot: attempt.snapshot,
        })
    }

    /// The live records holding one of `values` in `field`, an indexed
    /// `string` or `set<string>` attribute, at one snapshot.
    ///
    /// Exact and byte for byte: case folding and normalization are the
    /// application's, which stores a normalized key beside the display
    /// value. Keys are not unique: every live record holding a value comes
    /// back, ordered by the value's position in `values`, then by id; a
    /// record holding two of the values comes back once, under the first.
    /// The newest version of a record decides, so a key changed by an update
    /// no longer finds the record and a deleted record is never found.
    /// `missing` lists the values that found nothing, as often as they were
    /// asked. No values read no segment and find nothing.
    ///
    /// # Errors
    ///
    /// Before any read: [`ItzmaError::UnknownAttr`] for an undeclared field
    /// or a projected field the schema does not declare,
    /// [`ItzmaError::InvalidQuery`] for a field that is not an indexed
    /// `string` or `set<string>`, or for more than
    /// [`MAX_LOOKUP_VALUES`](crate::MAX_LOOKUP_VALUES) values. Then the read
    /// errors of [`get`](Self::get).
    pub async fn lookup(
        &self,
        field: &str,
        values: &[&str],
        options: &LookupOptions,
    ) -> Result<GetResult> {
        get::check_lookup(&self.schema.attrs, field, values)?;
        scan::check_projection(&options.attrs, &self.schema.attrs)?;
        let (result, _) = self.lookup_attempts(field, values, options, None).await?;
        Ok(result)
    }

    async fn lookup_attempts(
        &self,
        field: &str,
        values: &[&str],
        options: &LookupOptions,
        traced: Option<(&dyn ObjectStore, &PathTally)>,
    ) -> Result<(GetResult, u32)> {
        let full = options.clone().attrs(scan::AttrColumns::All);
        let attempt = self
            .get_attempts(&get::Wanted::Lookup { field, values }, &full, traced)
            .await?;
        let (records, missing) = get::lookup_answer(attempt.found, field, values, &options.attrs);
        Ok((
            GetResult {
                records,
                missing,
                snapshot: attempt.snapshot,
            },
            attempt.attempts,
        ))
    }

    async fn get_attempts(
        &self,
        wanted: &get::Wanted<'_>,
        options: &GetOptions,
        traced: Option<(&dyn ObjectStore, &PathTally)>,
    ) -> Result<GetAttempt> {
        let decoded = self.decoded();
        let store = traced.map_or(&*self.query_store, |(store, _)| store);
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempts = 1;
        loop {
            let mut reader = self.reader(&budget);
            reader.query_store = store;
            if let Some((_, paths)) = traced {
                paths.reset();
            }
            let seq = AtomicU64::new(0);
            let tail = async {
                let state = self.views.tail_state(&reader, &plan).await?;
                seq.store(state.last_seq, Ordering::Relaxed);
                Ok(state.layer.clone())
            };
            let open = get::GetOpen {
                store,
                namespace: &self.id,
                dim: self.schema.dim,
                budget: &budget,
                policy: &self.read_policy,
                decoded: decoded.as_ref(),
                options,
            };
            match get::run_wanted(&open, &plan.manifest, tail, wanted).await {
                Err(err) if is_stale_read(&err) && attempts < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempts += 1;
                }
                result => {
                    return Ok(GetAttempt {
                        found: result?,
                        snapshot: Snapshot {
                            generation: plan.manifest.generation,
                            seq: seq.load(Ordering::Relaxed),
                        },
                        attempts,
                    });
                }
            }
        }
    }

    /// Return the documents whose attributes match `predicate`, in ascending id
    /// order, one page at a time.
    ///
    /// No vector is involved and none is read: a [`Row`](crate::Row) is an id
    /// and its attributes. The predicate is checked against the namespace's
    /// attribute schema first, so a field that is not declared or an operator
    /// that does not fit its type is an error and never an empty result. A
    /// comparison against a null field is false and [`Predicate::Not`] flips it
    /// (see [`Predicate`] for the difference from SQL).
    ///
    /// The newest version of an id decides it, as for every query: an upsert
    /// that no longer matches hides the older copy that did, and a delete hides
    /// it too. Ids are compared in byte order. A page holds at most
    /// [`FilterOptions::limit`] rows, and [`FilterPage::next`] is the id to pass
    /// as [`FilterOptions::after`] for the following one. Paging is not a
    /// snapshot: a write or a compaction between two pages can change what the
    /// second sees, and each page is consistent on its own.
    ///
    /// The cost is linear in the ids and attributes read, and a page stops once
    /// it has `limit` matches, so a loose filter is cheap and a selective one
    /// reads most of the namespace. Reads are bounded by the handle's read
    /// budget and go through its cache if [`with_cache`](Self::with_cache) set
    /// one. A scan that would go over the budget stops with
    /// [`ItzmaError::ReadBudgetExceeded`] and returns no partial page and no
    /// cursor, so a selective filter on a namespace bigger than the budget
    /// cannot be paged through until the budget is raised.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidQuery`] for a `limit` of zero or above 10,000, a
    ///   malformed predicate (see [`Predicate`]), or a namespace made before
    ///   typed attributes, which has nothing to filter on.
    /// - [`ItzmaError::UnknownAttr`] and [`ItzmaError::AttrTypeMismatch`] for a
    ///   predicate that does not fit the schema.
    /// - [`ItzmaError::ReadBudgetExceeded`] and the other errors of
    ///   [`query`](Self::query).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{
    ///     AttrSchema, AttrType, Compare, Document, FilterOptions, Metric, Namespace,
    ///     Predicate, Schema,
    /// };
    /// use object_store::memory::InMemory;
    ///
    /// let schema = Schema::new(1, Metric::L2)
    ///     .with_attrs(AttrSchema::new().field("price", AttrType::Number));
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "shop", schema).await?;
    /// let item = |id: &str, price: f64| Document {
    ///     id: id.into(),
    ///     vector: vec![0.0],
    ///     attrs: Some(serde_json::json!({ "price": price })),
    ///     sparse: None,
    ///     payload: None,
    ///     named: Default::default(),
    /// };
    /// ns.upsert(vec![item("a", 5.0), item("b", 50.0), item("c", 12.0)]).await?;
    ///
    /// let cheap = Predicate::number("price", Compare::Lt, 20.0);
    /// let page = ns.filter(&cheap, &FilterOptions::default()).await?;
    /// let ids: Vec<&str> = page.rows.iter().map(|r| r.id.as_str()).collect();
    /// assert_eq!(ids, ["a", "c"]);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn filter(
        &self,
        predicate: &Predicate,
        options: &FilterOptions,
    ) -> Result<FilterPage> {
        options.validate()?;
        if self.schema.attrs.is_free_form() {
            return Err(ItzmaError::InvalidQuery(
                "this namespace has no attribute schema, so there is nothing to filter on",
            ));
        }
        predicate.check(&self.schema.attrs)?;
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempt = 1;
        let decoded = self.decoded();
        loop {
            let scan = filter::Scan {
                store: &*self.query_store,
                namespace: &self.id,
                dim: self.schema.dim,
                predicate,
                limit: options.limit,
                after: options.after.as_deref(),
                budget: &budget,
                policy: &self.read_policy,
                decoded: decoded.as_ref(),
                attr_indexes: &plan.manifest.attr_indexes,
                attrs: &self.schema.attrs,
                project: None,
            };
            let reader = self.reader(&budget);
            let tail = self.views.tail(&reader, &plan);
            match filter::run(&scan, &plan.manifest, tail).await {
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempt += 1;
                }
                done => return done,
            }
        }
    }

    /// One attempt at a filter page against `manifest` and `tail`, read
    /// through `store`.
    pub(crate) async fn filter_once(
        &self,
        store: &dyn ObjectStore,
        predicate: &Predicate,
        options: &FilterOptions,
        manifest: &Manifest,
        tail: impl Future<Output = Result<Arc<Layer>>>,
        budget: &ReadBudget,
    ) -> Result<FilterPage> {
        let decoded = self.decoded();
        let scan = filter::Scan {
            store,
            namespace: &self.id,
            dim: self.schema.dim,
            predicate,
            limit: options.limit,
            after: options.after.as_deref(),
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            attr_indexes: &manifest.attr_indexes,
            attrs: &self.schema.attrs,
            project: None,
        };
        filter::run(&scan, manifest, tail).await
    }

    /// Read the whole namespace in id order, as a stream of batches of ids
    /// and, as `options.columns` asks, attributes.
    ///
    /// The manifest is loaded once, the WAL tail folded once and every live
    /// segment opened once; batches then come from one merge kept between
    /// them, so a scan reads each block once however many batches it hands
    /// out. The handle's read budget is renewed for every slice of up to
    /// 1,024 rows a batch draws, so a namespace of any size can be scanned,
    /// even under a filter that matches almost nothing, but a batch whose
    /// vectors need more than the budget fails with
    /// [`ItzmaError::ReadBudgetExceeded`]: lower `batch_rows`.
    ///
    /// The contract:
    /// - Batches come in ascending id order, and no batch is empty.
    /// - A scan is not a snapshot. If a segment it reads is collected under it
    ///   (a merge and a [`gc`](Self::gc) ran), it reloads the manifest and
    ///   carries on after the last id it handed out, so later rows can come
    ///   from a newer state than earlier ones, as with paging
    ///   [`filter`](Self::filter).
    /// - Work advances only while the stream is polled; nothing runs in the
    ///   background. Dropping the stream stops it.
    /// - It reads through the store the handle was opened with, never the
    ///   query store set by [`with_cache`](Self::with_cache) or the decoded
    ///   cache, so a bulk read does not push out what queries keep warm. Its
    ///   CPU work runs on the maintenance pool.
    ///
    /// # Errors
    ///
    /// Before any storage call: [`ItzmaError::InvalidQuery`] for a
    /// `batch_rows` outside 1 to [`MAX_SCAN_BATCH_ROWS`](crate::scan::MAX_SCAN_BATCH_ROWS),
    /// or a filter or [`AttrColumns::Fields`]
    /// on a namespace without an attribute schema; [`ItzmaError::UnknownAttr`]
    /// and [`ItzmaError::AttrTypeMismatch`] for a filter or a field the schema
    /// does not have. As stream items, ending the stream: the errors of
    /// reading segments and the WAL, and [`ItzmaError::ReadBudgetExceeded`].
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::scan::ScanOptions;
    /// use itzma_core::{Document, Metric, Namespace, Schema};
    /// use futures::TryStreamExt;
    /// use object_store::memory::InMemory;
    ///
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str| Document { id: id.into(), vector: vec![0.0], attrs: None, sparse: None, payload: None, named: Default::default() };
    /// ns.upsert(vec![doc("b"), doc("a")]).await?;
    ///
    /// let batches: Vec<_> = ns.scan(ScanOptions::default())?.try_collect().await?;
    /// assert_eq!(batches[0].ids, ["a", "b"]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn scan(&self, options: ScanOptions) -> Result<ScanStream> {
        scan::validate(&options, &self.schema)?;
        self.check_filter(&options.filter)?;
        Ok(scan::start(scan::Owned {
            store: Arc::clone(&self.store),
            namespace: self.id.clone(),
            schema: self.schema.clone(),
            // A scan reads the store itself, never a cache, so alignment only
            // widens its reads.
            policy: self.fetch_policy.align(1),
            read_budget: self.read_budget,
            options,
        }))
    }

    /// Up to `n` contiguous id ranges that together cover the namespace,
    /// each holding about the same number of documents, to scan at the same
    /// time: pass each to [`ScanOptions::range`] and run one
    /// [`scan`](Self::scan) per range.
    ///
    /// The cuts come from the first id of each block in the live version 2
    /// segments' directories, so this reads one header and one directory per
    /// segment and no data. Version 1 segments and the WAL tail add no cuts,
    /// and a namespace with fewer blocks than `n` gets fewer ranges; an empty
    /// one gets a single unbounded range. Each range's scan loads its own
    /// manifest, so the set is not a snapshot, as one scan is not.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidQuery`] for an `n` outside 1 to
    /// [`MAX_SCAN_SPLITS`](crate::scan::MAX_SCAN_SPLITS), before any storage
    /// call; the errors of loading the manifest and opening segments; and
    /// [`ItzmaError::ReadBudgetExceeded`] if the headers and directories do not
    /// fit the handle's read budget.
    pub async fn scan_splits(&self, n: usize) -> Result<Vec<ScanRange>> {
        let budget = ReadBudget::new(self.read_budget);
        scan::split::splits(
            &*self.store,
            &self.id,
            self.schema.dim,
            &budget,
            &self.read_policy,
            n,
        )
        .await
    }

    /// Refuse a filter that cannot run, before any storage call.
    fn check_filter(&self, filter: &Option<Predicate>) -> Result<()> {
        let Some(predicate) = filter else {
            return Ok(());
        };
        if self.schema.attrs.is_free_form() {
            return Err(ItzmaError::InvalidQuery(
                "this namespace has no attribute schema, so there is nothing to filter on",
            ));
        }
        predicate.check(&self.schema.attrs)
    }

    /// Where this handle's queries read their snapshot from.
    fn reader<'a>(&'a self, budget: &'a ReadBudget) -> view::Reader<'a> {
        view::Reader {
            store: &*self.store,
            query_store: &*self.query_store,
            namespace: &self.id,
            own_last: self.next_seq.load(Ordering::Relaxed).saturating_sub(1),
            budget,
        }
    }

    /// `err` came from reading against `stale`. If it says a segment is gone
    /// or a WAL object is a fence, and the manifest has changed since, the
    /// caller was only behind (a compaction and a garbage collection ran after
    /// it loaded): return the current manifest to try again. Any other error,
    /// or an unchanged manifest, means the object really is missing or the fence
    /// really is misplaced, and `err` comes back as it was.
    async fn reload_if_moved(&self, stale: &Manifest, err: ItzmaError) -> Result<Manifest> {
        if !is_stale_read(&err) {
            return Err(err);
        }
        let fresh = self.load_manifest().await?;
        if fresh == *stale { Err(err) } else { Ok(fresh) }
    }

    /// Load the manifest and check its segment list against the invariant, so
    /// every reader fails the same way on a damaged manifest.
    async fn load_manifest(&self) -> Result<Manifest> {
        view::load_checked(&*self.store, &self.id).await
    }
}

/// Garbage collection removes segments and index objects and fences WAL
/// objects, so a reader that loaded its manifest before a collection
/// can meet any of the three. All of them mean "reload and look again" before
/// they mean damage.
pub(crate) fn is_stale_read(err: &ItzmaError) -> bool {
    segment::is_missing(err)
        || index::is_missing(err)
        || sparse_index::is_missing(err)
        || attr_index::is_missing(err)
        || crate::payload::is_missing(err)
        || crate::named::is_missing(err)
        || wal_codec::is_fenced(err)
}

/// What the upserts in `ops` carry: a sparse vector needs
/// [`wal::SPARSE_FORMAT_VERSION`], a payload [`wal::PAYLOAD_FORMAT_VERSION`]
/// and a named vector [`wal::NAMED_VECTORS_FORMAT_VERSION`] before the batch
/// is written.
fn extras_of(ops: &[WalOp]) -> wal_codec::Extras {
    let mut extras = wal_codec::Extras::default();
    for op in ops {
        if let WalOp::Upsert(doc) = op {
            extras.sparse |= doc.sparse.is_some();
            extras.payload |= doc.payload.is_some();
            extras.named |= !doc.named.is_empty();
        }
    }
    extras
}

/// Which request sources each recorder of a traced hybrid search serves: one
/// each, except that the exhaustive pass scores every dense and sparse source
/// in one recorder (the first slot) and each lookup keeps its own.
fn trace_slots(request: &SearchRequest) -> Vec<Vec<usize>> {
    if !request.exhaustive {
        return (0..request.sources.len()).map(|at| vec![at]).collect();
    }
    let (lookups, scored): (Vec<usize>, Vec<usize>) = (0..request.sources.len()).partition(|&at| {
        matches!(
            request.sources[at],
            SourceSpec::Lookup(_) | SourceSpec::Graph(_)
        )
    });
    std::iter::once(scored)
        .chain(lookups.into_iter().map(|at| vec![at]))
        .collect()
}

/// A dense or sparse source's list as the engine returned it, for the
/// replay's final bound: the distance is the raw value, negated for sparse.
fn engine_hits(list: &SourceList) -> Vec<Hit> {
    list.hits
        .iter()
        .map(|hit| Hit {
            id: hit.id.clone(),
            distance: match (list.kind, hit.raw) {
                (SourceKind::Sparse, Some(raw)) => -raw,
                (_, Some(raw)) => raw,
                (_, None) => 0.0,
            },
            attrs: None,
        })
        .collect()
}

/// A tail read at most once however many sources want it: the first to ask
/// reads it, concurrently with its own opening of segments, and the others
/// wait for that read and share its layer. A failed read is not kept: the next
/// source asks again, and each source reports its own error.
pub(crate) struct SharedTail<F> {
    held: futures::lock::Mutex<Option<Arc<Layer>>>,
    load: F,
}

impl<F, Fut> SharedTail<F>
where
    F: Fn() -> Fut,
    Fut: Future<Output = Result<Arc<Layer>>>,
{
    fn new(load: F) -> Self {
        Self {
            held: futures::lock::Mutex::new(None),
            load,
        }
    }

    pub(crate) async fn get(&self) -> Result<Arc<Layer>> {
        let mut held = self.held.lock().await;
        if let Some(layer) = &*held {
            return Ok(Arc::clone(layer));
        }
        let layer = (self.load)().await?;
        *held = Some(Arc::clone(&layer));
        Ok(layer)
    }
}

/// The seeds the graph source at `at` takes from the list of the source it
/// waits for: the entities its best hits name in the source's `link`
/// attribute.
fn seeds_from_list(request: &SearchRequest, at: usize, list: Option<&SourceList>) -> Vec<String> {
    let (SourceSpec::Graph(graph), Some(list)) = (&request.sources[at], list) else {
        return Vec::new();
    };
    let crate::retrieval::Seeds::FromSource { k, .. } = &graph.seeds else {
        return Vec::new();
    };
    crate::retrieval::graph::seeds_in(
        list.hits.iter().take(*k).map(|hit| hit.attrs.as_ref()),
        &graph.link,
    )
}

/// The request's own filter and the records that name a reached entity.
fn reached_filter(
    request: &SearchRequest,
    graph: &crate::retrieval::GraphSource,
    walked: &crate::retrieval::graph::Walked,
) -> Predicate {
    let reached = Predicate::ContainsAny {
        field: graph.link.clone(),
        values: walked
            .visited
            .iter()
            .cloned()
            .map(crate::predicate::AttrValue::Text)
            .collect(),
    };
    match &request.filter {
        Some(own) => Predicate::And(vec![own.clone(), reached]),
        None => reached,
    }
}

/// A graph source's seeds and walk for one attempt, kept so the rounds of an
/// expanding request walk once.
#[derive(Default)]
struct WalkMemo(Mutex<Option<MemoWalk>>);

/// The seeds another source gave a walk (none when it chose its own) and what
/// the walk found from them.
type MemoWalk = (
    Option<Vec<String>>,
    crate::retrieval::graph::Walked,
    crate::retrieval::GraphTrace,
);

/// A store that counts every read of one traced call, and what it counted.
struct Counted {
    store: Arc<dyn ObjectStore>,
    paths: Arc<PathTally>,
}

impl Counted {
    fn over(inner: &Arc<dyn ObjectStore>) -> Self {
        let paths = Arc::new(PathTally::default());
        Self {
            store: Arc::new(TallyStore::new(Arc::clone(inner), Arc::clone(&paths))),
            paths,
        }
    }
}

/// What a traced search threads through its attempts: where each
/// source records, and the counting store every read goes through.
struct Tracing<'a> {
    recorder: &'a Recorder,
    store: &'a dyn ObjectStore,
    paths: &'a PathTally,
}

struct GetAttempt {
    found: BTreeMap<String, get::Found>,
    snapshot: Snapshot,
    attempts: u32,
}

/// Storage and tracing borrowed by one read attempt.
struct SearchRead<'a> {
    manifest: &'a Manifest,
    budget: &'a ReadBudget,
    store: &'a dyn ObjectStore,
    recorder: Option<&'a Recorder>,
}

impl<'a> SearchRead<'a> {
    fn new(
        namespace: &'a Namespace,
        plan: &'a view::Plan,
        budget: &'a ReadBudget,
        traced: Option<(&'a dyn ObjectStore, &'a Recorder)>,
    ) -> Self {
        Self {
            manifest: &plan.manifest,
            budget,
            store: traced.map_or(&*namespace.query_store, |(store, _)| store),
            recorder: traced.map(|(_, recorder)| recorder),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_missing_named_sidecar_is_a_stale_read_and_a_payload_one_stays_distinct() {
        use object_store::path::Path;
        let named = crate::named::missing(&Path::from("docs/segments/s/vec-title.bin"));
        assert!(super::is_stale_read(&named));
        let payload = crate::payload::missing(&Path::from("docs/segments/s/payload.bin"));
        assert!(super::is_stale_read(&payload));
        assert!(!crate::named::is_missing(&payload));
    }
    use std::sync::Arc;

    use object_store::memory::InMemory;

    use super::*;
    use crate::document::Metric;

    #[test]
    fn fetch_policy_defaults_to_object_store_and_with_fetch_policy_overrides_it() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let manifest = Manifest::new(Schema::new(1, Metric::L2));
        let ns = Namespace::from_manifest(store, "docs", &manifest);
        assert_eq!(ns.fetch_policy, FetchPolicy::object_store());
        let ns = ns.with_fetch_policy(FetchPolicy::local());
        assert_eq!(ns.fetch_policy, FetchPolicy::local());
    }
}
