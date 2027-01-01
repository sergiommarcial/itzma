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

mod assembly;
mod exact;
mod graph;
mod index;
mod query;
mod read;
mod search;
mod upkeep;
mod write;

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
use crate::index as dense_index;
use crate::indexer::{self, IndexOptions, IndexReport, MIN_SEGMENT_FORMAT, Outcome};
use crate::layer::Layer;
use crate::lease::{LeaseOptions, MaintenanceLease};
use crate::maintain::{self, MaintenanceOptions, MaintenanceReport};
use crate::manifest::{self, Manifest};
use crate::predicate::Predicate;
use crate::put::{UploadOptions, Uploader};
use crate::query::{self as dense_query, Builtin, QueryOptions};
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
        || dense_index::is_missing(err)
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
    crate::graph::seeds_in(
        list.hits.iter().take(*k).map(|hit| hit.attrs.as_ref()),
        &graph.link,
    )
}

/// The request's own filter and the records that name a reached entity.
fn reached_filter(
    request: &SearchRequest,
    graph: &crate::retrieval::GraphSource,
    walked: &crate::graph::Walked,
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
    crate::graph::Walked,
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
