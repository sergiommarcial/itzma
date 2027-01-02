//! Itzma core: object-storage-backed vector retrieval.
//!
//! Vectors live as plain objects in a bucket. There is no server in the
//! middle: any process with access to the bucket can write, and any process
//! can query. Correctness comes from two primitives the object store already
//! provides, put-if-absent and conditional update.
//!
//! # Where to start
//!
//! [`Namespace`] is the public API. Create one, `upsert` documents, `query`
//! for nearest neighbors:
//!
//! ```
//! # #[tokio::main]
//! # async fn main() -> itzma_core::Result<()> {
//! use std::sync::Arc;
//!
//! use itzma_core::{Document, Metric, Namespace, Schema};
//! use object_store::memory::InMemory;
//!
//! let store = Arc::new(InMemory::new());
//! let schema = Schema::new(2, Metric::L2);
//! let ns = Namespace::create(store, "docs", schema).await?;
//!
//! ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0, 0.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
//! let hits = ns.query(&[0.0, 0.0], 5).await?;
//! assert_eq!(hits[0].id, "a");
//! # Ok(())
//! # }
//! ```
//!
//! Any `Arc<dyn object_store::ObjectStore>` works as the backend: in-memory
//! for tests, local disk, or S3, GCS and Azure. Note that `LocalFileSystem`
//! does not implement conditional update, which [`manifest::update`],
//! [`manifest::update_if`] and so [`Namespace::compact`] and
//! [`Namespace::upgrade_wal_format`] and [`Namespace::upgrade_segment_format`] need.
//!
//! # Modules
//!
//! | Module | Job |
//! |---|---|
//! | [`namespace`] | The [`Namespace`] handle: create, open, upsert, delete (each also keyed), query, query_sparse, filter, index, index_sparse, compact, gc, maintain, recover |
//! | [`document`] | [`Document`], [`WalOp`], [`Schema`], [`Metric`] |
//! | [`attrs`] | [`AttrSchema`], [`AttrType`]: the typed attribute fields a namespace declares |
//! | [`predicate`] | [`Predicate`]: a typed condition over attributes |
//! | [`filter`] | [`FilterOptions`], [`FilterPage`], [`Row`] and the run behind [`Namespace::filter`] |
//! | [`wal`] | Sequenced write-ahead log: [`wal::append`], [`wal::append_keyed`], [`wal::read_log`] |
//! | [`manifest`] | The namespace manifest and its compare-and-swap update |
//! | [`schema_object`] | `schema.json`, the schema written once at create |
//! | [`segment`] | Segment binary codecs (versions 2 and 3), ids, and the manifest invariant check |
//! | [`layer`] | [`layer::Layer`]: the net effect of applying operations in order |
//! | [`compaction`] | [`Compaction`], [`CompactionOptions`] and the run behind [`Namespace::compact`] |
//! | [`gc`] | [`GcOptions`], [`GcReport`] and the run behind [`Namespace::gc`] |
//! | [`indexer`] | [`IndexOptions`], [`IndexReport`] and the run behind [`Namespace::index`] |
//! | [`sparse`] | [`SparseVector`] storage beside a segment: `sparse.bin` |
//! | [`attr_indexer`] | [`IndexAttrsOptions`], [`IndexAttrsReport`] and the run behind [`Namespace::index_attrs`] |
//! | [`sparse_indexer`] | [`IndexSparseOptions`], [`IndexSparseReport`] and the run behind [`Namespace::index_sparse`] |
//! | [`maintain`] | [`MaintenanceOptions`] and the run behind [`Namespace::maintain`] |
//! | [`columns`] | [`DocColumns`]: a batch of upserts held as columns, for Arrow input |
//! | [`lease`] | [`MaintenanceLease`]: which process maintains a namespace |
//! | [`inspect`] | [`inspect::report`]: a read-only look at what a namespace holds and what looks wrong |
//! | [`search`] | Distance metrics and the flat top-k scan |
//! | [`error`] | [`ItzmaError`] and [`Result`] |
//!
//! A query or a compaction run reads at most a byte budget, [`DEFAULT_READ_BUDGET`] unless set
//! with [`Namespace::with_read_budget`], and stops with [`ItzmaError::ReadBudgetExceeded`] past
//! it.
//!
//! `wal`, `manifest`, `layer`, `segment` and `compaction` are public so
//! integration tests can drive them directly. Application code should stay on
//! [`Namespace`].
//!
//! # On-disk layout
//!
//! ```text
//! <namespace>/
//!   schema.json                    dimension, metric and attribute types, written once, never changed
//!   maintenance/lease.json         which process maintains the namespace, written by a loop's lease
//!   gc/fenced-through              how far the WAL fences reach, a hint for `gc` (only with fence_wal)
//!   manifest/current.json          schema, live segments, WAL fold point
//!   wal/00000000000000000001.json  one object per write batch (binary, see below)
//!   wal/00000000000000000002.json
//!   segments/<lo>-<hi>/data.bin    compacted data, named by the WAL range it covers
//!   segments/<lo>-<hi>/index-<n>.bin an index of that segment, generation n, once `index` built one
//!   segments/<lo>-<hi>/sparse.bin  the segment's sparse vectors, only if a document has one
//!   segments/<lo>-<hi>/sparse-idx-<n>.bin its sparse inverted index, once `index_sparse` built one
//! ```
//!
//! The manifest is JSON. WAL objects and segments are binary, and a WAL object
//! is ZSTD-compressed when that makes it smaller. The WAL key keeps
//! its `.json` suffix on purpose: every writer has to try the same key for the
//! same sequence number, or put-if-absent stops deciding the race. A write that carries an
//! idempotency key ([`WriteKey`]) is version 3, the same object with the key in
//! the header. A batch with a sparse vector is version 4, or 5 with a key.
//!
//! Nothing in the layout is ever overwritten but the manifest, and the WAL
//! objects that [`Namespace::gc`] is asked to fence. GC deletes segments that a
//! merge or a later fold superseded, and with
//! [`GcOptions::fence_wal`] replaces folded WAL objects with 8-byte fences that
//! keep put-if-absent working at their keys. Nothing else is removed. The
//! schema is kept in the manifest and again in `schema.json`, which is
//! written once, so losing the manifest does not lose it.
//! [`Namespace::recover`] then writes a new manifest from the schema object, the
//! segment names and the WAL listing.
//! [`Namespace::maintain`] is the call to schedule: it compacts when the WAL tail
//! is long enough and then collects.
//!
//! Every object carries a `format_version` so the encoding can change later. A
//! reader that meets a version it does not know fails with
//! [`ItzmaError::UnsupportedFormat`] instead of guessing. The manifest also
//! records the newest WAL format the namespace may contain, and a build that
//! reads an older one refuses the namespace with
//! [`ItzmaError::WalFormatTooNew`] before it touches the WAL.
//! [`Namespace::upgrade_wal_format`] raises that level, one way. A second level,
//! `segment_format`, does the same for segments: a build that reads an older
//! segment format is refused with [`ItzmaError::SegmentFormatTooNew`], and
//! [`Namespace::upgrade_segment_format`] raises it. Compaction writes
//! the segment version that level allows.
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
#![warn(missing_docs)]

// The crate README, which crates.io shows, runs as a doctest so its example
// can't drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctest;

// The repository README's Rust examples run too.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
pub struct RootReadmeDoctest;

mod application;
mod domain;
mod infrastructure;

// The modules under their older paths, so a path names a module rather than
// its layer. The public ones are the crate's API.
pub(crate) use application::stream;
pub use application::{inspect, maintain, namespace};
pub(crate) use domain::{attribute, dense, durability, graph, readpath, storage};
pub use domain::{document, error, retrieval, sparse};
pub(crate) use infrastructure::{buffer, cpu};

pub(crate) use attribute::attr_index;
pub use attribute::{attr_indexer, attrs};
pub(crate) use document::columnar;
pub use document::{columns, layer};
pub use durability::{lease, manifest, schema_object, wal};
pub(crate) use durability::{put, wal_codec};
pub(crate) use readpath::{budget, cache, decoded, fetch, gate};
pub(crate) use retrieval::view;
pub use retrieval::{filter, scan};
pub(crate) use storage::bloom;
pub use storage::{compaction, gc, recover, segment};

/// Building the dense index of a segment.
pub mod indexer {
    pub use crate::dense::{
        DEFAULT_MIN_ROWS, IndexKind, IndexOptions, IndexReport, default_nlist, default_nprobe,
    };
}
/// Named vector fields.
pub mod named {
    pub use crate::dense::named_path;
}
/// Scalar quantization of dense vectors.
pub mod quant {
    pub use crate::dense::{Sq8Codec, Sq8Query};
}
/// Distances and the flat top-k over documents.
pub mod search {
    pub use crate::dense::{distance, flat_top_k};
    pub use crate::document::hit::Hit;
}
/// Geographic points and the distances between them.
pub mod geo {
    pub use crate::document::geo::{EARTH_RADIUS_M, GeoPoint, MAX_RADIUS_M, distance_m};
}
/// The `payload.bin` sidecar's path.
pub mod payload {
    pub use crate::document::payload::payload_path;
}
/// Filters on attributes.
pub mod predicate {
    pub use crate::document::predicate::{AttrValue, Compare, Predicate, TextCompare};
}
/// Building the sparse inverted index.
pub mod sparse_indexer {
    pub use crate::sparse::{IndexSparseOptions, IndexSparseReport};
}

pub use attr_indexer::{IndexAttrsOptions, IndexAttrsReport};
pub use attrs::{AttrSchema, AttrType};
pub use budget::DEFAULT_READ_BUDGET;
pub use cache::{CacheOptions, CacheStore, DEFAULT_RAM_MAX_BYTES, NvmeOptions};
pub use columns::{AttrColumn, DocColumns, NamedColumn, PayloadColumn, SparseColumn};
pub use compaction::{Compaction, CompactionOptions};
pub use cpu::{CpuThreads, configure_cpu};
pub use decoded::{DEFAULT_DECODED_MAX_BYTES, DecodedCache, DecodedCacheOptions};
pub use dense::{
    DEFAULT_RERANK, FILTER_FIRST_MAX_ROWS, IndexKind, IndexOptions, IndexReport, QueryOptions,
};
pub use document::hit::Hit;
pub use document::{
    ChunkIds, Document, MAX_CHUNK_WIDTH, MAX_VECTOR_FIELDS, Metric, Schema, SparseVector,
    VectorField, WalOp,
};
pub use error::{ItzmaError, Result};
pub use fetch::FetchPolicy;
pub use filter::{FilterOptions, FilterPage, Row};
pub use gate::{DEFAULT_GATE_MAX_BYTES, DEFAULT_GATE_MAX_REQUESTS, GateOptions, GatedStore};
pub use gc::{GcOptions, GcReport};
pub use lease::{DEFAULT_LEASE_RENEW, DEFAULT_LEASE_TTL, LeaseOptions, MaintenanceLease, Role};
pub use maintain::{CompactTrigger, MaintenanceOptions, MaintenanceReport};
pub use manifest::{AttrIndexEntry, IndexEntry, Manifest, SparseIndexEntry};
pub use namespace::Namespace;
pub use predicate::{AttrValue, Compare, Predicate, TextCompare};
pub use put::{
    DEFAULT_FALLBACK_MAX, DEFAULT_PART_SIZE, DEFAULT_STREAM_ABOVE, DEFAULT_UPLOAD_CONCURRENCY,
    MIN_PART_SIZE, UploadOptions,
};
pub use recover::RecoverReport;
pub use retrieval::{
    BaseExplain, BaseScore, Boost, Bound, Budget, ContextAssembly, ContextChunk, ContextHydrate,
    Contribution, ContributionInput, Cursor, DEFAULT_EXPANSION_CANDIDATES,
    DEFAULT_EXPANSION_ROUNDS, DEFAULT_FAN_OUT, DEFAULT_MMR_LAMBDA, DEFAULT_NEAREST_SEEDS,
    DEFAULT_RERANK_WINDOW, DEFAULT_RRF_K, DEFAULT_SOURCE_DEPTH_FACTOR, DEFAULT_SOURCE_DEPTH_MIN,
    DEFAULT_TRACE_IDS, Decay, DenseSource, DepthPolicy, Direction, Diversity, DropReason, EdgeSpec,
    Evidence, Expansion, Explanation, FacetCount, FacetResult, FacetScope, FacetSpec, Feature,
    FeatureMatrix, Fingerprint, Fusion, GeoDistance, GeoNearestSource, GetOptions, GetResult,
    GraphHandle, GraphSource, GraphTrace, GroupBy, GroupCount, IndexLabel, LinearReranker,
    LookupOptions, LookupSource, MAX_BATCH, MAX_BOOSTS, MAX_CONTEXT_WINDOW, MAX_CURSOR_POSITIONS,
    MAX_FACET_LIMIT, MAX_FACETS, MAX_FAN_OUT, MAX_GET_IDS, MAX_HOPS, MAX_LOOKUP_VALUES,
    MAX_RELATIONS, MAX_RERANK_WINDOW, MAX_SEEDS, MAX_SOURCES, MissingGroup, MissingRule, Mmr,
    ModelHandle, NamedSource, OnError, ParentContext, ParentHandle, ParentSource, Pin, QueryVector,
    Record, RerankBatch, RerankMatrix, RerankQuery, RerankReport, RerankSpec, Reranker, SearchHit,
    SearchRequest, SearchResponse, Seeds, SimilarSource, Snapshot, SourceLabel, SourceMatch,
    SourcePlan, SourceSpec, SourceStop, SourceTrace, SparseSource, Stage, StageTrace, Trace,
    TraceLevel, TracedId, TracedIds, UnitBudget, Window, source_depth,
};
pub use segment::Matrix;
pub use sparse::{IndexSparseOptions, IndexSparseReport, SparseQueryOptions};
pub use stream::{
    DEFAULT_STREAM_DEPTH, DEFAULT_STREAM_TARGET_BYTES, StreamError, StreamOptions, StreamReport,
};
pub use wal::WriteKey;

/// The sections a namespace's segments may have, for a schema with
/// these named vector `fields`: the one place that names each concept's
/// section, in the order they are written.
pub(crate) fn sections(
    fields: &std::collections::BTreeMap<String, document::VectorField>,
) -> document::section::Sections {
    use std::sync::Arc;
    let mut sections: document::section::Sections = vec![
        Arc::new(sparse::SparseSection),
        Arc::new(document::payload::PayloadSection),
    ];
    sections.extend(fields.iter().map(|(field, of)| {
        Arc::new(dense::NamedSection {
            field: field.clone(),
            dim: of.dim,
        }) as Arc<dyn document::section::Section>
    }));
    sections
}

/// Whose index object is whose, as [`sections`] says for sidecars.
pub(crate) const INDEX_NAMES: gc::IndexNames = gc::IndexNames {
    dense: dense::index_generation_of,
    sparse: sparse::index_generation_of,
    attr: attr_index::generation_of,
    named: dense::named_generation_of,
};
