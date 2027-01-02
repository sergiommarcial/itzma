//! `Namespace::search`'s request and response. This directory is the Search
//! context, with `filter`, `scan` and the shared views beside the search
//! pipeline.

pub(crate) mod batch;
mod boost;
pub(crate) mod context;
pub(crate) mod cursor;
pub(crate) mod diversity;
pub(crate) mod exhaustive;
pub(crate) mod facet;
pub mod filter;
pub(crate) mod finish;
pub(crate) mod fuse;
pub(crate) mod get;
pub(crate) mod graph_spec;
pub(crate) mod handle;
pub(crate) mod linear;
pub(crate) mod rank;
mod request;
pub(crate) mod rerank;
pub mod scan;
pub(crate) mod stale;
pub(crate) mod tally_store;
pub(crate) mod trace;
pub(crate) mod view;

pub use batch::MAX_BATCH;
pub use boost::{
    BaseExplain, BaseScore, Boost, Contribution, ContributionInput, Decay, Explanation, MAX_BOOSTS,
    Pin,
};
pub use context::{
    Budget, ContextAssembly, ContextChunk, ContextHydrate, Evidence, MAX_CONTEXT_WINDOW,
    ParentContext, ParentSource, UnitBudget, Window,
};
pub use cursor::{Cursor, MAX_CURSOR_POSITIONS};
pub use diversity::{
    Bound, DEFAULT_EXPANSION_CANDIDATES, DEFAULT_EXPANSION_ROUNDS, DEFAULT_MMR_LAMBDA, Diversity,
    Expansion, Fingerprint, GroupBy, GroupCount, MissingGroup, Mmr,
};
pub use facet::{FacetCount, FacetResult, FacetScope, FacetSpec, MAX_FACET_LIMIT, MAX_FACETS};
pub use get::{GetOptions, GetResult, LookupOptions, MAX_GET_IDS, MAX_LOOKUP_VALUES, Record};
pub use graph_spec::{
    DEFAULT_FAN_OUT, DEFAULT_NEAREST_SEEDS, Direction, EdgeSpec, GraphSource, MAX_FAN_OUT,
    MAX_HOPS, MAX_RELATIONS, MAX_SEEDS, Seeds,
};
pub use handle::{NamespaceHandle as GraphHandle, NamespaceHandle as ParentHandle};
pub use linear::{LinearReranker, MissingRule};
pub use request::{
    DEFAULT_RRF_K, DEFAULT_SOURCE_DEPTH_FACTOR, DEFAULT_SOURCE_DEPTH_MIN, DEFAULT_TRACE_IDS,
    DenseSource, DepthPolicy, Fusion, GeoDistance, GeoNearestSource, LookupSource, MAX_SOURCES,
    NamedSource, SearchHit, SearchRequest, SearchResponse, SimilarSource, Snapshot, SourceMatch,
    SourceSpec, SparseSource, TraceLevel, source_depth,
};
pub use rerank::{
    DEFAULT_RERANK_WINDOW, Feature, FeatureMatrix, MAX_RERANK_WINDOW, ModelHandle, OnError,
    QueryVector, RerankBatch, RerankQuery, RerankReport, RerankSpec, Reranker,
};
pub use trace::{
    DropReason, GraphTrace, IndexLabel, RerankMatrix, SourceLabel, SourcePlan, SourceStop,
    SourceTrace, Stage, StageTrace, Trace, TracedId, TracedIds,
};
