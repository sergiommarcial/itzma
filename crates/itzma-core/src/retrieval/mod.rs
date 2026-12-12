//! `Namespace::search`'s request and response.

mod boost;
pub(crate) mod eligible;
pub(crate) mod exhaustive;
pub(crate) mod fuse;
pub(crate) mod get;
pub(crate) mod rank;
mod request;
pub(crate) mod tally_store;
pub(crate) mod trace;

pub use boost::{
    BaseExplain, BaseScore, Boost, Contribution, ContributionInput, Decay, Explanation, MAX_BOOSTS,
    Pin,
};
pub use get::{GetOptions, GetResult, LookupOptions, MAX_GET_IDS, MAX_LOOKUP_VALUES, Record};
pub use request::{
    DEFAULT_RRF_K, DEFAULT_SOURCE_DEPTH_FACTOR, DEFAULT_SOURCE_DEPTH_MIN, DEFAULT_TRACE_IDS,
    DenseSource, DepthPolicy, Fusion, GeoDistance, LookupSource, MAX_SOURCES, SearchHit,
    SearchRequest, SearchResponse, Snapshot, SourceMatch, SourceSpec, SparseSource, TraceLevel,
    source_depth,
};
pub use trace::{
    DropReason, IndexLabel, SourceLabel, SourcePlan, SourceStop, SourceTrace, Stage, StageTrace,
    Trace, TracedId, TracedIds,
};
