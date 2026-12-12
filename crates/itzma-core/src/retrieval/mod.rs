//! `Namespace::search`'s request and response.

pub(crate) mod eligible;
pub(crate) mod exhaustive;
pub(crate) mod get;
mod request;
pub(crate) mod tally_store;
pub(crate) mod trace;

pub use get::{GetOptions, GetResult, LookupOptions, MAX_GET_IDS, MAX_LOOKUP_VALUES, Record};
pub use request::{
    DEFAULT_TRACE_IDS, DenseSource, GeoDistance, LookupSource, SearchHit, SearchRequest,
    SearchResponse, Snapshot, SourceSpec, SparseSource, TraceLevel,
};
pub use trace::{
    DropReason, IndexLabel, SourceLabel, SourcePlan, SourceStop, SourceTrace, Stage, StageTrace,
    Trace, TracedId, TracedIds,
};
