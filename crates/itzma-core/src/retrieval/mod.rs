//! `Namespace::search`'s request and response.

pub(crate) mod exhaustive;
mod request;
pub(crate) mod tally_store;
pub(crate) mod trace;

pub use request::{
    DEFAULT_TRACE_IDS, DenseSource, SearchHit, SearchRequest, SearchResponse, Snapshot, SourceSpec,
    SparseSource, TraceLevel,
};
pub use trace::{
    DropReason, IndexLabel, SourceLabel, SourceStop, SourceTrace, Stage, StageTrace, Trace,
    TracedId, TracedIds,
};
