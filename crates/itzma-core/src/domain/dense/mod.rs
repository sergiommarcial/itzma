//! The dense vector context: distances, quantization, the IVF and
//! HNSW indexes, named vector fields and the dense query engine. This module
//! is its one entry; everything under it is private and named here.

mod bound;
mod index;
mod indexer;
mod kernels;
mod named;
mod quant;
mod query;
mod search;

pub use crate::attribute::eligible::FILTER_FIRST_MAX_ROWS;
#[cfg(test)]
pub(crate) use index::index_path;
pub(crate) use index::{
    generation_of as index_generation_of, is_missing as is_index_missing, named_generation_of,
};
pub use indexer::{
    DEFAULT_MIN_ROWS, IndexKind, IndexOptions, IndexReport, default_nlist, default_nprobe,
};
pub(crate) use indexer::{
    MIN_SEGMENT_FORMAT, Outcome as IndexOutcome, index_named_segment, index_segment,
};
pub use named::named_path;
pub(crate) use named::{
    NamedRows, NamedSection, is_missing as is_named_missing, missing as named_missing,
};
pub use quant::{Sq8Codec, Sq8Query};
pub(crate) use query::{Builtin, Query, run};
pub use query::{DEFAULT_RERANK, QueryOptions};
pub use search::{distance, flat_top_k};
