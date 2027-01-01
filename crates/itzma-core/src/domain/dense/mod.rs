//! The dense vector context: distances, quantization, the IVF and HNSW
//! indexes, named vector fields and the dense query engine.

pub(crate) mod bound;
pub(crate) mod index;
pub mod indexer;
pub(crate) mod kernels;
pub mod named;
pub mod quant;
pub(crate) mod query;
pub mod search;
