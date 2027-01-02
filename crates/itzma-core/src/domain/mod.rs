//! The domain: one directory per subdomain, core and supporting, and the
//! error type they share.
//!
//! A known gap: persistence is not separated from the model here. Many files
//! under this directory still read and write the object store themselves.

pub(crate) mod attribute;
pub(crate) mod dense;
pub mod document;
pub(crate) mod durability;
pub mod error;
pub(crate) mod graph;
pub(crate) mod readpath;
pub mod retrieval;
pub mod sparse;
pub(crate) mod storage;
