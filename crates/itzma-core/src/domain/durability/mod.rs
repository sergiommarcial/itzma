//! The Durability context: what makes an acknowledged write last. Each concept
//! keeps its own names; the crate root re-exports them under shorter paths.

pub mod lease;
pub mod manifest;
pub(crate) mod put;
pub mod schema_object;
pub mod wal;
pub(crate) mod wal_codec;
