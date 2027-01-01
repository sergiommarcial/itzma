//! The Storage lifecycle context: how folded writes are laid out as segments,
//! merged, collected and recovered.

pub(crate) mod bloom;
pub mod compaction;
pub mod gc;
pub mod recover;
pub mod segment;
