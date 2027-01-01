//! Judging a version 3 block against a predicate from its zone maps and typed
//! columns, without reading attributes whole. The `Predicate` value
//! and its meaning on one record are Document's; how a segment answers it
//! early is Storage's.

mod block;
mod columns;
mod passes;

pub(crate) use block::{BlockZones, Tri};
pub(crate) use passes::Passes;
