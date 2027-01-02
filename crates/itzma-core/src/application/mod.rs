//! The application layer: the public handle and the use cases that wire
//! several subdomains together. It holds no business rule of its own.

pub mod inspect;
pub mod maintain;
pub mod namespace;
pub(crate) mod stream;
