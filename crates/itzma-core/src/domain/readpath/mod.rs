//! The Read path subdomain: how much a read may cost and how it is made cheap
//! on object storage. Supporting: any context may use it, and it names none of
//! them.

pub(crate) mod budget;
pub(crate) mod cache;
pub(crate) mod decoded;
pub(crate) mod fetch;
pub(crate) mod gate;
