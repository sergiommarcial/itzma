//! A handle a request carries to another namespace it reads: a graph's edges
//! and entities, or a context's parents.

use std::sync::Arc;

use crate::namespace::Namespace;

/// A handle to a namespace, comparable by identity. Not part of a request's
/// JSON: a request deserialized without its handles is refused.
#[derive(Clone)]
pub struct NamespaceHandle(pub(crate) Arc<Namespace>);

impl From<Arc<Namespace>> for NamespaceHandle {
    fn from(namespace: Arc<Namespace>) -> Self {
        Self(namespace)
    }
}

impl std::fmt::Debug for NamespaceHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NamespaceHandle({})", self.0.id())
    }
}

impl PartialEq for NamespaceHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
