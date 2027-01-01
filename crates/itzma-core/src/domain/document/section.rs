//! The segment section port: what a concept keeps in an object of
//! its own beside a segment's rows. Each concept implements it for its own
//! format; storage writes, merges, digests and checks every section the same
//! way and names none. Row `i` of a section belongs to row `i` of the
//! segment's documents.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use object_store::ObjectStore;
use object_store::path::Path;

use crate::budget::ReadBudget;
use crate::buffer::{Body, Spill};
use crate::document::{Document, SparseVector};
use crate::error::{ItzmaError, Result};
use crate::fetch::FetchPolicy;

/// The sections a namespace's segments may have, in the order they are
/// written. An empty list writes and reads none.
pub(crate) type Sections = Vec<Arc<dyn Section>>;

/// Which section, as the manifest's digests name them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Slot {
    /// `sparse.bin`.
    Sparse,
    /// `payload.bin`.
    Payload,
    /// `vec-<field>.bin`.
    Named(String),
}

/// What one document may give to a section.
pub(crate) struct RowExtras<'a> {
    /// Its sparse vector.
    pub(crate) sparse: Option<&'a SparseVector>,
    /// Its payload.
    pub(crate) payload: Option<&'a Bytes>,
    /// Its vectors for named fields.
    pub(crate) named: &'a BTreeMap<String, Vec<f32>>,
}

/// Builds one section, a row at a time.
pub(crate) trait SectionWriter: Send {
    /// The next row.
    fn push(&mut self, row: &RowExtras<'_>) -> Result<()>;
    /// Keep sealed chunks in files under `spill` from now on.
    fn spill_to(&mut self, spill: &Spill);
    /// The object, and whether any row had something for it.
    fn finish(self: Box<Self>) -> Result<(Body, bool)>;
}

/// Decoded rows of a section, given to their documents one at a time.
pub(crate) trait SectionValues: Send {
    /// Give the value of `row`, counted within these values, to `document`.
    fn apply(&mut self, row: usize, document: &mut Document);
}

/// One decoded column: `set` gives a row's value, when it has one, to its
/// document.
pub(crate) fn column<T: Send + 'static>(
    values: Vec<Option<T>>,
    set: impl Fn(&mut Document, T) + Send + 'static,
) -> Box<dyn SectionValues> {
    Box::new(Column { values, set })
}

struct Column<T, F> {
    values: Vec<Option<T>>,
    set: F,
}

impl<T: Send, F: Fn(&mut Document, T) + Send> SectionValues for Column<T, F> {
    fn apply(&mut self, row: usize, document: &mut Document) {
        if let Some(value) = self.values.get_mut(row).and_then(Option::take) {
            (self.set)(document, value);
        }
    }
}

/// A section opened to be read a range of rows at a time.
pub(crate) trait SectionRows: Send + Sync {
    /// Stored bytes the rows would read.
    fn bytes_of(&self, rows: Range<u64>) -> u64;
    /// Fetch and decode the rows.
    fn values<'a>(&'a self, rows: Range<u64>) -> BoxFuture<'a, Result<Box<dyn SectionValues>>>;
}

/// One sidecar object of a segment.
pub(crate) trait Section: Send + Sync {
    /// Which digest it is recorded under.
    fn slot(&self) -> Slot;
    /// Its object key in segment `id`.
    fn path(&self, namespace: &str, id: &str) -> Path;
    /// A new, empty writer.
    fn writer(&self) -> Box<dyn SectionWriter>;
    /// Whether a segment whose digests name this object may be read without it.
    fn required_when_digested(&self) -> bool;
    /// Open it to read by rows, or `None` when the segment has none.
    fn open<'a>(
        &'a self,
        store: &'a dyn ObjectStore,
        namespace: &str,
        id: &str,
        rows: u64,
        budget: &'a ReadBudget,
    ) -> BoxFuture<'a, Result<Option<Box<dyn SectionRows + 'a>>>>;
    /// The whole object's bytes, charged to `budget`.
    fn fetch<'a>(
        &'a self,
        store: &'a dyn ObjectStore,
        path: &'a Path,
        budget: &'a ReadBudget,
        policy: &'a FetchPolicy,
    ) -> BoxFuture<'a, Result<Bytes>>;
    /// Decode the whole object of a segment with `rows` documents.
    fn decode(&self, path: &str, bytes: &[u8], rows: u64) -> Result<Box<dyn SectionValues>>;
    /// The error for this object being gone.
    fn missing(&self) -> fn(&Path) -> ItzmaError;
    /// Whether an error is that one.
    fn is_missing(&self) -> fn(&ItzmaError) -> bool;
    /// What to say when another object is already at the key.
    fn differs(&self) -> &'static str;
}
