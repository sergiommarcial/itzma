//! Records by id (`Namespace::get`): each id looked up newest source
//! first, the first source holding it as a document or a tombstone deciding.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use object_store::ObjectStore;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::request::Snapshot;
use crate::budget::ReadBudget;
use crate::decoded::DecodedRef;
use crate::document::attrs::{AttrSchema, AttrType};
use crate::document::payload::PayloadRows;
use crate::document::{self, SparseVector};
use crate::error::{ItzmaError, Result};
use crate::fetch::{FETCH_CONCURRENCY, FetchPolicy};
use crate::layer::Layer;
use crate::manifest::Manifest;
use crate::scan::AttrColumns;
use crate::scan::batch::project;
use crate::segment::{Located, RangedSegment};
use crate::sparse::SparseRows;

/// The most ids one [`Namespace::get`](crate::Namespace::get) takes.
pub const MAX_GET_IDS: usize = 1_000;

/// What [`Namespace::get`](crate::Namespace::get) returns of each record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct GetOptions {
    /// Which attributes to return. Every one by default.
    pub attrs: AttrColumns,
    /// Return each record's vector.
    pub vectors: bool,
    /// Return each record's sparse vector.
    pub sparse: bool,
    /// Return each record's payload. Off by default: a payload is read from
    /// its own sidecar, only for the records returned, and only when this is
    /// on.
    pub payload: bool,
    /// Return each record's vector of this named field and its dimension, in
    /// [`Record::named`]. Only a similar source asks.
    #[serde(skip)]
    pub(crate) named: Option<(String, usize)>,
}

impl Default for GetOptions {
    fn default() -> Self {
        Self {
            attrs: AttrColumns::All,
            vectors: false,
            sparse: false,
            payload: false,
            named: None,
        }
    }
}

impl GetOptions {
    /// Set [`attrs`](Self::attrs).
    #[must_use]
    pub fn attrs(mut self, attrs: AttrColumns) -> Self {
        self.attrs = attrs;
        self
    }

    /// Set [`vectors`](Self::vectors).
    #[must_use]
    pub fn vectors(mut self, on: bool) -> Self {
        self.vectors = on;
        self
    }

    /// Set [`sparse`](Self::sparse).
    #[must_use]
    pub fn sparse(mut self, on: bool) -> Self {
        self.sparse = on;
        self
    }

    /// Set [`payload`](Self::payload).
    #[must_use]
    pub fn payload(mut self, on: bool) -> Self {
        self.payload = on;
        self
    }
}

/// One live record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Record {
    /// Its id.
    pub id: String,
    /// Its attributes, projected as asked.
    pub attrs: Option<Value>,
    /// Its vector, when asked for.
    pub vector: Option<Vec<f32>>,
    /// Its sparse vector, when asked for and it has one.
    pub sparse: Option<SparseVector>,
    /// Its payload, when asked for and it has one (an empty payload is
    /// `Some` of no bytes).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::document::payload_serde"
    )]
    pub payload: Option<Bytes>,
    /// Its vector of the named field asked for, if it has one.
    #[serde(skip)]
    pub(crate) named: Option<Vec<f32>>,
}

/// The records found, the ids or values that found none, and the state read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GetResult {
    /// In the order asked.
    pub records: Vec<Record>,
    /// What found no live record, in the order asked.
    pub missing: Vec<String>,
    /// The manifest generation and WAL seq read.
    pub snapshot: Snapshot,
}

/// Check `ids` before any read: at most [`MAX_GET_IDS`], each a valid id.
pub(crate) fn check_ids(ids: &[&str]) -> Result<()> {
    if ids.len() > MAX_GET_IDS {
        return Err(ItzmaError::InvalidQuery("get takes at most 1,000 ids"));
    }
    for id in ids {
        document::validate_id(id)?;
    }
    Ok(())
}

/// What one id resolved to.
pub(crate) enum Found {
    Doc(Record),
    Missing,
}

/// What a lookup reads, against one manifest.
pub(crate) struct GetOpen<'a> {
    pub(crate) store: &'a dyn ObjectStore,
    pub(crate) namespace: &'a str,
    pub(crate) dim: usize,
    pub(crate) budget: &'a ReadBudget,
    pub(crate) policy: &'a FetchPolicy,
    pub(crate) decoded: Option<&'a DecodedRef>,
    pub(crate) options: &'a GetOptions,
}

/// Live segments already opened by this attempt.
type OpenedMap<'a> = BTreeMap<String, RangedSegment<'a>>;

pub(crate) async fn open_one<'a>(
    open: &GetOpen<'a>,
    segment: String,
) -> Result<(String, RangedSegment<'a>)> {
    let ranged = RangedSegment::open(
        open.store,
        open.namespace,
        &segment,
        open.dim,
        open.budget,
        open.policy,
        open.decoded,
    )
    .await?;
    ranged.load_bloom().await?;
    Ok((segment, ranged))
}

/// Open every live segment not yet open, together.
async fn open_all<'a>(
    open: &GetOpen<'a>,
    manifest: &Manifest,
    cache: &mut OpenedMap<'a>,
) -> Result<()> {
    use futures::stream::{self, StreamExt, TryStreamExt};
    let wanted: Vec<String> = manifest
        .live_segments
        .iter()
        .filter(|segment| !cache.contains_key(*segment))
        .cloned()
        .collect();
    let opened: Vec<(String, RangedSegment<'a>)> = stream::iter(wanted)
        .map(|segment| open_one(open, segment))
        .buffered(FETCH_CONCURRENCY)
        .try_collect()
        .await?;
    cache.extend(opened);
    Ok(())
}

/// Resolve every one of `ids` against `manifest` and `tail`, newest source
/// first. Once the tail leaves an id open, every segment is opened together
/// (an id found in a newer segment still costs the older ones their open and
/// Bloom filter, but no round trip one after another).
async fn run<'a>(
    open: &GetOpen<'a>,
    manifest: &Manifest,
    tail: impl Future<Output = Result<Arc<Layer>>>,
    ids: &BTreeSet<String>,
    cache: &mut OpenedMap<'a>,
) -> Result<BTreeMap<String, Found>> {
    let mut found: BTreeMap<String, Found> = BTreeMap::new();
    let tail = tail.await?;
    resolve_in_layer(open, &tail, ids, &mut found);
    if found.len() < ids.len() {
        open_all(open, manifest, cache).await?;
    }
    for segment in manifest.live_segments.iter().rev() {
        if found.len() == ids.len() {
            break;
        }
        let open_ids: Vec<&str> = ids
            .iter()
            .filter(|id| !found.contains_key(*id))
            .map(String::as_str)
            .collect();
        let has_payload = manifest.payload_segments.contains(segment);
        let named_required = open.options.named.as_ref().is_some_and(|(field, _)| {
            manifest
                .named_segments
                .get(field)
                .is_some_and(|segments| segments.contains(segment))
        });
        let files = (has_payload, named_required);
        resolve_in_segment(open, cache, segment, &open_ids, &mut found, files).await?;
    }
    for id in ids {
        found.entry(id.clone()).or_insert(Found::Missing);
    }
    Ok(found)
}

fn record_of(open: &GetOpen<'_>, doc: &crate::document::Document) -> Record {
    Record {
        id: doc.id.clone(),
        attrs: project(doc.attrs.clone(), &open.options.attrs),
        vector: open.options.vectors.then(|| doc.vector.clone()),
        sparse: if open.options.sparse {
            doc.sparse.clone()
        } else {
            None
        },
        payload: if open.options.payload {
            doc.payload.clone()
        } else {
            None
        },
        named: open
            .options
            .named
            .as_ref()
            .and_then(|(field, _)| doc.named.get(field).cloned()),
    }
}

fn resolve_in_layer(
    open: &GetOpen<'_>,
    layer: &Layer,
    ids: &BTreeSet<String>,
    found: &mut BTreeMap<String, Found>,
) {
    for id in ids {
        if found.contains_key(id) || !layer.holds(id) {
            continue;
        }
        let resolved = match layer.doc(id) {
            Some(doc) => Found::Doc(record_of(open, doc)),
            None => Found::Missing,
        };
        found.insert(id.clone(), resolved);
    }
}

async fn resolve_in_segment<'a>(
    open: &GetOpen<'a>,
    cache: &mut OpenedMap<'a>,
    segment: &str,
    ids: &[&str],
    found: &mut BTreeMap<String, Found>,
    (has_payload, named_required): (bool, bool),
) -> Result<()> {
    let ranged = match cache.entry(segment.to_owned()) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => entry.insert(open_one(open, segment.to_owned()).await?.1),
    };
    let mut rows: Vec<(u32, String)> = Vec::new();
    for (id, at) in ids.iter().zip(ranged.locate_many(ids).await?) {
        match at {
            Located::Doc(row) => rows.push((row, (*id).to_owned())),
            Located::Tombstone => {
                found.insert((*id).to_owned(), Found::Missing);
            }
            Located::No => {}
        }
    }
    if rows.is_empty() {
        return Ok(());
    }
    rows.sort_unstable();
    let row_numbers: Vec<u32> = rows.iter().map(|(row, _)| *row).collect();
    let attrs = if open.options.attrs == AttrColumns::None {
        vec![None; rows.len()]
    } else {
        ranged.attrs_of(&row_numbers).await?
    };
    let vectors = if open.options.vectors {
        Some(ranged.vectors_of(&row_numbers).await?)
    } else {
        None
    };
    let sparse = if open.options.sparse {
        match SparseRows::open(
            open.store,
            open.namespace,
            segment,
            ranged.doc_count(),
            open.budget,
        )
        .await?
        {
            Some(sparse_rows) => Some(sparse_rows.rows_at(&row_numbers).await?),
            None => None,
        }
    } else {
        None
    };
    let payloads = if open.options.payload && has_payload {
        match PayloadRows::open(
            open.store,
            open.namespace,
            segment,
            ranged.doc_count(),
            open.budget,
        )
        .await?
        {
            Some(payload_rows) => Some(payload_rows.rows_at(&row_numbers).await?),
            None => {
                return Err(crate::document::payload::missing(
                    &crate::document::payload::payload_path(open.namespace, segment),
                ));
            }
        }
    } else {
        None
    };
    let named = match &open.options.named {
        Some((field, dim)) => {
            let path = crate::dense::named_path(open.namespace, segment, field);
            match crate::dense::NamedRows::open(
                open.store,
                path.clone(),
                ranged.doc_count(),
                *dim,
                open.budget,
            )
            .await?
            {
                Some(named_rows) => Some(named_rows.rows_at(&row_numbers).await?),
                // The manifest names every segment that holds the field; one
                // it does not name has no sidecar.
                None if named_required => return Err(crate::dense::named_missing(&path)),
                None => None,
            }
        }
        None => None,
    };
    for (at, ((_, id), attrs)) in rows.into_iter().zip(attrs).enumerate() {
        let record = Record {
            named: named.as_ref().and_then(|rows| rows[at].clone()),
            attrs: project(attrs, &open.options.attrs),
            vector: vectors.as_ref().map(|m| m.row(at).to_vec()),
            sparse: sparse.as_ref().and_then(|rows| rows[at].clone()),
            payload: payloads.as_ref().and_then(|rows| rows[at].clone()),
            id: id.clone(),
        };
        found.insert(id, Found::Doc(record));
    }
    Ok(())
}

/// The most values one [`Namespace::lookup`](crate::Namespace::lookup) takes.
pub const MAX_LOOKUP_VALUES: usize = 1_000;

/// What [`Namespace::lookup`](crate::Namespace::lookup) returns of each
/// record: the same choices as [`GetOptions`].
pub type LookupOptions = GetOptions;

/// Check a lookup before any read: the field is a declared, indexed `string`
/// or `set<string>`, and there are at most [`MAX_LOOKUP_VALUES`] values.
pub(crate) fn check_lookup(attrs: &AttrSchema, field: &str, values: &[&str]) -> Result<AttrType> {
    let ty = attrs.get(field).ok_or_else(|| ItzmaError::UnknownAttr {
        field: field.to_owned(),
    })?;
    let indexed = attrs.indexed_field_names().any(|name| name == field);
    if !matches!(ty, AttrType::Text | AttrType::TextSet) || !indexed {
        return Err(ItzmaError::InvalidQuery(
            "a lookup needs an indexed string or set<string> field",
        ));
    }
    if values.len() > MAX_LOOKUP_VALUES {
        return Err(ItzmaError::InvalidQuery(
            "a lookup takes at most 1,000 values",
        ));
    }
    Ok(ty)
}

/// The position in `values` of the first value `attrs` holds in `field`, if
/// any: equal for a `string`, an element for a `set<string>`.
pub(crate) fn first_match(attrs: Option<&Value>, field: &str, values: &[&str]) -> Option<usize> {
    let held = attrs?.get(field)?;
    match held {
        Value::String(s) => values.iter().position(|v| v == s),
        Value::Array(items) => values
            .iter()
            .position(|v| items.iter().any(|item| item.as_str() == Some(v))),
        _ => None,
    }
}

/// Every id that holds one of `values` in `field` in some source, newest or
/// not: a superset of the answer, which the newest-first `get` then narrows.
/// Segments are searched together, and `get` reuses their handles.
async fn lookup_candidates<'a>(
    open: &GetOpen<'a>,
    manifest: &Manifest,
    tail: &Layer,
    field: &str,
    values: &[&str],
    cache: &mut OpenedMap<'a>,
) -> Result<BTreeSet<String>> {
    use futures::stream::{self, StreamExt, TryStreamExt};
    let mut ids = layer_candidates(tail, field, values);
    if values.is_empty() {
        return Ok(ids);
    }
    open_all(open, manifest, cache).await?;
    let cache = &*cache;
    let found: Vec<BTreeSet<String>> = stream::iter(0..manifest.live_segments.len())
        .map(|at| {
            segment_candidates(
                open,
                manifest,
                cache,
                &manifest.live_segments[at],
                field,
                values,
            )
        })
        .buffered(FETCH_CONCURRENCY)
        .try_collect()
        .await?;
    for more in found {
        ids.extend(more);
    }
    Ok(ids)
}

/// The ids in `layer` holding one of `values` in `field`.
fn layer_candidates(layer: &Layer, field: &str, values: &[&str]) -> BTreeSet<String> {
    layer
        .docs()
        .filter(|doc| first_match(doc.attrs.as_ref(), field, values).is_some())
        .map(|doc| doc.id.clone())
        .collect()
}

/// One segment's candidates: through its attribute index when it has one for
/// `field`, else by testing every row's attributes.
async fn segment_candidates(
    open: &GetOpen<'_>,
    manifest: &Manifest,
    cache: &OpenedMap<'_>,
    segment: &str,
    field: &str,
    values: &[&str],
) -> Result<BTreeSet<String>> {
    let ranged = cache.get(segment).ok_or(ItzmaError::InvalidConfig(
        "lookup: a live segment was not opened",
    ))?;
    if let Some(entry) = manifest.attr_indexes.get(segment) {
        let path = crate::attr_index::attr_index_path(open.namespace, segment, entry.generation);
        let index =
            crate::attr_index::open(open.store, open.budget, &path, ranged.doc_count()).await?;
        if let Some(by_value) = index.field(field) {
            let mut rows: Vec<u32> = values
                .iter()
                .flat_map(|v| by_value.rows_eq(&crate::attr_index::Value::Text((*v).to_owned())))
                .collect();
            rows.sort_unstable();
            rows.dedup();
            return Ok(ranged.ids_of(&rows).await?.into_iter().collect());
        }
    }
    let window = ranged.id_attr_window(0..ranged.doc_block_count()).await?;
    let label = ranged.label();
    let mut ids = BTreeSet::new();
    for row in 0..window.ids.len() {
        let attrs = window.attrs.get(row).value(&label)?;
        if first_match(attrs.as_ref(), field, values).is_some() {
            ids.insert(window.ids.get(row).to_owned());
        }
    }
    Ok(ids)
}

/// What one `get` attempt resolves: ids, or the ids a lookup finds.
pub(crate) enum Wanted<'a> {
    Ids(&'a BTreeSet<String>),
    Lookup {
        field: &'a str,
        values: &'a [&'a str],
    },
}

/// [`run`] for `wanted`, against one manifest and tail. A lookup finds its
/// candidates in the same snapshot first.
pub(crate) async fn run_wanted(
    open: &GetOpen<'_>,
    manifest: &Manifest,
    tail: impl Future<Output = Result<Arc<Layer>>>,
    wanted: &Wanted<'_>,
) -> Result<BTreeMap<String, Found>> {
    let mut cache = OpenedMap::new();
    match wanted {
        Wanted::Ids(ids) => run(open, manifest, tail, ids, &mut cache).await,
        Wanted::Lookup { field, values } => {
            let tail = tail.await?;
            let ids = lookup_candidates(open, manifest, &tail, field, values, &mut cache).await?;
            run(
                open,
                manifest,
                std::future::ready(Ok(tail)),
                &ids,
                &mut cache,
            )
            .await
        }
    }
}

/// A lookup's answer from the newest versions of its candidates: those still
/// holding a value, by the value's position then id, each once, under the
/// first value it holds; projected as asked at the end.
pub(crate) fn lookup_answer(
    found: BTreeMap<String, Found>,
    field: &str,
    values: &[&str],
    attrs: &AttrColumns,
) -> (Vec<Record>, Vec<String>) {
    let mut by_value: Vec<Vec<Record>> = vec![Vec::new(); values.len()];
    for (_, found) in found {
        if let Found::Doc(record) = found {
            if let Some(at) = first_match(record.attrs.as_ref(), field, values) {
                by_value[at].push(record);
            }
        }
    }
    // A value asked twice holds its records under its first position; it is
    // missing only if no position holding it found any.
    let matched: BTreeSet<&str> = values
        .iter()
        .zip(&by_value)
        .filter(|(_, records)| !records.is_empty())
        .map(|(value, _)| *value)
        .collect();
    let missing = values
        .iter()
        .filter(|value| !matched.contains(*value))
        .map(|value| (*value).to_owned())
        .collect();
    let records = by_value
        .into_iter()
        .flatten()
        .map(|mut record| {
            record.attrs = project(record.attrs.take(), attrs);
            record
        })
        .collect();
    (records, missing)
}
