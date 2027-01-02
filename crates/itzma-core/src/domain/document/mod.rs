//! The data model: documents, WAL operations, and the per-namespace schema.

pub(crate) mod attrs;
pub(crate) mod columnar;
pub mod columns;
pub(crate) mod geo;
pub(crate) mod geo_point;
pub(crate) mod hit;
pub mod layer;
pub(crate) mod payload;
pub(crate) mod predicate;
pub(crate) mod section;
pub(crate) mod trace;
use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::document::attrs::AttrSchema;
use crate::error::{ItzmaError, Result};

/// Rows per block. A constant of the version, so the layout is a function of
/// the counts alone.
pub(crate) const BLOCK_ROWS: usize = 256;

/// One stored item: an id, a vector, and optional free-form JSON.
///
/// The id is the identity. Upserting a document whose id already exists
/// replaces it wholesale, vector and attributes together.
///
/// # JSON form
///
/// This is what appears inside WAL objects. `attrs` is left out when `None`:
///
/// ```json
/// {"id": "a", "vector": [0.1, 0.2], "attrs": {"title": "hello"}, "sparse": [[3, 0.9]]}
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    /// Caller-chosen identifier, unique within a namespace. Any string.
    pub id: String,
    /// Embedding. Its length must equal the namespace's `dim`, and every
    /// component must be finite.
    pub vector: Vec<f32>,
    /// Arbitrary JSON stored next to the vector and returned on every
    /// [`Hit`](crate::Hit). It is checked against the namespace's attribute
    /// schema on write.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attrs: Option<serde_json::Value>,
    /// An optional sparse vector, searched by
    /// [`Namespace::query_sparse`](crate::Namespace::query_sparse). A
    /// namespace does not declare sparse support up front — some documents
    /// carry one, some don't, the same shape `attrs` has. `None` on a
    /// document written before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparse: Option<SparseVector>,
    /// Opaque bytes stored beside the record and read only by a
    /// [`get`](crate::Namespace::get) that asks for them: chunk
    /// text, typically. Itzma never looks inside, never filters or ranks on
    /// it, and keeps it out of every attribute block. At most
    /// [`MAX_PAYLOAD_BYTES`]. `Some` of an empty value is a payload; `None`
    /// is none. In JSON it is a base64 string.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "payload_serde"
    )]
    pub payload: Option<Bytes>,
    /// Further dense vectors for this record, by the name each was declared
    /// under with [`Schema::with_vector_field`]: a title embedding
    /// beside the body's. Optional per record and per field: a record without
    /// a field's vector is never a candidate of that field's source. Each is
    /// checked against its field's dimension and metric on write. Empty on a
    /// document that has none, and left out of its JSON then.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub named: BTreeMap<String, Vec<f32>>,
}

/// The most bytes one record's payload may hold. A larger body belongs in
/// the application's own store; the cap bounds an object's size, the way
/// [`MAX_ID_BYTES`] does for ids.
pub const MAX_PAYLOAD_BYTES: usize = 1 << 20;

/// `Option<Bytes>` as an optional base64 string (RFC 4648, standard alphabet,
/// padded), which is all a JSON form of a payload needs: the binary WAL never
/// uses it. A string is as small as JSON can make bytes and cheap for a client
/// to decode; an array of byte values was about 4 times the size and about
/// 10 times slower (a Python `get` of 50 payloads of 1 to 256 KiB, release
/// build: about 20 MB/s as an array, about 200 MB/s as base64).
pub(crate) mod payload_serde {
    use bytes::Bytes;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        value: &Option<Bytes>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        value
            .as_deref()
            .map(super::base64::encode)
            .serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Bytes>, D::Error> {
        Option::<String>::deserialize(deserializer)?
            .map(|text| {
                super::base64::decode(&text)
                    .map(Bytes::from)
                    .map_err(serde::de::Error::custom)
            })
            .transpose()
    }
}

/// Standard base64 (RFC 4648 section 4) with padding, strict on the way in:
/// anything outside the alphabet, a bad length or misplaced padding is an
/// error, never skipped.
pub(crate) mod base64 {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub(crate) fn encode(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            let n = u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2]);
            out.push(char::from(ALPHABET[(n >> 18) as usize & 63]));
            out.push(char::from(ALPHABET[(n >> 12) as usize & 63]));
            out.push(if chunk.len() > 1 {
                char::from(ALPHABET[(n >> 6) as usize & 63])
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                char::from(ALPHABET[n as usize & 63])
            } else {
                '='
            });
        }
        out
    }

    fn value(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some(u32::from(c - b'A')),
            b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    pub(crate) fn decode(text: &str) -> Result<Vec<u8>, &'static str> {
        let text = text.as_bytes();
        if !text.len().is_multiple_of(4) {
            return Err("a base64 string's length is a multiple of 4");
        }
        let mut out = Vec::with_capacity(text.len() / 4 * 3);
        let quads = text.len() / 4;
        for (at, quad) in text.chunks(4).enumerate() {
            let last = at + 1 == quads;
            let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
            if pad > 2 || (pad > 0 && !last) {
                return Err("base64 padding is only at the end, and at most two characters");
            }
            let mut n = 0u32;
            for &c in &quad[..4 - pad] {
                n = n << 6 | value(c).ok_or("a character outside the base64 alphabet")?;
            }
            n <<= 6 * pad as u32;
            // Padding stands for bits that must be zero.
            let dropped = match pad {
                0 => 0,
                1 => n & 0xff,
                _ => n & 0xffff,
            };
            if dropped != 0 {
                return Err("base64 padding bits are not zero");
            }
            out.push((n >> 16) as u8);
            if pad < 2 {
                out.push((n >> 8) as u8);
            }
            if pad < 1 {
                out.push(n as u8);
            }
        }
        Ok(out)
    }
}

/// A sparse vector: term id and weight pairs, in the style SPLADE and
/// similar learned-sparse models produce. Itzma assigns no meaning to a term
/// id — it is the caller's own vocabulary (a tokenizer's ids, typically) —
/// and keeps no string dictionary. See
/// [`Namespace::query_sparse`](crate::Namespace::query_sparse).
pub type SparseVector = Vec<(u32, f32)>;

/// The most terms one document's sparse vector may hold. The term count is a
/// `u16` in the WAL object and in `sparse.bin`, and a longer vector is refused
/// by `upsert` with [`ItzmaError::InvalidVector`] before anything is written.
pub const MAX_SPARSE_TERMS: usize = u16::MAX as usize;

/// The most bytes an id may be: a document's `id` on `upsert`, or an id
/// passed to `delete`. An id is a free-form string with no other structure
/// (a UUID, a natural key, whatever the caller already has), but it is
/// stored in every WAL object and segment that touches it, so an unbounded
/// one lets a single write blow up an object's size. 512 bytes covers any
/// realistic key (a UUID is 36) with room to spare.
pub const MAX_ID_BYTES: usize = 512;

/// One mutation recorded in the write-ahead log.
///
/// Ops replay in log order, and within a WAL object in list order. The last
/// op touching an id wins, whether that is an upsert or a delete.
///
/// # JSON form
///
/// Externally tagged, snake_case:
///
/// ```json
/// [{"upsert": {"id": "a", "vector": [1.0, 2.0]}}, {"delete": "b"}]
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WalOp {
    /// Insert the document, or replace the one with the same id.
    Upsert(Document),
    /// Remove the document with this id. Deleting an id that does not exist
    /// is not an error.
    Delete(String),
}

/// How distance between two vectors is measured.
///
/// The choice is made once per namespace. Every metric is reported so that
/// **lower means closer**; see [`crate::search::distance`] for the exact
/// formulas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    /// Angle between vectors, reported as `1 - cosine similarity`. Ignores
    /// vector length. Zero vectors are rejected on write.
    Cosine,
    /// Squared Euclidean distance. The square root is skipped because it does
    /// not change the ordering.
    L2,
    /// Inner product, negated so that a larger dot product sorts first.
    Dot,
}

/// The shape every document in a namespace must have.
///
/// Fixed when the namespace is created and stored in its manifest, and again in
/// `schema.json`, which is written once and never changed. It cannot be
/// changed afterwards; make a new namespace instead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Schema {
    /// Number of components in every vector. Must be at least 1.
    pub dim: usize,
    /// Distance metric used by queries.
    pub metric: Metric,
    /// The typed attribute fields. Empty means the namespace takes
    /// no attributes. A schemaless value has none declared and
    /// stays free-form; nothing public can build that state.
    #[serde(
        default = "AttrSchema::free_form",
        skip_serializing_if = "AttrSchema::is_free_form"
    )]
    pub attrs: AttrSchema,
    /// The id convention that makes records chunks of a parent, so
    /// a parent's chunks sort together and a chunk's neighbours are found by
    /// computed ids. `None` is a namespace with no such convention, which
    /// behaves as every namespace did before and is stored without the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunks: Option<ChunkIds>,
    /// The named vector fields, each with its own dimension and
    /// metric, beside the default vector, which stays required. Empty is a
    /// namespace with only the default vector, stored as it always was.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub vector_fields: BTreeMap<String, VectorField>,
}

/// One named vector field of a [`Schema`]: its dimension and the
/// metric its queries use. The default vector's `dim` and `metric` are not
/// repeated here; a field may differ from them, since a title and a body
/// often come from different models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VectorField {
    /// Number of components in the field's vectors, at least 1.
    pub dim: usize,
    /// Distance metric the field's queries use.
    pub metric: Metric,
}

impl VectorField {
    /// A field of `dim` components compared with `metric`.
    #[must_use]
    pub const fn new(dim: usize, metric: Metric) -> Self {
        Self { dim, metric }
    }
}

/// The most named vector fields a schema may declare.
pub const MAX_VECTOR_FIELDS: usize = 8;

/// The id convention of a namespace whose records are chunks of parent
/// documents: an id ending in the `separator` and exactly `width`
/// decimal digits is chunk `position` of the parent named by what comes
/// before, as `doc-17#0004` is chunk 4 of `doc-17` with `'#'` and width 4.
///
/// Positions are zero-padded, and segments are sorted by id, so a parent's
/// chunks are contiguous in every segment and its neighbours are a block or
/// two apart. Any other id is not a chunk (it may be a parent record); writes
/// never refuse an id for its shape.
///
/// # Examples
///
/// ```
/// use itzma_core::ChunkIds;
///
/// let ids = ChunkIds::new('#', 4);
/// assert_eq!(ids.split("doc-17#0004"), Some(("doc-17", 4)));
/// assert_eq!(ids.split("doc-17"), None);
/// assert_eq!(ids.id("doc-17", 5).as_deref(), Some("doc-17#0005"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ChunkIds {
    /// The character between the parent and the position. Not an ASCII
    /// digit, a `/` or a control character.
    pub separator: char,
    /// How many decimal digits the position has, zero-padded: 1 to
    /// [`MAX_CHUNK_WIDTH`].
    pub width: u8,
}

/// The widest position a [`ChunkIds`] convention may use, so every position
/// fits a `u32`.
pub const MAX_CHUNK_WIDTH: u8 = 9;

impl ChunkIds {
    /// Chunk ids ending in `separator` and `width` digits.
    #[must_use]
    pub const fn new(separator: char, width: u8) -> Self {
        Self { separator, width }
    }

    /// Check the convention.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidSchema`] for a width outside 1 to
    /// [`MAX_CHUNK_WIDTH`], or a separator that is an ASCII digit, a `/` or a
    /// control character.
    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_CHUNK_WIDTH).contains(&self.width) {
            return Err(ItzmaError::InvalidSchema(
                "a chunk id width is 1 to 9 digits",
            ));
        }
        if self.separator.is_ascii_digit() || self.separator == '/' || self.separator.is_control() {
            return Err(ItzmaError::InvalidSchema(
                "a chunk id separator is not a digit, a slash or a control character",
            ));
        }
        Ok(())
    }

    /// The parent and position of `id` when it is a chunk: it ends in the
    /// separator and exactly `width` ASCII digits, with a parent before them.
    /// Anything else is `None`.
    #[must_use]
    pub fn split<'a>(&self, id: &'a str) -> Option<(&'a str, u32)> {
        let width = usize::from(self.width);
        let at = id.len().checked_sub(width)?;
        let digits = id.get(at..)?;
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let parent = id.get(..at)?.strip_suffix(self.separator)?;
        if parent.is_empty() {
            return None;
        }
        digits.parse().ok().map(|position| (parent, position))
    }

    /// The id of chunk `position` of `parent`, zero-padded; `None` when the
    /// position needs more digits than the convention has.
    #[must_use]
    pub fn id(&self, parent: &str, position: u32) -> Option<String> {
        let width = usize::from(self.width);
        let digits = position.to_string();
        if digits.len() > width {
            return None;
        }
        Some(format!(
            "{parent}{}{digits:0>width$}",
            self.separator,
            width = width
        ))
    }
}

impl Schema {
    /// A schema with no attribute fields: documents may carry no `attrs`.
    /// Declare fields with [`with_attrs`](Self::with_attrs).
    pub const fn new(dim: usize, metric: Metric) -> Self {
        Self {
            dim,
            metric,
            attrs: AttrSchema::new(),
            chunks: None,
            vector_fields: BTreeMap::new(),
        }
    }

    /// This schema with a named vector field `name`, declared
    /// beside the default vector. [`Namespace::create`](crate::Namespace::create)
    /// checks the declaration with [`check_vector_fields`](Self::check_vector_fields)
    /// before any storage call. A later call with the same name replaces it.
    #[must_use]
    pub fn with_vector_field(mut self, name: impl Into<String>, field: VectorField) -> Self {
        self.vector_fields.insert(name.into(), field);
        self
    }

    /// Check the declared named vector fields: at most [`MAX_VECTOR_FIELDS`],
    /// each name of 1 to 64 characters from `[A-Za-z0-9_]` (the rule attribute
    /// names follow; a name may equal an attribute's, since the two are
    /// separate), each dimension at least 1.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidSchema`] for any of those.
    pub fn check_vector_fields(&self) -> Result<()> {
        if self.vector_fields.len() > MAX_VECTOR_FIELDS {
            return Err(ItzmaError::InvalidSchema("too many named vector fields"));
        }
        let well_formed = |name: &String| {
            (1..=64).contains(&name.len())
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        };
        if !self.vector_fields.keys().all(well_formed) {
            return Err(ItzmaError::InvalidSchema(
                "named vector field names must match [A-Za-z0-9_]{1,64}",
            ));
        }
        if self.vector_fields.values().any(|field| field.dim == 0) {
            return Err(ItzmaError::InvalidSchema(
                "a named vector field has at least one component",
            ));
        }
        Ok(())
    }

    /// Check a vector for the named field `name` against its own dimension and
    /// metric, as [`validate`](Self::validate) does for the default vector.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidVector`] if no field has that name, a component
    ///   is not finite, or the field is cosine and the vector is all zero.
    /// - [`ItzmaError::DimensionMismatch`] if the length is not the field's.
    pub fn validate_field(&self, name: &str, vector: &[f32]) -> Result<()> {
        let field = self
            .vector_fields
            .get(name)
            .ok_or(ItzmaError::InvalidVector("unknown named vector field"))?;
        check_vector(field.dim, field.metric, vector)
    }

    /// This schema with the chunk id convention `chunks`.
    /// [`Namespace::create`](crate::Namespace::create) checks it with
    /// [`ChunkIds::validate`] before any storage call.
    #[must_use]
    pub fn with_chunks(mut self, chunks: ChunkIds) -> Self {
        self.chunks = Some(chunks);
        self
    }
    /// This schema with the attribute fields `attrs`.
    #[must_use]
    pub fn with_attrs(mut self, attrs: AttrSchema) -> Self {
        self.attrs = attrs;
        self
    }

    /// Check a vector against this schema without touching storage.
    ///
    /// Used on every document written and on every query vector.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::DimensionMismatch`] if `vector.len() != self.dim`.
    /// - [`ItzmaError::InvalidVector`] if any component is NaN or infinite, or
    ///   if the metric is [`Metric::Cosine`] and every component is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use itzma_core::{Metric, Schema};
    ///
    /// let schema = Schema::new(2, Metric::Cosine);
    /// assert!(schema.validate(&[1.0, 0.5]).is_ok());
    /// assert!(schema.validate(&[1.0]).is_err());
    /// assert!(schema.validate(&[0.0, 0.0]).is_err());
    /// ```
    pub fn validate(&self, vector: &[f32]) -> Result<()> {
        check_vector(self.dim, self.metric, vector)
    }
}

/// The checks of [`Schema::validate`] for a vector of `dim` components under
/// `metric`, shared with the named fields.
fn check_vector(dim: usize, metric: Metric, vector: &[f32]) -> Result<()> {
    if vector.len() != dim {
        return Err(ItzmaError::DimensionMismatch {
            expected: dim,
            got: vector.len(),
        });
    }
    if vector.iter().any(|x| !x.is_finite()) {
        return Err(ItzmaError::InvalidVector("non-finite component"));
    }
    if metric == Metric::Cosine && vector.iter().all(|x| *x == 0.0) {
        return Err(ItzmaError::InvalidVector("zero vector under cosine"));
    }
    Ok(())
}

/// Check an id's shape without touching storage: not empty, not longer than
/// [`MAX_ID_BYTES`]. Shared by [`Document::validate_id`] (a document's `id`
/// on `upsert`) and by `Namespace::delete`, which has no `Document` to hang
/// the check on.
///
/// # Errors
///
/// [`ItzmaError::InvalidId`] if the id is empty or over the limit.
pub(crate) fn validate_id(id: &str) -> Result<()> {
    if id.is_empty() {
        return Err(ItzmaError::InvalidId("empty"));
    }
    if id.len() > MAX_ID_BYTES {
        return Err(ItzmaError::InvalidId("too long"));
    }
    Ok(())
}

impl Document {
    /// Check this document's id without touching storage. Called on every
    /// upsert, before [`validate_sparse`](Self::validate_sparse).
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidId`] if the id is empty or longer than
    /// [`MAX_ID_BYTES`].
    pub fn validate_id(&self) -> Result<()> {
        validate_id(&self.id)
    }

    /// Check this document's payload, if it has one, without touching
    /// storage. Called on every upsert, with the other checks.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidVector`] if it is longer than
    /// [`MAX_PAYLOAD_BYTES`] (the same error the other per-record size
    /// limits give).
    pub fn validate_payload(&self) -> Result<()> {
        match &self.payload {
            Some(payload) if payload.len() > MAX_PAYLOAD_BYTES => {
                Err(ItzmaError::InvalidVector("payload over 1 MiB"))
            }
            _ => Ok(()),
        }
    }

    /// Check this document's named vectors, if it has any, against the
    /// schema's declared fields without touching storage. Called on every
    /// upsert, with the other checks.
    ///
    /// # Errors
    ///
    /// As [`Schema::validate_field`], for the first vector that fails.
    pub fn validate_named(&self, schema: &Schema) -> Result<()> {
        self.named
            .iter()
            .try_for_each(|(name, vector)| schema.validate_field(name, vector))
    }

    /// Check this document's sparse vector, if it has one, without touching
    /// storage. Called on every upsert, after
    /// [`Schema::validate`](Schema::validate).
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidVector`] if the same term id appears twice, a
    /// weight is NaN or infinite, or there are more than [`MAX_SPARSE_TERMS`]
    /// terms (the stored term count is a `u16`).
    pub fn validate_sparse(&self) -> Result<()> {
        match &self.sparse {
            None => Ok(()),
            Some(sparse) => validate_sparse_terms(
                sparse.iter().map(|(term, _)| *term),
                sparse.iter().map(|(_, weight)| *weight),
            ),
        }
    }
}

/// The checks of [`Document::validate_sparse`] on terms and weights given
/// apart, so a columnar batch runs exactly the same ones.
pub(crate) fn validate_sparse_terms(
    terms: impl ExactSizeIterator<Item = u32>,
    mut weights: impl Iterator<Item = f32>,
) -> Result<()> {
    if terms.len() > MAX_SPARSE_TERMS {
        return Err(ItzmaError::InvalidVector("too many sparse terms"));
    }
    if weights.any(|weight| !weight.is_finite()) {
        return Err(ItzmaError::InvalidVector("non-finite sparse weight"));
    }
    let mut seen = std::collections::HashSet::with_capacity(terms.len());
    let mut terms = terms;
    if terms.any(|term| !seen.insert(term)) {
        return Err(ItzmaError::InvalidVector(
            "duplicate term id in sparse vector",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema(metric: Metric) -> Schema {
        Schema::new(3, metric)
    }

    fn planned() -> Schema {
        Schema::new(3, Metric::L2)
            .with_vector_field("title", VectorField::new(2, Metric::Cosine))
            .with_vector_field("body", VectorField::new(4, Metric::L2))
    }

    #[test]
    fn field_names_follow_the_attribute_name_rule_and_nine_fields_are_refused() {
        assert!(planned().check_vector_fields().is_ok());
        for bad in ["", "has space", "dash-ed", "slash/", &"x".repeat(65)] {
            let schema =
                Schema::new(3, Metric::L2).with_vector_field(bad, VectorField::new(2, Metric::L2));
            assert!(
                matches!(
                    schema.check_vector_fields(),
                    Err(ItzmaError::InvalidSchema(_))
                ),
                "{bad:?}"
            );
        }
        let mut nine = Schema::new(3, Metric::L2);
        for at in 0..9 {
            nine = nine.with_vector_field(format!("f{at}"), VectorField::new(2, Metric::L2));
        }
        assert!(nine.check_vector_fields().is_err());
        let mut eight = Schema::new(3, Metric::L2);
        for at in 0..8 {
            eight = eight.with_vector_field(format!("f{at}"), VectorField::new(2, Metric::L2));
        }
        assert!(eight.check_vector_fields().is_ok());
    }

    #[test]
    fn a_field_with_no_components_is_refused() {
        let schema =
            Schema::new(3, Metric::L2).with_vector_field("t", VectorField::new(0, Metric::L2));
        assert!(schema.check_vector_fields().is_err());
    }

    #[test]
    fn a_field_name_may_equal_an_attribute_name() {
        let schema = Schema::new(3, Metric::L2)
            .with_attrs(crate::AttrSchema::new().field("title", crate::AttrType::Text))
            .with_vector_field("title", VectorField::new(2, Metric::L2));
        assert!(schema.check_vector_fields().is_ok());
    }

    #[test]
    fn a_named_vector_is_checked_against_its_own_dim_and_metric() {
        let schema = planned();
        assert!(schema.validate_field("title", &[1.0, 0.0]).is_ok());
        assert!(schema.validate_field("body", &[1.0, 0.0, 0.0, 0.5]).is_ok());
        assert!(matches!(
            schema.validate_field("title", &[1.0, 0.0, 0.0]),
            Err(ItzmaError::DimensionMismatch {
                expected: 2,
                got: 3
            })
        ));
        assert!(matches!(
            schema.validate_field("body", &[1.0, f32::NAN, 0.0, 0.0]),
            Err(ItzmaError::InvalidVector(_))
        ));
        assert!(matches!(
            schema.validate_field("nope", &[1.0]),
            Err(ItzmaError::InvalidVector(_))
        ));
    }

    #[test]
    fn a_zero_vector_is_refused_per_field_only_under_cosine() {
        let schema = planned();
        assert!(schema.validate_field("title", &[0.0, 0.0]).is_err());
        assert!(schema.validate_field("body", &[0.0; 4]).is_ok());
    }

    #[test]
    fn document_json_omits_named_when_empty_and_round_trips_it_when_not() {
        let mut d = Document {
            id: "a".into(),
            vector: vec![1.0, 0.0, 0.0],
            attrs: None,
            sparse: None,
            payload: None,
            named: Default::default(),
        };
        let json = serde_json::to_string(&d).unwrap();
        assert!(!json.contains("named"), "{json}");
        d.named.insert("title".into(), vec![0.5, 0.25]);
        let json = serde_json::to_string(&d).unwrap();
        assert!(json.contains(r#""named":{"title":[0.5,0.25]}"#), "{json}");
        let back: Document = serde_json::from_str(&json).unwrap();
        assert_eq!(back, d);
        let old: Document = serde_json::from_str(r#"{"id":"a","vector":[1.0]}"#).unwrap();
        assert!(old.named.is_empty());
    }

    #[test]
    fn validate_named_checks_every_vector_of_the_document() {
        let schema = planned();
        let mut d = Document {
            id: "a".into(),
            vector: vec![1.0, 0.0, 0.0],
            attrs: None,
            sparse: None,
            payload: None,
            named: Default::default(),
        };
        assert!(d.validate_named(&schema).is_ok());
        d.named.insert("title".into(), vec![1.0, 0.0]);
        d.named.insert("body".into(), vec![1.0, 0.0, 0.0, 0.0]);
        assert!(d.validate_named(&schema).is_ok());
        d.named.insert("body".into(), vec![1.0]);
        assert!(d.validate_named(&schema).is_err());
    }

    #[test]
    fn schema_json_carries_attrs_and_reads_old_json_as_free_form() {
        let typed = Schema::new(2, Metric::L2)
            .with_attrs(crate::AttrSchema::new().field("price", crate::AttrType::Number));
        let json = serde_json::to_string(&typed).unwrap();
        assert_eq!(
            json,
            r#"{"dim":2,"metric":"l2","attrs":{"price":"number"}}"#
        );
        assert_eq!(serde_json::from_str::<Schema>(&json).unwrap(), typed);

        let old: Schema = serde_json::from_str(r#"{"dim":2,"metric":"l2"}"#).unwrap();
        assert!(old.attrs.is_free_form());
        assert_eq!(
            serde_json::to_string(&old).unwrap(),
            r#"{"dim":2,"metric":"l2"}"#,
            "a free-form schema writes no attrs"
        );
    }

    #[test]
    fn validate_accepts_good_vector() {
        assert!(schema(Metric::L2).validate(&[1.0, 2.0, 3.0]).is_ok());
    }

    #[test]
    fn validate_rejects_wrong_dim() {
        let err = schema(Metric::L2).validate(&[1.0, 2.0]).unwrap_err();
        assert!(matches!(
            err,
            ItzmaError::DimensionMismatch {
                expected: 3,
                got: 2
            }
        ));
    }

    #[test]
    fn validate_rejects_non_finite() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = schema(Metric::L2).validate(&[1.0, bad, 3.0]).unwrap_err();
            assert!(matches!(err, ItzmaError::InvalidVector(_)));
        }
    }

    #[test]
    fn validate_rejects_zero_vector_only_for_cosine() {
        let zero = [0.0, 0.0, 0.0];
        assert!(matches!(
            schema(Metric::Cosine).validate(&zero),
            Err(ItzmaError::InvalidVector(_))
        ));
        assert!(schema(Metric::L2).validate(&zero).is_ok());
        assert!(schema(Metric::Dot).validate(&zero).is_ok());
    }

    #[test]
    fn wal_op_json_roundtrip() {
        let ops = vec![
            WalOp::Upsert(Document {
                id: "a".into(),
                vector: vec![0.1, -2.5, 3.0],
                attrs: Some(serde_json::json!({"k": "v"})),
                sparse: None,
                payload: None,
                named: Default::default(),
            }),
            WalOp::Delete("b".into()),
        ];
        let json = serde_json::to_vec(&ops).unwrap();
        let back: Vec<WalOp> = serde_json::from_slice(&json).unwrap();
        assert_eq!(ops, back);
    }

    fn sparse_doc(id: &str, terms: &[(u32, f32)]) -> Document {
        Document {
            id: id.into(),
            vector: vec![1.0, 2.0, 3.0],
            attrs: None,
            sparse: Some(terms.to_vec()),
            payload: None,
            named: Default::default(),
        }
    }

    #[test]
    fn validate_sparse_accepts_none_and_distinct_terms() {
        let mut d = sparse_doc("a", &[(3, 0.5), (10, 0.25)]);
        assert!(d.validate_sparse().is_ok());
        d.sparse = None;
        assert!(d.validate_sparse().is_ok());
    }

    #[test]
    fn validate_sparse_rejects_a_duplicate_term_id() {
        let d = sparse_doc("a", &[(3, 0.5), (3, 0.25)]);
        let err = d.validate_sparse().unwrap_err();
        assert!(matches!(err, ItzmaError::InvalidVector(_)));
    }

    #[test]
    fn validate_sparse_allows_exactly_the_most_terms_and_refuses_one_more() {
        let terms = |n: u32| (0..n).map(|t| (t, 1.0)).collect::<Vec<_>>();
        let at_limit = sparse_doc("a", &terms(MAX_SPARSE_TERMS as u32));
        assert!(at_limit.validate_sparse().is_ok());
        let over = sparse_doc("a", &terms(MAX_SPARSE_TERMS as u32 + 1));
        assert!(matches!(
            over.validate_sparse(),
            Err(ItzmaError::InvalidVector("too many sparse terms"))
        ));
    }

    #[test]
    fn validate_sparse_rejects_a_non_finite_weight() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let d = sparse_doc("a", &[(1, 0.5), (2, bad)]);
            assert!(matches!(
                d.validate_sparse(),
                Err(ItzmaError::InvalidVector(_))
            ));
        }
    }

    fn doc_with_id(id: &str) -> Document {
        Document {
            id: id.into(),
            vector: vec![1.0, 2.0, 3.0],
            attrs: None,
            sparse: None,
            payload: None,
            named: Default::default(),
        }
    }

    #[test]
    fn validate_id_rejects_empty() {
        let err = doc_with_id("").validate_id().unwrap_err();
        assert!(matches!(err, ItzmaError::InvalidId(_)));
    }

    #[test]
    fn validate_id_allows_exactly_the_limit_and_refuses_one_more() {
        let at_limit = "a".repeat(MAX_ID_BYTES);
        assert!(doc_with_id(&at_limit).validate_id().is_ok());

        let over = "a".repeat(MAX_ID_BYTES + 1);
        assert!(matches!(
            doc_with_id(&over).validate_id(),
            Err(ItzmaError::InvalidId("too long"))
        ));
    }

    #[test]
    fn payload_is_omitted_from_json_when_none_and_round_trips_when_set() {
        let mut d = doc_with_id("a");
        let json = serde_json::to_value(&d).unwrap();
        assert!(json.get("payload").is_none(), "none must be omitted");
        d.payload = Some(Bytes::from_static(b"hi"));
        let json = serde_json::to_value(&d).unwrap();
        assert_eq!(json["payload"], serde_json::json!("aGk="));
        assert_eq!(serde_json::from_value::<Document>(json).unwrap(), d);
        // An empty payload is a payload, not none.
        d.payload = Some(Bytes::new());
        let back: Document = serde_json::from_value(serde_json::to_value(&d).unwrap()).unwrap();
        assert_eq!(back.payload, Some(Bytes::new()));
    }

    #[test]
    fn base64_matches_the_rfc_4648_vectors_and_round_trips() {
        for (plain, encoded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64::encode(plain.as_bytes()), encoded);
            assert_eq!(base64::decode(encoded).unwrap(), plain.as_bytes());
        }
        // Every length and every byte value, including ones that need `+` and `/`.
        let all: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        for len in 0..all.len().min(300) {
            let text = base64::encode(&all[..len]);
            assert_eq!(base64::decode(&text).unwrap(), &all[..len], "{len}");
        }
        assert_eq!(base64::encode(&[0xfb, 0xff, 0xbf]), "+/+/");
    }

    #[test]
    fn base64_refuses_what_is_not_canonical() {
        for bad in [
            "Zg=",      // length
            "Zg",       // length
            "Zm9v!",    // length and alphabet
            "Zm9*",     // outside the alphabet
            "Zm 9",     // whitespace is not skipped
            "Z===",     // three padding characters
            "Zg==Zm9v", // padding before the end
            "Zh==",     // padding bits that are not zero
            "Zm9=",     // padding bits that are not zero
            "Zm=v",     // padding in the middle of a quad
        ] {
            assert!(base64::decode(bad).is_err(), "{bad:?} decoded");
        }
    }

    #[test]
    fn a_payload_that_is_not_base64_is_a_json_error() {
        let bad = serde_json::json!({ "id": "a", "vector": [1.0], "payload": "not base64!" });
        assert!(serde_json::from_value::<Document>(bad).is_err());
        let array = serde_json::json!({ "id": "a", "vector": [1.0], "payload": [104, 105] });
        assert!(serde_json::from_value::<Document>(array).is_err());
    }

    #[test]
    fn validate_payload_allows_exactly_the_limit_and_refuses_one_more() {
        let mut d = doc_with_id("a");
        assert!(d.validate_payload().is_ok());
        d.payload = Some(Bytes::from(vec![0u8; MAX_PAYLOAD_BYTES]));
        assert!(d.validate_payload().is_ok());
        d.payload = Some(Bytes::from(vec![0u8; MAX_PAYLOAD_BYTES + 1]));
        assert!(matches!(
            d.validate_payload(),
            Err(ItzmaError::InvalidVector(_))
        ));
    }

    #[test]
    fn split_reads_prefix_and_position_and_refuses_everything_else() {
        let ids = ChunkIds::new('#', 4);
        for (id, want) in [
            ("doc-17#0004", Some(("doc-17", 4))),
            ("doc-17#0000", Some(("doc-17", 0))),
            ("doc-17#9999", Some(("doc-17", 9999))),
            // The separator may appear in the parent.
            ("a#b#0004", Some(("a#b", 4))),
            ("doc-17#4", None),
            ("doc-17#00045", None),
            ("doc-17", None),
            ("#0004", None),
            ("", None),
            ("0004", None),
            ("doc-17-0004", None),
            ("doc-17#000x", None),
            ("doc-17#0004\n", None),
            // Non-ASCII digits are not digits here.
            ("doc-17#\u{0664}\u{0664}\u{0664}\u{0664}", None),
            ("é#0001", Some(("é", 1))),
        ] {
            assert_eq!(ids.split(id), want, "{id:?}");
        }
        let wide = ChunkIds::new('→', 9);
        assert_eq!(wide.split("p→000000042"), Some(("p", 42)));
        assert_eq!(wide.split("p→999999999"), Some(("p", 999_999_999)));
        // A cut in the middle of a multi-byte character is no chunk, not a panic.
        assert_eq!(ChunkIds::new('#', 2).split("é#"), None);
    }

    #[test]
    fn id_zero_pads_and_refuses_a_position_that_needs_more_digits_than_width() {
        let ids = ChunkIds::new('#', 4);
        assert_eq!(ids.id("doc-17", 0).as_deref(), Some("doc-17#0000"));
        assert_eq!(ids.id("doc-17", 42).as_deref(), Some("doc-17#0042"));
        assert_eq!(ids.id("doc-17", 9999).as_deref(), Some("doc-17#9999"));
        assert_eq!(ids.id("doc-17", 10_000), None);
        assert_eq!(ids.id("doc-17", u32::MAX), None);
        // `id` and `split` agree.
        for position in [0, 1, 17, 999, 9999] {
            let id = ids.id("p", position).unwrap();
            assert_eq!(ids.split(&id), Some(("p", position)));
        }
    }

    #[test]
    fn a_chunk_convention_is_checked() {
        assert!(ChunkIds::new('#', 1).validate().is_ok());
        assert!(ChunkIds::new('#', MAX_CHUNK_WIDTH).validate().is_ok());
        assert!(ChunkIds::new('_', 4).validate().is_ok());
        for bad in [
            ChunkIds::new('#', 0),
            ChunkIds::new('#', MAX_CHUNK_WIDTH + 1),
            ChunkIds::new('7', 4),
            ChunkIds::new('/', 4),
            ChunkIds::new('\n', 4),
            ChunkIds::new('\u{0}', 4),
        ] {
            assert!(
                matches!(bad.validate(), Err(ItzmaError::InvalidSchema(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn chunk_ids_serialize_in_the_schema_and_a_schema_without_them_is_unchanged() {
        let plain = Schema::new(3, Metric::L2);
        let json = serde_json::to_string(&plain).unwrap();
        assert!(!json.contains("chunks"), "{json}");
        let chunked = plain.clone().with_chunks(ChunkIds::new('#', 4));
        let json = serde_json::to_value(&chunked).unwrap();
        assert_eq!(
            json["chunks"],
            serde_json::json!({"separator": "#", "width": 4})
        );
        assert_eq!(serde_json::from_value::<Schema>(json).unwrap(), chunked);
        // A schema written before the field existed reads without one.
        let old = r#"{"dim":3,"metric":"l2"}"#;
        assert_eq!(serde_json::from_str::<Schema>(old).unwrap().chunks, None);
    }

    #[test]
    fn validate_id_accepts_a_normal_id() {
        assert!(doc_with_id("doc-1").validate_id().is_ok());
    }

    #[test]
    fn sparse_field_round_trips_and_is_omitted_when_none() {
        let with = sparse_doc("a", &[(1, 0.5)]);
        let json = serde_json::to_value(&with).unwrap();
        assert_eq!(json["sparse"], serde_json::json!([[1, 0.5]]));
        let back: Document = serde_json::from_value(json).unwrap();
        assert_eq!(back, with);

        let without = Document {
            id: "b".into(),
            vector: vec![1.0],
            attrs: None,
            sparse: None,
            payload: None,
            named: Default::default(),
        };
        let json = serde_json::to_value(&without).unwrap();
        assert!(
            json.get("sparse").is_none(),
            "sparse must be omitted, not null, when None"
        );

        // A pre-existing WAL object, written before this field existed, must
        // still decode: no "sparse" key at all.
        let old = serde_json::json!({"id": "c", "vector": [1.0]});
        let decoded: Document = serde_json::from_value(old).unwrap();
        assert_eq!(decoded.sparse, None);
    }
}
