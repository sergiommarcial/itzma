//! Encoding and decoding of one WAL object, format versions 2 through 5,
//! and the fence that garbage collection leaves in place of an old one.
//!
//! Bytes in, bytes out: nothing here touches the object store. The layout is
//! a 13-byte header followed by a payload:
//!
//! | Field | Contents |
//! |---|---|
//! | Magic | `ITZW` |
//! | `format_version` | u32, 2 or 3 |
//! | Codec | u8: 0 payload is the body, 1 payload is a ZSTD frame of the body |
//! | `body_len` | u32, the body's length once decompressed |
//!
//! Version 3 is written for keyed batches. It has one more field after
//! `body_len`, the caller's idempotency key: a `key_len` byte (1 to 128) and
//! that many UTF-8 bytes. Everything after it is exactly the version 2 payload.
//! The key sits in the header, uncompressed, so a writer looking for an earlier
//! attempt can read it with a ranged GET of [`HEADER_PEEK_LEN`] bytes.
//!
//! The body is a fixed list of columns, all integers little-endian: counts
//! (`op_count`, `upsert_count`, `dim`), one kind byte per op, the ids, the
//! vectors as four byte planes, and the attributes as length-prefixed JSON.
//! Operation order and duplicates are kept, because the last op on an id in a
//! batch wins. A new column would be a new format version — version 4 adds
//! exactly one: a sparse-vector column after the attributes, one entry per
//! upsert, `term_count` u16 then that many `(term_id u32, weight f32)` pairs.
//! Version 5 is version 4 with the version-3 idempotency key in
//! the header. Both are opt-in per batch: [`encode`]/[`encode_keyed`] only
//! step up to them when at least one op in the batch actually carries a
//! sparse vector, so an ordinary batch is unaffected and stays at version 2
//! or 3 forever.
//!
//! A fence is not a batch. It is 8 bytes, the magic `ITZF` and a u32 version
//! (1), and it stands at the key of a WAL object that garbage collection
//! removed. Put-if-absent still fails there, which is all it is for. It
//! carries no key and no ops, so decoding one is an error that says so
//! ([`fenced`]) and the reader decides what that means.

use std::borrow::Cow;
use std::io::Read;

use bytes::Bytes;

use crate::columns::{AttrColumn, DocColumns};
use crate::document::{Document, SparseVector, WalOp};
use crate::error::{ItzmaError, Result};
use crate::wal::WalEntry;

const MAGIC: [u8; 4] = *b"ITZW";
const FENCE_MAGIC: [u8; 4] = *b"ITZF";
const FENCE_VERSION: u32 = 1;
/// The size of a fence. Every real object is longer than its 13-byte header,
/// so a listing can tell a fence by size alone.
pub(crate) const FENCE_LEN: usize = 8;
const V2: u32 = 2;
const V3: u32 = 3;
/// Version 2's body plus a sparse-vector column. Unkeyed.
const V4: u32 = 4;
/// Version 4's body with version 3's idempotency key in the header. Keyed.
const V5: u32 = 5;
/// Version 6: a flags byte after `body_len` says which of a key, a sparse
/// column and a payload column the object has. Written only with a payload
/// column.
const V6: u32 = 6;
const FLAG_KEY: u8 = 1;
const FLAG_SPARSE: u8 = 2;
/// A payload column after the sparse column. Flag value 4 is unassigned.
const FLAG_PAYLOAD: u8 = 8;
/// A named-vector column after the payload column. A version 6
/// object has an envelope, a payload column, a named column or any of them.
const FLAG_NAMED: u8 = 16;
/// The most named fields one body holds, which is the most a schema declares.
const MAX_NAMED_FIELDS: usize = crate::document::MAX_VECTOR_FIELDS;
/// The longest field name in a named column, as in a schema.
const MAX_FIELD_NAME_LEN: usize = 64;
/// The fixed part of a binary header: magic, version, codec and `body_len`.
pub(crate) const HEADER_LEN: usize = 13;
/// The longest idempotency key, in bytes.
pub(crate) const MAX_KEY_LEN: usize = 128;
/// How many bytes from the start of an object always hold its whole header,
/// key included.
pub(crate) const HEADER_PEEK_LEN: usize = HEADER_LEN + 1 + MAX_KEY_LEN;
pub(crate) const COUNTS_LEN: usize = 12;
const CODEC_RAW: u8 = 0;
const CODEC_ZSTD: u8 = 1;
/// Level 1, not ZSTD's default 3: the same size or smaller on SIFT and
/// GloVe batches and 30 to 50% faster to write. A frame decodes the same
/// whatever level wrote it.
const ZSTD_LEVEL: i32 = 1;
const KIND_UPSERT: u8 = 0;
const KIND_DELETE: u8 = 1;

/// Whether an object starts with the WAL magic.
pub(crate) fn is_binary(bytes: &[u8]) -> bool {
    bytes.starts_with(&MAGIC)
}

/// The fence object: `ITZF` and the version, 8 bytes.
pub(crate) fn fence() -> Bytes {
    let mut out = Vec::with_capacity(FENCE_LEN);
    out.extend_from_slice(&FENCE_MAGIC);
    out.extend_from_slice(&FENCE_VERSION.to_le_bytes());
    Bytes::from(out)
}

/// Whether an object starts with the fence magic. [`check_fence`] says whether
/// it is a good one.
pub(crate) fn is_fence(bytes: &[u8]) -> bool {
    bytes.starts_with(&FENCE_MAGIC)
}

/// Check that `bytes` are exactly a fence of a version this build knows.
///
/// # Errors
///
/// - [`ItzmaError::CorruptWal`] if the magic is wrong or the length is not
///   [`FENCE_LEN`].
/// - [`ItzmaError::UnsupportedFormat`] for a fence version other than 1.
pub(crate) fn check_fence(path: &str, bytes: &[u8]) -> Result<()> {
    if !is_fence(bytes) {
        return Err(corrupt(path, "bad fence magic"));
    }
    if bytes.len() != FENCE_LEN {
        return Err(corrupt(path, "a fence is 8 bytes"));
    }
    let mut head = Reader::new(path, bytes);
    head.take(FENCE_MAGIC.len())?;
    match head.u32()? {
        FENCE_VERSION => Ok(()),
        version => Err(ItzmaError::UnsupportedFormat { version }),
    }
}

/// The `reason` of the error for a fence found where a batch was expected.
/// Callers recognise it through [`is_fenced`], never by text.
const FENCED: &str = "a fence stands where a batch should be";

/// The error for reading a fence as a batch. A reader that loaded its manifest
/// before garbage collection ran can meet one, and reloads. Against
/// a current manifest it is damage, since only objects at or below the fold
/// point are ever fenced.
pub(crate) fn fenced(path: &str) -> ItzmaError {
    corrupt(path, FENCED)
}

/// Whether `err` is what [`fenced`] builds.
pub(crate) fn is_fenced(err: &ItzmaError) -> bool {
    matches!(err, ItzmaError::CorruptWal { reason, .. } if reason == FENCED)
}

/// What a batch's body carries beyond the plain columns, and so which gate
/// levels writing it needs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Extras {
    /// A sparse column: needs [`crate::wal::SPARSE_FORMAT_VERSION`].
    pub(crate) sparse: bool,
    /// A payload column: needs [`crate::wal::PAYLOAD_FORMAT_VERSION`].
    pub(crate) payload: bool,
    /// A named-vector column: needs [`crate::wal::NAMED_VECTORS_FORMAT_VERSION`].
    pub(crate) named: bool,
}

/// A keyed object and the `body_len` in its header, which a later attempt
/// compares to tell a retry from a reused key.
#[derive(Debug)]
pub(crate) struct Keyed {
    pub(crate) bytes: Bytes,
    pub(crate) body_len: u32,
}

/// What a header read of a keyed object yields.
#[derive(Debug)]
pub(crate) struct Peek {
    pub(crate) key: String,
    pub(crate) body_len: u32,
}

/// Check an idempotency key and return its length as the header stores it.
///
/// # Errors
///
/// [`ItzmaError::InvalidKey`] unless the key is 1 to [`MAX_KEY_LEN`] bytes.
pub(crate) fn validate_key(key: &str) -> Result<u8> {
    if key.is_empty() || key.len() > MAX_KEY_LEN {
        return Err(ItzmaError::InvalidKey("must be 1 to 128 bytes"));
    }
    u8::try_from(key.len()).map_err(|_| ItzmaError::InvalidKey("must be 1 to 128 bytes"))
}

/// Encode a batch as a version 2 object.
///
/// The exact body size is worked out before the vector planes are allocated,
/// so a batch over `max_body` builds nothing. The body is compressed with
/// ZSTD and the frame is kept only when it is strictly smaller.
///
/// # Errors
///
/// - [`ItzmaError::DimensionMismatch`] if the upserts do not all have vectors
///   of the same length.
/// - [`ItzmaError::BatchTooLarge`] if the body would exceed `max_body`.
/// - [`ItzmaError::Serde`] if an attribute cannot be serialized.
/// - [`ItzmaError::CorruptWal`] if a length does not fit in a u32 or ZSTD
///   fails (neither can happen under the 64 MiB writer limit).
pub(crate) fn encode(ops: &[WalOp], max_body: usize) -> Result<Bytes> {
    Ok(encode_with(ops, max_body, None)?.bytes)
}

/// Encode a batch as a version 3 object carrying `key`. Same body, same size
/// rules and same errors as [`encode`], plus [`ItzmaError::InvalidKey`].
pub(crate) fn encode_keyed(ops: &[WalOp], max_body: usize, key: &str) -> Result<Keyed> {
    validate_key(key)?;
    encode_with(ops, max_body, Some(key))
}

fn encode_with(ops: &[WalOp], max_body: usize, key: Option<&str>) -> Result<Keyed> {
    let (upserts, dim) = shape(ops)?;
    let attrs = attribute_json(ops)?;
    let has_sparse = ops
        .iter()
        .any(|op| matches!(op, WalOp::Upsert(doc) if doc.sparse.is_some()));
    let sparse = has_sparse.then(|| sparse_terms(ops));
    let has_payload = ops
        .iter()
        .any(|op| matches!(op, WalOp::Upsert(doc) if doc.payload.is_some()));
    let payloads = has_payload.then(|| payload_rows(ops));
    let named = named_fields(ops)?;
    let size = body_size(
        ops,
        upserts,
        dim,
        &attrs,
        sparse.as_deref(),
        payloads.as_deref(),
        &named,
    );
    if size > max_body as u64 {
        return Err(ItzmaError::BatchTooLarge {
            bytes: size,
            max: max_body as u64,
        });
    }

    let parts = Parts {
        attrs: &attrs,
        sparse: sparse.as_deref(),
        payloads: payloads.as_deref(),
        named: &named,
    };
    let body = build_body(ops, upserts, dim, &parts, size)?;
    let extras = Extras {
        sparse: has_sparse,
        payload: has_payload,
        named: !named.is_empty(),
    };
    frame(body, key, extras)
}

/// Compress `body` when that makes it smaller, and put the header (and the
/// key, for a keyed object) in front. The version follows from the key and
/// whether the body has a sparse column; a body with a payload or a named
/// column is version 6 with its flags.
fn frame(body: Vec<u8>, key: Option<&str>, extras: Extras) -> Result<Keyed> {
    let Extras {
        sparse: has_sparse,
        payload: has_payload,
        named: has_named,
    } = extras;
    let body_len = len32(body.len())?;
    let compressed = zstd::bulk::compress(&body, ZSTD_LEVEL)
        .map_err(|e| encoding_error(format!("ZSTD failed: {e}")))?;
    let (codec, payload) = if compressed.len() < body.len() {
        (CODEC_ZSTD, compressed)
    } else {
        (CODEC_RAW, body)
    };

    let version = match (has_payload || has_named, key.is_some(), has_sparse) {
        (true, ..) => V6,
        (false, false, false) => V2,
        (false, true, false) => V3,
        (false, false, true) => V4,
        (false, true, true) => V5,
    };
    let key_len = key.map_or(0, |k| 1 + k.len());
    let mut out = Vec::with_capacity(HEADER_LEN + 1 + key_len + payload.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.push(codec);
    out.extend_from_slice(&body_len.to_le_bytes());
    if has_payload || has_named {
        let mut flags = 0;
        if has_payload {
            flags |= FLAG_PAYLOAD;
        }
        if has_named {
            flags |= FLAG_NAMED;
        }
        if key.is_some() {
            flags |= FLAG_KEY;
        }
        if has_sparse {
            flags |= FLAG_SPARSE;
        }
        out.push(flags);
    }
    if let Some(key) = key {
        out.push(validate_key(key)?);
        out.extend_from_slice(key.as_bytes());
    }
    out.extend_from_slice(&payload);
    Ok(Keyed {
        bytes: Bytes::from(out),
        body_len,
    })
}

/// Encode a columnar batch as the version 2 or 4 object that
/// [`encode`] writes for the same documents, byte for byte: every row an
/// upsert, attributes written as JSON straight from the columns, a sparse
/// column only when some row has a sparse vector. Same size rule and errors
/// as [`encode`] (the batch's shape was checked when it was built).
pub(crate) fn encode_columns(cols: &DocColumns, max_body: usize) -> Result<Bytes> {
    Ok(encode_columns_with(cols, max_body, None)?.bytes)
}

/// [`encode_columns`] as a version 3 or 5 object carrying `key`, as
/// [`encode_keyed`] writes it.
pub(crate) fn encode_columns_keyed(cols: &DocColumns, max_body: usize, key: &str) -> Result<Keyed> {
    validate_key(key)?;
    encode_columns_with(cols, max_body, Some(key))
}

/// The exact body length [`encode_columns`] would write for `cols`.
// The tests check it against `body_size`; the stream's chunker sums
// `row_body_bytes` instead, row by row.
#[cfg(test)]
pub(crate) fn columns_body_size(cols: &DocColumns) -> u64 {
    let mut scratch = Vec::new();
    let attrs: u64 = (0..cols.rows())
        .map(|row| {
            scratch.clear();
            write_row_attrs(cols, row, &mut scratch);
            4 + scratch.len() as u64
        })
        .sum();
    columns_size(cols, attrs)
}

/// What row `row` adds to a body: its kind byte, its id, its vector, its
/// attribute entry, and with `sparse` its sparse entry. A body is
/// [`COUNTS_LEN`] plus this over its rows, so the stream's chunker can cut a
/// batch at a size without encoding it.
pub(crate) fn row_body_bytes(
    cols: &DocColumns,
    row: usize,
    sparse: bool,
    payload: bool,
    scratch: &mut Vec<u8>,
) -> u64 {
    scratch.clear();
    write_row_attrs(cols, row, scratch);
    let sparse_bytes = match cols.sparse().filter(|_| sparse) {
        None => 0,
        Some(column) => {
            2 + column
                .row(row)
                .map_or(0, |(terms, _)| terms.len() as u64 * 8)
        }
    };
    let payload_bytes = match cols.payload().filter(|_| payload) {
        None => 0,
        Some(column) => 4 + column.row(row).map_or(0, |bytes| bytes.len() as u64),
    };
    let named_bytes: u64 = cols
        .named()
        .iter()
        .filter(|column| column.has(row))
        .map(|column| column.dim() as u64 * 4)
        .sum();
    1 + 4
        + cols.id(row).len() as u64
        + cols.dim() as u64 * 4
        + 4
        + scratch.len() as u64
        + sparse_bytes
        + payload_bytes
        + named_bytes
}

/// The body length given the attribute column's total length (length
/// prefixes included).
fn columns_size(cols: &DocColumns, attrs: u64) -> u64 {
    let rows = cols.rows() as u64;
    let ids: u64 = (0..cols.rows())
        .map(|row| 4 + cols.id(row).len() as u64)
        .sum();
    let vectors = (cols.vectors().len() as u64).saturating_mul(4);
    let sparse: u64 = match cols.sparse().filter(|s| s.any()) {
        None => 0,
        Some(sparse) => (0..cols.rows())
            .map(|row| {
                2 + sparse
                    .row(row)
                    .map_or(0, |(terms, _)| terms.len() as u64 * 8)
            })
            .sum(),
    };
    let payload: u64 = match cols.payload().filter(|p| p.any()) {
        None => 0,
        Some(payload) => (0..cols.rows())
            .map(|row| 4 + payload.row(row).map_or(0, |bytes| bytes.len() as u64))
            .sum(),
    };
    let named = named_size(&named_of(cols), cols.rows());
    COUNTS_LEN as u64 + rows + ids + vectors + attrs + sparse + payload + named
}

/// The batch's named columns that some row carries, as the row path's
/// `named_fields` lists them.
fn named_of(cols: &DocColumns) -> Vec<NamedField<'_>> {
    cols.named()
        .iter()
        .filter(|column| column.any())
        .map(|column| NamedField {
            name: column.name(),
            dim: column.dim(),
            rows: column.per_row(),
        })
        .collect()
}

fn encode_columns_with(cols: &DocColumns, max_body: usize, key: Option<&str>) -> Result<Keyed> {
    let rows = cols.rows();
    // Every row's attribute entry, one after the other, and where each ends.
    let mut attrs = Vec::new();
    let mut attr_ends = Vec::with_capacity(rows);
    for row in 0..rows {
        write_row_attrs(cols, row, &mut attrs);
        attr_ends.push(attrs.len());
    }
    let size = columns_size(cols, 4 * rows as u64 + attrs.len() as u64);
    if size > max_body as u64 {
        return Err(ItzmaError::BatchTooLarge {
            bytes: size,
            max: max_body as u64,
        });
    }

    let mut body = Vec::with_capacity(usize::try_from(size).unwrap_or(0));
    // A batch of no upserts has no vectors and `encode` writes dim 0.
    let dim = if rows == 0 { 0 } else { cols.dim() };
    body.extend_from_slice(&len32(rows)?.to_le_bytes());
    body.extend_from_slice(&len32(rows)?.to_le_bytes());
    body.extend_from_slice(&len32(dim)?.to_le_bytes());
    body.resize(body.len() + rows, KIND_UPSERT);
    for row in 0..rows {
        put_bytes(&mut body, cols.id(row).as_bytes())?;
    }

    // The vectors are row-major already, which is the order `build_body`
    // walks them in.
    let values = cols.vectors();
    let plane_len = values.len();
    let start = body.len();
    body.resize(start + plane_len * 4, 0);
    for (i, x) in values.iter().enumerate() {
        for (k, byte) in x.to_le_bytes().into_iter().enumerate() {
            body[start + k * plane_len + i] = byte;
        }
    }

    let mut from = 0;
    for end in attr_ends {
        put_bytes(&mut body, &attrs[from..end])?;
        from = end;
    }

    let sparse = cols.sparse().filter(|s| s.any());
    if let Some(sparse) = sparse {
        for row in 0..rows {
            let (terms, weights) = sparse.row(row).unwrap_or((&[], &[]));
            let term_count = u16::try_from(terms.len())
                .map_err(|_| encoding_error("a row has more sparse terms than fit a u16"))?;
            body.extend_from_slice(&term_count.to_le_bytes());
            for (term, weight) in terms.iter().zip(weights) {
                body.extend_from_slice(&term.to_le_bytes());
                body.extend_from_slice(&weight.to_le_bytes());
            }
        }
    }
    let payload = cols.payload().filter(|p| p.any());
    if let Some(payload) = payload {
        for row in 0..rows {
            body.extend_from_slice(&payload_len_word(payload.row(row)).to_le_bytes());
        }
        for row in 0..rows {
            body.extend_from_slice(payload.row(row).unwrap_or_default());
        }
    }
    let named = named_of(cols);
    write_named(&mut body, &named, rows)?;
    let extras = Extras {
        sparse: sparse.is_some(),
        payload: payload.is_some(),
        named: !named.is_empty(),
    };
    frame(body, key, extras)
}

/// Row `row`'s attributes as the JSON `serde_json::to_vec` writes for the
/// same object: nothing when the batch has no attribute columns, otherwise
/// every column in name order (the batch keeps them sorted, as
/// `serde_json`'s map does), `null` for a row that is not valid.
fn write_row_attrs(cols: &DocColumns, row: usize, out: &mut Vec<u8>) {
    let columns = cols.attrs();
    if columns.is_empty() {
        return;
    }
    out.push(b'{');
    for (at, (name, column)) in columns.iter().enumerate() {
        if at > 0 {
            out.push(b',');
        }
        json_str(out, name);
        out.push(b':');
        write_value(column, row, out);
    }
    out.push(b'}');
}

fn write_value(column: &AttrColumn, row: usize, out: &mut Vec<u8>) {
    if column.is_null(row) {
        out.extend_from_slice(b"null");
        return;
    }
    match column {
        AttrColumn::Null { .. } => out.extend_from_slice(b"null"),
        AttrColumn::Bool { values, .. } => {
            out.extend_from_slice(if values[row] { b"true" } else { b"false" });
        }
        AttrColumn::I64 { values, .. } => json_number(out, &values[row]),
        AttrColumn::F64 { values, .. } => json_number(out, &values[row]),
        // The object a row write gives: serde_json's map is sorted, so `lat`
        // comes first.
        AttrColumn::GeoPoint { lat, lon, .. } => {
            out.extend_from_slice(b"{\"lat\":");
            json_number(out, &lat[row]);
            out.extend_from_slice(b",\"lon\":");
            json_number(out, &lon[row]);
            out.push(b'}');
        }
        AttrColumn::Text { bytes, offsets, .. } => {
            json_str(out, AttrColumn::text(bytes, offsets, row));
        }
        AttrColumn::I64Set {
            offsets,
            items_valid,
            values,
            ..
        } => json_array(
            out,
            AttrColumn::items(offsets, row),
            items_valid,
            |out, i| {
                json_number(out, &values[i]);
            },
        ),
        AttrColumn::F64Set {
            offsets,
            items_valid,
            values,
            ..
        } => json_array(
            out,
            AttrColumn::items(offsets, row),
            items_valid,
            |out, i| {
                json_number(out, &values[i]);
            },
        ),
        AttrColumn::TextSet {
            offsets,
            items_valid,
            bytes,
            byte_offsets,
            ..
        } => json_array(
            out,
            AttrColumn::items(offsets, row),
            items_valid,
            |out, i| {
                json_str(out, AttrColumn::text(bytes, byte_offsets, i));
            },
        ),
    }
}

fn json_array(
    out: &mut Vec<u8>,
    items: std::ops::Range<usize>,
    items_valid: &[bool],
    mut item: impl FnMut(&mut Vec<u8>, usize),
) {
    out.push(b'[');
    for (at, i) in items.enumerate() {
        if at > 0 {
            out.push(b',');
        }
        if items_valid[i] {
            item(out, i);
        } else {
            out.extend_from_slice(b"null");
        }
    }
    out.push(b']');
}

/// A string through `serde_json`'s own escaping, so the bytes match a
/// `Value::String` written by `serde_json::to_vec`. Writing to a `Vec`
/// cannot fail.
fn json_str(out: &mut Vec<u8>, s: &str) {
    let _ = serde_json::to_writer(&mut *out, s);
}

/// A number through `serde_json`: `5` for an integer, `5.0` for a float, as
/// a `Value::Number` built from either writes it. A non-finite float would
/// come out as `null`; the batch's checks refuse one first.
fn json_number<T: serde::Serialize>(out: &mut Vec<u8>, n: &T) {
    let _ = serde_json::to_writer(&mut *out, n);
}

/// The number of upserts and the shared vector length (0 with no upserts).
fn shape(ops: &[WalOp]) -> Result<(usize, usize)> {
    let mut dim = None;
    let mut upserts = 0;
    for op in ops {
        if let WalOp::Upsert(doc) = op {
            upserts += 1;
            let expected = *dim.get_or_insert(doc.vector.len());
            if doc.vector.len() != expected {
                return Err(ItzmaError::DimensionMismatch {
                    expected,
                    got: doc.vector.len(),
                });
            }
        }
    }
    Ok((upserts, dim.unwrap_or(0)))
}

/// Each upsert's attributes as JSON bytes, in upsert order. `None` is empty.
fn attribute_json(ops: &[WalOp]) -> Result<Vec<Vec<u8>>> {
    ops.iter()
        .filter_map(|op| match op {
            WalOp::Upsert(doc) => Some(doc),
            WalOp::Delete(_) => None,
        })
        .map(|doc| match &doc.attrs {
            None => Ok(Vec::new()),
            Some(value) => serde_json::to_vec(value).map_err(|source| ItzmaError::Serde {
                path: "wal entry".into(),
                source,
            }),
        })
        .collect()
}

/// Each upsert's sparse vector, in upsert order, `None` as an empty `Vec`.
/// Only called when the batch actually has at least one.
fn sparse_terms(ops: &[WalOp]) -> Vec<Vec<(u32, f32)>> {
    ops.iter()
        .filter_map(|op| match op {
            WalOp::Upsert(doc) => Some(doc),
            WalOp::Delete(_) => None,
        })
        .map(|doc| doc.sparse.clone().unwrap_or_default())
        .collect()
}

/// Each upsert's payload, in upsert order. Only called when the
/// batch has at least one.
/// A row's payload length as the body writes it: 0 for none, the length plus
/// one for a payload, so an empty payload and no payload stay apart. A payload
/// is at most `MAX_PAYLOAD_BYTES`, so the word cannot wrap.
fn payload_len_word(payload: Option<&[u8]>) -> u32 {
    payload.map_or(0, |bytes| {
        u32::try_from(bytes.len()).map_or(u32::MAX, |n| n.saturating_add(1))
    })
}

fn payload_rows(ops: &[WalOp]) -> Vec<Option<&[u8]>> {
    ops.iter()
        .filter_map(|op| match op {
            WalOp::Upsert(doc) => Some(doc.payload.as_deref()),
            WalOp::Delete(_) => None,
        })
        .collect()
}

fn op_id(op: &WalOp) -> &str {
    match op {
        WalOp::Upsert(doc) => &doc.id,
        WalOp::Delete(id) => id,
    }
}

/// The exact length of the body, without building it. `sparse`, present only
/// for a batch stepping up to version 4/5, adds one `term_count` u16 plus
/// `term_id`/`weight` pairs (8 bytes each) per upsert.
fn body_size(
    ops: &[WalOp],
    upserts: usize,
    dim: usize,
    attrs: &[Vec<u8>],
    sparse: Option<&[Vec<(u32, f32)>]>,
    payloads: Option<&[Option<&[u8]>]>,
    named: &[NamedField<'_>],
) -> u64 {
    let ids: u64 = ops.iter().map(|op| 4 + op_id(op).len() as u64).sum();
    let vectors = (upserts as u64)
        .saturating_mul(dim as u64)
        .saturating_mul(4);
    let attrs: u64 = attrs.iter().map(|a| 4 + a.len() as u64).sum();
    let sparse: u64 = sparse
        .map(|rows| rows.iter().map(|r| 2 + r.len() as u64 * 8).sum())
        .unwrap_or(0);
    let payloads: u64 = payloads
        .map(|rows| {
            rows.iter()
                .map(|row| 4 + row.map_or(0, |bytes| bytes.len() as u64))
                .sum()
        })
        .unwrap_or(0);
    COUNTS_LEN as u64
        + ops.len() as u64
        + ids
        + vectors
        + attrs
        + sparse
        + payloads
        + named_size(named, upserts)
}

/// The columns of a body after the ids and vectors, each worked out once for
/// both the size and the bytes.
struct Parts<'a> {
    attrs: &'a [Vec<u8>],
    sparse: Option<&'a [Vec<(u32, f32)>]>,
    payloads: Option<&'a [Option<&'a [u8]>]>,
    named: &'a [NamedField<'a>],
}

fn build_body(
    ops: &[WalOp],
    upserts: usize,
    dim: usize,
    parts: &Parts<'_>,
    size: u64,
) -> Result<Vec<u8>> {
    let Parts {
        attrs,
        sparse,
        payloads,
        named,
    } = *parts;
    let mut body = Vec::with_capacity(usize::try_from(size).unwrap_or(0));
    body.extend_from_slice(&len32(ops.len())?.to_le_bytes());
    body.extend_from_slice(&len32(upserts)?.to_le_bytes());
    body.extend_from_slice(&len32(dim)?.to_le_bytes());
    for op in ops {
        body.push(match op {
            WalOp::Upsert(_) => KIND_UPSERT,
            WalOp::Delete(_) => KIND_DELETE,
        });
    }
    for op in ops {
        put_bytes(&mut body, op_id(op).as_bytes())?;
    }

    // Byte-stream-split: plane k holds byte k of every float. Same-position
    // bytes compress far better together than interleaved.
    let plane_len = upserts * dim;
    let start = body.len();
    body.resize(start + plane_len * 4, 0);
    let mut i = 0;
    for op in ops {
        if let WalOp::Upsert(doc) = op {
            for x in &doc.vector {
                for (k, byte) in x.to_le_bytes().into_iter().enumerate() {
                    body[start + k * plane_len + i] = byte;
                }
                i += 1;
            }
        }
    }

    for json in attrs {
        put_bytes(&mut body, json)?;
    }

    if let Some(sparse) = sparse {
        for terms in sparse {
            let term_count = u16::try_from(terms.len())
                .map_err(|_| encoding_error("a row has more sparse terms than fit a u16"))?;
            body.extend_from_slice(&term_count.to_le_bytes());
            for &(term, weight) in terms {
                body.extend_from_slice(&term.to_le_bytes());
                body.extend_from_slice(&weight.to_le_bytes());
            }
        }
    }

    if let Some(payloads) = payloads {
        for row in payloads {
            body.extend_from_slice(&payload_len_word(*row).to_le_bytes());
        }
        for row in payloads {
            body.extend_from_slice(row.unwrap_or_default());
        }
    }
    write_named(&mut body, named, upserts)?;
    Ok(body)
}

/// One named field of a batch: its name, its vectors' length and, per
/// upsert in order, the vector the row has for it.
struct NamedField<'a> {
    name: &'a str,
    dim: usize,
    rows: Vec<Option<&'a [f32]>>,
}

/// The named columns of a batch, one per field some upsert carries, in name
/// order; empty when no upsert has a named vector.
fn named_fields(ops: &[WalOp]) -> Result<Vec<NamedField<'_>>> {
    let upserts: Vec<&Document> = ops
        .iter()
        .filter_map(|op| match op {
            WalOp::Upsert(doc) => Some(doc),
            WalOp::Delete(_) => None,
        })
        .collect();
    let mut dims: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for doc in &upserts {
        for (name, vector) in &doc.named {
            let expected = *dims.entry(name.as_str()).or_insert(vector.len());
            if vector.len() != expected {
                return Err(ItzmaError::DimensionMismatch {
                    expected,
                    got: vector.len(),
                });
            }
        }
    }
    if dims.len() > MAX_NAMED_FIELDS {
        return Err(encoding_error(
            "a batch has more named fields than a schema holds",
        ));
    }
    Ok(dims
        .into_iter()
        .map(|(name, dim)| NamedField {
            name,
            dim,
            rows: upserts
                .iter()
                .map(|doc| doc.named.get(name).map(Vec::as_slice))
                .collect(),
        })
        .collect())
}

/// What the named column adds to a body: nothing for a batch without one,
/// else a field count and per field its name, `dim`, present count, a
/// bitmap over the upserts and the present vectors' four byte planes.
fn named_size(named: &[NamedField<'_>], upserts: usize) -> u64 {
    if named.is_empty() {
        return 0;
    }
    let bitmap = upserts.div_ceil(8) as u64;
    2 + named
        .iter()
        .map(|field| {
            let present = field.rows.iter().flatten().count() as u64;
            1 + field.name.len() as u64 + 4 + 4 + bitmap + present * field.dim as u64 * 4
        })
        .sum::<u64>()
}

fn write_named(body: &mut Vec<u8>, named: &[NamedField<'_>], upserts: usize) -> Result<()> {
    if named.is_empty() {
        return Ok(());
    }
    let count = u16::try_from(named.len())
        .map_err(|_| encoding_error("a batch has more named fields than fit a u16"))?;
    body.extend_from_slice(&count.to_le_bytes());
    for field in named {
        let name_len = u8::try_from(field.name.len())
            .map_err(|_| encoding_error("a named field's name does not fit a u8 length"))?;
        body.push(name_len);
        body.extend_from_slice(field.name.as_bytes());
        body.extend_from_slice(&len32(field.dim)?.to_le_bytes());
        let present = field.rows.iter().flatten().count();
        body.extend_from_slice(&len32(present)?.to_le_bytes());
        let mut bitmap = vec![0u8; upserts.div_ceil(8)];
        for (at, row) in field.rows.iter().enumerate() {
            if row.is_some() {
                bitmap[at / 8] |= 1 << (at % 8);
            }
        }
        body.extend_from_slice(&bitmap);
        let plane_len = present * field.dim;
        let start = body.len();
        body.resize(start + plane_len * 4, 0);
        let mut i = 0;
        for vector in field.rows.iter().flatten() {
            for x in *vector {
                for (k, byte) in x.to_le_bytes().into_iter().enumerate() {
                    body[start + k * plane_len + i] = byte;
                }
                i += 1;
            }
        }
    }
    Ok(())
}

fn put_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> Result<()> {
    buf.extend_from_slice(&len32(bytes.len())?.to_le_bytes());
    buf.extend_from_slice(bytes);
    Ok(())
}

fn len32(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| encoding_error("a length does not fit in a u32"))
}

fn encoding_error(reason: impl Into<String>) -> ItzmaError {
    ItzmaError::CorruptWal {
        path: "(encoding)".into(),
        reason: reason.into(),
    }
}

fn corrupt(path: &str, reason: impl Into<String>) -> ItzmaError {
    ItzmaError::CorruptWal {
        path: path.to_string(),
        reason: reason.into(),
    }
}

/// The fixed fields at the start of a binary object.
struct Header {
    version: u32,
    codec: u8,
    body_len: u32,
    key: Option<String>,
    sparse: bool,
    payload: bool,
    named: bool,
}

/// Read the header and leave the reader at the start of the payload.
fn read_header(head: &mut Reader<'_>) -> Result<Header> {
    if head.take(MAGIC.len())? != MAGIC {
        return Err(head.corrupt("bad magic"));
    }
    let version = head.u32()?;
    if !matches!(version, V2 | V3 | V4 | V5 | V6) {
        return Err(ItzmaError::UnsupportedFormat { version });
    }
    let codec = head.u8()?;
    let body_len = head.u32()?;
    let flags = if version == V6 {
        let flags = head.u8()?;
        if flags & !(FLAG_KEY | FLAG_SPARSE | FLAG_PAYLOAD | FLAG_NAMED) != 0 {
            return Err(head.corrupt("unknown flag bits"));
        }
        if flags & (FLAG_PAYLOAD | FLAG_NAMED) == 0 {
            return Err(head.corrupt("a version 6 object with no payload or named column"));
        }
        flags
    } else {
        0
    };
    let keyed = matches!(version, V3 | V5) || flags & FLAG_KEY != 0;
    let sparse = matches!(version, V4 | V5) || flags & FLAG_SPARSE != 0;
    let payload = flags & FLAG_PAYLOAD != 0;
    let named = flags & FLAG_NAMED != 0;
    let key = if keyed {
        let len = usize::from(head.u8()?);
        if len == 0 || len > MAX_KEY_LEN {
            return Err(head.corrupt("key length is outside 1 to 128"));
        }
        let raw = head.take(len)?;
        let key = std::str::from_utf8(raw)
            .map_err(|_| head.corrupt("key is not valid UTF-8"))?
            .to_owned();
        Some(key)
    } else {
        None
    };
    Ok(Header {
        version,
        codec,
        body_len,
        key,
        sparse,
        payload,
        named,
    })
}

/// Read the idempotency key from the start of an object, without decoding the
/// body. `prefix` needs to be at least the header, which the first
/// [`HEADER_PEEK_LEN`] bytes always are. Returns `None` for versions 2 and 4,
/// which carry no key, and for bytes that are not a WAL object.
///
/// # Errors
///
/// - [`ItzmaError::UnsupportedFormat`] if the header names a version this
///   build does not read.
/// - [`ItzmaError::CorruptWal`] if the header is cut short or damaged.
pub(crate) fn peek_key(path: &str, prefix: &[u8]) -> Result<Option<Peek>> {
    if !is_binary(prefix) {
        return Ok(None);
    }
    let header = read_header(&mut Reader::new(path, prefix))?;
    Ok(header.key.map(|key| Peek {
        key,
        body_len: header.body_len,
    }))
}

/// The `body_len` a binary object's header declares, read from its first
/// [`HEADER_LEN`] bytes, so a reader can decide whether it may afford the
/// object before it has the rest. `None` for bytes without the WAL magic,
/// which [`decode`] then refuses. Does not check the key or the payload.
///
/// # Errors
///
/// - [`ItzmaError::UnsupportedFormat`] for a version other than 2 through 5.
/// - [`ItzmaError::CorruptWal`] if the prefix is cut short.
pub(crate) fn declared_body_len(path: &str, prefix: &[u8]) -> Result<Option<u64>> {
    if !is_binary(prefix) {
        return Ok(None);
    }
    let mut head = Reader::new(path, prefix);
    head.take(MAGIC.len())?;
    let version = head.u32()?;
    if !matches!(version, V2 | V3 | V4 | V5 | V6) {
        return Err(ItzmaError::UnsupportedFormat { version });
    }
    head.u8()?;
    Ok(Some(u64::from(head.u32()?)))
}

/// Decode a version 2 through 6 object. `path` only labels errors.
///
/// # Errors
///
/// - [`ItzmaError::UnsupportedFormat`] if the header names a version other
///   than 2 through 6.
/// - [`ItzmaError::CorruptWal`] for anything else wrong with the bytes.
pub(crate) fn decode(path: &str, bytes: &[u8]) -> Result<WalEntry> {
    let mut head = Reader::new(path, bytes);
    let Header {
        version,
        codec,
        body_len,
        key,
        sparse,
        payload: has_payload,
        named: has_named,
    } = read_header(&mut head)?;
    let body_len = usize::try_from(body_len)
        .map_err(|_| corrupt(path, "body_len does not fit in memory on this target"))?;
    let payload = head.rest();

    let body = match codec {
        CODEC_RAW => {
            if payload.len() != body_len {
                return Err(corrupt(path, "payload length differs from body_len"));
            }
            Cow::Borrowed(payload)
        }
        CODEC_ZSTD => Cow::Owned(inflate(path, payload, body_len)?),
        other => return Err(corrupt(path, format!("unknown codec {other}"))),
    };
    let extras = Extras {
        sparse,
        payload: has_payload,
        named: has_named,
    };
    parse_body(path, &body, version, key, extras)
}

/// The decompressed body of a binary object, without its header (key). Two
/// encodings of one batch have the same body whatever their key or
/// compression, which is how a keyed retry tells itself from a reused key.
///
/// # Errors
///
/// As for [`decode`], without parsing the body.
pub(crate) fn body_of<'a>(path: &str, bytes: &'a [u8]) -> Result<Cow<'a, [u8]>> {
    let mut head = Reader::new(path, bytes);
    let header = read_header(&mut head)?;
    let body_len = usize::try_from(header.body_len)
        .map_err(|_| corrupt(path, "body_len does not fit in memory on this target"))?;
    // The payload as a slice of `bytes`, not of the reader, whose lifetime
    // is tied to `path` too.
    let payload = &bytes[bytes.len() - head.rest().len()..];
    match header.codec {
        CODEC_RAW if payload.len() == body_len => Ok(Cow::Borrowed(payload)),
        CODEC_RAW => Err(corrupt(path, "payload length differs from body_len")),
        CODEC_ZSTD => Ok(Cow::Owned(inflate(path, payload, body_len)?)),
        other => Err(corrupt(path, format!("unknown codec {other}"))),
    }
}

/// Decompress a frame that must hold exactly `body_len` bytes. Nothing is
/// allocated from a claimed length: the frame's recorded size must match the
/// header first, and the output is read in growing chunks and stopped one byte
/// past `body_len`.
fn inflate(path: &str, frame: &[u8], body_len: usize) -> Result<Vec<u8>> {
    match zstd::zstd_safe::get_frame_content_size(frame) {
        Ok(Some(size)) if size == body_len as u64 => {}
        Ok(Some(size)) => {
            return Err(corrupt(
                path,
                format!("frame holds {size} bytes, header says {body_len}"),
            ));
        }
        Ok(None) => return Err(corrupt(path, "frame does not record its size")),
        Err(_) => return Err(corrupt(path, "payload is not a ZSTD frame")),
    }
    let mut body = Vec::new();
    zstd::stream::read::Decoder::new(frame)
        .and_then(|decoder| decoder.take(body_len as u64 + 1).read_to_end(&mut body))
        .map_err(|e| corrupt(path, format!("ZSTD failed: {e}")))?;
    if body.len() != body_len {
        return Err(corrupt(path, "decompressed length differs from body_len"));
    }
    Ok(body)
}

fn parse_body(
    path: &str,
    body: &[u8],
    version: u32,
    key: Option<String>,
    extras: Extras,
) -> Result<WalEntry> {
    let Extras {
        sparse: has_sparse,
        payload: has_payload,
        named: has_named,
    } = extras;
    let mut r = Reader::new(path, body);
    let op_count = r.count()?;
    let upsert_count = r.count()?;
    let dim = r.count()?;
    if upsert_count > op_count {
        return Err(r.corrupt("upsert_count exceeds op_count"));
    }
    if upsert_count == 0 && dim != 0 {
        return Err(r.corrupt("dim is set but there are no upserts"));
    }
    // Every op needs a kind byte and an id length, every upsert its vector
    // and an attribute length. Refusing counts the rest of the body cannot
    // hold stops a forged header from forcing a large allocation. The sums
    // saturate so they cannot wrap.
    let needed = (op_count as u64).saturating_mul(5).saturating_add(
        (upsert_count as u64).saturating_mul((dim as u64).saturating_mul(4).saturating_add(4)),
    );
    if needed > r.remaining() as u64 {
        return Err(r.corrupt("counts exceed the body size"));
    }

    let kinds = r.take(op_count)?;
    if let Some(bad) = kinds.iter().find(|k| **k > KIND_DELETE) {
        return Err(r.corrupt(format!("unknown op kind {bad}")));
    }
    if kinds.iter().filter(|k| **k == KIND_UPSERT).count() != upsert_count {
        return Err(r.corrupt("kinds disagree with upsert_count"));
    }
    let mut ids = Vec::with_capacity(op_count);
    for _ in 0..op_count {
        ids.push(r.string("id")?);
    }

    // The check above bounds upsert_count * dim * 4 by the body length, so
    // these products cannot overflow.
    let plane_len = upsert_count * dim;
    let planes = [
        r.take(plane_len)?,
        r.take(plane_len)?,
        r.take(plane_len)?,
        r.take(plane_len)?,
    ];
    let vector_of = |upsert: usize| -> Vec<f32> {
        (upsert * dim..(upsert + 1) * dim)
            .map(|i| f32::from_le_bytes([planes[0][i], planes[1][i], planes[2][i], planes[3][i]]))
            .collect()
    };

    let mut attrs = Vec::with_capacity(upsert_count);
    for _ in 0..upsert_count {
        let len = r.count()?;
        attrs.push(if len == 0 {
            None
        } else {
            let raw = r.take(len)?;
            let value = serde_json::from_slice(raw)
                .map_err(|e| r.corrupt(format!("attributes are not valid JSON: {e}")))?;
            Some(value)
        });
    }

    // The sparse column exists only for version 4/5, always right
    // after the attributes, one entry per upsert. A count is bounds-checked
    // against the bytes that remain before its terms are read, the same rule
    // every other length here follows.
    let mut sparse: Vec<Option<SparseVector>> = Vec::with_capacity(upsert_count);
    if has_sparse {
        for _ in 0..upsert_count {
            let term_count = usize::from(r.u16()?);
            if term_count == 0 {
                sparse.push(None);
                continue;
            }
            if term_count.saturating_mul(8) > r.remaining() {
                return Err(r.corrupt("sparse term count exceeds the body size"));
            }
            let mut terms = Vec::with_capacity(term_count);
            for _ in 0..term_count {
                terms.push((r.u32()?, r.f32()?));
            }
            sparse.push(Some(terms));
        }
    }
    // The payload column follows the sparse column: a length word
    // per upsert (0 none, n + 1 for n bytes), then every payload's bytes.
    // The words are bounds-checked against the bytes that remain before any
    // payload is read, so a forged length cannot force an allocation.
    let mut payloads: Vec<Option<Bytes>> = Vec::with_capacity(upsert_count);
    if has_payload {
        let mut words = Vec::with_capacity(upsert_count);
        let mut total = 0u64;
        for _ in 0..upsert_count {
            let word = r.u32()?;
            total += u64::from(word.saturating_sub(1));
            words.push(word);
        }
        if total > r.remaining() as u64 {
            return Err(r.corrupt("payload lengths exceed the body size"));
        }
        for word in words {
            payloads.push(match word {
                0 => None,
                n => Some(Bytes::copy_from_slice(r.take((n - 1) as usize)?)),
            });
        }
    }
    // The named column follows the payload column. Every count is
    // bounds-checked against the bytes that remain before it allocates.
    let mut named: Vec<NamedRead> = Vec::new();
    if has_named {
        named = read_named(&mut r, upsert_count)?;
    }
    r.finish()?;

    let mut attrs = attrs.into_iter();
    let mut sparse = sparse.into_iter();
    let mut payloads = payloads.into_iter();
    let mut upsert = 0;
    let mut ops = Vec::with_capacity(op_count);
    for (kind, id) in kinds.iter().zip(ids) {
        if *kind == KIND_UPSERT {
            ops.push(WalOp::Upsert(Document {
                id,
                vector: vector_of(upsert),
                attrs: attrs.next().flatten(),
                sparse: sparse.next().flatten(),
                payload: payloads.next().flatten(),
                named: named
                    .iter_mut()
                    .filter_map(|(name, _, rows)| {
                        rows[upsert].take().map(|vector| (name.clone(), vector))
                    })
                    .collect(),
            }));
            upsert += 1;
        } else {
            ops.push(WalOp::Delete(id));
        }
    }
    Ok(WalEntry {
        format_version: version,
        key,
        ops,
    })
}

/// One named field as read: its name, `dim` and its vector per upsert.
type NamedRead = (String, usize, Vec<Option<Vec<f32>>>);

/// Read the named column: a field count, then per field its name (1 to 64
/// bytes, strictly ascending across fields), `dim`, present count, a bitmap
/// over the upserts whose padding bits are zero and whose set bits are the
/// present count, and the present vectors as four byte planes. Returns each
/// field's name, `dim` and per-upsert vector.
fn read_named(r: &mut Reader<'_>, upsert_count: usize) -> Result<Vec<NamedRead>> {
    let fields = usize::from(r.u16()?);
    if fields == 0 || fields > MAX_NAMED_FIELDS {
        return Err(r.corrupt("a named column has no fields or too many"));
    }
    let mut out: Vec<NamedRead> = Vec::with_capacity(fields);
    for _ in 0..fields {
        let name_len = usize::from(r.u8()?);
        if name_len == 0 || name_len > MAX_FIELD_NAME_LEN {
            return Err(r.corrupt("a named field's name is not 1 to 64 bytes"));
        }
        let name = std::str::from_utf8(r.take(name_len)?)
            .map_err(|_| r.corrupt("a named field's name is not valid UTF-8"))?
            .to_owned();
        if out.last().is_some_and(|(last, ..)| *last >= name) {
            return Err(r.corrupt("named fields are not in ascending order"));
        }
        let dim = r.count()?;
        let present = r.count()?;
        if dim == 0 {
            return Err(r.corrupt("a named field has no components"));
        }
        if present > upsert_count {
            return Err(r.corrupt("a named field is present on more rows than there are"));
        }
        let bitmap = r.take(upsert_count.div_ceil(8))?;
        let set: usize = bitmap.iter().map(|b| b.count_ones() as usize).sum();
        if set != present {
            return Err(r.corrupt("a named field's bitmap disagrees with its present count"));
        }
        if !upsert_count.is_multiple_of(8)
            && bitmap
                .last()
                .is_some_and(|last| last >> (upsert_count % 8) != 0)
        {
            return Err(r.corrupt("a named field's bitmap has bits past the last row"));
        }
        let values = (present as u64).saturating_mul(dim as u64);
        if values.saturating_mul(4) > r.remaining() as u64 {
            return Err(r.corrupt("a named field's vectors exceed the body size"));
        }
        // The check above bounds the product by the body length.
        let plane_len = present * dim;
        let planes = [
            r.take(plane_len)?,
            r.take(plane_len)?,
            r.take(plane_len)?,
            r.take(plane_len)?,
        ];
        let mut next = 0;
        let rows = (0..upsert_count)
            .map(|at| {
                (bitmap[at / 8] >> (at % 8) & 1 == 1).then(|| {
                    let vector = (next * dim..(next + 1) * dim)
                        .map(|i| {
                            f32::from_le_bytes([
                                planes[0][i],
                                planes[1][i],
                                planes[2][i],
                                planes[3][i],
                            ])
                        })
                        .collect();
                    next += 1;
                    vector
                })
            })
            .collect();
        out.push((name, dim, rows));
    }
    Ok(out)
}

/// A cursor over an object's bytes. Every read is bounds-checked and failures
/// carry the object's key.
struct Reader<'a> {
    path: &'a str,
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(path: &'a str, buf: &'a [u8]) -> Self {
        Reader { path, buf, pos: 0 }
    }

    fn corrupt(&self, reason: impl Into<String>) -> ItzmaError {
        corrupt(self.path, reason)
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let out = self
            .buf
            .get(self.pos..)
            .and_then(|rest| rest.get(..n))
            .ok_or_else(|| self.corrupt("object is truncated"))?;
        self.pos += n;
        Ok(out)
    }

    fn rest(&mut self) -> &'a [u8] {
        let out = self.buf.get(self.pos..).unwrap_or_default();
        self.pos = self.buf.len();
        out
    }

    fn u8(&mut self) -> Result<u8> {
        let bytes = self.take(1)?;
        bytes
            .first()
            .copied()
            .ok_or_else(|| self.corrupt("object is truncated"))
    }

    fn u16(&mut self) -> Result<u16> {
        let bytes = self.take(2)?;
        <[u8; 2]>::try_from(bytes)
            .map(u16::from_le_bytes)
            .map_err(|_| self.corrupt("object is truncated"))
    }

    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        <[u8; 4]>::try_from(bytes)
            .map(u32::from_le_bytes)
            .map_err(|_| self.corrupt("object is truncated"))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// A u32 used as a count or length. A u32 always fits in a `usize` on the
    /// targets this crate supports, and `try_from` says so without a cast.
    fn count(&mut self) -> Result<usize> {
        let n = self.u32()?;
        usize::try_from(n).map_err(|_| self.corrupt("count does not fit in memory on this target"))
    }

    fn string(&mut self, what: &str) -> Result<String> {
        let len = self.count()?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| self.corrupt(format!("{what} is not valid UTF-8")))
    }

    fn finish(&self) -> Result<()> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(self.corrupt("trailing bytes after the last column"))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const BIG: usize = 1 << 30;

    fn up(id: &str, v: &[f32], attrs: Option<serde_json::Value>) -> WalOp {
        WalOp::Upsert(Document {
            id: id.into(),
            vector: v.to_vec(),
            attrs,
            sparse: None,
            payload: None,
            named: Default::default(),
        })
    }

    fn del(id: &str) -> WalOp {
        WalOp::Delete(id.into())
    }

    fn up_payload(id: &str, v: &[f32], payload: Option<&[u8]>) -> WalOp {
        WalOp::Upsert(Document {
            id: id.into(),
            vector: v.to_vec(),
            attrs: None,
            sparse: None,
            payload: payload.map(Bytes::copy_from_slice),
            named: Default::default(),
        })
    }

    fn payload_ops() -> Vec<WalOp> {
        vec![
            up_payload("a", &[1.0], Some(b"first chunk")),
            up_payload("b", &[2.0], None),
            del("c"),
            up_payload("d", &[3.0], Some(b"")),
        ]
    }

    #[test]
    fn a_batch_with_a_payload_is_version_6_with_the_payload_flag_and_round_trips() {
        let ops = payload_ops();
        let bytes = encode(&ops, BIG).unwrap();
        assert_eq!(&bytes[4..8], &6u32.to_le_bytes());
        assert_eq!(bytes[13], FLAG_PAYLOAD);
        let entry = decode("wal/test", &bytes).unwrap();
        assert_eq!(entry.format_version, 6);
        assert_eq!(entry.ops, ops);
        assert_eq!(entry.key, None);
    }

    #[test]
    fn an_empty_payload_is_present_and_none_is_absent() {
        let entry = roundtrip(&payload_ops());
        let payloads: Vec<_> = entry
            .ops
            .iter()
            .filter_map(|op| match op {
                WalOp::Upsert(doc) => Some(doc.payload.clone()),
                WalOp::Delete(_) => None,
            })
            .collect();
        assert_eq!(
            payloads,
            vec![
                Some(Bytes::from_static(b"first chunk")),
                None,
                Some(Bytes::new())
            ]
        );
    }

    #[test]
    fn a_payload_with_a_key_and_a_sparse_column_round_trips() {
        let ops = vec![
            WalOp::Upsert(Document {
                id: "a".into(),
                vector: vec![1.0],
                attrs: Some(json!({"k": 1})),
                sparse: Some(vec![(3, 0.5)]),
                payload: Some(Bytes::from_static(b"text")),
                named: Default::default(),
            }),
            up_payload("b", &[2.0], None),
        ];
        for key in [None, Some("k1")] {
            let bytes = match key {
                None => encode(&ops, BIG).unwrap(),
                Some(key) => encode_keyed(&ops, BIG, key).unwrap().bytes,
            };
            let mut flags = FLAG_PAYLOAD | FLAG_SPARSE;
            if key.is_some() {
                flags |= FLAG_KEY;
            }
            assert_eq!(bytes[13], flags);
            let entry = decode("wal/test", &bytes).unwrap();
            assert_eq!(
                (entry.ops.clone(), entry.key.as_deref()),
                (ops.clone(), key)
            );
        }
    }

    #[test]
    fn a_batch_without_a_payload_is_byte_identical_to_before() {
        // Without a payload no flag is set and the version is what the key
        // and the sparse column decide, as before this column existed.
        let plain = sample_ops();
        let sparse = vec![up_sparse("a", &[1.0], Some(vec![(3, 0.5)]))];
        for (ops, key, version) in [
            (&plain, None, 2u32),
            (&plain, Some("k"), 3),
            (&sparse, None, 4),
            (&sparse, Some("k"), 5),
        ] {
            let bytes = match key {
                None => encode(ops, BIG).unwrap(),
                Some(key) => encode_keyed(ops, BIG, key).unwrap().bytes,
            };
            assert_eq!(&bytes[4..8], &version.to_le_bytes());
        }
    }

    #[test]
    fn a_payload_flag_without_a_payload_column_is_corrupt() {
        let bytes = encode(&payload_ops(), BIG).unwrap();
        // Strip the column: the flag stays but the bytes are gone.
        let body = body_of("p", &bytes).unwrap().into_owned();
        let keep = body.len() - (4 * 3 + b"first chunk".len());
        let framed = frame(
            body[..keep].to_vec(),
            None,
            Extras {
                sparse: false,
                payload: true,
                named: false,
            },
        )
        .unwrap()
        .bytes;
        assert!(decode("wal/test", &framed).is_err());
    }

    #[test]
    fn a_payload_length_larger_than_the_body_is_refused_before_allocating() {
        let ops = vec![up_payload("a", &[1.0], Some(b"abc"))];
        let bytes = encode(&ops, BIG).unwrap();
        let mut forged = body_of("p", &bytes).unwrap().into_owned();
        // The length word is the 4 bytes before the 3 payload bytes.
        let at = forged.len() - 3 - 4;
        forged[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let bytes = frame(
            forged,
            None,
            Extras {
                sparse: false,
                payload: true,
                named: false,
            },
        )
        .unwrap()
        .bytes;
        match decode("wal/test", &bytes).unwrap_err() {
            ItzmaError::CorruptWal { reason, .. } => assert!(reason.contains("payload lengths")),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn every_truncation_and_bit_flip_of_a_payload_batch_is_an_error_never_a_panic() {
        for key in [None, Some("k1")] {
            let good = match key {
                None => encode(&payload_ops(), BIG).unwrap(),
                Some(key) => encode_keyed(&payload_ops(), BIG, key).unwrap().bytes,
            };
            for len in 0..good.len() {
                assert!(
                    decode("wal/test", &good[..len]).is_err(),
                    "{len} bytes decoded"
                );
            }
            for i in 0..good.len() {
                let mut bad = good.to_vec();
                bad[i] ^= 0xFF;
                let _ = decode("wal/test", &bad); // must not panic
            }
        }
    }

    #[test]
    fn a_batch_over_the_limit_counts_its_payload_bytes() {
        let ops = vec![up_payload("a", &[1.0], Some(&[7u8; 1000]))];
        let size = body_size(
            &ops,
            1,
            1,
            &attribute_json(&ops).unwrap(),
            None,
            Some(&payload_rows(&ops)),
            &[],
        );
        assert!(matches!(
            encode(&ops, size as usize - 1),
            Err(ItzmaError::BatchTooLarge { .. })
        ));
        assert!(encode(&ops, size as usize).is_ok());
    }

    /// A header followed by `payload`, for hand-made objects.
    fn header(codec: u8, body_len: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"ITZW");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.push(codec);
        out.extend_from_slice(&body_len.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// The body of `[up("a", [1.0, 2.0]), del("b")]`, written by hand from
    /// the layout table at the top of this module.
    fn sample_body() -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&2u32.to_le_bytes()); // op_count
        body.extend_from_slice(&1u32.to_le_bytes()); // upsert_count
        body.extend_from_slice(&2u32.to_le_bytes()); // dim
        body.extend_from_slice(&[0, 1]); // kinds: upsert, delete
        body.extend_from_slice(&1u32.to_le_bytes());
        body.extend_from_slice(b"a");
        body.extend_from_slice(&1u32.to_le_bytes());
        body.extend_from_slice(b"b");
        // 1.0 is 00 00 80 3f and 2.0 is 00 00 00 40 in little endian. Byte
        // plane k holds byte k of each float: 00 00 | 00 00 | 80 00 | 3f 40.
        body.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x3f, 0x40]);
        body.extend_from_slice(&0u32.to_le_bytes()); // no attributes
        body
    }

    fn sample_ops() -> Vec<WalOp> {
        vec![up("a", &[1.0, 2.0], None), del("b")]
    }

    fn roundtrip(ops: &[WalOp]) -> WalEntry {
        let bytes = encode(ops, BIG).unwrap();
        decode("wal/test", &bytes).unwrap()
    }

    #[test]
    fn layout_matches_adr_012() {
        let body = sample_body();
        let expected = header(0, body.len() as u32, &body);
        let got = encode(&sample_ops(), BIG).unwrap();
        assert_eq!(got.as_ref(), expected.as_slice());
        assert!(is_binary(&got));
    }

    #[test]
    fn roundtrip_keeps_order_duplicates_and_attributes() {
        let ops = vec![
            up("a", &[1.0, 2.0], None),
            del("a"),
            up("a", &[3.0, 4.0], Some(json!(null))),
            del("b"),
            up("c", &[5.0, 6.0], Some(json!({"k": [1, 2], "s": "x"}))),
        ];
        let entry = roundtrip(&ops);
        assert_eq!(entry.format_version, 2);
        assert_eq!(entry.ops, ops);
    }

    fn up_sparse(id: &str, v: &[f32], sparse: Option<Vec<(u32, f32)>>) -> WalOp {
        WalOp::Upsert(Document {
            id: id.into(),
            vector: v.to_vec(),
            attrs: None,
            sparse,
            payload: None,
            named: Default::default(),
        })
    }

    #[test]
    fn a_plain_batch_stays_at_version_2_regardless_of_other_ops_in_the_wal() {
        // No op in this batch has a sparse vector, so it must not step up.
        let ops = vec![up("a", &[1.0], None), del("b")];
        assert_eq!(roundtrip(&ops).format_version, 2);
    }

    #[test]
    fn a_batch_with_any_sparse_vector_is_version_4_and_round_trips() {
        let ops = vec![
            up_sparse("a", &[1.0], Some(vec![(3, 0.5), (9, 1.0)])),
            up_sparse("b", &[2.0], None), // no sparse vector of its own
            del("c"),
        ];
        let entry = roundtrip(&ops);
        assert_eq!(entry.format_version, 4);
        assert_eq!(entry.ops, ops);
    }

    #[test]
    fn a_keyed_batch_with_a_sparse_vector_is_version_5() {
        let ops = vec![up_sparse("a", &[1.0], Some(vec![(1, 1.0)]))];
        let keyed = encode_keyed(&ops, BIG, "k1").unwrap();
        let entry = decode("wal/test", &keyed.bytes).unwrap();
        assert_eq!(entry.format_version, 5);
        assert_eq!(entry.key.as_deref(), Some("k1"));
        assert_eq!(entry.ops, ops);
    }

    #[test]
    fn every_truncation_and_bit_flip_of_a_sparse_batch_is_an_error_never_a_panic() {
        let ops = vec![
            up_sparse("a", &[1.0], Some(vec![(3, 0.5), (9, 1.0)])),
            up_sparse("b", &[2.0], Some(vec![(4, 2.0)])),
        ];
        let good = encode(&ops, BIG).unwrap();
        for len in 0..good.len() {
            let _ = decode("wal/test", &good[..len]); // must not panic
        }
        for i in 0..good.len() {
            let mut bad = good.to_vec();
            bad[i] ^= 0xFF;
            let _ = decode("wal/test", &bad); // must not panic
        }
    }

    #[test]
    fn a_delete_only_batch_has_no_dimension() {
        let ops = vec![del("a"), del("b")];
        assert_eq!(roundtrip(&ops).ops, ops);
    }

    #[test]
    fn floats_survive_bit_for_bit() {
        let odd = [
            -0.0,
            f32::MIN_POSITIVE / 2.0,
            f32::MAX,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0001),
        ];
        let entry = roundtrip(&[up("a", &odd, None)]);
        let WalOp::Upsert(doc) = &entry.ops[0] else {
            panic!("expected an upsert");
        };
        let got: Vec<u32> = doc.vector.iter().map(|x| x.to_bits()).collect();
        let want: Vec<u32> = odd.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn unicode_ids_roundtrip() {
        let ops = vec![up("naïve-日本-🦀", &[1.0], None), del("é")];
        assert_eq!(roundtrip(&ops).ops, ops);
    }

    fn compressible() -> Vec<WalOp> {
        (0..200)
            .map(|i| {
                up(
                    &format!("doc-{i:04}"),
                    &[0.0; 32],
                    Some(json!({"lang": "en", "year": 2024})),
                )
            })
            .collect()
    }

    #[test]
    fn a_compressible_batch_is_stored_as_a_zstd_frame() {
        let ops = compressible();
        let bytes = encode(&ops, BIG).unwrap();
        assert_eq!(bytes[8], 1, "codec byte");
        // The body is about 34 KB.
        assert!(bytes.len() < 4_000, "got {} bytes", bytes.len());
        assert_eq!(decode("wal/test", &bytes).unwrap().ops, ops);
    }

    /// `compressible()` as a build with `zstd` 0.13.3 wrote it. Buckets hold WAL
    /// objects like this, so every later `zstd` must still read them.
    const ZSTD_0_13_WAL: &[u8] = include_bytes!("../../../tests/fixtures/wal_zstd_0_13.bin");

    #[test]
    fn a_wal_object_from_zstd_0_13_still_decodes() {
        assert_eq!(ZSTD_0_13_WAL[8], 1, "the fixture is a ZSTD frame");
        assert_eq!(
            decode("wal/old", ZSTD_0_13_WAL).unwrap().ops,
            compressible()
        );
    }

    #[test]
    fn encoding_matches_the_zstd_0_13_bytes() {
        // Not a format rule (WAL objects are never byte-compared), but a change
        // here means the compressor changed, which is worth knowing.
        assert_eq!(
            encode(&compressible(), BIG).unwrap().as_ref(),
            ZSTD_0_13_WAL
        );
    }

    #[test]
    fn a_tiny_batch_stays_raw_because_zstd_would_not_shrink_it() {
        let bytes = encode(&sample_ops(), BIG).unwrap();
        assert_eq!(bytes[8], 0, "codec byte");
    }

    #[test]
    fn the_writer_limit_counts_the_exact_body_size() {
        // The hand-written body is 36 bytes.
        assert_eq!(sample_body().len(), 36);
        let err = encode(&sample_ops(), 35).unwrap_err();
        assert!(
            matches!(err, ItzmaError::BatchTooLarge { bytes: 36, max: 35 }),
            "unexpected error: {err:?}"
        );
        assert!(encode(&sample_ops(), 36).is_ok());
    }

    #[test]
    fn vectors_of_different_lengths_are_refused() {
        let ops = vec![up("a", &[1.0, 2.0], None), up("b", &[1.0], None)];
        let err = encode(&ops, BIG).unwrap_err();
        assert!(matches!(
            err,
            ItzmaError::DimensionMismatch {
                expected: 2,
                got: 1
            }
        ));
    }

    #[test]
    fn a_version_1_reader_cannot_parse_a_version_2_object() {
        // Compatibility canary: this is why the rollout rule exists. If a v2
        // object ever parses as v1 JSON, the rule and the ADR need a rethink.
        let bytes = encode(&sample_ops(), BIG).unwrap();
        assert!(serde_json::from_slice::<WalEntry>(&bytes).is_err());
    }

    #[test]
    fn the_object_is_far_smaller_than_json() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let ops: Vec<WalOp> = (0..100)
            .map(|i| {
                let v: Vec<f32> = (0..128).map(|_| next()).collect();
                up(&format!("doc-{i:06}"), &v, Some(json!({"n": i})))
            })
            .collect();
        let v2 = encode(&ops, BIG).unwrap();
        let v1 = serde_json::to_vec(&WalEntry {
            format_version: 1,
            key: None,
            ops,
        })
        .unwrap();
        assert!(
            v2.len() * 2 < v1.len(),
            "v2 {} bytes, v1 {}",
            v2.len(),
            v1.len()
        );
    }

    fn reason(err: ItzmaError) -> String {
        match err {
            ItzmaError::CorruptWal { reason, .. } => reason,
            other => panic!("expected CorruptWal, got {other:?}"),
        }
    }

    fn raw_object(body: &[u8]) -> Vec<u8> {
        header(0, body.len() as u32, body)
    }

    #[test]
    fn every_truncation_is_an_error_and_none_panics() {
        for object in [
            encode(&sample_ops(), BIG).unwrap(),
            encode(&compressible(), BIG).unwrap(),
            keyed(&sample_ops()),
            keyed(&compressible()),
        ] {
            // Shorter than the magic is not a version 2 object at all.
            for len in MAGIC.len()..object.len() {
                assert!(
                    decode("wal/test", &object[..len]).is_err(),
                    "a {len}-byte prefix decoded"
                );
            }
        }
    }

    #[test]
    fn a_flipped_bit_never_panics() {
        for object in [
            encode(&sample_ops(), BIG).unwrap(),
            encode(&compressible(), BIG).unwrap(),
            keyed(&sample_ops()),
            keyed(&compressible()),
        ] {
            for i in 0..object.len() {
                for bit in 0..8 {
                    let mut damaged = object.to_vec();
                    damaged[i] ^= 1 << bit;
                    // Ok or Err are both fine: a flipped bit inside an id may
                    // still be a valid id. The point is that it returns.
                    let _ = decode("wal/test", &damaged);
                    let _ = peek_key("wal/test", &damaged);
                }
            }
        }
    }

    #[test]
    fn an_unknown_version_is_unsupported_format() {
        let mut object = encode(&sample_ops(), BIG).unwrap().to_vec();
        object[4..8].copy_from_slice(&7u32.to_le_bytes());
        let err = decode("wal/test", &object).unwrap_err();
        assert!(matches!(err, ItzmaError::UnsupportedFormat { version: 7 }));
    }

    #[test]
    fn an_unknown_codec_is_corrupt() {
        let object = header(2, 0, &[]);
        assert_eq!(
            reason(decode("wal/test", &object).unwrap_err()),
            "unknown codec 2"
        );
    }

    #[test]
    fn a_raw_payload_must_match_body_len() {
        let body = sample_body();
        let longer = header(0, body.len() as u32 - 1, &body);
        let shorter = header(0, body.len() as u32 + 1, &body);
        for object in [longer, shorter] {
            let why = reason(decode("wal/test", &object).unwrap_err());
            assert!(why.contains("body_len"), "{why}");
        }
    }

    #[test]
    fn a_huge_claimed_body_len_is_refused_without_allocating() {
        let object = header(0, u32::MAX, &[0; 16]);
        assert!(decode("wal/test", &object).is_err());
    }

    #[test]
    fn a_zstd_frame_that_disagrees_with_body_len_is_refused() {
        // A megabyte of zeros is a few dozen bytes of ZSTD. The header claims
        // a small body, then a huge one; neither may be believed.
        let frame = zstd::bulk::compress(&vec![0u8; 1 << 20], 3).unwrap();
        for claimed in [100, u32::MAX] {
            let object = header(1, claimed, &frame);
            let why = reason(decode("wal/test", &object).unwrap_err());
            assert!(why.contains("header says"), "{why}");
        }
    }

    #[test]
    fn a_zstd_frame_without_a_recorded_size_is_refused() {
        use std::io::Write;
        // The streaming encoder never pledges a size, so its frame records
        // none, at any length. `encode_all` does record one for short input
        // since zstd 0.14.4.
        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 3).unwrap();
        encoder.write_all(&sample_body()).unwrap();
        let frame = encoder.finish().unwrap();
        assert_eq!(
            zstd::zstd_safe::get_frame_content_size(&frame).unwrap(),
            None,
            "the test needs a frame without a recorded size"
        );
        let object = header(1, sample_body().len() as u32, &frame);
        let why = reason(decode("wal/test", &object).unwrap_err());
        assert!(why.contains("does not record its size"), "{why}");
    }

    #[test]
    fn a_payload_that_is_not_a_zstd_frame_is_refused() {
        let object = header(1, 36, &[0xde; 40]);
        assert!(decode("wal/test", &object).is_err());
    }

    /// Counts, kinds and the rest of a body, for forging bad ones.
    fn body(counts: [u32; 3], rest: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for c in counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(rest);
        out
    }

    fn cat(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    fn id(s: &[u8]) -> Vec<u8> {
        let mut out = (s.len() as u32).to_le_bytes().to_vec();
        out.extend_from_slice(s);
        out
    }

    #[test]
    fn a_body_that_contradicts_itself_is_refused() {
        let mut trailing = sample_body();
        trailing.push(0);
        let cases: Vec<(&str, Vec<u8>, &str)> = vec![
            (
                "an op count the body cannot hold",
                body([u32::MAX, 0, 0], &[]),
                "counts exceed the body size",
            ),
            (
                "more upserts than ops",
                body([1, 2, 1], &[0; 32]),
                "upsert_count exceeds op_count",
            ),
            (
                "a dimension with no upserts",
                body([1, 0, 5], &cat(&[&[1], &id(b"a")])),
                "dim is set but there are no upserts",
            ),
            (
                "an unknown op kind",
                body([1, 0, 0], &cat(&[&[2], &id(b"a")])),
                "unknown op kind 2",
            ),
            (
                "kinds that do not add up to upsert_count",
                body([1, 1, 0], &cat(&[&[1], &id(b"a"), &[0; 4]])),
                "kinds disagree with upsert_count",
            ),
            (
                "trailing bytes",
                trailing,
                "trailing bytes after the last column",
            ),
            (
                "an id that is not UTF-8",
                body([1, 0, 0], &cat(&[&[1], &id(&[0xff])])),
                "id is not valid UTF-8",
            ),
            (
                "attributes that are not JSON",
                body(
                    [1, 1, 0],
                    &cat(&[&[0], &id(b"a"), &1u32.to_le_bytes(), b"{"]),
                ),
                "attributes are not valid JSON",
            ),
        ];
        for (name, body, expected) in cases {
            let err = decode("wal/test", &raw_object(&body)).unwrap_err();
            let why = reason(err);
            assert!(why.contains(expected), "{name}: got {why:?}");
        }
    }

    const KEY: &str = "job-7/batch-42";

    fn keyed(ops: &[WalOp]) -> Bytes {
        encode_keyed(ops, BIG, KEY).unwrap().bytes
    }

    /// A version 3 header followed by `payload`, for hand-made objects. The
    /// key length byte is given separately so a test can lie about it.
    fn header_v3(key_len: u8, key: &[u8], body_len: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"ITZW");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.push(0);
        out.extend_from_slice(&body_len.to_le_bytes());
        out.push(key_len);
        out.extend_from_slice(key);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn a_keyed_batch_is_version_3_and_carries_its_key() {
        let ops = vec![up("a", &[1.0, 2.0], Some(json!({"k": 1}))), del("b")];
        let entry = decode("wal/test", &keyed(&ops)).unwrap();
        assert_eq!(entry.format_version, 3);
        assert_eq!(entry.key.as_deref(), Some(KEY));
        assert_eq!(entry.ops, ops);

        let plain = roundtrip(&ops);
        assert_eq!(plain.format_version, 2);
        assert_eq!(plain.key, None);
    }

    #[test]
    fn a_keyed_object_is_the_version_2_object_with_a_key_in_the_header() {
        let ops = sample_ops();
        let plain = encode(&ops, BIG).unwrap();
        let object = encode_keyed(&ops, BIG, KEY).unwrap();
        let bytes = object.bytes;
        let key_end = 14 + KEY.len();

        assert_eq!(&bytes[..4], b"ITZW");
        assert_eq!(bytes[4..8], 3u32.to_le_bytes());
        assert_eq!(bytes[8..13], plain[8..13], "codec and body_len");
        assert_eq!(usize::from(bytes[13]), KEY.len());
        assert_eq!(&bytes[14..key_end], KEY.as_bytes());
        assert_eq!(&bytes[key_end..], &plain[13..], "the payload is the same");
        assert_eq!(object.body_len.to_le_bytes(), plain[9..13]);
    }

    #[test]
    fn the_key_is_read_from_the_first_142_bytes_alone() {
        let object = encode_keyed(&compressible(), BIG, KEY).unwrap();
        assert!(object.bytes.len() > HEADER_PEEK_LEN);
        let peek = peek_key("wal/test", &object.bytes[..HEADER_PEEK_LEN])
            .unwrap()
            .unwrap();
        assert_eq!(peek.key, KEY);
        assert_eq!(peek.body_len, object.body_len);

        // The longest key still fits in the peek.
        let longest = "k".repeat(MAX_KEY_LEN);
        let object = encode_keyed(&compressible(), BIG, &longest).unwrap();
        let peek = peek_key("wal/test", &object.bytes[..HEADER_PEEK_LEN])
            .unwrap()
            .unwrap();
        assert_eq!(peek.key, longest);
    }

    #[test]
    fn peek_finds_no_key_in_json_and_version_2_objects() {
        let v2 = encode(&sample_ops(), BIG).unwrap();
        assert!(peek_key("wal/test", &v2).unwrap().is_none());
        let v1 = br#"{"format_version": 1, "ops": []}"#;
        assert!(peek_key("wal/test", v1).unwrap().is_none());
    }

    #[test]
    fn peek_refuses_a_header_that_stops_early_or_names_a_newer_version() {
        let bytes = keyed(&sample_ops());
        let header_end = 14 + KEY.len();
        for len in MAGIC.len()..header_end {
            assert!(
                peek_key("wal/test", &bytes[..len]).is_err(),
                "a {len}-byte prefix peeked"
            );
        }
        assert!(peek_key("wal/test", &bytes[..header_end]).is_ok());

        let mut newer = bytes.to_vec();
        newer[4..8].copy_from_slice(&7u32.to_le_bytes());
        let err = peek_key("wal/test", &newer).unwrap_err();
        assert!(matches!(err, ItzmaError::UnsupportedFormat { version: 7 }));
    }

    #[test]
    fn a_key_must_be_1_to_128_bytes() {
        for bad in ["".to_string(), "k".repeat(MAX_KEY_LEN + 1)] {
            let err = encode_keyed(&sample_ops(), BIG, &bad).unwrap_err();
            assert!(matches!(err, ItzmaError::InvalidKey(_)), "{err:?}");
        }
        assert!(encode_keyed(&sample_ops(), BIG, "k").is_ok());
        assert!(encode_keyed(&sample_ops(), BIG, &"k".repeat(MAX_KEY_LEN)).is_ok());
        // The limit counts bytes, not characters.
        let wide = "🦀".repeat(MAX_KEY_LEN / 4 + 1);
        assert!(encode_keyed(&sample_ops(), BIG, &wide).is_err());
    }

    #[test]
    fn a_forged_key_is_refused() {
        let body = sample_body();
        let cases: Vec<(&str, Vec<u8>, &str)> = vec![
            (
                "a zero-length key",
                header_v3(0, b"", body.len() as u32, &body),
                "key length",
            ),
            (
                "a key over the limit",
                header_v3(129, &[b'k'; 129], body.len() as u32, &body),
                "key length",
            ),
            (
                "a key that is not UTF-8",
                header_v3(2, &[0xff, 0xfe], body.len() as u32, &body),
                "key is not valid UTF-8",
            ),
            (
                "a key that runs past the end",
                header_v3(9, b"ab", 0, &[]),
                "truncated",
            ),
        ];
        for (name, object, expected) in cases {
            let why = reason(decode("wal/test", &object).unwrap_err());
            assert!(why.contains(expected), "{name}: got {why:?}");
        }
    }

    #[test]
    fn a_keyed_batch_counts_toward_the_writer_limit_by_its_body_only() {
        let err = encode_keyed(&sample_ops(), 35, KEY).unwrap_err();
        assert!(matches!(
            err,
            ItzmaError::BatchTooLarge { bytes: 36, max: 35 }
        ));
        assert!(encode_keyed(&sample_ops(), 36, KEY).is_ok());
    }

    #[test]
    fn errors_name_the_object_key() {
        let err = decode("ns/wal/00000000000000000007.json", &header(2, 0, &[])).unwrap_err();
        match err {
            ItzmaError::CorruptWal { path, .. } => {
                assert_eq!(path, "ns/wal/00000000000000000007.json");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn the_declared_body_len_is_read_from_the_first_13_bytes() {
        let v2 = encode(&compressible(), BIG).unwrap();
        let want = u32::from_le_bytes(v2[9..13].try_into().unwrap());
        assert_eq!(
            declared_body_len("wal/test", &v2[..HEADER_LEN]).unwrap(),
            Some(u64::from(want))
        );

        let v3 = encode_keyed(&compressible(), BIG, KEY).unwrap();
        assert_eq!(
            declared_body_len("wal/test", &v3.bytes[..HEADER_LEN]).unwrap(),
            Some(u64::from(v3.body_len))
        );
    }

    #[test]
    fn a_json_object_declares_nothing() {
        let v1 = br#"{"format_version": 1, "ops": []}"#;
        assert_eq!(declared_body_len("wal/test", v1).unwrap(), None);
    }

    #[test]
    fn a_binary_prefix_cut_short_is_corrupt() {
        let v2 = encode(&sample_ops(), BIG).unwrap();
        for len in 4..HEADER_LEN {
            let err = declared_body_len("wal/test", &v2[..len]).unwrap_err();
            assert!(
                matches!(err, ItzmaError::CorruptWal { .. }),
                "{len}: {err:?}"
            );
        }
    }

    #[test]
    fn an_unknown_version_is_unsupported_when_the_length_is_asked_for() {
        let mut bytes = header(0, 5, b"12345");
        bytes[4..8].copy_from_slice(&9u32.to_le_bytes());
        let err = declared_body_len("wal/test", &bytes).unwrap_err();
        assert!(
            matches!(err, ItzmaError::UnsupportedFormat { version: 9 }),
            "{err:?}"
        );
    }

    #[test]
    fn a_fence_is_the_magic_and_version_1() {
        assert_eq!(fence().as_ref(), b"ITZF\x01\x00\x00\x00");
        assert_eq!(fence().len(), FENCE_LEN);
    }

    #[test]
    fn only_the_fence_magic_is_a_fence() {
        assert!(is_fence(&fence()));
        assert!(!is_fence(&encode(&sample_ops(), BIG).unwrap()));
        assert!(!is_fence(br#"{"format_version": 1, "ops": []}"#));
        assert!(!is_fence(b""));
        assert!(!is_fence(b"ITZ"));
    }

    #[test]
    fn a_fence_and_no_other_bytes_check_out() {
        assert!(check_fence("wal/test", &fence()).is_ok());

        let mut longer = fence().to_vec();
        longer.push(0);
        assert!(matches!(
            check_fence("wal/test", &longer),
            Err(ItzmaError::CorruptWal { .. })
        ));

        let mut newer = fence().to_vec();
        newer[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            check_fence("wal/test", &newer),
            Err(ItzmaError::UnsupportedFormat { version: 2 })
        ));
    }

    #[test]
    fn every_truncation_and_bit_flip_of_a_fence_is_an_error() {
        let fence = fence();
        for len in 0..fence.len() {
            assert!(
                check_fence("wal/test", &fence[..len]).is_err(),
                "a {len}-byte prefix passed"
            );
        }
        for i in 0..fence.len() {
            for bit in 0..8 {
                let mut damaged = fence.to_vec();
                damaged[i] ^= 1 << bit;
                assert!(
                    check_fence("wal/test", &damaged).is_err(),
                    "byte {i} bit {bit} passed"
                );
            }
        }
    }

    #[test]
    fn the_fenced_error_is_recognised_and_other_errors_are_not() {
        let err = fenced("wal/test");
        assert!(is_fenced(&err));
        assert!(matches!(&err, ItzmaError::CorruptWal { path, .. } if path == "wal/test"));
        assert!(!is_fenced(&corrupt("wal/test", "bad magic")));
        assert!(!is_fenced(&ItzmaError::EmptyBatch));
    }
}

/// `encode_columns` against `encode`: the same batch, given as
/// columns and as documents built here from the same raw cells, must give
/// the same bytes.
#[cfg(test)]
mod column_tests {
    use serde_json::{Map, Number, Value};

    use super::*;
    use crate::columns::{AttrColumn, DocColumns, PayloadColumn, SparseColumn};

    const BIG: usize = 1 << 30;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn text(&mut self, min: u64, max: u64) -> String {
            const CHARS: [&str; 10] = ["a", "Z", "\"", "\\", "é", "\n", "😀", " ", "0", "\u{1}"];
            let len = min + self.below(max - min + 1);
            (0..len)
                .map(|_| CHARS[self.below(CHARS.len() as u64) as usize])
                .collect()
        }

        fn int(&mut self) -> i64 {
            match self.below(4) {
                0 => i64::MIN,
                1 => i64::MAX,
                _ => self.below(2_000) as i64 - 1_000,
            }
        }

        fn float(&mut self) -> f64 {
            if self.below(2) == 0 {
                self.below(100) as f64
            } else {
                (self.below(1_000_000) as f64 - 500_000.0) / 7.0
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Kind {
        Null,
        Bool,
        I64,
        F64,
        Text,
        I64Set,
        F64Set,
        TextSet,
        Geo,
    }

    const KINDS: [Kind; 9] = [
        Kind::Null,
        Kind::Bool,
        Kind::I64,
        Kind::F64,
        Kind::Text,
        Kind::I64Set,
        Kind::F64Set,
        Kind::TextSet,
        Kind::Geo,
    ];

    #[derive(Clone)]
    enum Cell {
        Null,
        Bool(bool),
        I64(i64),
        F64(f64),
        Text(String),
        I64Set(Vec<Option<i64>>),
        F64Set(Vec<Option<f64>>),
        TextSet(Vec<Option<String>>),
        Geo(f64, f64),
    }

    fn cell(rng: &mut Rng, kind: Kind) -> Cell {
        let items = rng.below(5) as usize;
        let null_item = |rng: &mut Rng| rng.below(4) == 0;
        match kind {
            Kind::Null => Cell::Null,
            Kind::Bool => Cell::Bool(rng.below(2) == 0),
            Kind::I64 => Cell::I64(rng.int()),
            Kind::F64 => Cell::F64(rng.float()),
            Kind::Text => Cell::Text(rng.text(0, 8)),
            Kind::I64Set => Cell::I64Set(
                (0..items)
                    .map(|_| (!null_item(rng)).then(|| rng.int()))
                    .collect(),
            ),
            Kind::F64Set => Cell::F64Set(
                (0..items)
                    .map(|_| (!null_item(rng)).then(|| rng.float()))
                    .collect(),
            ),
            Kind::TextSet => Cell::TextSet(
                (0..items)
                    .map(|_| (!null_item(rng)).then(|| rng.text(0, 5)))
                    .collect(),
            ),
            Kind::Geo => Cell::Geo(
                (rng.below(180_001) as f64 - 90_000.0) / 1_000.0,
                (rng.below(360_001) as f64 - 180_000.0) / 1_000.0,
            ),
        }
    }

    fn json(cell: &Cell) -> Value {
        let float = |f: f64| Value::Number(Number::from_f64(f).unwrap());
        match cell {
            Cell::Null => Value::Null,
            Cell::Bool(b) => Value::Bool(*b),
            Cell::I64(i) => Value::from(*i),
            Cell::F64(f) => float(*f),
            Cell::Text(s) => Value::String(s.clone()),
            Cell::I64Set(items) => Value::Array(
                items
                    .iter()
                    .map(|i| i.map_or(Value::Null, Value::from))
                    .collect(),
            ),
            Cell::F64Set(items) => {
                Value::Array(items.iter().map(|f| f.map_or(Value::Null, float)).collect())
            }
            Cell::TextSet(items) => Value::Array(
                items
                    .iter()
                    .map(|s| s.clone().map_or(Value::Null, Value::String))
                    .collect(),
            ),
            Cell::Geo(lat, lon) => serde_json::json!({ "lat": float(*lat), "lon": float(*lon) }),
        }
    }

    /// The column for `cells`, a `Null` cell being a row that is not valid.
    fn column(kind: Kind, cells: &[Cell]) -> AttrColumn {
        let valid: Vec<bool> = cells.iter().map(|c| !matches!(c, Cell::Null)).collect();
        let mut offsets = vec![0u32];
        let mut items_valid = Vec::new();
        let mut bytes = Vec::new();
        let mut byte_offsets = vec![0u32];
        let mut ints = Vec::new();
        let mut floats = Vec::new();
        let mut bools = Vec::new();
        let (mut lats, mut lons) = (Vec::new(), Vec::new());
        for c in cells {
            match c {
                // A null row still takes a slot in a scalar column's values;
                // a set or text column gives it no items or bytes.
                Cell::Null => match kind {
                    Kind::Bool => bools.push(false),
                    Kind::I64 => ints.push(0),
                    Kind::F64 => floats.push(0.0),
                    Kind::Geo => {
                        lats.push(0.0);
                        lons.push(0.0);
                    }
                    _ => {}
                },
                Cell::Geo(lat, lon) => {
                    lats.push(*lat);
                    lons.push(*lon);
                }
                Cell::Bool(b) => bools.push(*b),
                Cell::I64(i) => ints.push(*i),
                Cell::F64(f) => floats.push(*f),
                Cell::Text(s) => bytes.extend_from_slice(s.as_bytes()),
                Cell::I64Set(items) => {
                    for i in items {
                        items_valid.push(i.is_some());
                        ints.push(i.unwrap_or(0));
                    }
                }
                Cell::F64Set(items) => {
                    for f in items {
                        items_valid.push(f.is_some());
                        floats.push(f.unwrap_or(0.0));
                    }
                }
                Cell::TextSet(items) => {
                    for s in items {
                        items_valid.push(s.is_some());
                        bytes.extend_from_slice(s.as_deref().unwrap_or("").as_bytes());
                        byte_offsets.push(bytes.len() as u32);
                    }
                }
            }
            offsets.push(match kind {
                Kind::Text => bytes.len() as u32,
                _ => items_valid.len() as u32,
            });
        }
        match kind {
            Kind::Null => AttrColumn::Null { rows: cells.len() },
            Kind::Bool => AttrColumn::Bool {
                valid,
                values: bools,
            },
            Kind::I64 => AttrColumn::I64 {
                valid,
                values: ints,
            },
            Kind::F64 => AttrColumn::F64 {
                valid,
                values: floats,
            },
            Kind::Text => AttrColumn::Text {
                valid,
                bytes,
                offsets,
            },
            Kind::I64Set => AttrColumn::I64Set {
                valid,
                offsets,
                items_valid,
                values: ints,
            },
            Kind::F64Set => AttrColumn::F64Set {
                valid,
                offsets,
                items_valid,
                values: floats,
            },
            Kind::TextSet => AttrColumn::TextSet {
                valid,
                offsets,
                items_valid,
                bytes,
                byte_offsets,
            },
            Kind::Geo => AttrColumn::GeoPoint {
                valid,
                lat: lats,
                lon: lons,
            },
        }
    }

    /// One random batch, as columns and as the equivalent upserts.
    fn case(seed: u64) -> (DocColumns, Vec<WalOp>) {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let rows = [1, 2, 17, 300][rng.below(4) as usize];
        let dim = [1, 3, 8][rng.below(3) as usize];
        let ids: Vec<String> = (0..rows).map(|_| rng.text(1, 40)).collect();
        let vectors: Vec<f32> = (0..rows * dim)
            .map(|_| (rng.below(20_000) as f32 - 10_000.0) / 3.0)
            .collect();

        let mut names = Vec::new();
        let mut columns: Vec<(Kind, Vec<Cell>)> = Vec::new();
        for _ in 0..rng.below(7) {
            let name = rng.text(1, 6);
            if names.contains(&name) {
                continue;
            }
            let kind = KINDS[rng.below(KINDS.len() as u64) as usize];
            // All valid, all null, or mixed.
            let mode = rng.below(3);
            let cells = (0..rows)
                .map(|_| {
                    let null = mode == 1 || (mode == 2 && rng.below(3) == 0);
                    if null {
                        Cell::Null
                    } else {
                        cell(&mut rng, kind)
                    }
                })
                .collect();
            names.push(name);
            columns.push((kind, cells));
        }
        let sparse: Option<Vec<Option<SparseVector>>> = (rng.below(3) == 0).then(|| {
            (0..rows)
                .map(|_| match rng.below(3) {
                    0 => None,
                    1 => Some(Vec::new()),
                    _ => Some(
                        (0..1 + rng.below(4))
                            .map(|t| (t as u32 * 7, rng.float() as f32))
                            .collect(),
                    ),
                })
                .collect()
        });

        // Payloads on a third of the batches: none, empty and non-empty rows.
        let payload: Option<Vec<Option<Vec<u8>>>> = (rng.below(3) == 0).then(|| {
            (0..rows)
                .map(|_| match rng.below(3) {
                    0 => None,
                    1 => Some(Vec::new()),
                    _ => Some(rng.text(1, 60).into_bytes()),
                })
                .collect()
        });

        let mut id_bytes = Vec::new();
        let mut id_offsets = vec![0u32];
        for id in &ids {
            id_bytes.extend_from_slice(id.as_bytes());
            id_offsets.push(id_bytes.len() as u32);
        }
        let mut cols = DocColumns::new(id_bytes, id_offsets, vectors.clone(), dim).unwrap();
        for (name, (kind, cells)) in names.iter().zip(&columns) {
            cols = cols.with_attr(name.clone(), column(*kind, cells)).unwrap();
        }
        if let Some(rows) = &sparse {
            let (mut valid, mut offsets, mut terms, mut weights) =
                (vec![], vec![0u32], vec![], vec![]);
            for row in rows {
                valid.push(row.is_some());
                for &(t, w) in row.iter().flatten() {
                    terms.push(t);
                    weights.push(w);
                }
                offsets.push(terms.len() as u32);
            }
            cols = cols
                .with_sparse(SparseColumn::new(valid, offsets, terms, weights).unwrap())
                .unwrap();
        }

        if let Some(rows) = &payload {
            let (mut valid, mut offsets, mut bytes) = (vec![], vec![0u32], vec![]);
            for row in rows {
                valid.push(row.is_some());
                bytes.extend_from_slice(row.as_deref().unwrap_or_default());
                offsets.push(bytes.len() as u32);
            }
            cols = cols
                .with_payload(PayloadColumn::new(valid, offsets, bytes).unwrap())
                .unwrap();
        }

        let ops = (0..rows)
            .map(|row| {
                WalOp::Upsert(Document {
                    id: ids[row].clone(),
                    vector: vectors[row * dim..(row + 1) * dim].to_vec(),
                    attrs: (!columns.is_empty()).then(|| {
                        let mut map = Map::new();
                        for (name, (_, cells)) in names.iter().zip(&columns) {
                            map.insert(name.clone(), json(&cells[row]));
                        }
                        Value::Object(map)
                    }),
                    sparse: sparse.as_ref().and_then(|rows| rows[row].clone()),
                    payload: payload
                        .as_ref()
                        .and_then(|rows| rows[row].clone())
                        .map(Bytes::from),
                    named: Default::default(),
                })
            })
            .collect();
        (cols, ops)
    }

    #[test]
    fn encode_columns_equals_encode() {
        for seed in 0..500 {
            let (cols, ops) = case(seed);
            assert_eq!(
                encode_columns(&cols, BIG).unwrap(),
                encode(&ops, BIG).unwrap(),
                "seed {seed}"
            );
            assert_eq!(
                encode_columns_keyed(&cols, BIG, "k").unwrap().bytes,
                encode_keyed(&ops, BIG, "k").unwrap().bytes,
                "seed {seed}, keyed"
            );
        }
    }

    #[test]
    fn the_size_limit_is_at_the_same_byte() {
        for seed in 0..50 {
            let (cols, ops) = case(seed);
            let size = columns_body_size(&cols);
            let (upserts, dim) = shape(&ops).unwrap();
            let attrs = attribute_json(&ops).unwrap();
            let has_sparse = ops
                .iter()
                .any(|op| matches!(op, WalOp::Upsert(doc) if doc.sparse.is_some()));
            let sparse = has_sparse.then(|| sparse_terms(&ops));
            let has_payload = ops
                .iter()
                .any(|op| matches!(op, WalOp::Upsert(doc) if doc.payload.is_some()));
            let payloads = has_payload.then(|| payload_rows(&ops));
            assert_eq!(
                size,
                body_size(
                    &ops,
                    upserts,
                    dim,
                    &attrs,
                    sparse.as_deref(),
                    payloads.as_deref(),
                    &[]
                ),
                "seed {seed}"
            );
            let at = usize::try_from(size).unwrap();
            assert!(matches!(
                encode_columns(&cols, at - 1),
                Err(ItzmaError::BatchTooLarge { bytes, max }) if bytes == size && max == size - 1
            ));
            assert!(encode_columns(&cols, at).is_ok());
        }
    }
}
