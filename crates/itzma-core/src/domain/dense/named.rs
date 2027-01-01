//! The `vec-<field>.bin` sidecar: one segment's vectors for one
//! named vector field, kept apart from `data.bin` so a record without the
//! field pays nothing and the default vector's reads are unchanged. Written
//! by compaction only for a field some row of the segment has a vector for.
//! Read by the named source (a flat scan, an index build, exact rescoring)
//! and by merges; filters and the default vector never open it.
//!
//! # Layout
//!
//! All integers are little-endian. Only the rows that have a vector are
//! stored, in `data.bin`'s row order, cut into blocks of 256 present rows
//! (`BLOCK_ROWS`). The presence bitmap, over every row of the segment, says
//! which rows those are, so an index over this field numbers the *present*
//! rows and the bitmap maps them back to segment rows.
//!
//! | Section | Contents |
//! |---|---|
//! | Header | magic `ITZV`, `format_version` u32, `dim` u32, `rows` u32, `present` u32 |
//! | Blocks | one frame per block: the block's vectors as four byte planes, ZSTD level 1 when that is smaller, otherwise raw |
//! | Directory | per block: `offset` u64, `len` u32, `body_len` u32, `codec` u8 (0 raw, 1 ZSTD) |
//! | Bitmap | `ceil(rows / 8)` bytes, bit `i % 8` of byte `i / 8` set when row `i` has a vector; bits past the last row are zero |
//! | Trailer | `directory_offset` u64, `rows` u32, `present` u32, `dim` u32, `format_version` u32, magic |
//!
//! The bitmap and the trailer are at the end with the directory, so a reader
//! opens the sidecar with one suffix request: the segment's row count bounds
//! the directory and fixes the bitmap's length. The whole decoder checks the
//! leading and trailing magic; the ranged reader opens with the suffix alone
//! and trusts the rest, as the payload sidecar does.

use std::ops::Range;
use std::sync::PoisonError;

use futures::future::BoxFuture;
use object_store::ObjectStore;
use object_store::path::Path;

use crate::budget::ReadBudget;
use crate::document::section::{
    RowExtras, Section, SectionRows, SectionValues, SectionWriter, Slot, column,
};
use crate::error::{ItzmaError, Result};

const MAGIC: [u8; 4] = *b"ITZV";
pub(crate) const FORMAT_VERSION: u32 = 1;
/// Present rows to a block.
pub(crate) const BLOCK_ROWS: usize = 256;
/// Magic, format_version, dim, rows, present.
const HEADER_LEN: usize = 4 + 4 + 4 + 4 + 4;
/// offset, len, body_len, codec.
const DIR_ENTRY_LEN: usize = 8 + 4 + 4 + 1;
/// directory_offset, rows, present, dim, format_version, magic.
const TRAILER_LEN: usize = 8 + 4 + 4 + 4 + 4 + 4;
const CODEC_RAW: u8 = 0;
const CODEC_ZSTD: u8 = 1;
/// Level 1, as the WAL and the other sidecars use.
const ZSTD_LEVEL: i32 = 1;

/// Object key of a segment's sidecar for `field`:
/// `<namespace>/segments/<id>/vec-<field>.bin`. Absent when no row of the
/// segment has a vector for the field.
pub fn named_path(namespace: &str, id: &str, field: &str) -> Path {
    Path::from(format!("{namespace}/segments/{id}/vec-{field}.bin"))
}

fn encoding_error(reason: &str) -> ItzmaError {
    ItzmaError::CorruptSegment {
        path: "(encoding)".into(),
        reason: reason.into(),
    }
}

fn corrupt(path: &str, reason: impl Into<String>) -> ItzmaError {
    ItzmaError::CorruptSegment {
        path: path.to_string(),
        reason: reason.into(),
    }
}

/// How many blocks `present` vectors take.
fn block_count(present: u64) -> u64 {
    present.div_ceil(BLOCK_ROWS as u64)
}

/// How many bytes the presence bitmap of a `rows`-row segment takes.
fn bitmap_len(rows: u64) -> u64 {
    rows.div_ceil(8)
}

/// One directory entry: where a block's frame is and how to read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Entry {
    offset: u64,
    len: u32,
    body_len: u32,
    codec: u8,
}

/// A block's frame: ZSTD when that is strictly smaller than the body.
fn frame(body: Vec<u8>) -> Result<(u8, Vec<u8>)> {
    let compressed = zstd::bulk::compress(&body, ZSTD_LEVEL)
        .map_err(|e| encoding_error(&format!("ZSTD failed: {e}")))?;
    Ok(if compressed.len() < body.len() {
        (CODEC_ZSTD, compressed)
    } else {
        (CODEC_RAW, body)
    })
}

/// A block's body: its `vectors` as four byte planes, plane `k` holding byte
/// `k` of every component, the way the WAL stores the default vector.
fn block_body(vectors: &[f32]) -> Vec<u8> {
    let plane = vectors.len();
    let mut body = vec![0u8; plane * 4];
    for (i, x) in vectors.iter().enumerate() {
        for (k, byte) in x.to_le_bytes().into_iter().enumerate() {
            body[k * plane + i] = byte;
        }
    }
    body
}

fn header_bytes(dim: u32, rows: u32, present: u32) -> Vec<u8> {
    let mut head = Vec::with_capacity(HEADER_LEN);
    head.extend_from_slice(&MAGIC);
    head.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    head.extend_from_slice(&dim.to_le_bytes());
    head.extend_from_slice(&rows.to_le_bytes());
    head.extend_from_slice(&present.to_le_bytes());
    head
}

fn tail_bytes(
    entries: &[Entry],
    bitmap: &[u8],
    dir_offset: u64,
    (dim, rows, present): (u32, u32, u32),
) -> Vec<u8> {
    let mut tail = Vec::with_capacity(entries.len() * DIR_ENTRY_LEN + bitmap.len() + TRAILER_LEN);
    for entry in entries {
        tail.extend_from_slice(&entry.offset.to_le_bytes());
        tail.extend_from_slice(&entry.len.to_le_bytes());
        tail.extend_from_slice(&entry.body_len.to_le_bytes());
        tail.push(entry.codec);
    }
    tail.extend_from_slice(bitmap);
    tail.extend_from_slice(&dir_offset.to_le_bytes());
    tail.extend_from_slice(&rows.to_le_bytes());
    tail.extend_from_slice(&present.to_le_bytes());
    tail.extend_from_slice(&dim.to_le_bytes());
    tail.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    tail.extend_from_slice(&MAGIC);
    tail
}

/// Builds `vec-<field>.bin` one row at a time, in `data.bin`'s row order. A
/// block is framed as soon as 256 present vectors are held, so the writer
/// keeps one block and the bitmap, not the segment.
pub(crate) struct NamedWriter {
    dim: usize,
    entries: Vec<Entry>,
    body: crate::buffer::Chunks,
    block: Vec<f32>,
    bitmap: Vec<u8>,
    rows: u64,
    present: u64,
}

impl NamedWriter {
    /// A writer for a field of `dim` components.
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            dim,
            entries: Vec::new(),
            body: crate::buffer::Chunks::default(),
            block: Vec::with_capacity(BLOCK_ROWS * dim),
            bitmap: Vec::new(),
            rows: 0,
            present: 0,
        }
    }

    /// The next row: its vector for the field, or `None` for a row without.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] if a vector is not `dim` long or a
    /// block cannot be framed.
    pub(crate) fn row(&mut self, vector: Option<&[f32]>) -> Result<()> {
        let at = self.rows as usize;
        if at.is_multiple_of(8) {
            self.bitmap.push(0);
        }
        if let Some(vector) = vector {
            if vector.len() != self.dim {
                return Err(encoding_error("a named vector is not the field's length"));
            }
            self.bitmap[at / 8] |= 1 << (at % 8);
            self.block.extend_from_slice(vector);
            self.present += 1;
            if self.block.len() == BLOCK_ROWS * self.dim {
                self.seal()?;
            }
        }
        self.rows += 1;
        Ok(())
    }

    /// Frame the vectors held so far as one block.
    fn seal(&mut self) -> Result<()> {
        if self.block.is_empty() {
            return Ok(());
        }
        let body = block_body(&self.block);
        let body_len =
            u32::try_from(body.len()).map_err(|_| encoding_error("a block is over 4 GiB"))?;
        let (codec, frame) = frame(body)?;
        self.entries.push(Entry {
            offset: (HEADER_LEN as u64) + self.body.len(),
            len: u32::try_from(frame.len()).map_err(|_| encoding_error("a block is over 4 GiB"))?,
            body_len,
            codec,
        });
        self.body.push(&frame);
        self.block.clear();
        Ok(())
    }

    /// Spill the body's sealed chunks to files under `spill`.
    pub(crate) fn spill_to(&mut self, spill: &crate::buffer::Spill) {
        self.body.spill_to(spill);
    }

    /// The object as a body, which may be in a spill file, and whether any
    /// row had a vector: a field present on no row is not written.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] for more rows than the u32 row count
    /// holds, or a block that cannot be framed.
    pub(crate) fn finish_body(mut self) -> Result<(crate::buffer::Body, bool)> {
        self.seal()?;
        let too_many = || encoding_error("too many rows for vec-<field>.bin's u32 counts");
        let rows = u32::try_from(self.rows).map_err(|_| too_many())?;
        let present = u32::try_from(self.present).map_err(|_| too_many())?;
        let dim = u32::try_from(self.dim).map_err(|_| too_many())?;
        let dir_offset = (HEADER_LEN as u64) + self.body.len();
        let mut body = crate::buffer::Body::default();
        body.push(bytes::Bytes::from(header_bytes(dim, rows, present)));
        self.body.into_body(&mut body)?;
        body.push(bytes::Bytes::from(tail_bytes(
            &self.entries,
            &self.bitmap,
            dir_offset,
            (dim, rows, present),
        )));
        Ok((body, present > 0))
    }

    /// The object in memory.
    #[cfg(test)]
    pub(crate) fn finish(self) -> Result<(object_store::PutPayload, bool)> {
        let (body, any) = self.finish_body()?;
        Ok((body.into_memory()?, any))
    }
}

/// The whole-layer encoder tests compare [`NamedWriter`] against: every
/// row's vector for `field` in `sorted_docs()` order, built without
/// streaming.
#[cfg(test)]
pub(crate) fn reference_encode(
    layer: &crate::layer::Layer,
    field: &str,
    dim: usize,
) -> Result<bytes::Bytes> {
    let docs = layer.sorted_docs();
    let to_u32 = |n: usize| u32::try_from(n).map_err(|_| encoding_error("too many rows"));
    let rows = to_u32(docs.len())?;
    let vectors: Vec<&[f32]> = docs
        .iter()
        .filter_map(|doc| doc.named.get(field).map(Vec::as_slice))
        .collect();
    let present = to_u32(vectors.len())?;
    let mut bitmap = vec![0u8; docs.len().div_ceil(8)];
    for (at, doc) in docs.iter().enumerate() {
        if doc.named.contains_key(field) {
            bitmap[at / 8] |= 1 << (at % 8);
        }
    }
    let dim_u32 = to_u32(dim)?;
    let mut out = header_bytes(dim_u32, rows, present);
    let mut entries = Vec::new();
    for block in vectors.chunks(BLOCK_ROWS) {
        let flat: Vec<f32> = block.iter().flat_map(|v| v.iter().copied()).collect();
        let body = block_body(&flat);
        let body_len = to_u32(body.len())?;
        let (codec, frame) = frame(body)?;
        entries.push(Entry {
            offset: out.len() as u64,
            len: to_u32(frame.len())?,
            body_len,
            codec,
        });
        out.extend_from_slice(&frame);
    }
    let dir_offset = out.len() as u64;
    out.extend_from_slice(&tail_bytes(
        &entries,
        &bitmap,
        dir_offset,
        (dim_u32, rows, present),
    ));
    Ok(bytes::Bytes::from(out))
}

fn le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn le_u64(bytes: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&bytes[..8]);
    u64::from_le_bytes(a)
}

/// What a trailer says.
struct Trailer {
    dir_offset: u64,
    present: u64,
    dim: usize,
}

/// Check a trailer (exactly [`TRAILER_LEN`] bytes) against the segment's row
/// count and, when the caller knows it, the field's dimension.
fn check_trailer(path: &str, trailer: &[u8], rows: u64, dim: Option<usize>) -> Result<Trailer> {
    if trailer[24..28] != MAGIC {
        return Err(corrupt(path, "bad trailing magic"));
    }
    match le_u32(&trailer[20..24]) {
        FORMAT_VERSION => {}
        version => return Err(ItzmaError::UnsupportedFormat { version }),
    }
    let got_rows = u64::from(le_u32(&trailer[8..12]));
    if got_rows != rows {
        return Err(corrupt(
            path,
            format!("{got_rows} rows, the segment has {rows}"),
        ));
    }
    let present = u64::from(le_u32(&trailer[12..16]));
    if present > rows {
        return Err(corrupt(path, "more present rows than rows"));
    }
    let got_dim = le_u32(&trailer[16..20]) as usize;
    if got_dim == 0 {
        return Err(corrupt(path, "a field of no components"));
    }
    if dim.is_some_and(|expected| expected != got_dim) {
        return Err(corrupt(
            path,
            format!("dim {got_dim}, the field has {}", dim.unwrap_or(0)),
        ));
    }
    Ok(Trailer {
        dir_offset: le_u64(&trailer[..8]),
        present,
        dim: got_dim,
    })
}

/// The most a block's body can hold: 256 vectors of `dim` floats.
fn max_block_body(dim: usize) -> u64 {
    (BLOCK_ROWS as u64)
        .saturating_mul(dim as u64)
        .saturating_mul(4)
}

/// Parse and check the directory: entries that follow each other from the end
/// of the header to `dir_offset`, one per block of `present` vectors.
fn check_dir(path: &str, raw: &[u8], dir_offset: u64, dim: usize) -> Result<Vec<Entry>> {
    let mut entries = Vec::with_capacity(raw.len() / DIR_ENTRY_LEN);
    let mut next = HEADER_LEN as u64;
    for chunk in raw.chunks_exact(DIR_ENTRY_LEN) {
        let entry = Entry {
            offset: le_u64(&chunk[..8]),
            len: le_u32(&chunk[8..12]),
            body_len: le_u32(&chunk[12..16]),
            codec: chunk[16],
        };
        if entry.offset != next {
            return Err(corrupt(path, "blocks are not contiguous"));
        }
        if !matches!(entry.codec, CODEC_RAW | CODEC_ZSTD) {
            return Err(corrupt(path, format!("unknown codec {}", entry.codec)));
        }
        if u64::from(entry.body_len) > max_block_body(dim) {
            return Err(corrupt(path, "a block claims more bytes than it can hold"));
        }
        if entry.codec == CODEC_RAW && entry.len != entry.body_len {
            return Err(corrupt(path, "a raw block's length differs from its body"));
        }
        next = next
            .checked_add(u64::from(entry.len))
            .ok_or_else(|| corrupt(path, "block offsets overflow"))?;
        entries.push(entry);
    }
    if next != dir_offset {
        return Err(corrupt(path, "the directory does not follow the blocks"));
    }
    Ok(entries)
}

/// A block's body: the frame as is, or inflated. Nothing is allocated from a
/// claimed length: the frame's recorded size must match the directory, and the
/// output is read in growing chunks, stopped one byte past `body_len`.
fn open_block(path: &str, entry: &Entry, frame: &[u8]) -> Result<Vec<u8>> {
    if entry.codec == CODEC_RAW {
        return Ok(frame.to_vec());
    }
    match zstd::zstd_safe::get_frame_content_size(frame) {
        Ok(Some(size)) if size == u64::from(entry.body_len) => {}
        Ok(Some(_)) => return Err(corrupt(path, "a frame's size differs from its directory")),
        Ok(None) => return Err(corrupt(path, "a frame does not record its size")),
        Err(_) => return Err(corrupt(path, "a block is not a ZSTD frame")),
    }
    let mut body = Vec::new();
    std::io::Read::read_to_end(
        &mut std::io::Read::take(
            zstd::stream::read::Decoder::new(frame)
                .map_err(|e| corrupt(path, format!("ZSTD failed: {e}")))?,
            u64::from(entry.body_len) + 1,
        ),
        &mut body,
    )
    .map_err(|e| corrupt(path, format!("ZSTD failed: {e}")))?;
    if body.len() != entry.body_len as usize {
        return Err(corrupt(path, "a block inflated to the wrong length"));
    }
    Ok(body)
}

/// A block's `vectors` vectors of `dim` components, from its four planes.
fn split_block(path: &str, body: &[u8], vectors: usize, dim: usize) -> Result<Vec<Vec<f32>>> {
    let plane = vectors * dim;
    if body.len() != plane * 4 {
        return Err(corrupt(path, "a block's length disagrees with its rows"));
    }
    Ok((0..vectors)
        .map(|v| {
            (v * dim..(v + 1) * dim)
                .map(|i| {
                    f32::from_le_bytes([
                        body[i],
                        body[plane + i],
                        body[2 * plane + i],
                        body[3 * plane + i],
                    ])
                })
                .collect()
        })
        .collect())
}

/// How many present vectors block `block` of `present` holds.
fn vectors_in_block(present: u64, block: usize) -> usize {
    let first = block as u64 * BLOCK_ROWS as u64;
    (present - first).min(BLOCK_ROWS as u64) as usize
}

/// A presence bitmap checked against its segment: the right length, no bits
/// past the last row, and exactly `present` bits set.
fn check_bitmap(path: &str, bitmap: &[u8], rows: u64, present: u64) -> Result<()> {
    if bitmap.len() as u64 != bitmap_len(rows) {
        return Err(corrupt(path, "the presence bitmap has the wrong length"));
    }
    if !rows.is_multiple_of(8) && bitmap.last().is_some_and(|b| b >> (rows % 8) != 0) {
        return Err(corrupt(
            path,
            "the presence bitmap has bits past the last row",
        ));
    }
    let set: u64 = bitmap.iter().map(|b| u64::from(b.count_ones())).sum();
    if set != present {
        return Err(corrupt(
            path,
            "the presence bitmap disagrees with the present count",
        ));
    }
    Ok(())
}

/// Which rows of a segment have a vector, with rank and select over the
/// bitmap: `rank(row)` is the number of present rows before it, which is the
/// row's place among the stored vectors and in an index over the field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Presence {
    rows: u64,
    bitmap: Vec<u8>,
    /// Present rows before each 64-row word.
    before: Vec<u32>,
}

impl Presence {
    fn new(rows: u64, bitmap: Vec<u8>) -> Self {
        let mut before = Vec::with_capacity(bitmap.len().div_ceil(8) + 1);
        let mut total = 0u32;
        for word in bitmap.chunks(8) {
            before.push(total);
            total += word.iter().map(|b| b.count_ones()).sum::<u32>();
        }
        before.push(total);
        Self {
            rows,
            bitmap,
            before,
        }
    }

    /// Whether `row` has a vector.
    pub(crate) fn has(&self, row: u32) -> bool {
        let row = row as usize;
        self.bitmap
            .get(row / 8)
            .is_some_and(|byte| byte >> (row % 8) & 1 == 1)
    }

    /// The number of present rows before `row` (its rank among the stored
    /// vectors when it is present).
    pub(crate) fn rank(&self, row: u32) -> u32 {
        let row = row as usize;
        let word = row / 64;
        let mut n = self.before.get(word).copied().unwrap_or(0);
        for byte in self.bitmap.iter().skip(word * 8).take(8).enumerate() {
            let (at, byte) = byte;
            let first = (word * 8 + at) * 8;
            if first >= row {
                break;
            }
            let keep = (row - first).min(8);
            n += (byte & (((1u16 << keep) - 1) as u8)).count_ones();
        }
        n
    }

    /// The row holding the `rank`-th stored vector, from 0.
    pub(crate) fn select(&self, rank: u32) -> Option<u32> {
        let word = self.before.partition_point(|&b| b <= rank).checked_sub(1)?;
        let mut left = rank - self.before[word];
        for (at, byte) in self.bitmap.iter().enumerate().skip(word * 8) {
            let ones = byte.count_ones();
            if left < ones {
                let bit = (0..8).filter(|b| byte >> b & 1 == 1).nth(left as usize)?;
                return u32::try_from(at * 8 + bit as usize).ok();
            }
            left -= ones;
        }
        None
    }

    /// How many rows have a vector.
    #[cfg(test)]
    pub(crate) fn present(&self) -> u32 {
        self.before.last().copied().unwrap_or(0)
    }

    /// The segment's row count.
    pub(crate) fn rows(&self) -> u64 {
        self.rows
    }
}

/// A decoded sidecar: the field's dimension, which rows have a vector, and
/// the vectors in row order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Decoded {
    pub(crate) dim: usize,
    pub(crate) presence: Presence,
    pub(crate) vectors: Vec<Vec<f32>>,
}

impl Decoded {
    /// One entry per row of the segment: its vector, or `None`.
    pub(crate) fn per_row(&self) -> Vec<Option<&[f32]>> {
        let mut next = self.vectors.iter();
        (0..self.presence.rows())
            .map(|row| {
                if self.presence.has(row as u32) {
                    next.next().map(Vec::as_slice)
                } else {
                    None
                }
            })
            .collect()
    }
}

/// Decode `bytes` for a segment of `rows` rows and a field of `dim`
/// components, checking it against both.
///
/// # Errors
///
/// [`ItzmaError::CorruptSegment`] for a bad or mismatched magic, a row count,
/// present count or dimension that disagrees, a bitmap that does not match
/// its count, a directory or block that runs past the object, a frame that
/// inflates to another length than the directory says.
/// [`ItzmaError::UnsupportedFormat`] for a version this build does not read.
pub(crate) fn decode(path: &str, bytes: &[u8], rows: u64, dim: usize) -> Result<Decoded> {
    if bytes.len() < HEADER_LEN + TRAILER_LEN {
        return Err(corrupt(path, "vec-<field>.bin is truncated"));
    }
    if bytes[..4] != MAGIC {
        return Err(corrupt(path, "bad magic"));
    }
    match le_u32(&bytes[4..8]) {
        FORMAT_VERSION => {}
        version => return Err(ItzmaError::UnsupportedFormat { version }),
    }
    let trailer_at = bytes.len() - TRAILER_LEN;
    let trailer = check_trailer(path, &bytes[trailer_at..], rows, Some(dim))?;
    if le_u32(&bytes[8..12]) as usize != trailer.dim
        || u64::from(le_u32(&bytes[12..16])) != rows
        || u64::from(le_u32(&bytes[16..20])) != trailer.present
    {
        return Err(corrupt(path, "the header disagrees with the trailer"));
    }
    let bitmap_at = trailer_at
        .checked_sub(bitmap_len(rows) as usize)
        .ok_or_else(|| corrupt(path, "the bitmap runs past the object"))?;
    check_bitmap(path, &bytes[bitmap_at..trailer_at], rows, trailer.present)?;
    let dir_len = block_count(trailer.present) * DIR_ENTRY_LEN as u64;
    if trailer.dir_offset.checked_add(dir_len) != Some(bitmap_at as u64) {
        return Err(corrupt(path, "the directory is not where the trailer says"));
    }
    let dir_start = trailer.dir_offset as usize;
    let entries = check_dir(path, &bytes[dir_start..bitmap_at], trailer.dir_offset, dim)?;
    let mut vectors = Vec::with_capacity(trailer.present as usize);
    for (block, entry) in entries.iter().enumerate() {
        let start = entry.offset as usize;
        let body = open_block(path, entry, &bytes[start..start + entry.len as usize])?;
        vectors.extend(split_block(
            path,
            &body,
            vectors_in_block(trailer.present, block),
            dim,
        )?);
    }
    Ok(Decoded {
        dim,
        presence: Presence::new(rows, bytes[bitmap_at..trailer_at].to_vec()),
        vectors,
    })
}

/// A block's number and its vectors, kept by [`NamedRows`] for the next read.
type KeptBlock = (usize, std::sync::Arc<Vec<Vec<f32>>>);

/// A segment's `vec-<field>.bin`, read a block range at a time: the
/// directory, the bitmap and the trailer once from the object's end, then
/// one ranged request per run of blocks. Every request is charged to the
/// budget before its body is read.
pub(crate) struct NamedRows<'a> {
    store: &'a dyn ObjectStore,
    budget: &'a ReadBudget,
    path: Path,
    dim: usize,
    present: u64,
    size: u64,
    presence: Presence,
    entries: Vec<Entry>,
    /// The last block read alone, so a second read in the same block (the
    /// next window of a merge over a field present on few rows) costs nothing.
    last: std::sync::Mutex<Option<KeptBlock>>,
}

impl<'a> NamedRows<'a> {
    /// Open segment `id`'s sidecar for `field` for a segment of `rows` rows,
    /// or `Ok(None)` when it has none. One suffix request reads the directory,
    /// the bitmap and the trailer.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] for a bad magic, a row count or
    /// dimension other than the segment's and field's, a bitmap that does not
    /// match its count, a directory that does not follow the blocks or an
    /// object shorter than its directory; [`ItzmaError::UnsupportedFormat`]
    /// for a version this build does not read.
    pub(crate) async fn open(
        store: &'a dyn ObjectStore,
        path: Path,
        rows: u64,
        dim: usize,
        budget: &'a ReadBudget,
    ) -> Result<Option<Self>> {
        let name = path.to_string();
        // The segment's row count bounds the directory, so one suffix request
        // that long holds the directory, the bitmap and the trailer.
        let want = block_count(rows)
            .checked_mul(DIR_ENTRY_LEN as u64)
            .and_then(|dir| dir.checked_add(bitmap_len(rows) + TRAILER_LEN as u64))
            .ok_or_else(|| corrupt(&name, "the directory overflows"))?;
        let options = object_store::GetOptions {
            range: Some(object_store::GetRange::Suffix(want)),
            ..object_store::GetOptions::default()
        };
        let got = match store.get_opts(&path, options).await {
            Ok(got) => got,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let size = got.meta.size;
        budget.charge(path.as_ref(), want.min(size))?;
        let tail = got.bytes().await?;
        let fixed = (bitmap_len(rows) + TRAILER_LEN as u64) as usize;
        if tail.len() as u64 != want.min(size) || tail.len() < fixed {
            return Err(corrupt(&name, "vec-<field>.bin is truncated"));
        }
        let trailer_at = tail.len() - TRAILER_LEN;
        let trailer = check_trailer(&name, &tail[trailer_at..], rows, Some(dim))?;
        let bitmap_at = trailer_at - bitmap_len(rows) as usize;
        check_bitmap(&name, &tail[bitmap_at..trailer_at], rows, trailer.present)?;
        let dir_len = block_count(trailer.present) * DIR_ENTRY_LEN as u64;
        let dir_end = size - fixed as u64;
        if trailer.dir_offset.checked_add(dir_len) != Some(dir_end)
            || dir_len > bitmap_at as u64
            || size < HEADER_LEN as u64 + fixed as u64 + dir_len
        {
            return Err(corrupt(
                &name,
                "the directory is not where the trailer says",
            ));
        }
        let entries = check_dir(
            &name,
            &tail[bitmap_at - dir_len as usize..bitmap_at],
            trailer.dir_offset,
            dim,
        )?;
        Ok(Some(Self {
            store,
            budget,
            path,
            dim,
            present: trailer.present,
            size,
            presence: Presence::new(rows, tail[bitmap_at..trailer_at].to_vec()),
            entries,
            last: std::sync::Mutex::new(None),
        }))
    }

    /// The size of the whole sidecar in bytes: what an index over the field
    /// records of the object it was built from.
    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    /// How many rows have a vector.
    pub(crate) fn present(&self) -> u64 {
        self.present
    }

    /// Which rows have a vector.
    pub(crate) fn presence(&self) -> &Presence {
        &self.presence
    }

    fn corrupt(&self, reason: &str) -> ItzmaError {
        corrupt(self.path.as_ref(), reason)
    }

    /// The vectors of blocks `blocks`, in order, one ranged request for the
    /// whole run.
    async fn blocks(&self, blocks: Range<usize>) -> Result<Vec<Vec<f32>>> {
        let kept = || self.last.lock().unwrap_or_else(PoisonError::into_inner);
        if blocks.len() == 1 {
            if let Some((at, vectors)) = kept().as_ref() {
                if *at == blocks.start {
                    return Ok(vectors.as_ref().clone());
                }
            }
        }
        let last_block = blocks.end - 1;
        let first = &self.entries[blocks.start];
        let last = &self.entries[blocks.end - 1];
        let range = first.offset..last.offset + u64::from(last.len);
        let frames = charged_range(self.store, self.budget, &self.path, range.clone()).await?;
        let name = self.path.to_string();
        let mut out = Vec::new();
        for block in blocks {
            let entry = &self.entries[block];
            let at = (entry.offset - range.start) as usize;
            let body = open_block(&name, entry, &frames[at..at + entry.len as usize])?;
            let vectors = split_block(
                &name,
                &body,
                vectors_in_block(self.present, block),
                self.dim,
            )?;
            if block == last_block {
                *kept() = Some((block, std::sync::Arc::new(vectors.clone())));
            }
            out.extend(vectors);
        }
        Ok(out)
    }

    /// The compressed bytes of the blocks the rows `rows` touch, for sizing a
    /// read-ahead window; 0 for rows the segment does not hold or none with a
    /// vector.
    pub(crate) fn bytes_of(&self, rows: Range<u64>) -> u64 {
        if rows.is_empty() || rows.end > self.presence.rows() {
            return 0;
        }
        let first = self.presence.rank(rows.start as u32) as usize;
        let end = self.presence.rank(rows.end as u32) as usize;
        if first >= end {
            return 0;
        }
        self.entries[first / BLOCK_ROWS..=(end - 1) / BLOCK_ROWS]
            .iter()
            .map(|e| u64::from(e.len))
            .sum()
    }

    /// Every row of `rows`, in order, `None` for a row without a vector.
    ///
    /// # Errors
    ///
    /// As for [`rows_at`](Self::rows_at).
    pub(crate) async fn rows(&self, rows: Range<u64>) -> Result<Vec<Option<Vec<f32>>>> {
        let listed: Vec<u32> = rows
            .map(|row| u32::try_from(row).map_err(|_| self.corrupt("rows past the segment")))
            .collect::<Result<_>>()?;
        self.rows_at(&listed).await
    }

    /// The stored vectors of ranks `ranks` (ascending, from 0), in order. A
    /// rank is a row's place among the rows that have a vector.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] for ranks the directory does not hold or
    /// a damaged block, [`missing`] for an object that is gone.
    pub(crate) async fn at_ranks(&self, ranks: &[u32]) -> Result<Vec<Vec<f32>>> {
        if ranks
            .last()
            .is_some_and(|&last| u64::from(last) >= self.present)
        {
            return Err(self.corrupt("ranks past the directory"));
        }
        let block_of = |rank: u32| rank as usize / BLOCK_ROWS;
        let mut runs: Vec<Range<usize>> = Vec::new();
        for &rank in ranks {
            let block = block_of(rank);
            match runs.last_mut() {
                Some(run) if block <= run.end => run.end = run.end.max(block + 1),
                _ => runs.push(block..block + 1),
            }
        }
        // Indexed by position, not mapped over borrowed values (see
        // `query::open_sources`).
        let fetched =
            futures::future::try_join_all((0..runs.len()).map(|i| self.blocks(runs[i].clone())))
                .await?;
        let mut out = Vec::with_capacity(ranks.len());
        let mut at = 0;
        for &rank in ranks {
            while !runs[at].contains(&block_of(rank)) {
                at += 1;
            }
            let within = rank as usize - runs[at].start * BLOCK_ROWS;
            out.push(fetched[at][within].clone());
        }
        Ok(out)
    }

    /// The vectors of the listed segment rows, in the order given (any
    /// order, no row twice), as a matrix. Every row must have a vector.
    ///
    /// # Errors
    ///
    /// As for [`at_ranks`](Self::at_ranks), and [`ItzmaError::CorruptSegment`]
    /// for a row with no vector.
    pub(crate) async fn matrix_of(&self, rows: &[u32]) -> Result<crate::segment::Matrix> {
        let mut order: Vec<(u32, usize)> = Vec::with_capacity(rows.len());
        for (at, &row) in rows.iter().enumerate() {
            if !self.presence.has(row) {
                return Err(self.corrupt("a row without a vector was asked for one"));
            }
            order.push((self.presence.rank(row), at));
        }
        order.sort_unstable();
        let ranks: Vec<u32> = order.iter().map(|&(rank, _)| rank).collect();
        let fetched = self.at_ranks(&ranks).await?;
        let mut values = vec![0f32; rows.len() * self.dim];
        for ((_, at), vector) in order.into_iter().zip(fetched) {
            values[at * self.dim..(at + 1) * self.dim].copy_from_slice(&vector);
        }
        Ok(crate::segment::Matrix {
            rows: rows.len(),
            dim: self.dim,
            values,
        })
    }

    /// The vector of each listed segment row (ascending), `None` for a row
    /// that has none.
    ///
    /// # Errors
    ///
    /// As for [`at_ranks`](Self::at_ranks), and rows past the segment.
    pub(crate) async fn rows_at(&self, rows: &[u32]) -> Result<Vec<Option<Vec<f32>>>> {
        if rows
            .last()
            .is_some_and(|&last| u64::from(last) >= self.presence.rows())
        {
            return Err(self.corrupt("rows past the segment"));
        }
        let ranks: Vec<u32> = rows
            .iter()
            .filter(|&&row| self.presence.has(row))
            .map(|&row| self.presence.rank(row))
            .collect();
        let mut vectors = self.at_ranks(&ranks).await?.into_iter();
        Ok(rows
            .iter()
            .map(|&row| self.presence.has(row).then(|| vectors.next()).flatten())
            .collect())
    }
}

/// One ranged GET of the sidecar, charged once the response headers say the
/// object is there and before its body is read, as every segment read is
///: a missing object is [`missing`] and costs nothing.
async fn charged_range(
    store: &dyn ObjectStore,
    budget: &ReadBudget,
    path: &Path,
    range: Range<u64>,
) -> Result<bytes::Bytes> {
    let options = object_store::GetOptions {
        range: Some(object_store::GetRange::Bounded(range.clone())),
        ..object_store::GetOptions::default()
    };
    let got = match store.get_opts(path, options).await {
        Ok(got) => got,
        Err(object_store::Error::NotFound { .. }) => return Err(missing(path)),
        Err(e) => return Err(e.into()),
    };
    budget.charge(path.as_ref(), range.end - range.start)?;
    let bytes = got.bytes().await?;
    if bytes.len() as u64 != range.end - range.start {
        return Err(corrupt(path.as_ref(), "vec-<field>.bin is truncated"));
    }
    Ok(bytes)
}

/// Fetch one sidecar whole, charging its bytes to `budget` before they are
/// read. Above `policy`'s `split_above`, the object is fetched as
/// parallel planner parts instead of one connection.
pub(crate) async fn fetch_bytes(
    store: &dyn ObjectStore,
    path: &Path,
    budget: &ReadBudget,
    policy: &crate::fetch::FetchPolicy,
) -> Result<bytes::Bytes> {
    match crate::fetch::whole_object(store, budget, policy, path).await {
        Ok(bytes) => Ok(bytes),
        Err(ItzmaError::Storage(object_store::Error::NotFound { .. })) => Err(missing(path)),
        Err(e) => Err(e),
    }
}

/// The `reason` of the error for a sidecar the store does not have. Distinct
/// from the payload sidecar's, since the two are told apart by their reason.
const MISSING: &str = "named vector sidecar missing from the store";

/// The error for a segment's named sidecar the store lacks. A segment with no
/// vector for the field legitimately has none: callers check [`is_missing`]
/// and treat it as "no vectors here", not damage.
pub(crate) fn missing(path: &Path) -> ItzmaError {
    ItzmaError::CorruptSegment {
        path: path.to_string(),
        reason: MISSING.into(),
    }
}

/// Whether `err` is what [`missing`] builds.
pub(crate) fn is_missing(err: &ItzmaError) -> bool {
    matches!(err, ItzmaError::CorruptSegment { reason, .. } if reason == MISSING)
}

/// One field's `vec-<field>.bin` as a segment section.
pub(crate) struct NamedSection {
    /// The field.
    pub(crate) field: String,
    /// Its dimension.
    pub(crate) dim: usize,
}

fn give_named(field: String, values: Vec<Option<Vec<f32>>>) -> Box<dyn SectionValues> {
    column(values, move |document, vector| {
        document.named.insert(field.clone(), vector);
    })
}

impl Section for NamedSection {
    fn slot(&self) -> Slot {
        Slot::Named(self.field.clone())
    }
    fn path(&self, namespace: &str, id: &str) -> Path {
        named_path(namespace, id, &self.field)
    }
    fn writer(&self) -> Box<dyn SectionWriter> {
        Box::new(NamedSectionWriter {
            field: self.field.clone(),
            inner: NamedWriter::new(self.dim),
        })
    }
    fn required_when_digested(&self) -> bool {
        true
    }
    fn open<'a>(
        &'a self,
        store: &'a dyn ObjectStore,
        namespace: &str,
        id: &str,
        rows: u64,
        budget: &'a ReadBudget,
    ) -> BoxFuture<'a, Result<Option<Box<dyn SectionRows + 'a>>>> {
        let path = self.path(namespace, id);
        Box::pin(async move {
            let opened = NamedRows::open(store, path, rows, self.dim, budget).await?;
            Ok(opened.map(|rows| {
                Box::new(NamedSectionRows {
                    field: &self.field,
                    rows,
                }) as Box<dyn SectionRows + 'a>
            }))
        })
    }
    fn fetch<'a>(
        &'a self,
        store: &'a dyn ObjectStore,
        path: &'a Path,
        budget: &'a ReadBudget,
        policy: &'a crate::fetch::FetchPolicy,
    ) -> BoxFuture<'a, Result<bytes::Bytes>> {
        Box::pin(fetch_bytes(store, path, budget, policy))
    }
    fn decode(&self, path: &str, bytes: &[u8], rows: u64) -> Result<Box<dyn SectionValues>> {
        let decoded = decode(path, bytes, rows, self.dim)?;
        let values = decoded
            .per_row()
            .into_iter()
            .map(|row| row.map(<[f32]>::to_vec))
            .collect();
        Ok(give_named(self.field.clone(), values))
    }
    fn missing(&self) -> fn(&Path) -> ItzmaError {
        missing
    }
    fn is_missing(&self) -> fn(&ItzmaError) -> bool {
        is_missing
    }
    fn differs(&self) -> &'static str {
        "an object already at this key differs from the named vector sidecar \
         this range produces; if the manifest's segment is not live, delete it \
         and rerun"
    }
}

struct NamedSectionRows<'a> {
    field: &'a str,
    rows: NamedRows<'a>,
}

impl SectionRows for NamedSectionRows<'_> {
    fn bytes_of(&self, rows: Range<u64>) -> u64 {
        self.rows.bytes_of(rows)
    }
    fn values<'a>(&'a self, rows: Range<u64>) -> BoxFuture<'a, Result<Box<dyn SectionValues>>> {
        Box::pin(async move {
            let values = self.rows.rows(rows).await?;
            Ok(give_named(self.field.to_owned(), values))
        })
    }
}

struct NamedSectionWriter {
    field: String,
    inner: NamedWriter,
}

impl SectionWriter for NamedSectionWriter {
    fn push(&mut self, row: &RowExtras<'_>) -> Result<()> {
        self.inner
            .row(row.named.get(&self.field).map(Vec::as_slice))
    }
    fn spill_to(&mut self, spill: &crate::buffer::Spill) {
        self.inner.spill_to(spill);
    }
    fn finish(self: Box<Self>) -> Result<(crate::buffer::Body, bool)> {
        self.inner.finish_body()
    }
}

#[cfg(test)]
mod tests {
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;

    use super::*;
    use crate::document::{Document, WalOp};
    use crate::layer::Layer;

    const NS: &str = "ns";
    const ID: &str = "00000000000000000001-00000000000000000003";
    const FIELD: &str = "title";
    const DIM: usize = 3;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    fn doc(id: &str, vector: Option<Vec<f32>>) -> Document {
        Document {
            id: id.into(),
            vector: vec![0.0],
            attrs: None,
            sparse: None,
            payload: None,
            named: vector
                .map(|v| [(FIELD.to_owned(), v)].into())
                .unwrap_or_default(),
        }
    }

    fn layer_of(docs: Vec<Document>) -> Layer {
        let mut layer = Layer::new();
        for d in docs {
            layer.apply(WalOp::Upsert(d));
        }
        layer
    }

    /// Rows `0..n`: every third without a vector, the rest a vector that
    /// follows a pattern (so blocks compress).
    fn pattern_layer(n: usize) -> Layer {
        layer_of(
            (0..n)
                .map(|i| {
                    let v = (i % 3 != 0).then(|| vec![(i % 7) as f32, 0.5, -1.0]);
                    doc(&format!("d{i:05}"), v)
                })
                .collect(),
        )
    }

    fn want(layer: &Layer) -> Vec<Option<Vec<f32>>> {
        layer
            .sorted_docs()
            .iter()
            .map(|d| d.named.get(FIELD).cloned())
            .collect()
    }

    fn rows_of(decoded: &Decoded) -> Vec<Option<Vec<f32>>> {
        decoded
            .per_row()
            .into_iter()
            .map(|row| row.map(<[f32]>::to_vec))
            .collect()
    }

    async fn stored(bytes: bytes::Bytes) -> InMemory {
        let store = InMemory::new();
        store
            .put(&named_path(NS, ID, FIELD), bytes.into())
            .await
            .expect("put");
        store
    }

    async fn open<'a>(store: &'a InMemory, rows: u64, budget: &'a ReadBudget) -> NamedRows<'a> {
        NamedRows::open(store, named_path(NS, ID, FIELD), rows, DIM, budget)
            .await
            .expect("open")
            .expect("present")
    }

    fn entries_of(bytes: &[u8], rows: u64, present: u64) -> Vec<Entry> {
        let end = bytes.len() - TRAILER_LEN - bitmap_len(rows) as usize;
        let dir_len = block_count(present) as usize * DIR_ENTRY_LEN;
        check_dir("p", &bytes[end - dir_len..end], (end - dir_len) as u64, DIM).unwrap()
    }

    #[test]
    fn a_round_trip_keeps_absent_and_present_rows_apart() {
        let layer = pattern_layer(10);
        let bytes = reference_encode(&layer, FIELD, DIM).unwrap();
        let decoded = decode("p", &bytes, 10, DIM).unwrap();
        assert_eq!(rows_of(&decoded), want(&layer));
        assert_eq!(decoded.presence.present(), 6);
    }

    #[test]
    fn an_empty_layer_decodes_to_no_rows() {
        let bytes = reference_encode(&Layer::new(), FIELD, DIM).unwrap();
        let decoded = decode("p", &bytes, 0, DIM).unwrap();
        assert!(decoded.vectors.is_empty() && decoded.per_row().is_empty());
    }

    #[test]
    fn the_writer_equals_the_reference_encode_on_random_layers() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for case in 0..60 {
            let rows = [0usize, 1, 2, 7, 8, 9, 255, 256, 257, 700][rng.below(10) as usize];
            let density = 1 + rng.below(4);
            let layer = layer_of(
                (0..rows)
                    .map(|i| {
                        let v = (rng.below(density + 1) != 0)
                            .then(|| (0..DIM).map(|_| rng.below(50) as f32).collect());
                        doc(&format!("d{i:05}"), v)
                    })
                    .collect(),
            );
            let mut writer = NamedWriter::new(DIM);
            for d in layer.sorted_docs() {
                writer.row(d.named.get(FIELD).map(Vec::as_slice)).unwrap();
            }
            let (put, any) = writer.finish().unwrap();
            let got = bytes::Bytes::from(put);
            assert_eq!(
                got,
                reference_encode(&layer, FIELD, DIM).unwrap(),
                "case {case}"
            );
            assert_eq!(
                any,
                layer
                    .sorted_docs()
                    .iter()
                    .any(|d| d.named.contains_key(FIELD))
            );
            assert_eq!(
                rows_of(&decode("p", &got, rows as u64, DIM).unwrap()),
                want(&layer),
                "case {case}"
            );
        }
    }

    #[test]
    fn a_field_present_on_no_row_writes_nothing() {
        let mut writer = NamedWriter::new(DIM);
        for _ in 0..5 {
            writer.row(None).unwrap();
        }
        assert!(!writer.finish_body().unwrap().1);
        let mut writer = NamedWriter::new(DIM);
        writer.row(None).unwrap();
        writer.row(Some(&[1.0, 2.0, 3.0])).unwrap();
        assert!(writer.finish_body().unwrap().1);
    }

    #[test]
    fn a_vector_of_the_wrong_length_is_refused() {
        let mut writer = NamedWriter::new(DIM);
        assert!(writer.row(Some(&[1.0])).is_err());
    }

    #[test]
    fn a_block_is_zstd_only_when_smaller() {
        let mut rng = Rng(7);
        let random = layer_of(
            (0..2)
                .map(|i| {
                    let v = (0..DIM).map(|_| rng.next() as f32).collect();
                    doc(&format!("d{i:05}"), Some(v))
                })
                .collect(),
        );
        let codecs = |layer: &Layer, rows: u64, present: u64| -> Vec<u8> {
            let bytes = reference_encode(layer, FIELD, DIM).unwrap();
            entries_of(&bytes, rows, present)
                .iter()
                .map(|e| e.codec)
                .collect()
        };
        assert_eq!(codecs(&random, 2, 2), vec![CODEC_RAW]);
        let patterned = pattern_layer(900);
        assert_eq!(codecs(&patterned, 900, 600), vec![CODEC_ZSTD; 3]);
        let bytes = reference_encode(&random, FIELD, DIM).unwrap();
        assert_eq!(
            rows_of(&decode("p", &bytes, 2, DIM).unwrap()),
            want(&random)
        );
    }

    #[tokio::test]
    async fn ranged_rows_equal_the_whole_decode_at_every_block_edge() {
        for n in [1usize, 8, 9, 255, 256, 257, 400, 700, 1000] {
            let layer = pattern_layer(n);
            let bytes = reference_encode(&layer, FIELD, DIM).unwrap();
            let all = want(&layer);
            let store = stored(bytes).await;
            let budget = ReadBudget::unlimited();
            let named = open(&store, n as u64, &budget).await;
            let every: Vec<u32> = (0..n as u32).collect();
            assert_eq!(named.rows_at(&every).await.unwrap(), all, "{n} rows");
            let pick: Vec<u32> = [
                0usize,
                1,
                255,
                256,
                257,
                383,
                384,
                385,
                767,
                768,
                999,
                n - 1,
            ]
            .into_iter()
            .filter(|&r| r < n)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|r| r as u32)
            .collect();
            let got = named.rows_at(&pick).await.unwrap();
            let expected: Vec<_> = pick.iter().map(|&r| all[r as usize].clone()).collect();
            assert_eq!(got, expected, "{n} rows, rows_at");
            assert!(named.rows_at(&[]).await.unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn opening_costs_the_suffix_and_a_read_costs_its_blocks() {
        let layer = pattern_layer(900);
        let bytes = reference_encode(&layer, FIELD, DIM).unwrap();
        let size = bytes.len() as u64;
        let store = stored(bytes).await;
        let budget = ReadBudget::unlimited();
        let named = open(&store, 900, &budget).await;
        // The bound on the directory (4 blocks of 900 rows) plus the bitmap and
        // the trailer, or the whole object if that is shorter.
        let bound = (4 * DIR_ENTRY_LEN + bitmap_len(900) as usize + TRAILER_LEN) as u64;
        assert_eq!(budget.used(), bound.min(size));
        let before = budget.used();
        // Rows 1 and 2 are the first two present ranks; row 899 is the last
        // block: the block between them is skipped.
        let got = named.rows_at(&[1, 2, 899]).await.unwrap();
        assert_eq!(got.len(), 3);
        let spent = budget.used() - before;
        let blocks: u64 = [0usize, 2]
            .iter()
            .map(|&b| u64::from(named.entries[b].len))
            .sum();
        assert_eq!(spent, blocks);
    }

    /// A field present on few rows spans many segment blocks with one of its
    /// own, so windows of a merge that follow each other must not fetch and
    /// charge that block again.
    #[tokio::test]
    async fn consecutive_windows_in_one_block_read_it_once() {
        let layer = pattern_layer(900);
        let bytes = reference_encode(&layer, FIELD, DIM).unwrap();
        let store = stored(bytes).await;
        let budget = ReadBudget::unlimited();
        let named = open(&store, 900, &budget).await;
        let before = budget.used();
        let first = named.rows(0..100).await.unwrap();
        let spent_first = budget.used() - before;
        assert!(spent_first > 0);
        let before = budget.used();
        let second = named.rows(100..200).await.unwrap();
        assert_eq!(
            budget.used() - before,
            0,
            "the second window is in the block the first read"
        );
        let all = want(&layer);
        assert_eq!(first, all[0..100]);
        assert_eq!(second, all[100..200]);
    }

    #[tokio::test]
    async fn a_missing_object_opens_as_none_and_a_gone_one_is_missing() {
        let store = InMemory::new();
        let budget = ReadBudget::unlimited();
        assert!(
            NamedRows::open(&store, named_path(NS, ID, FIELD), 5, DIM, &budget)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(budget.used(), 0);
        let bytes = reference_encode(&pattern_layer(300), FIELD, DIM).unwrap();
        let store = stored(bytes).await;
        let named = open(&store, 300, &budget).await;
        store.delete(&named_path(NS, ID, FIELD)).await.unwrap();
        let err = named.rows_at(&[1, 2, 4]).await.unwrap_err();
        assert!(is_missing(&err), "{err:?}");
    }

    #[test]
    fn a_missing_named_sidecar_is_not_a_missing_payload_sidecar() {
        let err = missing(&named_path(NS, ID, FIELD));
        assert!(is_missing(&err) && !crate::document::payload::is_missing(&err));
        let err =
            crate::document::payload::missing(&crate::document::payload::payload_path(NS, ID));
        assert!(!is_missing(&err));
    }

    #[test]
    fn a_row_count_or_dim_that_disagrees_is_corrupt() {
        let bytes = reference_encode(&pattern_layer(5), FIELD, DIM).unwrap();
        for rows in [0u64, 4, 6, 300] {
            assert!(
                matches!(
                    decode("p", &bytes, rows, DIM),
                    Err(ItzmaError::CorruptSegment { .. })
                ),
                "{rows}"
            );
        }
        assert!(matches!(
            decode("p", &bytes, 5, DIM + 1),
            Err(ItzmaError::CorruptSegment { .. })
        ));
    }

    #[tokio::test]
    async fn a_ranged_open_refuses_a_row_count_a_dim_or_a_short_object() {
        let bytes = reference_encode(&pattern_layer(300), FIELD, DIM).unwrap();
        let store = stored(bytes.clone()).await;
        let budget = ReadBudget::unlimited();
        let path = named_path(NS, ID, FIELD);
        for rows in [1u64, 299, 301, 600] {
            let got = NamedRows::open(&store, path.clone(), rows, DIM, &budget).await;
            assert!(
                matches!(got.err(), Some(ItzmaError::CorruptSegment { .. })),
                "{rows} rows opened"
            );
        }
        let got = NamedRows::open(&store, path.clone(), 300, DIM + 2, &budget).await;
        assert!(matches!(got.err(), Some(ItzmaError::CorruptSegment { .. })));
        let short = stored(bytes.slice(..20)).await;
        assert!(
            NamedRows::open(&short, path, 300, DIM, &budget)
                .await
                .is_err()
        );
    }

    #[test]
    fn rank_and_select_agree_with_a_naive_bitmap_at_every_word_edge() {
        let mut rng = Rng(11);
        for rows in [1u64, 7, 8, 9, 63, 64, 65, 127, 128, 129, 200, 513] {
            for density in [1u64, 2, 5] {
                let present: Vec<bool> = (0..rows).map(|_| rng.below(density + 1) != 0).collect();
                let mut bitmap = vec![0u8; bitmap_len(rows) as usize];
                for (at, &p) in present.iter().enumerate() {
                    if p {
                        bitmap[at / 8] |= 1 << (at % 8);
                    }
                }
                let presence = Presence::new(rows, bitmap);
                let mut before = 0u32;
                for (row, &p) in present.iter().enumerate() {
                    assert_eq!(presence.has(row as u32), p, "{rows} rows, row {row}");
                    assert_eq!(presence.rank(row as u32), before, "{rows} rows, row {row}");
                    if p {
                        assert_eq!(presence.select(before), Some(row as u32));
                        before += 1;
                    }
                }
                assert_eq!(presence.present(), before);
                assert_eq!(presence.select(before), None);
                assert_eq!(presence.rank(rows as u32), before);
            }
        }
    }

    #[test]
    fn every_truncation_and_bit_flip_is_an_error_never_a_panic() {
        let bytes = reference_encode(&pattern_layer(40), FIELD, DIM).unwrap();
        for len in 0..bytes.len() {
            assert!(decode("p", &bytes[..len], 40, DIM).is_err(), "{len} bytes");
        }
        for i in 0..bytes.len() {
            let mut bad = bytes.to_vec();
            bad[i] ^= 0xFF;
            let _ = decode("p", &bad, 40, DIM);
        }
    }

    #[test]
    fn forged_objects_are_refused_with_their_reason() {
        let good = reference_encode(&pattern_layer(10), FIELD, DIM)
            .unwrap()
            .to_vec();
        let end = good.len();
        let reason = |bytes: &[u8]| match decode("p", bytes, 10, DIM).unwrap_err() {
            ItzmaError::CorruptSegment { reason, .. } => reason,
            other => panic!("{other:?}"),
        };
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert!(reason(&bad_magic).contains("magic"));
        let mut bad_trailer = good.clone();
        bad_trailer[end - 1] = b'X';
        assert!(reason(&bad_trailer).contains("trailing magic"));
        // bitmap: the byte before the trailer is the last bitmap byte
        let bitmap_at = end - TRAILER_LEN - bitmap_len(10) as usize;
        let mut extra = good.clone();
        extra[bitmap_at + 1] |= 0b100;
        assert!(reason(&extra).contains("bitmap"));
        let mut wrong_count = good.clone();
        wrong_count[bitmap_at] ^= 1;
        assert!(reason(&wrong_count).contains("bitmap"));
        let mut header_rows = good.clone();
        header_rows[12..16].copy_from_slice(&11u32.to_le_bytes());
        assert!(reason(&header_rows).contains("header"));
    }

    #[test]
    fn an_unknown_version_is_unsupported_not_corrupt() {
        let mut bytes = reference_encode(&pattern_layer(5), FIELD, DIM)
            .unwrap()
            .to_vec();
        bytes[4..8].copy_from_slice(&9u32.to_le_bytes());
        assert!(matches!(
            decode("p", &bytes, 5, DIM),
            Err(ItzmaError::UnsupportedFormat { version: 9 })
        ));
    }
}
