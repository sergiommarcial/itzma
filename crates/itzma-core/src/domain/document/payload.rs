//! The `payload.bin` sidecar: one segment's record payloads,
//! row-addressed the way `data.bin`'s rows are. Written by compaction only
//! when at least one row has a payload, and read only by hydration: a `get`
//! or a context assembly that asks for payload bytes. Filtering, ranking and
//! every index never open it.
//!
//! # Layout
//!
//! All integers are little-endian. Rows are cut into blocks of
//! 256 rows (`BLOCK_ROWS`), in `data.bin`'s row order; the last block may be
//! short.
//!
//! | Section | Contents |
//! |---|---|
//! | Header | magic `ITZY`, `format_version` u32, `rows` u32 |
//! | Blocks | one frame per block: ZSTD level 1 when that is smaller, otherwise raw |
//! | Directory | per block: `offset` u64, `len` u32, `body_len` u32, `codec` u8 (0 raw, 1 ZSTD) |
//! | Trailer | `directory_offset` u64, `rows` u32, `format_version` u32, magic |
//!
//! A block's body is one length word per row (0 for no payload, `n + 1` for
//! `n` bytes, so an empty payload and none stay apart) followed by every
//! present payload's bytes. The directory has a fixed size once the row
//! count is known, so a reader opens a segment's sidecar with one suffix
//! request and reads the blocks it needs with ranged requests after that.
//! Neighbouring ids sort next to each other, so neighbouring chunks usually
//! share a block and the over-read is usually wanted bytes.
//!
//! The whole decoder checks both; the ranged reader opens with the trailer
//! alone and trusts the rest as the ranged segment reader trusts its Bloom
//! filter, since a leading-magic check would cost the request the suffix read
//! saves. `verify` and the digests cover what it does not read.

use std::ops::Range;

use bytes::Bytes;
use futures::future::BoxFuture;
use object_store::ObjectStore;
use object_store::path::Path;

use crate::budget::ReadBudget;
use crate::document::MAX_PAYLOAD_BYTES;
use crate::document::section::{
    RowExtras, Section, SectionRows, SectionValues, SectionWriter, Slot, column,
};
use crate::error::{ItzmaError, Result};

const MAGIC: [u8; 4] = *b"ITZY";
pub(crate) const FORMAT_VERSION: u32 = 1;
/// Rows to a block, the same as `data.bin`'s.
pub(crate) const BLOCK_ROWS: usize = crate::document::BLOCK_ROWS;
/// Magic, format_version, rows.
const HEADER_LEN: usize = 4 + 4 + 4;
/// offset, len, body_len, codec.
const DIR_ENTRY_LEN: usize = 8 + 4 + 4 + 1;
/// directory_offset, rows, format_version, magic.
const TRAILER_LEN: usize = 8 + 4 + 4 + 4;
const CODEC_RAW: u8 = 0;
const CODEC_ZSTD: u8 = 1;
/// Level 1, as the WAL uses: text compresses about as well and
/// writes faster. A frame decodes the same whatever level wrote it.
const ZSTD_LEVEL: i32 = 1;
/// The most a block's body can hold: a length word per row and a full
/// payload in every row. A directory entry claiming more is damage.
const MAX_BLOCK_BODY: u64 = (BLOCK_ROWS * (4 + MAX_PAYLOAD_BYTES)) as u64;

/// Object key of a segment's payload sidecar:
/// `<namespace>/segments/<id>/payload.bin`. Absent when no row in the
/// segment has a payload.
pub fn payload_path(namespace: &str, id: &str) -> Path {
    Path::from(format!("{namespace}/segments/{id}/payload.bin"))
}

fn encoding_error(reason: &str) -> ItzmaError {
    ItzmaError::CorruptSegment {
        path: "(encoding)".into(),
        reason: reason.into(),
    }
}

/// How many blocks `rows` rows take.
fn block_count(rows: u64) -> u64 {
    rows.div_ceil(BLOCK_ROWS as u64)
}

/// One directory entry: where a block's frame is and how to read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Entry {
    offset: u64,
    len: u32,
    body_len: u32,
    codec: u8,
}

/// A block's body: a length word per row, then the payloads' bytes.
fn block_body(lens: &[u32], bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(lens.len() * 4 + bytes.len());
    for word in lens {
        body.extend_from_slice(&word.to_le_bytes());
    }
    body.extend_from_slice(bytes);
    body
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

/// The length word a row writes: 0 for none, the length plus one otherwise.
fn word(payload: Option<&[u8]>) -> Result<u32> {
    match payload {
        None => Ok(0),
        Some(bytes) => u32::try_from(bytes.len())
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| encoding_error("a payload does not fit a u32 length")),
    }
}

fn header_bytes(rows: u32) -> Vec<u8> {
    let mut head = Vec::with_capacity(HEADER_LEN);
    head.extend_from_slice(&MAGIC);
    head.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    head.extend_from_slice(&rows.to_le_bytes());
    head
}

fn tail_bytes(entries: &[Entry], dir_offset: u64, rows: u32) -> Vec<u8> {
    let mut tail = Vec::with_capacity(entries.len() * DIR_ENTRY_LEN + TRAILER_LEN);
    for entry in entries {
        tail.extend_from_slice(&entry.offset.to_le_bytes());
        tail.extend_from_slice(&entry.len.to_le_bytes());
        tail.extend_from_slice(&entry.body_len.to_le_bytes());
        tail.push(entry.codec);
    }
    tail.extend_from_slice(&dir_offset.to_le_bytes());
    tail.extend_from_slice(&rows.to_le_bytes());
    tail.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    tail.extend_from_slice(&MAGIC);
    tail
}

/// Builds `payload.bin` one row at a time, in `data.bin`'s row order. A block
/// is framed as soon as it is full, so the writer holds one block of rows,
/// not the segment; the header comes first in the object but is complete only
/// at the end, so [`finish_body`](Self::finish_body) writes it last into the
/// body's front.
pub(crate) struct PayloadWriter {
    entries: Vec<Entry>,
    body: crate::buffer::Chunks,
    lens: Vec<u32>,
    bytes: Vec<u8>,
    rows: u64,
    any: bool,
}

impl PayloadWriter {
    pub(crate) fn new() -> Self {
        Self {
            entries: Vec::new(),
            body: crate::buffer::Chunks::default(),
            lens: Vec::with_capacity(BLOCK_ROWS),
            bytes: Vec::new(),
            rows: 0,
            any: false,
        }
    }

    /// The next row: a record's payload, or `None` for one without.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] if a block cannot be framed or a
    /// payload does not fit its length word (neither happens under
    /// [`MAX_PAYLOAD_BYTES`]).
    pub(crate) fn row(&mut self, payload: Option<&Bytes>) -> Result<()> {
        self.any |= payload.is_some();
        self.lens.push(word(payload.map(Bytes::as_ref))?);
        if let Some(payload) = payload {
            self.bytes.extend_from_slice(payload);
        }
        self.rows += 1;
        if self.lens.len() == BLOCK_ROWS {
            self.seal()?;
        }
        Ok(())
    }

    /// Frame the rows held so far as one block.
    fn seal(&mut self) -> Result<()> {
        if self.lens.is_empty() {
            return Ok(());
        }
        let body = block_body(&self.lens, &self.bytes);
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
        self.lens.clear();
        self.bytes.clear();
        Ok(())
    }

    /// Spill the body's sealed chunks to files under `spill`.
    pub(crate) fn spill_to(&mut self, spill: &crate::buffer::Spill) {
        self.body.spill_to(spill);
    }

    /// The object as a body, which may be in a spill file, and whether any
    /// row was given a payload.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] for more rows than the u32 row count
    /// holds, or a block that cannot be framed.
    pub(crate) fn finish_body(mut self) -> Result<(crate::buffer::Body, bool)> {
        self.seal()?;
        let rows = u32::try_from(self.rows)
            .map_err(|_| encoding_error("too many rows for payload.bin's u32 row count"))?;
        let dir_offset = (HEADER_LEN as u64) + self.body.len();
        let mut body = crate::buffer::Body::default();
        body.push(Bytes::from(header_bytes(rows)));
        self.body.into_body(&mut body)?;
        body.push(Bytes::from(tail_bytes(&self.entries, dir_offset, rows)));
        Ok((body, self.any))
    }

    /// The object in memory.
    #[cfg(test)]
    pub(crate) fn finish(self) -> Result<(object_store::PutPayload, bool)> {
        let (body, any) = self.finish_body()?;
        Ok((body.into_memory()?, any))
    }
}

/// The whole-layer encoder tests compare [`PayloadWriter`] against: every
/// row's payload in `sorted_docs()` order, built without streaming.
#[cfg(test)]
pub(crate) fn reference_encode(layer: &crate::layer::Layer) -> Result<Bytes> {
    let docs = layer.sorted_docs();
    let rows = u32::try_from(docs.len()).map_err(|_| encoding_error("too many rows"))?;
    let mut out = header_bytes(rows);
    let mut entries = Vec::new();
    for block in docs.chunks(BLOCK_ROWS) {
        let mut lens = Vec::new();
        let mut bytes = Vec::new();
        for doc in block {
            lens.push(word(doc.payload.as_deref())?);
            bytes.extend_from_slice(doc.payload.as_deref().unwrap_or_default());
        }
        let body = block_body(&lens, &bytes);
        let body_len = u32::try_from(body.len()).map_err(|_| encoding_error("block"))?;
        let (codec, frame) = frame(body)?;
        entries.push(Entry {
            offset: out.len() as u64,
            len: u32::try_from(frame.len()).map_err(|_| encoding_error("block"))?,
            body_len,
            codec,
        });
        out.extend_from_slice(&frame);
    }
    let dir_offset = out.len() as u64;
    out.extend_from_slice(&tail_bytes(&entries, dir_offset, rows));
    Ok(Bytes::from(out))
}

fn corrupt(path: &str, reason: impl Into<String>) -> ItzmaError {
    ItzmaError::CorruptSegment {
        path: path.to_string(),
        reason: reason.into(),
    }
}

fn le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn le_u64(bytes: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&bytes[..8]);
    u64::from_le_bytes(a)
}

/// Check a trailer (exactly [`TRAILER_LEN`] bytes) against the segment's row
/// count and return its directory offset.
fn check_trailer(path: &str, trailer: &[u8], rows: u64) -> Result<u64> {
    if trailer[16..20] != MAGIC {
        return Err(corrupt(path, "bad trailing magic"));
    }
    match le_u32(&trailer[12..16]) {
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
    Ok(le_u64(&trailer[..8]))
}

/// Parse and check the directory: `nblocks` entries that follow each other
/// from the end of the header to `dir_offset`.
fn check_dir(path: &str, raw: &[u8], dir_offset: u64) -> Result<Vec<Entry>> {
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
        if u64::from(entry.body_len) > MAX_BLOCK_BODY {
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

/// A block's rows: `rows` length words, then the payloads they describe. The
/// words are checked against the bytes that remain before any is cut.
fn split_block(path: &str, body: Vec<u8>, rows: usize) -> Result<Vec<Option<Bytes>>> {
    let words_len = rows * 4;
    if body.len() < words_len {
        return Err(corrupt(path, "a block is shorter than its length words"));
    }
    let mut total = 0u64;
    for at in 0..rows {
        total += u64::from(le_u32(&body[at * 4..]).saturating_sub(1));
    }
    if total != (body.len() - words_len) as u64 {
        return Err(corrupt(path, "a block's lengths disagree with its bytes"));
    }
    let body = Bytes::from(body);
    let mut out = Vec::with_capacity(rows);
    let mut at = words_len;
    for row in 0..rows {
        out.push(match le_u32(&body[row * 4..]) {
            0 => None,
            n => {
                let len = (n - 1) as usize;
                let slice = body.slice(at..at + len);
                at += len;
                Some(slice)
            }
        });
    }
    Ok(out)
}

/// How many rows block `block` of a `rows`-row segment holds.
fn rows_in_block(rows: u64, block: usize) -> usize {
    let first = block as u64 * BLOCK_ROWS as u64;
    (rows - first).min(BLOCK_ROWS as u64) as usize
}

/// Decode `bytes` into one entry per row (`None` for a row with no payload),
/// checked against the segment's own row count.
///
/// # Errors
///
/// [`ItzmaError::CorruptSegment`] for a bad or mismatched magic, a row count
/// that disagrees with `rows`, a directory or block that runs past the
/// object, a frame that inflates to another length than the directory says,
/// or lengths that disagree with a block's bytes.
/// [`ItzmaError::UnsupportedFormat`] for a version this build does not read.
pub(crate) fn decode(path: &str, bytes: &[u8], rows: u64) -> Result<Vec<Option<Bytes>>> {
    if bytes.len() < HEADER_LEN + TRAILER_LEN {
        return Err(corrupt(path, "payload.bin is truncated"));
    }
    if bytes[..4] != MAGIC {
        return Err(corrupt(path, "bad magic"));
    }
    match le_u32(&bytes[4..8]) {
        FORMAT_VERSION => {}
        version => return Err(ItzmaError::UnsupportedFormat { version }),
    }
    let got_rows = u64::from(le_u32(&bytes[8..12]));
    if got_rows != rows {
        return Err(corrupt(
            path,
            format!("{got_rows} rows, the segment has {rows}"),
        ));
    }
    let trailer_at = bytes.len() - TRAILER_LEN;
    let dir_offset = check_trailer(path, &bytes[trailer_at..], rows)?;
    let dir_len = block_count(rows)
        .checked_mul(DIR_ENTRY_LEN as u64)
        .ok_or_else(|| corrupt(path, "the directory overflows"))?;
    if dir_offset.checked_add(dir_len) != Some(trailer_at as u64) {
        return Err(corrupt(path, "the directory is not where the trailer says"));
    }
    let dir_start = usize::try_from(dir_offset).map_err(|_| corrupt(path, "offset overflows"))?;
    let entries = check_dir(path, &bytes[dir_start..trailer_at], dir_offset)?;
    let mut out = Vec::with_capacity(rows as usize);
    for (block, entry) in entries.iter().enumerate() {
        let start = entry.offset as usize;
        let frame = &bytes[start..start + entry.len as usize];
        let body = open_block(path, entry, frame)?;
        out.extend(split_block(path, body, rows_in_block(rows, block))?);
    }
    Ok(out)
}

/// Kept rows in blocks at most this far apart are read in one range:
/// neighbouring blocks cost one request instead of two.
const RUN_GAP_BLOCKS: usize = 0;

/// A segment's `payload.bin`, read a block range at a time: the directory
/// once from the object's end, then one ranged request per run of blocks.
/// Every request is charged to the budget before its body is read.
pub(crate) struct PayloadRows<'a> {
    store: &'a dyn ObjectStore,
    budget: &'a ReadBudget,
    path: Path,
    rows: u64,
    entries: Vec<Entry>,
}

impl<'a> PayloadRows<'a> {
    /// Open segment `id`'s sidecar for a segment of `rows` rows, or
    /// `Ok(None)` when it has none. One suffix request reads the directory
    /// and the trailer.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] for a bad magic, a row count other than
    /// `rows`, a directory that does not follow the blocks or an object
    /// shorter than its directory; [`ItzmaError::UnsupportedFormat`] for a
    /// version this build does not read.
    pub(crate) async fn open(
        store: &'a dyn ObjectStore,
        namespace: &str,
        id: &str,
        rows: u64,
        budget: &'a ReadBudget,
    ) -> Result<Option<Self>> {
        let path = payload_path(namespace, id);
        let name = path.to_string();
        let dir_len = block_count(rows)
            .checked_mul(DIR_ENTRY_LEN as u64)
            .ok_or_else(|| corrupt(&name, "the directory overflows"))?;
        let want = dir_len + TRAILER_LEN as u64;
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
        if tail.len() as u64 != want || size < HEADER_LEN as u64 + want {
            return Err(corrupt(&name, "payload.bin is truncated"));
        }
        let split = tail.len() - TRAILER_LEN;
        let dir_offset = check_trailer(&name, &tail[split..], rows)?;
        if dir_offset.checked_add(want) != Some(size) {
            return Err(corrupt(
                &name,
                "the directory is not where the trailer says",
            ));
        }
        let entries = check_dir(&name, &tail[..split], dir_offset)?;
        Ok(Some(Self {
            store,
            budget,
            path,
            rows,
            entries,
        }))
    }

    fn corrupt(&self, reason: &str) -> ItzmaError {
        corrupt(self.path.as_ref(), reason)
    }

    /// The compressed bytes of the blocks `rows` touch, for sizing a
    /// read-ahead window; 0 for rows the directory does not hold.
    pub(crate) fn bytes_of(&self, rows: Range<u64>) -> u64 {
        if rows.is_empty() || rows.end > self.rows {
            return 0;
        }
        let first = (rows.start / BLOCK_ROWS as u64) as usize;
        let last = ((rows.end - 1) / BLOCK_ROWS as u64) as usize;
        self.entries[first..=last]
            .iter()
            .map(|e| u64::from(e.len))
            .sum()
    }

    /// The rows of blocks `blocks`, in order, one ranged request for the whole
    /// run. Each block is inflated and cut into rows.
    async fn blocks(&self, blocks: Range<usize>) -> Result<Vec<Option<Bytes>>> {
        let first = &self.entries[blocks.start];
        let last = &self.entries[blocks.end - 1];
        let range = first.offset..last.offset + u64::from(last.len);
        let frames = charged_range(self.store, self.budget, &self.path, range.clone()).await?;
        let name = self.path.to_string();
        let mut out = Vec::new();
        for block in blocks {
            let entry = &self.entries[block];
            let at = (entry.offset - range.start) as usize;
            let frame = &frames[at..at + entry.len as usize];
            let body = open_block(&name, entry, frame)?;
            out.extend(split_block(&name, body, rows_in_block(self.rows, block))?);
        }
        Ok(out)
    }

    /// Rows `rows`, in order, `None` for a row without a payload.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] for rows the directory does not hold or
    /// a damaged block, [`missing`] for an object that is gone.
    pub(crate) async fn rows(&self, rows: Range<u64>) -> Result<Vec<Option<Bytes>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if rows.end > self.rows {
            return Err(self.corrupt("rows past the directory"));
        }
        let first = (rows.start / BLOCK_ROWS as u64) as usize;
        let last = ((rows.end - 1) / BLOCK_ROWS as u64) as usize;
        let all = self.blocks(first..last + 1).await?;
        let skip = (rows.start - first as u64 * BLOCK_ROWS as u64) as usize;
        Ok(all[skip..skip + (rows.end - rows.start) as usize].to_vec())
    }

    /// The listed rows, ascending, in order. Rows in neighbouring blocks are
    /// read as one range and the runs are fetched at the same time, so blocks
    /// holding none of the rows cost nothing.
    ///
    /// # Errors
    ///
    /// As for [`rows`](Self::rows).
    pub(crate) async fn rows_at(&self, rows: &[u32]) -> Result<Vec<Option<Bytes>>> {
        if rows
            .last()
            .is_some_and(|&last| u64::from(last) >= self.rows)
        {
            return Err(self.corrupt("rows past the directory"));
        }
        let block_of = |row: u32| row as usize / BLOCK_ROWS;
        // Runs of blocks, as ranges over block numbers.
        let mut runs: Vec<Range<usize>> = Vec::new();
        for &row in rows {
            let block = block_of(row);
            match runs.last_mut() {
                Some(run) if block <= run.end + RUN_GAP_BLOCKS => run.end = run.end.max(block + 1),
                _ => runs.push(block..block + 1),
            }
        }
        // Indexed by position, not mapped over borrowed values (see
        // `query::open_sources`).
        let fetched =
            futures::future::try_join_all((0..runs.len()).map(|i| self.blocks(runs[i].clone())))
                .await?;
        // Rows and runs both ascend, so one pointer finds each row's run.
        let mut out = Vec::with_capacity(rows.len());
        let mut at = 0;
        for &row in rows {
            while !runs[at].contains(&block_of(row)) {
                at += 1;
            }
            let within = row as usize - runs[at].start * BLOCK_ROWS;
            out.push(fetched[at].get(within).cloned().flatten());
        }
        Ok(out)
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
) -> Result<Bytes> {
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
        return Err(corrupt(path.as_ref(), "payload.bin is truncated"));
    }
    Ok(bytes)
}

/// Fetch one `payload.bin` object whole, charging its bytes to `budget`
/// before they are read. Above `policy`'s `split_above`, the object
/// is fetched as parallel planner parts instead of one connection.
pub(crate) async fn fetch_bytes(
    store: &dyn ObjectStore,
    path: &Path,
    budget: &ReadBudget,
    policy: &crate::fetch::FetchPolicy,
) -> Result<Bytes> {
    match crate::fetch::whole_object(store, budget, policy, path).await {
        Ok(bytes) => Ok(bytes),
        Err(ItzmaError::Storage(object_store::Error::NotFound { .. })) => Err(missing(path)),
        Err(e) => Err(e),
    }
}

/// The `reason` of the error for a `payload.bin` the store does not have.
const MISSING: &str = "missing from the store";

/// The error for a segment's payload sidecar the store lacks. A segment with
/// no payloads legitimately has none: callers check [`is_missing`] and treat
/// it as "no payloads here", not damage.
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

/// `payload.bin` as a segment section.
pub(crate) struct PayloadSection;

fn give_payload(values: Vec<Option<Bytes>>) -> Box<dyn SectionValues> {
    column(values, |document, payload| document.payload = Some(payload))
}

impl Section for PayloadSection {
    fn slot(&self) -> Slot {
        Slot::Payload
    }
    fn path(&self, namespace: &str, id: &str) -> Path {
        payload_path(namespace, id)
    }
    fn writer(&self) -> Box<dyn SectionWriter> {
        Box::new(PayloadWriter::new())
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
        let (namespace, id) = (namespace.to_owned(), id.to_owned());
        Box::pin(async move {
            let opened = PayloadRows::open(store, &namespace, &id, rows, budget).await?;
            Ok(opened.map(|r| Box::new(r) as Box<dyn SectionRows + 'a>))
        })
    }
    fn fetch<'a>(
        &'a self,
        store: &'a dyn ObjectStore,
        path: &'a Path,
        budget: &'a ReadBudget,
        policy: &'a crate::fetch::FetchPolicy,
    ) -> BoxFuture<'a, Result<Bytes>> {
        Box::pin(fetch_bytes(store, path, budget, policy))
    }
    fn decode(&self, path: &str, bytes: &[u8], rows: u64) -> Result<Box<dyn SectionValues>> {
        Ok(give_payload(decode(path, bytes, rows)?))
    }
    fn missing(&self) -> fn(&Path) -> ItzmaError {
        missing
    }
    fn is_missing(&self) -> fn(&ItzmaError) -> bool {
        is_missing
    }
    fn differs(&self) -> &'static str {
        "an object already at this key differs from the payload sidecar this range \
         produces; if the manifest's segment is not live, delete it and rerun"
    }
}

impl SectionRows for PayloadRows<'_> {
    fn bytes_of(&self, rows: Range<u64>) -> u64 {
        self.bytes_of(rows)
    }
    fn values<'a>(&'a self, rows: Range<u64>) -> BoxFuture<'a, Result<Box<dyn SectionValues>>> {
        Box::pin(async move { Ok(give_payload(self.rows(rows).await?)) })
    }
}

impl SectionWriter for PayloadWriter {
    fn push(&mut self, row: &RowExtras<'_>) -> Result<()> {
        self.row(row.payload)
    }
    fn spill_to(&mut self, spill: &crate::buffer::Spill) {
        self.spill_to(spill);
    }
    fn finish(self: Box<Self>) -> Result<(crate::buffer::Body, bool)> {
        (*self).finish_body()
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

    fn doc(id: &str, payload: Option<Vec<u8>>) -> Document {
        Document {
            id: id.into(),
            vector: vec![0.0],
            attrs: None,
            sparse: None,
            payload: payload.map(Bytes::from),
            named: Default::default(),
        }
    }

    fn layer_of(docs: Vec<Document>) -> Layer {
        let mut layer = Layer::new();
        for d in docs {
            layer.apply(WalOp::Upsert(d));
        }
        layer
    }

    /// xorshift64, so every run sees the same cases without a `rand`
    /// dependency.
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

    /// Rows `0..n`: every third without a payload, every seventh with an
    /// empty one, the rest text that compresses.
    fn text_layer(n: usize) -> Layer {
        layer_of(
            (0..n)
                .map(|i| {
                    let payload = match i {
                        _ if i % 3 == 0 => None,
                        _ if i % 7 == 0 => Some(Vec::new()),
                        _ => Some(
                            format!("chunk {i}: the quick brown fox ")
                                .repeat(1 + i % 5)
                                .into_bytes(),
                        ),
                    };
                    doc(&format!("d{i:05}"), payload)
                })
                .collect(),
        )
    }

    fn want(layer: &Layer) -> Vec<Option<Bytes>> {
        layer
            .sorted_docs()
            .iter()
            .map(|d| d.payload.clone())
            .collect()
    }

    async fn stored(bytes: Bytes) -> InMemory {
        let store = InMemory::new();
        store
            .put(&payload_path(NS, ID), bytes.into())
            .await
            .expect("put");
        store
    }

    async fn open<'a>(store: &'a InMemory, rows: u64, budget: &'a ReadBudget) -> PayloadRows<'a> {
        PayloadRows::open(store, NS, ID, rows, budget)
            .await
            .expect("open")
            .expect("present")
    }

    fn entries_of(bytes: &[u8], rows: u64) -> Vec<Entry> {
        let dir_len = block_count(rows) as usize * DIR_ENTRY_LEN;
        let end = bytes.len() - TRAILER_LEN;
        check_dir("p", &bytes[end - dir_len..end], (end - dir_len) as u64).unwrap()
    }

    #[test]
    fn a_round_trip_keeps_none_empty_and_bytes_apart() {
        let layer = layer_of(vec![
            doc("c", Some(b"third".to_vec())),
            doc("a", None),
            doc("b", Some(Vec::new())),
        ]);
        let bytes = reference_encode(&layer).unwrap();
        let rows = decode("p", &bytes, 3).unwrap();
        assert_eq!(
            rows,
            vec![None, Some(Bytes::new()), Some(Bytes::from_static(b"third"))]
        );
    }

    #[test]
    fn an_empty_layer_decodes_to_no_rows() {
        let bytes = reference_encode(&Layer::new()).unwrap();
        assert!(decode("p", &bytes, 0).unwrap().is_empty());
    }

    #[test]
    fn the_writer_equals_the_reference_encode_on_random_layers() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for case in 0..60 {
            let rows = [0usize, 1, 2, 255, 256, 257, 700][rng.below(7) as usize];
            let layer = layer_of(
                (0..rows)
                    .map(|i| {
                        let payload = match rng.below(4) {
                            0 => None,
                            1 => Some(Vec::new()),
                            2 => Some((0..rng.below(200)).map(|_| rng.next() as u8).collect()),
                            _ => Some(b"text text text text ".repeat(rng.below(40) as usize)),
                        };
                        doc(&format!("d{i:05}"), payload)
                    })
                    .collect(),
            );
            let mut writer = PayloadWriter::new();
            for d in layer.sorted_docs() {
                writer.row(d.payload.as_ref()).unwrap();
            }
            let (payload, _) = writer.finish().unwrap();
            let got = Bytes::from(payload);
            assert_eq!(got, reference_encode(&layer).unwrap(), "case {case}");
            assert_eq!(
                decode("p", &got, rows as u64).unwrap(),
                want(&layer),
                "case {case}"
            );
        }
    }

    #[test]
    fn a_writer_with_no_payload_says_so() {
        let mut writer = PayloadWriter::new();
        writer.row(None).unwrap();
        writer.row(None).unwrap();
        assert!(!writer.finish_body().unwrap().1);
        let mut writer = PayloadWriter::new();
        writer.row(None).unwrap();
        writer.row(Some(&Bytes::new())).unwrap();
        assert!(writer.finish_body().unwrap().1, "an empty payload counts");
    }

    #[test]
    fn a_block_is_zstd_only_when_smaller() {
        let mut rng = Rng(7);
        // Two short random rows: the frame's own overhead is more than it
        // saves, so the block stays raw.
        let random = layer_of(
            (0..2)
                .map(|i| {
                    let noise: Vec<u8> = (0..8).map(|_| rng.next() as u8).collect();
                    doc(&format!("d{i:05}"), Some(noise))
                })
                .collect(),
        );
        let text = text_layer(300);
        let codecs = |layer: &Layer, rows: u64| -> Vec<u8> {
            let bytes = reference_encode(layer).unwrap();
            entries_of(&bytes, rows).iter().map(|e| e.codec).collect()
        };
        assert_eq!(codecs(&random, 2), vec![CODEC_RAW]);
        assert_eq!(codecs(&text, 300), vec![CODEC_ZSTD, CODEC_ZSTD]);
        // A raw block's directory length is its body's, which decode checks.
        let bytes = reference_encode(&random).unwrap();
        assert_eq!(decode("p", &bytes, 2).unwrap(), want(&random));
    }

    #[tokio::test]
    async fn ranged_rows_equal_the_whole_decode_at_every_block_edge() {
        for n in [1usize, 255, 256, 257, 512, 700] {
            let layer = text_layer(n);
            let bytes = reference_encode(&layer).unwrap();
            let all = want(&layer);
            let store = stored(bytes).await;
            let budget = ReadBudget::unlimited();
            let payloads = open(&store, n as u64, &budget).await;
            assert_eq!(payloads.rows(0..n as u64).await.unwrap(), all, "{n} rows");
            for edge in [0usize, 1, 254, 255, 256, 257, 511, 512, 699] {
                if edge >= n {
                    continue;
                }
                let end = (edge + 3).min(n);
                assert_eq!(
                    payloads.rows(edge as u64..end as u64).await.unwrap(),
                    all[edge..end],
                    "{n} rows, from {edge}"
                );
            }
            let pick: Vec<u32> = [0usize, 255, 256, 257, 699, n - 1]
                .into_iter()
                .filter(|&r| r < n)
                .map(|r| r as u32)
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let got = payloads.rows_at(&pick).await.unwrap();
            let expected: Vec<_> = pick.iter().map(|&r| all[r as usize].clone()).collect();
            assert_eq!(got, expected, "{n} rows, rows_at");
            assert!(payloads.rows_at(&[]).await.unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn opening_costs_the_directory_and_a_read_costs_its_blocks() {
        let layer = text_layer(700);
        let bytes = reference_encode(&layer).unwrap();
        let store = stored(bytes).await;
        let budget = ReadBudget::unlimited();
        let payloads = open(&store, 700, &budget).await;
        assert_eq!(budget.used(), (3 * DIR_ENTRY_LEN + TRAILER_LEN) as u64);
        let before = budget.used();
        // Rows 3 and 5 share block 0; row 600 is block 2: block 1 is skipped.
        let got = payloads.rows_at(&[3, 5, 600]).await.unwrap();
        assert_eq!(got.len(), 3);
        let charged = payloads.bytes_of(0..256) + payloads.bytes_of(512..700);
        assert_eq!(budget.used() - before, charged);
        // Rows in neighbouring blocks are one run, so one block span.
        let before = budget.used();
        payloads.rows_at(&[3, 300]).await.unwrap();
        assert_eq!(budget.used() - before, payloads.bytes_of(0..512));
    }

    #[tokio::test]
    async fn a_missing_object_opens_as_none_and_a_gone_one_is_missing() {
        let store = InMemory::new();
        let budget = ReadBudget::unlimited();
        assert!(
            PayloadRows::open(&store, NS, ID, 5, &budget)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(budget.used(), 0);
        let layer = text_layer(300);
        let bytes = reference_encode(&layer).unwrap();
        let store = stored(bytes).await;
        let payloads = open(&store, 300, &budget).await;
        store.delete(&payload_path(NS, ID)).await.unwrap();
        let err = payloads.rows(0..10).await.unwrap_err();
        assert!(is_missing(&err), "{err:?}");
    }

    #[test]
    fn a_row_count_that_disagrees_with_the_segment_is_corrupt() {
        let bytes = reference_encode(&text_layer(5)).unwrap();
        for rows in [0u64, 4, 6, 300] {
            assert!(
                matches!(
                    decode("p", &bytes, rows),
                    Err(ItzmaError::CorruptSegment { .. })
                ),
                "{rows}"
            );
        }
    }

    #[tokio::test]
    async fn a_ranged_open_refuses_a_row_count_or_a_short_object() {
        let bytes = reference_encode(&text_layer(300)).unwrap();
        let store = stored(bytes.clone()).await;
        let budget = ReadBudget::unlimited();
        for rows in [1u64, 299, 301, 600] {
            let err = PayloadRows::open(&store, NS, ID, rows, &budget)
                .await
                .err()
                .unwrap_or_else(|| panic!("{rows} rows opened"));
            assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err:?}");
        }
        let short = stored(bytes.slice(..20)).await;
        assert!(
            PayloadRows::open(&short, NS, ID, 300, &budget)
                .await
                .is_err()
        );
    }

    /// The ranged reader is held to the whole decoder's standard: every
    /// truncation of the object is refused at open, and no flipped byte makes
    /// the open or a read panic (a damaged block is an error or, where only
    /// payload bytes changed, different bytes that `verify`'s digests catch).
    #[tokio::test]
    async fn the_ranged_reader_survives_every_truncation_and_bit_flip() {
        let good = reference_encode(&text_layer(300)).unwrap();
        let budget = ReadBudget::unlimited();
        for len in 0..good.len() {
            let store = stored(good.slice(..len)).await;
            let opened = PayloadRows::open(&store, NS, ID, 300, &budget).await;
            assert!(opened.is_err(), "a {len}-byte truncation opened");
        }
        for at in 0..good.len() {
            let mut bad = good.to_vec();
            bad[at] ^= 0xff;
            let store = stored(Bytes::from(bad)).await;
            if let Ok(Some(rows)) = PayloadRows::open(&store, NS, ID, 300, &budget).await {
                let _ = rows.rows(0..300).await; // must not panic
                let _ = rows.rows_at(&[0, 255, 256, 299]).await;
            }
        }
    }

    /// The ranged open reads the directory and trailer from the object's end
    /// and trusts nothing in them: a trailer whose offset would overflow is an
    /// error, never a panic or a wrapped sum.
    #[tokio::test]
    async fn a_ranged_open_refuses_a_forged_trailer() {
        let good = reference_encode(&text_layer(300)).unwrap().to_vec();
        let trailer = good.len() - TRAILER_LEN;
        let budget = ReadBudget::unlimited();
        for offset in [
            u64::MAX,
            u64::MAX - 1,
            u64::MAX - 40,
            0,
            12,
            good.len() as u64,
        ] {
            let mut bad = good.clone();
            bad[trailer..trailer + 8].copy_from_slice(&offset.to_le_bytes());
            let store = stored(Bytes::from(bad)).await;
            let err = PayloadRows::open(&store, NS, ID, 300, &budget)
                .await
                .err()
                .unwrap_or_else(|| panic!("offset {offset} opened"));
            assert!(
                matches!(err, ItzmaError::CorruptSegment { .. }),
                "{offset}: {err:?}"
            );
        }
    }

    #[test]
    fn every_truncation_and_bit_flip_is_an_error_never_a_panic() {
        let layer = text_layer(300);
        let good = reference_encode(&layer).unwrap();
        for len in 0..good.len() {
            assert!(decode("p", &good[..len], 300).is_err(), "{len} decoded");
        }
        for i in 0..good.len() {
            let mut bad = good.to_vec();
            bad[i] ^= 0xFF;
            let _ = decode("p", &bad, 300); // must not panic
        }
    }

    /// One forged object per decoder check, with a reason substring, so a
    /// check that stops firing fails a test.
    #[test]
    fn forged_objects_are_refused_with_their_reason() {
        let good = reference_encode(&text_layer(300)).unwrap().to_vec();
        let reason = |bytes: &[u8]| match decode("p", bytes, 300).unwrap_err() {
            ItzmaError::CorruptSegment { reason, .. } => reason,
            other => panic!("{other:?}"),
        };
        let trailer = good.len() - TRAILER_LEN;
        let dir = trailer - 2 * DIR_ENTRY_LEN;

        let mut bad = good.clone();
        bad[0] = b'X';
        assert!(reason(&bad).contains("bad magic"));

        let mut bad = good.clone();
        bad[good.len() - 1] = b'X';
        assert!(reason(&bad).contains("trailing magic"));

        let mut bad = good.clone();
        bad[trailer..trailer + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(reason(&bad).contains("directory"));

        let mut bad = good.clone();
        bad[dir..dir + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(reason(&bad).contains("contiguous"));

        let mut bad = good.clone();
        bad[dir + 16] = 9;
        assert!(reason(&bad).contains("unknown codec"));

        let mut bad = good.clone();
        bad[dir + 12..dir + 16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(reason(&bad).contains("more bytes than it can hold"));

        // A frame whose directory length disagrees with what it inflates to.
        let mut bad = good.clone();
        let body_len = u32::from_le_bytes(good[dir + 12..dir + 16].try_into().unwrap());
        bad[dir + 12..dir + 16].copy_from_slice(&(body_len + 1).to_le_bytes());
        assert!(reason(&bad).contains("size differs"));

        // Lengths that claim more bytes than the block holds.
        let entry = entries_of(&good, 300)[0];
        let mut body = open_block(
            "p",
            &entry,
            &good[entry.offset as usize..][..entry.len as usize],
        )
        .unwrap();
        body[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            matches!(split_block("p", body, 256), Err(ItzmaError::CorruptSegment { reason, .. }) if reason.contains("disagree"))
        );
    }

    #[test]
    fn an_unknown_version_is_unsupported_not_corrupt() {
        let mut bytes = reference_encode(&text_layer(5)).unwrap().to_vec();
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            decode("p", &bytes, 5),
            Err(ItzmaError::UnsupportedFormat { version: 2 })
        ));
    }

    /// A writer given a spill writes the very bytes it writes in memory, and
    /// the files go once the bodies are dropped.
    #[tokio::test]
    async fn a_spilled_writer_writes_the_same_bytes_and_cleans_up() {
        // Over `SECTION_CHUNK` of incompressible payload, so chunks seal.
        let mut rng = Rng(99);
        let docs: Vec<Option<Bytes>> = (0..3000)
            .map(|_| {
                Some(Bytes::from(
                    (0..1500).map(|_| rng.next() as u8).collect::<Vec<u8>>(),
                ))
            })
            .collect();
        let write = |spill: Option<&crate::buffer::Spill>| {
            let mut w = PayloadWriter::new();
            if let Some(spill) = spill {
                w.spill_to(spill);
            }
            for d in &docs {
                w.row(d.as_ref()).unwrap();
            }
            w.finish_body().unwrap().0
        };
        let plain = write(None);
        let dir = tempfile::tempdir().unwrap();
        let spill = crate::put::UploadOptions::default()
            .spill_dir(Some(dir.path().to_owned()))
            .spill();
        let spilled = write(Some(&spill));
        assert!(spilled.spilled(), "the sealed chunks went to files");
        assert_eq!(
            Bytes::from(spilled.into_payload().await.unwrap()),
            Bytes::from(plain.into_payload().await.unwrap())
        );
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}
