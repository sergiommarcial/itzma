//! Byte buffers that may live in memory or in spill files: what an
//! object is built in and uploaded from. Plumbing, not domain.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use object_store::PutPayload;

use crate::cpu::{self, Cost, Lane};
use crate::error::{ItzmaError, Result};

/// Most bytes one chunk of a section holds before the next one starts. A
/// chunk can pass it by the one row or block that crossed it.
pub(crate) const SECTION_CHUNK: usize = 8 * 1024 * 1024;

/// One section of an object being written: sealed chunks and an open tail.
/// Given a [`Spill`], sealed chunks go to a spill file instead of staying in
/// memory; a failed spill write is kept and returned by
/// [`into_body`](Self::into_body).
#[derive(Default)]
pub(crate) struct Chunks {
    done: Vec<Sealed>,
    open: Vec<u8>,
    len: u64,
    spill: Option<Spill>,
    file: Option<Arc<SpillFile>>,
    failed: Option<ItzmaError>,
}

enum Sealed {
    Memory(Bytes),
    Spilled { offset: u64, len: u64 },
}

impl Chunks {
    pub(crate) fn push(&mut self, bytes: &[u8]) {
        self.open.extend_from_slice(bytes);
        self.len += bytes.len() as u64;
        if self.open.len() >= SECTION_CHUNK {
            self.seal();
        }
    }

    /// Little-endian `f32`s, written straight into the open chunk.
    pub(crate) fn push_f32s(&mut self, values: &[f32]) {
        self.open.reserve(values.len() * 4);
        for x in values {
            self.open.extend_from_slice(&x.to_le_bytes());
        }
        self.len += values.len() as u64 * 4;
        if self.open.len() >= SECTION_CHUNK {
            self.seal();
        }
    }

    /// Bytes pushed so far.
    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    /// Send sealed chunks to a file under `spill` from now on, and the ones
    /// sealed already.
    pub(crate) fn spill_to(&mut self, spill: &Spill) {
        self.spill = Some(spill.clone());
        let earlier = std::mem::take(&mut self.done);
        for sealed in earlier {
            match sealed {
                Sealed::Memory(bytes) => self.spill_bytes(&bytes),
                spilled => self.done.push(spilled),
            }
        }
    }

    fn seal(&mut self) {
        if self.open.is_empty() {
            return;
        }
        let open = std::mem::take(&mut self.open);
        if self.spill.is_some() {
            self.spill_bytes(&open);
        } else {
            self.done.push(Sealed::Memory(Bytes::from(open)));
        }
    }

    fn spill_bytes(&mut self, bytes: &[u8]) {
        if self.failed.is_some() {
            return;
        }
        let written = (|| {
            let file = match &self.file {
                Some(file) => file.clone(),
                None => {
                    let spill = self
                        .spill
                        .as_ref()
                        .expect("spill_bytes runs with a spill set");
                    let file = spill.file()?;
                    self.file = Some(file.clone());
                    file
                }
            };
            file.append(bytes)
        })();
        match written {
            Ok(offset) => self.done.push(Sealed::Spilled {
                offset,
                len: bytes.len() as u64,
            }),
            Err(e) => self.failed = Some(e),
        }
    }

    /// The section's chunks appended to `body`, in order.
    pub(crate) fn into_body(mut self, body: &mut Body) -> Result<()> {
        self.seal();
        if let Some(e) = self.failed {
            return Err(e);
        }
        for sealed in self.done {
            match sealed {
                Sealed::Memory(bytes) => body.push(bytes),
                Sealed::Spilled { offset, len } => {
                    let file = self.file.as_ref().expect("a spilled chunk has its file");
                    body.push_spilled(file, offset, len);
                }
            }
        }
        Ok(())
    }

    /// The section's chunks in memory. Only for a section never given a
    /// spill (the zone section).
    pub(crate) fn into_bytes(mut self) -> Vec<Bytes> {
        self.seal();
        self.done
            .into_iter()
            .filter_map(|sealed| match sealed {
                Sealed::Memory(bytes) => Some(bytes),
                Sealed::Spilled { .. } => None,
            })
            .collect()
    }
}

/// An object's bytes, in file order: pieces in memory or in spill files.
#[derive(Default)]
pub(crate) struct Body {
    pieces: Vec<Piece>,
    len: u64,
}

enum Piece {
    Memory(Bytes),
    Spilled {
        file: Arc<SpillFile>,
        offset: u64,
        len: u64,
    },
}

impl Body {
    pub(crate) fn push(&mut self, bytes: Bytes) {
        if !bytes.is_empty() {
            self.len += bytes.len() as u64;
            self.pieces.push(Piece::Memory(bytes));
        }
    }

    pub(crate) fn push_spilled(&mut self, file: &Arc<SpillFile>, offset: u64, len: u64) {
        if len > 0 {
            self.len += len;
            self.pieces.push(Piece::Spilled {
                file: file.clone(),
                offset,
                len,
            });
        }
    }

    /// Bytes in all.
    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    /// The body cut into spans of at most `size` bytes, in order: what
    /// reading it a part at a time visits. Each span owns what it reads, so
    /// it can be read on the pool.
    pub(crate) fn spans(&self, size: u64) -> Vec<Span> {
        let size = size.max(1);
        let mut spans = Vec::new();
        for piece in &self.pieces {
            let len = piece.len();
            let mut at = 0;
            while at < len {
                let n = (len - at).min(size);
                spans.push(match piece {
                    Piece::Memory(bytes) => {
                        Span::Memory(bytes.slice(at as usize..(at + n) as usize))
                    }
                    Piece::Spilled { file, offset, .. } => Span::Spilled {
                        file: file.clone(),
                        offset: offset + at,
                        len: n,
                    },
                });
                at += n;
            }
        }
        spans
    }

    /// The body as a payload, when every piece is in memory (a writer that
    /// was never given a spill).
    ///
    /// # Errors
    ///
    /// [`ItzmaError::CorruptSegment`] for a body with a spilled piece.
    pub(crate) fn into_memory(self) -> Result<PutPayload> {
        self.pieces
            .into_iter()
            .map(|piece| match piece {
                Piece::Memory(bytes) => Ok(bytes),
                Piece::Spilled { .. } => Err(ItzmaError::CorruptSegment {
                    path: "(encoding)".into(),
                    reason: "a spilled section read as if in memory".into(),
                }),
            })
            .collect::<Result<Vec<Bytes>>>()
            .map(|parts| parts.into_iter().collect())
    }

    /// Whether any piece is in a spill file.
    #[cfg(test)]
    pub(crate) fn spilled(&self) -> bool {
        self.pieces
            .iter()
            .any(|p| matches!(p, Piece::Spilled { .. }))
    }

    /// The whole body in memory, for one PUT.
    pub(crate) async fn into_payload(self) -> Result<PutPayload> {
        if self.pieces.iter().all(|p| matches!(p, Piece::Memory(_))) {
            return Ok(self
                .pieces
                .into_iter()
                .filter_map(|p| match p {
                    Piece::Memory(bytes) => Some(bytes),
                    Piece::Spilled { .. } => None,
                })
                .collect());
        }
        let len = self.len;
        let spans = self.spans(u64::MAX);
        cpu::run(Lane::Maintenance, bytes_cost(len), move || {
            spans
                .into_iter()
                .map(Span::read)
                .collect::<Result<Vec<Bytes>>>()
                .map(|parts| parts.into_iter().collect())
        })
        .await
    }
}

impl From<PutPayload> for Body {
    fn from(payload: PutPayload) -> Self {
        let mut body = Body::default();
        for bytes in payload.iter() {
            body.push(bytes.clone());
        }
        body
    }
}

/// Part of a [`Body`], owning what it reads.
pub(crate) enum Span {
    Memory(Bytes),
    Spilled {
        file: Arc<SpillFile>,
        offset: u64,
        len: u64,
    },
}

impl Span {
    pub(crate) fn len(&self) -> u64 {
        match self {
            Span::Memory(bytes) => bytes.len() as u64,
            Span::Spilled { len, .. } => *len,
        }
    }

    /// The span's bytes, read from its spill file if it is in one.
    pub(crate) fn read(self) -> Result<Bytes> {
        match self {
            Span::Memory(bytes) => Ok(bytes),
            Span::Spilled { file, offset, len } => file.read_at(offset, len),
        }
    }
}

impl Piece {
    fn len(&self) -> u64 {
        match self {
            Piece::Memory(bytes) => bytes.len() as u64,
            Piece::Spilled { len, .. } => *len,
        }
    }
}

/// Where spill files go: one directory per process.
#[derive(Debug, Clone)]
pub(crate) struct Spill {
    pub(crate) dir: PathBuf,
}

impl Spill {
    /// A new, empty spill file, deleted when the last handle to it drops.
    pub(crate) fn file(&self) -> Result<Arc<SpillFile>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::fs::create_dir_all(&self.dir).map_err(spill_error)?;
        let path = self.dir.join(format!(
            "{}-{}.spill",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(spill_error)?;
        // On Unix the name goes at once and the open handle keeps the file,
        // so a process killed mid-merge leaves nothing on disk. Elsewhere
        // the file is removed when dropped, and one a killed process left
        // stays in its `itzma-<pid>` directory.
        #[cfg(unix)]
        let path = {
            std::fs::remove_file(&path).map_err(spill_error)?;
            None
        };
        #[cfg(not(unix))]
        let path = Some(path);
        Ok(Arc::new(SpillFile {
            path,
            file: Mutex::new(file),
            len: AtomicU64::new(0),
        }))
    }
}

/// One spill file, appended to while a section is written and read back
/// while it is uploaded. Removed when dropped.
pub(crate) struct SpillFile {
    /// The file's name while it has one: on Unix it is removed at once.
    path: Option<PathBuf>,
    file: Mutex<std::fs::File>,
    len: AtomicU64,
}

impl SpillFile {
    /// Append `bytes` and return the offset they start at.
    pub(crate) fn append(&self, bytes: &[u8]) -> Result<u64> {
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        let offset = self.len.load(Ordering::Relaxed);
        file.seek(SeekFrom::Start(offset)).map_err(spill_error)?;
        file.write_all(bytes).map_err(spill_error)?;
        self.len
            .store(offset + bytes.len() as u64, Ordering::Relaxed);
        Ok(offset)
    }

    pub(crate) fn read_at(&self, offset: u64, len: u64) -> Result<Bytes> {
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        file.seek(SeekFrom::Start(offset)).map_err(spill_error)?;
        let mut out = vec![0; usize::try_from(len).map_err(|_| spill_error("too large"))?];
        file.read_exact(&mut out).map_err(spill_error)?;
        Ok(Bytes::from(out))
    }
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// The compute pool's cost for `len` bytes.
pub(crate) fn bytes_cost(len: u64) -> Cost {
    Cost::Bytes(usize::try_from(len).unwrap_or(usize::MAX))
}

pub(crate) fn spill_error(source: impl std::fmt::Display) -> ItzmaError {
    ItzmaError::Storage(object_store::Error::Generic {
        store: "spill",
        source: format!("a merge's spill file: {source}").into(),
    })
}
