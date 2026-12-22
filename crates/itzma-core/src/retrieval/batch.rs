//! The reads a `search_batch` shares.
//!
//! A batch's requests run on one snapshot, and many of them want the same
//! partitions. `BatchStore` sits under all of them for the life of one
//! attempt and lets the first request to ask for a `(path, range)` fetch it
//! while the others wait for that fetch and take its bytes. It keeps no
//! answer past the attempt, so a stale read throws the whole memo away.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
};
use tokio::sync::OnceCell;

use crate::cache::{CacheKey, CachedRead, is_cacheable, to_get_result};

/// The most requests one `search_batch` takes.
pub const MAX_BATCH: usize = 256;

/// The most bytes a [`BatchStore`] keeps for sharing within one attempt. A
/// read past it is still answered and still shared with those waiting on it,
/// but is not kept for later requests, so a batch of many large reads does
/// not hold every body at once.
pub(crate) const MEMO_MAX_BYTES: u64 = 64 << 20;

/// How many of a batch's requests run at once.
pub(crate) const BATCH_PARALLEL: usize = 8;

type Slot = Arc<OnceCell<CachedRead>>;

/// An `ObjectStore` that turns concurrent identical reads into one.
///
/// Objects here are immutable, so two reads of one `(path, range)` return the
/// same bytes and the second can wait for the first. A read that fails leaves
/// its slot empty, so the next asker tries again: an error is never shared.
/// Conditional, versioned and HEAD reads pass straight through.
pub(crate) struct BatchStore {
    inner: Arc<dyn ObjectStore>,
    slots: Mutex<HashMap<CacheKey, Slot>>,
    /// Bytes of the bodies in `slots`.
    held: AtomicU64,
    limit: u64,
}

impl BatchStore {
    pub(crate) fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self::with_limit(inner, MEMO_MAX_BYTES)
    }

    /// A store that keeps at most `limit` bytes of read bodies.
    pub(crate) fn with_limit(inner: Arc<dyn ObjectStore>, limit: u64) -> Self {
        Self {
            inner,
            slots: Mutex::new(HashMap::new()),
            held: AtomicU64::new(0),
            limit,
        }
    }

    /// How many bodies are kept.
    #[cfg(test)]
    fn kept(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Stop keeping `key`'s body, which took `len` bytes: it was the read that
    /// went over the limit.
    fn forget(&self, key: &CacheKey, len: u64) {
        self.slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
        self.held.fetch_sub(len, Ordering::Relaxed);
    }

    fn slot(&self, key: CacheKey) -> Slot {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(slots.entry(key).or_default())
    }
}

impl fmt::Debug for BatchStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchStore").finish_non_exhaustive()
    }
}

impl fmt::Display for BatchStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BatchStore({})", self.inner)
    }
}

#[async_trait]
impl ObjectStore for BatchStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        if !is_cacheable(&options) {
            return self.inner.get_opts(location, options).await;
        }
        let key = CacheKey::new(location, options.range.as_ref());
        let slot = self.slot(key.clone());
        let mut fetched = None;
        let read = slot
            .get_or_try_init(|| async {
                let result = self.inner.get_opts(location, options).await?;
                let (meta, range, attributes) = (
                    result.meta.clone(),
                    result.range.clone(),
                    result.attributes.clone(),
                );
                let bytes = result.bytes().await?;
                fetched = Some(bytes.len() as u64);
                Ok::<_, object_store::Error>(CachedRead {
                    bytes,
                    meta,
                    range,
                    attributes,
                })
            })
            .await?;
        let read = read.clone();
        // Only the read that fetched it counts its bytes; past the limit it
        // is dropped from the memo once its waiters have their copies.
        if let Some(len) = fetched {
            if self.held.fetch_add(len, Ordering::Relaxed) + len > self.limit {
                self.forget(&key, len);
            }
        }
        Ok(to_get_result(read))
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use object_store::memory::InMemory;
    use object_store::{GetRange, ObjectStoreExt};

    use super::*;

    async fn store_with(bytes: &[u8]) -> (Arc<dyn ObjectStore>, Path) {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("docs/segments/s1/data.bin");
        inner.put(&path, bytes.to_vec().into()).await.unwrap();
        (inner, path)
    }

    #[tokio::test]
    async fn a_repeated_ranged_read_returns_the_same_bytes() {
        let (inner, path) = store_with(&[1, 2, 3, 4, 5, 6]).await;
        let batch = BatchStore::new(inner);
        let first = batch.get_range(&path, 1..4).await.unwrap();
        let again = batch.get_range(&path, 1..4).await.unwrap();
        assert_eq!(first, again);
        assert_eq!(&first[..], &[2, 3, 4]);
    }

    #[tokio::test]
    async fn different_ranges_are_different_reads() {
        let (inner, path) = store_with(&[1, 2, 3, 4, 5, 6]).await;
        let batch = BatchStore::new(inner);
        assert_eq!(&batch.get_range(&path, 0..2).await.unwrap()[..], &[1, 2]);
        assert_eq!(&batch.get_range(&path, 2..4).await.unwrap()[..], &[3, 4]);
    }

    #[tokio::test]
    async fn bodies_past_the_limit_are_not_kept() {
        let (inner, path) = store_with(&[0u8; 100]).await;
        let batch = BatchStore::with_limit(inner, 150);
        batch.get_range(&path, 0..60).await.unwrap();
        batch.get_range(&path, 60..100).await.unwrap();
        assert_eq!(batch.kept(), 2, "100 bytes are within the limit");
        batch.get_range(&path, 0..100).await.unwrap();
        assert_eq!(
            batch.kept(),
            2,
            "the third would pass 150, so it is dropped"
        );
        assert_eq!(batch.held.load(Ordering::Relaxed), 100);
        let again = batch.get_range(&path, 0..60).await.unwrap();
        assert_eq!(again.len(), 60, "what is kept still answers");
    }

    #[tokio::test]
    async fn a_failed_read_is_not_kept() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("docs/late.bin");
        let batch = BatchStore::new(Arc::clone(&inner));
        assert!(batch.get(&path).await.is_err());
        inner.put(&path, vec![7u8].into()).await.unwrap();
        let got = batch.get(&path).await.unwrap().bytes().await.unwrap();
        assert_eq!(&got[..], &[7]);
    }

    #[tokio::test]
    async fn a_head_read_passes_through() {
        let (inner, path) = store_with(&[1, 2, 3]).await;
        let batch = BatchStore::new(inner);
        assert_eq!(batch.head(&path).await.unwrap().size, 3);
        let suffix = batch
            .get_opts(
                &path,
                GetOptions {
                    range: Some(GetRange::Suffix(2)),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(&suffix.bytes().await.unwrap()[..], &[2, 3]);
    }
}
