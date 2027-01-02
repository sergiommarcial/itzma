//! Counting a traced search's reads per object, so the trace can say what
//! each source fetched. Installed only for a traced search, above
//! the query store (a cache included), so an untraced search pays nothing.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
};

use crate::document::trace::SourceLabel;

/// Requests and bytes per object key.
#[derive(Debug, Default)]
pub(crate) struct PathTally(Mutex<HashMap<String, (u64, u64)>>);

impl PathTally {
    fn add(&self, path: &Path, bytes: u64) {
        let mut map = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = map.entry(path.to_string()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += bytes;
    }

    /// Forget every read so far: a new attempt starts counting from zero.
    pub(crate) fn reset(&self) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Requests and bytes under any key starting with `prefix`.
    pub(crate) fn under(&self, prefix: &str) -> (u64, u64) {
        let map = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        map.iter()
            .filter(|(path, _)| path.starts_with(prefix))
            .fold((0, 0), |(r, b), (_, (r2, b2))| (r + r2, b + b2))
    }

    /// Requests and bytes of the objects a source reads: its segments'
    /// directories (data, index, sidecars), or the WAL for the tail.
    pub(crate) fn of(&self, label: &SourceLabel, namespace: &str) -> (u64, u64) {
        let segment = |id: &str| self.under(&format!("{namespace}/segments/{id}/"));
        match label {
            SourceLabel::Segment { id, .. } => segment(id),
            SourceLabel::Run { segments } => segments
                .iter()
                .map(|id| segment(id))
                .fold((0, 0), |(r, b), (r2, b2)| (r + r2, b + b2)),
            SourceLabel::Tail => self.under(&format!("{namespace}/wal/")),
            SourceLabel::Exhaustive
            | SourceLabel::Lookup { .. }
            | SourceLabel::Seed { .. }
            | SourceLabel::Nearest { .. } => {
                let (r, b) = self.under(&format!("{namespace}/segments/"));
                let (r2, b2) = self.under(&format!("{namespace}/wal/"));
                (r + r2, b + b2)
            }
        }
    }
}

/// An `ObjectStore` that counts every read into a [`PathTally`] and passes
/// every call through.
#[derive(Debug)]
pub(crate) struct TallyStore {
    inner: Arc<dyn ObjectStore>,
    tally: Arc<PathTally>,
}

impl TallyStore {
    pub(crate) fn new(inner: Arc<dyn ObjectStore>, tally: Arc<PathTally>) -> Self {
        Self { inner, tally }
    }
}

impl fmt::Display for TallyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TallyStore({})", self.inner)
    }
}

#[async_trait]
impl ObjectStore for TallyStore {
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
        let result = self.inner.get_opts(location, options).await?;
        self.tally.add(
            location,
            result.range.end.saturating_sub(result.range.start),
        );
        Ok(result)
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

    #[tokio::test]
    async fn requests_and_bytes_are_counted_by_key() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let (a, b) = (
            Path::from("docs/segments/s1/data.bin"),
            Path::from("docs/wal/1.json"),
        );
        inner.put(&a, vec![0u8; 100].into()).await.unwrap();
        inner.put(&b, vec![0u8; 10].into()).await.unwrap();
        let tally = Arc::new(PathTally::default());
        let store = TallyStore::new(inner, Arc::clone(&tally));
        store.get_range(&a, 0..40).await.unwrap();
        store
            .get_opts(
                &a,
                GetOptions {
                    range: Some(GetRange::Bounded(40..100)),
                    ..GetOptions::default()
                },
            )
            .await
            .unwrap();
        store.get(&b).await.unwrap();
        store.put(&b, vec![1u8; 3].into()).await.unwrap();
        assert_eq!(tally.under("docs/segments/"), (2, 100));
        assert_eq!(tally.under("docs/wal/"), (1, 10));
        assert_eq!(tally.of(&SourceLabel::Exhaustive, "docs"), (3, 110));
    }

    #[tokio::test]
    async fn reset_forgets_earlier_reads() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let a = Path::from("docs/segments/s1/data.bin");
        inner.put(&a, vec![0u8; 10].into()).await.unwrap();
        let tally = Arc::new(PathTally::default());
        let store = TallyStore::new(inner, Arc::clone(&tally));
        store.get(&a).await.unwrap();
        tally.reset();
        store.get_range(&a, 0..4).await.unwrap();
        assert_eq!(tally.under("docs/"), (1, 4));
    }
}
