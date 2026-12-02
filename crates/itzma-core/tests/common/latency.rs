//! A store wrapper that waits a fixed time before every read and listing, a
//! stand-in for an object store's time to first byte. `InMemory` and MinIO on
//! localhost answer at once, which hides what a request costs on S3.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
};

#[derive(Debug)]
pub struct Latency {
    inner: Arc<dyn ObjectStore>,
    delay: Duration,
    /// With [`jittered`](Self::jittered), the state of the generator that
    /// picks each read's wait.
    jitter: Option<AtomicU64>,
}

impl Latency {
    /// `inner` with `delay` added before each read and each listing.
    pub fn new(inner: Arc<dyn ObjectStore>, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            inner,
            delay,
            jitter: None,
        })
    }

    /// `inner` with a pseudo-random wait of up to `max` before each read, so
    /// concurrent reads finish in a different order from run to run, the way
    /// requests to a real store do.
    pub fn jittered(inner: Arc<dyn ObjectStore>, max: Duration, seed: u64) -> Arc<Self> {
        Arc::new(Self {
            inner,
            delay: max,
            jitter: Some(AtomicU64::new(seed)),
        })
    }

    /// The wait before the next read.
    fn read_delay(&self) -> Duration {
        let Some(state) = &self.jitter else {
            return self.delay;
        };
        let next = state
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
            .wrapping_mul(6_364_136_223_846_793_005);
        let micros = self.delay.as_micros().max(1) as u64;
        Duration::from_micros((next >> 33) % micros)
    }

    fn delayed<T: Send + 'static>(
        &self,
        listing: BoxStream<'static, Result<T>>,
    ) -> BoxStream<'static, Result<T>> {
        let delay = self.delay;
        stream::once(tokio::time::sleep(delay))
            .filter_map(|()| async { None })
            .chain(listing)
            .boxed()
    }
}

impl fmt::Display for Latency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Latency({:?}, {})", self.delay, self.inner)
    }
}

#[async_trait]
impl ObjectStore for Latency {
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
        tokio::time::sleep(self.read_delay()).await;
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.delayed(self.inner.list(prefix))
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        self.delayed(self.inner.list_with_offset(prefix, offset))
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        tokio::time::sleep(self.delay).await;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}
