//! A merge holds about one output segment and a read-ahead window per input,
//! not several copies of its input. A file of its own: the counting
//! allocator sees every allocation in the binary, so no other test may run
//! beside this one.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use itzma_core::{Compaction, CompactionOptions, Document, Metric, Namespace, Schema};
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Counts the bytes allocated right now and the most ever at once.
struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = NOW.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        NOW.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const DIM: usize = 128;
const SEGMENTS: usize = 8;
const ROWS: usize = 12_500;
const MIB: usize = 1024 * 1024;
/// `compaction::merge::MERGE_WINDOW`, which is crate-private.
const WINDOW: usize = 8 * MIB;

/// xorshift64, so the data is the same on every run.
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

/// `InMemory`, except that staging objects live on local disk:
/// `InMemory` assembles a multipart upload in memory, which would count the
/// store's copy of the staging object as the merge's. A copy from staging
/// reads the file and puts the object, the output's one copy in memory.
#[derive(Debug)]
struct DiskStaging {
    memory: InMemory,
    disk: LocalFileSystem,
    disk_root: std::path::PathBuf,
}

fn is_staging(path: &Path) -> bool {
    path.as_ref().contains("/staging-")
}

impl std::fmt::Display for DiskStaging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DiskStaging")
    }
}

#[async_trait]
impl ObjectStore for DiskStaging {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.memory.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        if is_staging(location) {
            self.disk.put_multipart_opts(location, opts).await
        } else {
            self.memory.put_multipart_opts(location, opts).await
        }
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        if is_staging(location) {
            self.disk.get_opts(location, options).await
        } else {
            self.memory.get_opts(location, options).await
        }
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let (memory, disk) = (self.memory.clone(), self.disk_clone());
        locations
            .then(move |path| {
                let (memory, disk) = (memory.clone(), disk.clone());
                async move {
                    let path = path?;
                    if is_staging(&path) {
                        disk.delete(&path).await?;
                    } else {
                        memory.delete(&path).await?;
                    }
                    Ok(path)
                }
            })
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.memory.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.memory.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        if !is_staging(from) {
            return self.memory.copy_opts(from, to, options).await;
        }
        let bytes = self.disk.get(from).await?.bytes().await?;
        let mode = match options.mode {
            object_store::CopyMode::Create => PutMode::Create,
            object_store::CopyMode::Overwrite => PutMode::Overwrite,
        };
        self.memory
            .put_opts(to, bytes.into(), mode.into())
            .await
            .map(|_| ())
    }
}

impl DiskStaging {
    fn disk_clone(&self) -> Arc<LocalFileSystem> {
        Arc::new(LocalFileSystem::new_with_prefix(self.disk_root.clone()).expect("disk"))
    }
}

/// What a merge wrote, and how much it held beyond that.
struct Peak {
    /// `data.bin`'s size.
    output: usize,
    /// `payload.bin`'s size, 0 when the rows had no payloads.
    payload: usize,
    /// Bytes the merge held beyond what it wrote.
    held: usize,
}

/// The output's size and how much the merge held beyond it. With
/// `payload_bytes` above zero every row carries that many incompressible
/// payload bytes.
async fn merge_peak(upload: itzma_core::UploadOptions, payload_bytes: usize) -> Peak {
    let disk = tempfile::tempdir().unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(DiskStaging {
        memory: InMemory::new(),
        disk: LocalFileSystem::new_with_prefix(disk.path()).unwrap(),
        disk_root: disk.path().to_owned(),
    });
    let ns = Namespace::create(store.clone(), "docs", Schema::new(DIM, Metric::L2))
        .await
        .unwrap()
        .with_upload_options(upload)
        .unwrap();
    let fold = CompactionOptions {
        max_segments: SEGMENTS + 1,
        ..CompactionOptions::default()
    };
    let mut rng = Rng(0x5eed_0037);
    for s in 0..SEGMENTS {
        let docs = (0..ROWS)
            .map(|i| Document {
                id: format!("s{s}-{i:05}"),
                vector: (0..DIM).map(|_| rng.next_f32()).collect(),
                attrs: None,
                sparse: None,
                payload: (payload_bytes > 0).then(|| {
                    (0..payload_bytes)
                        .map(|_| (rng.next_f32() * 256.0) as u8)
                        .collect::<Vec<u8>>()
                        .into()
                }),
                named: Default::default(),
            })
            .collect();
        ns.upsert(docs).await.unwrap();
        ns.compact(&fold).await.unwrap();
    }

    let before = NOW.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let merge = CompactionOptions {
        max_segments: 1,
        ..CompactionOptions::default()
    };
    let segments = match ns.compact(&merge).await.unwrap() {
        Compaction::Published { segments, .. } => segments,
        other => panic!("expected a merge, got {other:?}"),
    };
    let grew = PEAK.load(Ordering::SeqCst) - before;

    assert_eq!(segments.len(), 1);
    let path = itzma_core::segment::segment_path("docs", &segments[0]);
    let output = store.head(&path).await.unwrap().size as usize;
    let payload = match store
        .head(&itzma_core::payload::payload_path("docs", &segments[0]))
        .await
    {
        Ok(meta) => meta.size as usize,
        Err(_) => 0,
    };
    // The store keeps its own copy of the output, so the merge itself is
    // what grew beyond that.
    Peak {
        output,
        payload,
        held: grew.saturating_sub(output + payload),
    }
}

/// One test, both cases in turn: the allocator counts the whole binary.
#[tokio::test]
async fn a_merge_holds_about_one_output_segment_and_a_spilled_one_far_less() {
    let Peak { output, held, .. } = merge_peak(itzma_core::UploadOptions::default(), 0).await;
    eprintln!(
        "in memory: output {} MiB, merge held {} MiB",
        output / MIB,
        held / MIB
    );
    assert!(
        held < output + SEGMENTS * WINDOW + 16 * MIB,
        "the merge held {held} bytes for an output of {output}"
    );

    // Spilled and streamed: the sections go to files as they fill
    // and the upload reads them back a part at a time.
    let dir = tempfile::tempdir().unwrap();
    let streamed = itzma_core::UploadOptions::default()
        .stream_above(MIB as u64)
        .spill_dir(Some(dir.path().to_owned()));
    let Peak {
        output,
        held: spilled,
        ..
    } = merge_peak(streamed, 0).await;
    eprintln!(
        "spilled: output {} MiB, merge held {} MiB",
        output / MIB,
        spilled / MIB
    );
    // About half. The spilled case grew when `Document` gained its map of
    // named vectors, so the bound is three fifths.
    assert!(
        spilled < held * 3 / 5,
        "spilling held {spilled} bytes, in memory {held}"
    );

    payloads_stream_through_a_merge(held).await;
}

/// Payloads stream through a merge like the rest: window by window from each
/// input's `payload.bin`, so a merge of payload-heavy segments holds about
/// one more copy of the payloads (the output it is building) and a window per
/// input, not several. Run by the test above, after its own cases:
/// the allocator counts the whole binary, so this cannot be a test beside it.
async fn payloads_stream_through_a_merge(plain_held: usize) {
    // 256 random bytes a row: about 16 MB of payloads in all once ZSTD has
    // had its share.
    let heavy = merge_peak(itzma_core::UploadOptions::default(), 256).await;
    assert!(heavy.payload > 10 * MIB, "{} payload bytes", heavy.payload);
    eprintln!(
        "payloads {} MiB: merge held {} MiB, {} MiB without",
        heavy.payload / MIB,
        heavy.held / MIB,
        plain_held / MIB
    );
    assert!(
        heavy.held < plain_held + heavy.payload + heavy.payload / 4 + 8 * MIB,
        "held {} bytes with {} bytes of payloads, {} without",
        heavy.held,
        heavy.payload,
        plain_held
    );
}
