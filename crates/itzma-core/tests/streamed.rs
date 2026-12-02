//! Streamed segment uploads: a segment over the handle's
//! `stream_above` goes up in parts to a staging key and is copied to its key
//! with put-if-absent. The thresholds here are tiny so every test streams.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::faulty::{Fault, FaultyStore, PutKind};
use common::{Lcg, assert_consistent, assert_untouched, cas_backends, doc, schema};
use futures::TryStreamExt;
use itzma_core::inspect;
use itzma_core::{Compaction, CompactionOptions, GcOptions, Metric, Namespace, UploadOptions};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};

const DIM: usize = 8;
const MERGE: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};
const FOLD: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};
const NOW: GcOptions = GcOptions {
    min_age: Duration::ZERO,
    dry_run: false,
    fence_wal: false,
};

/// Every segment streams, in one part (S3 takes a last part of any size;
/// cutting into many parts is `put.rs`'s unit tests').
fn tiny() -> UploadOptions {
    UploadOptions::default().stream_above(1024)
}

async fn load(ns: &Namespace, batch: usize, rows: usize, seed: u64) {
    let mut rng = Lcg(seed);
    let docs = (0..rows)
        .map(|i| doc(&format!("b{batch}-{i:05}"), &rng.vector(DIM)))
        .collect();
    ns.upsert(docs).await.unwrap();
}

/// Every object under `segments/` whose name is a staging object's.
async fn staging(store: &dyn ObjectStore) -> Vec<String> {
    let prefix = Path::from("docs/segments");
    store
        .list(Some(&prefix))
        .map_ok(|m| m.location.to_string())
        .try_filter(|p| futures::future::ready(p.contains("/staging-")))
        .try_collect()
        .await
        .unwrap()
}

/// Folds and merges through the staged copy write the bytes single PUTs
/// write: `assert_consistent` rebuilds every live segment from its WAL range
/// and compares, and no staging object is left.
#[tokio::test]
async fn folds_and_merges_stream_the_bytes_a_put_writes() {
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", schema(DIM, Metric::L2))
            .await
            .unwrap()
            .with_upload_options(tiny())
            .unwrap();
        for batch in 0..3 {
            load(&ns, batch, 200, batch as u64).await;
            assert!(matches!(
                ns.compact(&FOLD).await.unwrap(),
                Compaction::Published { .. }
            ));
        }
        load(&ns, 3, 200, 9).await;
        assert!(matches!(
            ns.compact(&MERGE).await.unwrap(),
            Compaction::Published {
                merged_segments: 3,
                ..
            }
        ));
        assert_consistent(b.store.clone(), DIM, Metric::L2).await;
        assert_eq!(staging(&*b.store).await, Vec::<String>::new(), "{}", b.name);
    }
}

/// A merge whose output is expected over `stream_above` spills its sections
/// to files as they fill, writes the same bytes, and leaves no file behind.
#[tokio::test]
async fn a_large_merge_spills_and_leaves_no_file() {
    let store: Arc<dyn ObjectStore> = common::memory();
    let dir = tempfile::tempdir().unwrap();
    let options = UploadOptions::default()
        .stream_above(1024 * 1024)
        .spill_dir(Some(dir.path().to_owned()));
    let dim = 128;
    let ns = Namespace::create(store.clone(), "docs", schema(dim, Metric::L2))
        .await
        .unwrap()
        .with_upload_options(options)
        .unwrap();
    let mut rng = Lcg(5);
    for batch in 0..3 {
        let docs = (0..7000)
            .map(|i| doc(&format!("b{batch}-{i:05}"), &rng.vector(dim)))
            .collect();
        ns.upsert(docs).await.unwrap();
        ns.compact(&FOLD).await.unwrap();
    }
    assert!(matches!(
        ns.compact(&MERGE).await.unwrap(),
        Compaction::Published {
            merged_segments: 3,
            ..
        }
    ));
    assert_consistent(store.clone(), dim, Metric::L2).await;
    let left: Vec<_> = std::fs::read_dir(dir.path())
        .map(|d| d.flatten().collect())
        .unwrap_or_default();
    assert!(left.is_empty(), "{left:?}");
    assert_eq!(staging(&*store).await, Vec::<String>::new());
}

/// A rerun after a publish that failed finds its segment at the key and
/// reuses it after the byte compare, through the staged path too.
#[tokio::test]
async fn a_rerun_reuses_its_streamed_segment() {
    let store = FaultyStore::new(Arc::new(InMemory::new()));
    let dyn_store: Arc<dyn ObjectStore> = store.clone();
    let ns = Namespace::create(dyn_store.clone(), "docs", schema(DIM, Metric::L2))
        .await
        .unwrap()
        .with_upload_options(tiny())
        .unwrap();
    load(&ns, 0, 300, 1).await;
    store.fail_puts(
        "manifest/current.json",
        PutKind::Update,
        Fault::Generic,
        Some(1),
    );
    ns.compact(&FOLD).await.unwrap_err();
    assert!(matches!(
        ns.compact(&FOLD).await.unwrap(),
        Compaction::Published { .. }
    ));
    assert_consistent(dyn_store.clone(), DIM, Metric::L2).await;
    assert_eq!(staging(&*dyn_store).await, Vec::<String>::new());
}

/// Two compactors on one range: the second publishes while the first sits
/// between its staged upload and its copy. The first's copy then finds the
/// segment at the key, compares it equal, and its publish declines.
#[tokio::test]
async fn two_compactors_on_one_range_agree() {
    let store = FaultyStore::new(Arc::new(InMemory::new()));
    let dyn_store: Arc<dyn ObjectStore> = store.clone();
    let first = Namespace::create(dyn_store.clone(), "docs", schema(DIM, Metric::L2))
        .await
        .unwrap()
        .with_upload_options(tiny())
        .unwrap();
    load(&first, 0, 300, 2).await;
    let second = Namespace::open(dyn_store.clone(), "docs")
        .await
        .unwrap()
        .with_upload_options(tiny())
        .unwrap();
    store.before_put("data.bin", async move {
        assert!(matches!(
            second.compact(&FOLD).await.unwrap(),
            Compaction::Published { .. }
        ));
    });
    assert_eq!(first.compact(&FOLD).await.unwrap(), Compaction::Superseded);
    let (m, _) = itzma_core::manifest::load(&*dyn_store, "docs")
        .await
        .unwrap();
    assert_eq!(m.live_segments.len(), 1);
    assert_consistent(dyn_store.clone(), DIM, Metric::L2).await;
    assert_eq!(staging(&*dyn_store).await, Vec::<String>::new());
}

/// A fault at every operation of a streamed fold and merge, as an error and
/// as a lost acknowledgement, then a fresh handle reruns: the store stays
/// consistent, nothing that was there changes, and `gc` leaves no staging
/// object once it is old enough.
#[tokio::test]
async fn a_fault_at_every_operation_of_a_streamed_compaction_converges() {
    async fn setup(store: Arc<dyn ObjectStore>) -> Namespace {
        let ns = Namespace::create(store, "docs", schema(DIM, Metric::L2))
            .await
            .unwrap()
            .with_upload_options(tiny())
            .unwrap();
        for batch in 0..2 {
            load(&ns, batch, 150, batch as u64).await;
            ns.compact(&FOLD).await.unwrap();
        }
        load(&ns, 2, 150, 7).await;
        ns
    }
    let probe = FaultyStore::new(Arc::new(InMemory::new()));
    let probe_ns = setup(probe.clone()).await;
    probe.reset_ops();
    probe_ns.compact(&MERGE).await.unwrap();
    let total = probe.ops();
    assert!(total > 0);

    for fault in [Fault::Generic, Fault::LostAck] {
        for n in 0..total {
            eprintln!("{fault:?} at operation {n} of {total}");
            let store = FaultyStore::new(Arc::new(InMemory::new()));
            let dyn_store: Arc<dyn ObjectStore> = store.clone();
            let ns = setup(dyn_store.clone()).await;
            let before = common::snapshot(&*store).await;
            store.fail_nth_op(n, fault);
            let _ = ns.compact(&MERGE).await;
            store.clear();
            drop(ns);
            assert_consistent(dyn_store.clone(), DIM, Metric::L2).await;
            assert_untouched(&*store, &before).await;

            let resumed = Namespace::open(dyn_store.clone(), "docs")
                .await
                .unwrap()
                .with_upload_options(tiny())
                .unwrap();
            resumed.compact(&MERGE).await.unwrap();
            resumed.gc(&NOW).await.unwrap();
            assert_consistent(dyn_store.clone(), DIM, Metric::L2).await;
            assert_eq!(staging(&*dyn_store).await, Vec::<String>::new());
        }
    }
}

/// A staging object a stopped write left in a live segment's directory is
/// shown by `inspect` without a problem, kept by `gc` while young, and
/// deleted once old enough; the segment beside it is never touched.
#[tokio::test]
async fn gc_ages_and_deletes_a_staging_object_and_keeps_the_segment() {
    let store: Arc<dyn ObjectStore> = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema(DIM, Metric::L2))
        .await
        .unwrap();
    load(&ns, 0, 50, 3).await;
    ns.compact(&FOLD).await.unwrap();
    let (m, _) = itzma_core::manifest::load(&*store, "docs").await.unwrap();
    let id = &m.live_segments[0];
    let leftover = Path::from(format!("docs/segments/{id}/staging-1-2-3.bin"));
    store.put(&leftover, vec![7u8; 100].into()).await.unwrap();

    let report = inspect::report(&*store, "docs").await.unwrap();
    assert!(report.problems.is_empty(), "{:?}", report.problems);
    assert_eq!(report.segments[0].staging_objects, 1);

    let young = ns
        .gc(&GcOptions {
            min_age: Duration::from_secs(3600),
            ..NOW
        })
        .await
        .unwrap();
    assert_eq!((young.staging_deleted, young.staging_too_young), (0, 1));
    let collected = ns.gc(&NOW).await.unwrap();
    assert_eq!(collected.staging_deleted, 1);
    assert_eq!(collected.bytes_freed, 100);
    assert!(store.head(&leftover).await.is_err());
    assert_consistent(store.clone(), DIM, Metric::L2).await;
}

#[test]
fn a_zero_part_size_is_refused_by_the_handle() {
    let store: Arc<dyn ObjectStore> = common::memory();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let ns = rt
        .block_on(Namespace::create(store, "docs", schema(DIM, Metric::L2)))
        .unwrap();
    assert!(
        ns.with_upload_options(UploadOptions::default().part_size(0))
            .is_err()
    );
}

/// A fresh staging object beside a live segment does not make that segment
/// look new: the dead segments it replaced are collected once they and the
/// live `data.bin` are `min_age` old, while the staging object waits.
#[tokio::test]
async fn a_staging_object_does_not_delay_collecting_what_its_segment_replaced() {
    let store: Arc<dyn ObjectStore> = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema(DIM, Metric::L2))
        .await
        .unwrap();
    for batch in 0..2 {
        load(&ns, batch, 50, batch as u64).await;
        ns.compact(&FOLD).await.unwrap();
    }
    ns.compact(&MERGE).await.unwrap();
    let min_age = Duration::from_secs(2);
    tokio::time::sleep(min_age + Duration::from_secs(1)).await;
    let (m, _) = itzma_core::manifest::load(&*store, "docs").await.unwrap();
    let leftover = Path::from(format!(
        "docs/segments/{}/staging-9-9-9.bin",
        m.live_segments[0]
    ));
    store.put(&leftover, vec![1u8; 10].into()).await.unwrap();

    let report = ns.gc(&GcOptions { min_age, ..NOW }).await.unwrap();
    assert_eq!(report.segments_deleted, 2, "{report:?}");
    assert_eq!(report.staging_too_young, 1);
}
