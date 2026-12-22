//! `Namespace::scan`: the rows equal a naive replay of the WAL at
//! every stage a namespace goes through, batch by batch.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use common::{Lcg, cas_backends, doc};
use futures::TryStreamExt;
use itzma_core::scan::{AttrColumns, Columns, ScanOptions};
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Compare, Document, FilterOptions, ItzmaError, Metric,
    Namespace, Predicate, Schema,
};
use object_store::{ObjectStore, ObjectStoreExt};
use serde_json::{Value, json};

const DIM: usize = 2;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 8,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 2,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};

fn typed() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("active", AttrType::Bool)
            .field("price", AttrType::Number)
            .field("name", AttrType::Text)
            .field("tags", AttrType::TextSet),
    )
}

fn item(id: &str, attrs: Value) -> Document {
    let mut d = doc(id, &[1.0, 1.0]);
    d.attrs = Some(attrs);
    d
}

fn price_under_20() -> (Predicate, fn(&Document) -> bool) {
    (Predicate::number("price", Compare::Lt, 20.0), |d| {
        d.attrs
            .as_ref()
            .and_then(|a| a["price"].as_f64())
            .is_some_and(|p| p < 20.0)
    })
}

fn batch(lcg: &mut Lcg, from: usize, count: usize) -> Vec<Document> {
    (from..from + count)
        .map(|n| {
            let mut attrs = json!({
                "price": lcg.below(40) as f64,
                "active": lcg.below(2) == 0,
                "name": format!("n{}", lcg.below(5)),
            });
            if lcg.below(3) > 0 {
                let tags: Vec<&str> = ["red", "blue"][..1 + lcg.below(2) as usize].to_vec();
                attrs["tags"] = json!(tags);
            }
            item(&format!("d{n:05}"), attrs)
        })
        .collect()
}

type Rows = Vec<(String, Option<Value>)>;

/// Every row of a scan, checking the shape of each batch on the way.
async fn scan_all(ns: &Namespace, options: ScanOptions) -> Rows {
    let batch_rows = options.batch_rows;
    let mut stream = ns.scan(options).expect("scan");
    let mut rows = Vec::new();
    while let Some(batch) = stream.try_next().await.expect("batch") {
        assert!(!batch.ids.is_empty(), "no empty batch");
        assert!(batch.ids.len() <= batch_rows);
        assert_eq!(Some(&batch.last_id), batch.ids.last());
        let attrs = batch.attrs.expect("attributes asked for");
        assert_eq!(attrs.len(), batch.ids.len());
        rows.extend(batch.ids.into_iter().zip(attrs));
    }
    assert!(
        rows.windows(2).all(|w| w[0].0 < w[1].0),
        "ids strictly ascending"
    );
    rows
}

fn rows_of<'a>(docs: impl Iterator<Item = &'a Document>) -> Rows {
    docs.map(|d| (d.id.clone(), d.attrs.clone())).collect()
}

async fn check_stage(ns: &Namespace, store: &Arc<dyn ObjectStore>, stage: &str) {
    let docs = common::assert_consistent(store.clone(), DIM, Metric::L2).await;
    let (filter, matches) = price_under_20();
    for batch_rows in [1, 7, 256, 8_192] {
        let options = ScanOptions::default().batch_rows(batch_rows);
        assert_eq!(
            scan_all(ns, options.clone()).await,
            rows_of(docs.iter()),
            "{stage}, {batch_rows} a batch"
        );
        assert_eq!(
            scan_all(ns, options.filter(filter.clone())).await,
            rows_of(docs.iter().filter(|d| matches(d))),
            "{stage}, filtered, {batch_rows} a batch"
        );
    }
}

/// With `raise_to_3`, the namespace moves to segment format 3
/// after its first fold, so a scan reads version 2 and 3 segments together.
async fn scan_stages(raise_to_3: bool) {
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", typed())
            .await
            .unwrap();
        let mut lcg = Lcg(7);

        check_stage(&ns, &b.store, "empty").await;
        ns.upsert(batch(&mut lcg, 0, 300)).await.unwrap();
        check_stage(&ns, &b.store, "tail only").await;
        ns.compact(&ROOMY).await.unwrap();
        check_stage(&ns, &b.store, "folded").await;
        if raise_to_3 {
            ns.upgrade_segment_format(3).await.unwrap();
        }
        ns.upsert(batch(&mut lcg, 300, 300)).await.unwrap();
        check_stage(&ns, &b.store, "folded plus tail").await;
        ns.compact(&ROOMY).await.unwrap();
        check_stage(&ns, &b.store, "two segments").await;
        ns.upsert(batch(&mut lcg, 100, 200)).await.unwrap();
        ns.delete(
            (0..300)
                .step_by(3)
                .map(|n| format!("d{n:05}"))
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
        check_stage(&ns, &b.store, "shadowing tail").await;
        ns.compact(&TIGHT).await.unwrap();
        check_stage(&ns, &b.store, "three segments").await;
        ns.compact(&TIGHT).await.unwrap();
        check_stage(&ns, &b.store, "merged").await;
        if raise_to_3 {
            let versions = common::live_segment_versions(&*b.store).await;
            assert!(versions.contains(&3), "{versions:?}");
        }
    }
}

#[tokio::test]
async fn equals_a_naive_replay_at_every_stage() {
    scan_stages(false).await;
}

#[tokio::test]
async fn equals_a_naive_replay_at_every_stage_across_versions_2_and_3() {
    scan_stages(true).await;
}

#[tokio::test]
async fn filter_pages_equal_the_scan() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", typed())
        .await
        .unwrap();
    let mut lcg = Lcg(3);
    ns.upsert(batch(&mut lcg, 0, 400)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.upsert(batch(&mut lcg, 200, 400)).await.unwrap();
    ns.delete(vec!["d00010".to_string(), "d00500".to_string()])
        .await
        .unwrap();
    let (filter, _) = price_under_20();
    let mut paged: Rows = Vec::new();
    let mut after: Option<String> = None;
    loop {
        let mut options = FilterOptions::default().limit(100);
        if let Some(a) = &after {
            options = options.after(a.clone());
        }
        let page = ns.filter(&filter, &options).await.unwrap();
        paged.extend(page.rows.into_iter().map(|r| (r.id, r.attrs)));
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    let scanned = scan_all(&ns, ScanOptions::default().filter(filter)).await;
    assert_eq!(scanned, paged);
}

#[tokio::test]
async fn an_empty_namespace_yields_no_batch_and_stays_ended() {
    let ns = Namespace::create(common::memory(), "docs", typed())
        .await
        .unwrap();
    let mut stream = ns.scan(ScanOptions::default()).unwrap();
    assert!(stream.try_next().await.unwrap().is_none());
    assert!(stream.try_next().await.unwrap().is_none());
}

#[tokio::test]
async fn fields_projection_keeps_only_named_keys_and_tolerates_missing_ones() {
    let ns = Namespace::create(common::memory(), "docs", typed())
        .await
        .unwrap();
    ns.upsert(vec![
        item("a", json!({ "price": 3.0, "name": "x" })),
        item("b", json!({ "name": "y" })),
        doc("c", &[0.0, 0.0]),
    ])
    .await
    .unwrap();
    for fold in [false, true] {
        if fold {
            ns.compact(&ROOMY).await.unwrap();
        }
        let only_price = ScanOptions::default()
            .columns(Columns::default().attrs(AttrColumns::Fields(vec!["price".into()])));
        assert_eq!(
            scan_all(&ns, only_price).await,
            vec![
                ("a".to_string(), Some(json!({ "price": 3.0 }))),
                ("b".to_string(), Some(json!({}))),
                ("c".to_string(), None),
            ],
            "folded: {fold}"
        );
        let mut stream = ns
            .scan(ScanOptions::default().columns(Columns::default().attrs(AttrColumns::None)))
            .unwrap();
        let batch = stream.try_next().await.unwrap().expect("one batch");
        assert_eq!(batch.ids, ["a", "b", "c"]);
        assert!(batch.attrs.is_none(), "folded: {fold}");
    }
}

#[tokio::test]
async fn after_inside_a_block_with_multibyte_ids() {
    let ns = Namespace::create(common::memory(), "docs", typed())
        .await
        .unwrap();
    let mut docs: Vec<Document> = (0..600)
        .map(|n| doc(&format!("d{n:05}"), &[0.0, 0.0]))
        .collect();
    for id in ["é1", "é2", "z"] {
        docs.push(doc(id, &[0.0, 0.0]));
    }
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();

    let ids = |rows: Rows| rows.into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    let from = ids(scan_all(&ns, ScanOptions::default().after("d00300")).await);
    assert_eq!(from.first().map(String::as_str), Some("d00301"));
    assert_eq!(from.len(), 299 + 3);
    // Byte order: "z" (0x7a) sorts before "é" (0xc3 0xa9).
    let past_z = ids(scan_all(&ns, ScanOptions::default().after("z")).await);
    assert_eq!(past_z, ["é1", "é2"]);
    let past_all = ids(scan_all(&ns, ScanOptions::default().after("é2")).await);
    assert!(past_all.is_empty());
}

#[tokio::test]
async fn limit_edges() {
    let ns = Namespace::create(common::memory(), "docs", typed())
        .await
        .unwrap();
    ns.upsert(batch(&mut Lcg(5), 0, 300)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();

    let sizes = |options: ScanOptions| {
        let ns = &ns;
        async move {
            let stream = ns.scan(options).unwrap();
            let batches: Vec<_> = stream.try_collect().await.unwrap();
            batches.iter().map(|b| b.ids.len()).collect::<Vec<_>>()
        }
    };
    assert_eq!(
        sizes(ScanOptions::default().limit(u64::MAX)).await,
        [300],
        "a limit past the end"
    );
    assert_eq!(
        sizes(ScanOptions::default().limit(5).batch_rows(100)).await,
        [5]
    );
    assert_eq!(
        sizes(ScanOptions::default().limit(256).batch_rows(100)).await,
        [100, 100, 56]
    );
    assert_eq!(
        sizes(ScanOptions::default().limit(0)).await,
        Vec::<usize>::new()
    );
    assert_eq!(
        sizes(ScanOptions::default().batch_rows(100)).await,
        [100, 100, 100]
    );
}

#[tokio::test]
async fn refused_before_any_storage_call() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", typed())
        .await
        .unwrap();
    store.reset();
    let refusals = [
        ScanOptions::default().batch_rows(0),
        ScanOptions::default().batch_rows(itzma_core::scan::MAX_SCAN_BATCH_ROWS + 1),
        ScanOptions::default().filter(Predicate::number("nope", Compare::Lt, 1.0)),
        ScanOptions::default()
            .columns(Columns::default().attrs(AttrColumns::Fields(vec!["nope".into()]))),
    ];
    let errors: Vec<ItzmaError> = refusals
        .into_iter()
        .map(|options| ns.scan(options).expect_err("refused"))
        .collect();
    assert!(
        matches!(errors[0], ItzmaError::InvalidQuery(_)),
        "{:?}",
        errors[0]
    );
    assert!(
        matches!(errors[1], ItzmaError::InvalidQuery(_)),
        "{:?}",
        errors[1]
    );
    assert!(
        matches!(errors[2], ItzmaError::UnknownAttr { .. }),
        "{:?}",
        errors[2]
    );
    assert!(
        matches!(errors[3], ItzmaError::UnknownAttr { .. }),
        "{:?}",
        errors[3]
    );
    assert_eq!((store.requests(), store.lists()), (0, 0));
}

#[tokio::test]
async fn the_stream_runs_on_a_spawned_task() {
    let ns = Namespace::create(common::memory(), "docs", typed())
        .await
        .unwrap();
    ns.upsert(batch(&mut Lcg(1), 0, 50)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let stream = ns.scan(ScanOptions::default().batch_rows(16)).unwrap();
    let batches: Vec<_> = tokio::spawn(async move { stream.try_collect::<Vec<_>>().await })
        .await
        .unwrap()
        .unwrap();
    assert_eq!(batches.iter().map(|b| b.ids.len()).sum::<usize>(), 50);
}

/// A document with its own vector, attributes, and a sparse vector on every
/// third one.
fn full_doc(lcg: &mut Lcg, n: usize) -> Document {
    let mut d = item(
        &format!("d{n:05}"),
        json!({ "price": lcg.below(40) as f64, "name": format!("n{n}") }),
    );
    d.vector = lcg.vector(DIM);
    if n.is_multiple_of(3) {
        d.sparse = Some(vec![(n as u32, 1.5), (n as u32 + 7, -0.25)]);
    }
    d
}

/// Every row of a scan with every column: (id, vector, attrs, sparse).
async fn scan_full(
    ns: &Namespace,
    options: ScanOptions,
) -> Vec<(
    String,
    Vec<f32>,
    Option<Value>,
    Option<itzma_core::SparseVector>,
)> {
    let mut stream = ns.scan(options).expect("scan");
    let mut rows = Vec::new();
    while let Some(batch) = stream.try_next().await.expect("batch") {
        let vectors = batch.vectors.expect("vectors asked for");
        let attrs = batch.attrs.expect("attributes asked for");
        let sparse = batch.sparse.expect("sparse asked for");
        assert_eq!(vectors.rows(), batch.ids.len());
        assert_eq!(vectors.dim(), DIM);
        for (i, ((id, attrs), sparse)) in batch.ids.into_iter().zip(attrs).zip(sparse).enumerate() {
            rows.push((id, vectors.row(i).to_vec(), attrs, sparse));
        }
    }
    rows
}

/// Set the manifest's `segment_format` by hand, as a build from before
/// version 2 segments would have left it.
#[tokio::test]
async fn vectors_and_sparse_equal_the_replay_at_every_stage() {
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", typed())
            .await
            .unwrap();
        let mut lcg = Lcg(11);
        let check = |stage: &'static str| {
            let ns = &ns;
            let store = b.store.clone();
            async move {
                let docs = common::assert_consistent(store, DIM, Metric::L2).await;
                let want: Vec<_> = docs
                    .iter()
                    .map(|d| {
                        (
                            d.id.clone(),
                            d.vector.clone(),
                            d.attrs.clone(),
                            d.sparse.clone(),
                        )
                    })
                    .collect();
                for batch_rows in [5, 300] {
                    let got = scan_full(ns, ScanOptions::default().batch_rows(batch_rows)).await;
                    assert_eq!(got, want, "{stage}, {batch_rows} a batch");
                }
            }
        };

        ns.upsert((0..300).map(|n| full_doc(&mut lcg, n)).collect())
            .await
            .unwrap();
        check("tail only").await;
        ns.compact(&ROOMY).await.unwrap();
        check("a version 2 segment").await;
        ns.upsert((200..500).map(|n| full_doc(&mut lcg, n)).collect())
            .await
            .unwrap();
        ns.compact(&ROOMY).await.unwrap();
        check("two version 2 segments").await;
        ns.upsert((450..700).map(|n| full_doc(&mut lcg, n)).collect())
            .await
            .unwrap();
        ns.delete(vec!["d00460".to_string(), "d00010".to_string()])
            .await
            .unwrap();
        check("two segments and a shadowing tail").await;
        ns.compact(&TIGHT).await.unwrap();
        ns.compact(&TIGHT).await.unwrap();
        check("merged").await;
    }
}

/// A store whose only object of interest is one version 2 segment of
/// `count` documents with sparse vectors, and the size of its `data.bin`.
async fn one_segment(count: usize, cheap: usize) -> (Arc<CountingStore>, Namespace, u64) {
    use object_store::ObjectStoreExt;
    let store = Arc::new(CountingStore::default());
    // `local()` reads exactly what is asked, so the byte counts below are
    // about what the scan reads, not how the planner rounds it.
    let ns = Namespace::create(store.clone(), "docs", typed())
        .await
        .unwrap()
        .with_fetch_policy(itzma_core::FetchPolicy::local());
    let mut lcg = Lcg(2);
    let docs = (0..count)
        .map(|n| {
            let mut d = full_doc(&mut lcg, n);
            d.attrs = Some(json!({ "price": if n < cheap { 1.0 } else { 99.0 } }));
            d
        })
        .collect();
    ns.upsert(docs).await.unwrap();
    let folded = ns.compact(&ROOMY).await.unwrap();
    let itzma_core::Compaction::Published { segments, .. } = folded else {
        panic!("expected a fold, got {folded:?}");
    };
    let data = itzma_core::segment::segment_path("docs", &segments[0]);
    let size = store.head(&data).await.unwrap().size;
    (store, ns, size)
}

/// Bytes a scan with `options` reads, and how many rows it returned.
async fn bytes_of_scan(
    store: &CountingStore,
    ns: &Namespace,
    options: ScanOptions,
) -> (u64, usize) {
    store.reset();
    let batches: Vec<_> = ns.scan(options).unwrap().try_collect().await.unwrap();
    (store.bytes(), batches.iter().map(|b| b.ids.len()).sum())
}

#[tokio::test]
async fn an_ids_and_attrs_scan_fetches_no_vector_or_sparse_bytes() {
    let count = 2_000;
    let (store, ns, _) = one_segment(count, 0).await;
    let lean = Columns::default().vectors(false).sparse(false);
    let (without, rows) =
        bytes_of_scan(&store, &ns, ScanOptions::default().columns(lean.clone())).await;
    assert_eq!(rows, count);
    assert!(
        store.paths().iter().all(|p| !p.ends_with("sparse.bin")),
        "{:?}",
        store.paths()
    );
    let (with, _) = bytes_of_scan(
        &store,
        &ns,
        ScanOptions::default().columns(lean.vectors(true)),
    )
    .await;
    // Under `local()` every row's vector is fetched exactly once, and only
    // when asked for.
    assert_eq!(with - without, (count * DIM * 4) as u64);
}

#[tokio::test]
async fn a_filtered_out_row_costs_no_vector_fetch() {
    let count = 2_000;
    let (store, ns, _) = one_segment(count, 10).await;
    let cheap = ScanOptions::default().filter(Predicate::number("price", Compare::Lt, 20.0));
    let lean = Columns::default().vectors(false).sparse(false);
    let (without, rows) = bytes_of_scan(&store, &ns, cheap.clone().columns(lean.clone())).await;
    assert_eq!(rows, 10);
    let (with, _) = bytes_of_scan(&store, &ns, cheap.columns(lean.vectors(true))).await;
    assert_eq!(
        with - without,
        (10 * DIM * 4) as u64,
        "only the ten matches' vectors"
    );
}

const NOW: itzma_core::GcOptions = itzma_core::GcOptions {
    min_age: std::time::Duration::ZERO,
    dry_run: false,
    fence_wal: false,
};

/// `count` documents written and folded in `folds` equal parts.
async fn folded(ns: &Namespace, count: usize, folds: usize) {
    let mut lcg = Lcg(9);
    let per = count / folds;
    for f in 0..folds {
        ns.upsert(
            (f * per..(f + 1) * per)
                .map(|n| full_doc(&mut lcg, n))
                .collect(),
        )
        .await
        .unwrap();
        ns.compact(&itzma_core::CompactionOptions {
            max_segments: 64,
            ..ROOMY
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn a_merge_and_gc_between_polls_neither_repeats_nor_skips() {
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", typed())
            .await
            .unwrap();
        folded(&ns, 900, 3).await;
        let want: Vec<String> = common::assert_consistent(b.store.clone(), DIM, Metric::L2)
            .await
            .into_iter()
            .map(|d| d.id)
            .collect();

        let mut stream = ns.scan(ScanOptions::default().batch_rows(100)).unwrap();
        let first = stream.try_next().await.unwrap().expect("a first batch");
        let mut got = first.ids;

        // Another process merges the three segments and collects them.
        let other = Namespace::open(b.store.clone(), "docs").await.unwrap();
        assert!(matches!(
            other.compact(&TIGHT).await.unwrap(),
            itzma_core::Compaction::Published { .. }
        ));
        assert!(other.gc(&NOW).await.unwrap().segments_deleted > 0);

        while let Some(batch) = stream.try_next().await.unwrap() {
            got.extend(batch.ids);
        }
        assert_eq!(got, want);
    }
}

/// A scan over three segments whose second is deleted just before the scan
/// first reads it, while the manifest still names it.
async fn scan_with_a_lost_segment() -> itzma_core::scan::ScanStream {
    let inner = common::memory();
    let faulty = common::faulty::FaultyStore::new(inner.clone());
    let ns = Namespace::create(faulty.clone(), "docs", typed())
        .await
        .unwrap();
    folded(&ns, 300, 3).await;
    let (manifest, _) = itzma_core::manifest::load(&*inner, "docs").await.unwrap();
    let doomed = itzma_core::segment::segment_path("docs", &manifest.live_segments[1]);
    let store = inner.clone();
    let needle = doomed.to_string();
    faulty.before_get(&needle, async move {
        store.delete(&doomed).await.unwrap();
    });
    ns.scan(ScanOptions::default()).unwrap()
}

#[tokio::test]
async fn a_segment_deleted_under_an_unmoved_manifest_is_an_error() {
    let mut stream = scan_with_a_lost_segment().await;
    let err = stream.try_next().await.expect_err("the segment is gone");
    assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err:?}");
}

#[tokio::test]
async fn the_stream_ends_after_an_error() {
    let mut stream = scan_with_a_lost_segment().await;
    assert!(stream.try_next().await.is_err());
    assert!(stream.try_next().await.unwrap().is_none());
    assert!(stream.try_next().await.unwrap().is_none());
}

#[tokio::test]
async fn every_operation_faulted_is_an_error_or_the_right_rows() {
    use common::faulty::{Fault, FaultyStore};
    let store = FaultyStore::new(common::memory());
    let schema = Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .indexed_field("price", AttrType::Number)
            .field("name", AttrType::Text),
    );
    let ns = Namespace::create(store.clone(), "docs", schema)
        .await
        .unwrap();
    folded(&ns, 600, 2).await;
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();
    let mut lcg = Lcg(4);
    ns.upsert((550..650).map(|n| full_doc(&mut lcg, n)).collect())
        .await
        .unwrap();

    let options = ScanOptions::default()
        .batch_rows(50)
        .filter(Predicate::number("price", Compare::Lt, 20.0));
    let run = |options: ScanOptions| {
        let ns = &ns;
        async move {
            let stream = ns.scan(options)?;
            stream.try_collect::<Vec<_>>().await
        }
    };
    store.reset_ops();
    let clean = run(options.clone()).await.unwrap();
    let total_ops = store.ops();
    assert!(total_ops > 5, "{total_ops} operations");
    assert!(!clean.is_empty());

    // A scan never writes, so one namespace serves every fault.
    for fault in [Fault::Generic, Fault::LostAck] {
        for n in 0..total_ops {
            store.fail_nth_op(n, fault);
            if let Ok(batches) = run(options.clone()).await {
                assert_eq!(batches, clean, "{fault:?} at op {n} of {total_ops}");
            }
        }
    }
    store.clear();
    assert_eq!(run(options).await.unwrap(), clean);
}

#[tokio::test]
async fn a_namespace_bigger_than_the_budget_scans_and_one_big_batch_fails() {
    const WIDE: usize = 64;
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", Schema::new(WIDE, Metric::L2))
        .await
        .unwrap();
    let mut lcg = Lcg(8);
    for half in 0..2 {
        let docs = (half * 2_000..(half + 1) * 2_000)
            .map(|n| doc(&format!("d{n:05}"), &lcg.vector(WIDE)))
            .collect();
        ns.upsert(docs).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    // About 1.1 MB of segments, read in batches under a 512 KiB budget.
    let ns = ns.with_read_budget(512 << 10);
    let batches: Vec<_> = ns
        .scan(ScanOptions::default().batch_rows(256))
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(batches.iter().map(|b| b.ids.len()).sum::<usize>(), 4_000);

    let err = ns
        .scan(ScanOptions::default().batch_rows(4_000))
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .expect_err("one batch of every vector is over the budget");
    assert!(
        matches!(err, ItzmaError::ReadBudgetExceeded { .. }),
        "{err:?}"
    );
}

#[tokio::test]
async fn a_scan_reads_the_store_not_the_query_store() {
    let shared = object_store::memory::InMemory::new();
    let store = Arc::new(CountingStore::wrapping(shared.clone()));
    let query_store = Arc::new(CountingStore::wrapping(shared));
    let ns = Namespace::create(store.clone(), "docs", typed())
        .await
        .unwrap();
    ns.upsert(batch(&mut Lcg(6), 0, 300)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.upsert(batch(&mut Lcg(7), 300, 50)).await.unwrap();
    let ns = ns.with_cache(query_store.clone());
    store.reset();
    query_store.reset();
    assert_eq!(scan_all(&ns, ScanOptions::default()).await.len(), 350);
    assert_eq!(query_store.requests() + query_store.lists(), 0);
    assert!(store.requests() > 0);
}

/// Every row of each range's scan, in range order.
async fn scan_ranges(
    ns: &Namespace,
    ranges: &[itzma_core::scan::ScanRange],
) -> Vec<(
    String,
    Vec<f32>,
    Option<Value>,
    Option<itzma_core::SparseVector>,
)> {
    let mut rows = Vec::new();
    for range in ranges {
        rows.extend(scan_full(ns, ScanOptions::default().batch_rows(64).range(range)).await);
    }
    rows
}

#[tokio::test]
async fn ranges_cover_the_namespace_once_at_every_stage() {
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", typed())
            .await
            .unwrap();
        let mut lcg = Lcg(13);
        let check = |stage: &'static str| {
            let ns = &ns;
            async move {
                let whole = scan_full(ns, ScanOptions::default()).await;
                for n in [1, 2, 4, 7] {
                    let ranges = ns.scan_splits(n).await.unwrap();
                    assert!(!ranges.is_empty() && ranges.len() <= n, "{stage}, {n}");
                    assert_eq!(ranges.first().unwrap().after, None);
                    assert_eq!(ranges.last().unwrap().until, None);
                    assert_eq!(scan_ranges(ns, &ranges).await, whole, "{stage}, {n} ranges");
                }
            }
        };
        check("empty").await;
        ns.upsert((0..600).map(|n| full_doc(&mut lcg, n)).collect())
            .await
            .unwrap();
        check("tail only").await;
        ns.compact(&ROOMY).await.unwrap();
        check("a version 2 segment").await;
        ns.upsert((400..1_400).map(|n| full_doc(&mut lcg, n)).collect())
            .await
            .unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.upsert((1_300..1_500).map(|n| full_doc(&mut lcg, n)).collect())
            .await
            .unwrap();
        ns.delete(vec!["d00450".to_string(), "d01350".to_string()])
            .await
            .unwrap();
        check("two version 2 segments and a shadowing tail").await;
        ns.compact(&TIGHT).await.unwrap();
        ns.compact(&TIGHT).await.unwrap();
        check("merged").await;
    }
}

/// A version 2 segment of tombstones over an older version 2 segment holding
/// those ids: bounded at every edge of the tombstone blocks, a scan never
/// returns a deleted id. A tombstone block whose first id is at or below
/// `until` must be read even when the rest of it lies past the bound.
#[tokio::test]
async fn a_tombstone_block_straddling_until_still_shadows_the_older_segment() {
    use std::collections::BTreeMap;
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", typed())
            .await
            .unwrap();
        let mut lcg = Lcg(21);
        let docs: Vec<Document> = (0..1_200).map(|n| full_doc(&mut lcg, n)).collect();
        let mut model: BTreeMap<String, Document> =
            docs.iter().map(|d| (d.id.clone(), d.clone())).collect();
        ns.upsert(docs).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        // Every odd id: 600 tombstones in three blocks, whose first ids are
        // d00001, d00513 and d01025, each inside an id block of the older
        // segment (those start at d00000, d00256, d00512, d00768 and d01024).
        let deleted: Vec<String> = (1..1_200).step_by(2).map(|n| format!("d{n:05}")).collect();
        for id in &deleted {
            model.remove(id);
        }
        ns.delete(deleted).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        let segments = b
            .store
            .list(Some(&"docs/segments".into()))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .iter()
            .filter(|m| m.location.as_ref().ends_with("/data.bin"))
            .count();
        assert_eq!(segments, 2, "two segments, the newer of tombstones");

        let replay = |after: Option<&str>, until: Option<&str>| {
            model
                .values()
                .filter(|d| after.is_none_or(|a| d.id.as_str() > a))
                .filter(|d| until.is_none_or(|u| d.id.as_str() <= u))
                .map(|d| {
                    (
                        d.id.clone(),
                        d.vector.clone(),
                        d.attrs.clone(),
                        d.sparse.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let untils = [
            "a", "d", "d00000", "d00001", "d00002", "d00255", "d00256", "d00511", "d00512",
            "d00513", "d00514", "d00768", "d01024", "d01025", "d01026", "d01198", "d01199", "z",
        ];
        for after in [None, Some("d00100"), Some("d00511"), Some("d00512")] {
            for until in untils {
                let mut options = ScanOptions::default().batch_rows(64).until(until);
                if let Some(after) = after {
                    options = options.after(after);
                }
                assert_eq!(
                    scan_full(&ns, options).await,
                    replay(after, Some(until)),
                    "after {after:?}, until {until:?}"
                );
            }
        }
        let whole = replay(None, None);
        for n in [2, 3, 4, 7, 16] {
            let ranges = ns.scan_splits(n).await.unwrap();
            assert_eq!(scan_ranges(&ns, &ranges).await, whole, "{n} ranges");
        }
    }
}

#[tokio::test]
async fn splits_are_roughly_even() {
    let ns = Namespace::create(common::memory(), "docs", typed())
        .await
        .unwrap();
    let mut lcg = Lcg(14);
    ns.upsert((0..4_096).map(|n| full_doc(&mut lcg, n)).collect())
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let ranges = ns.scan_splits(4).await.unwrap();
    assert_eq!(ranges.len(), 4);
    for range in &ranges {
        let rows = scan_all(&ns, ScanOptions::default().range(range))
            .await
            .len();
        assert!((768..=1_280).contains(&rows), "{range:?} has {rows} rows");
    }
}

#[tokio::test]
async fn until_bounds_a_scan_and_an_empty_range_is_no_error() {
    let ns = Namespace::create(common::memory(), "docs", typed())
        .await
        .unwrap();
    ns.upsert(batch(&mut Lcg(15), 0, 600)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let ids = |rows: Rows| rows.into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    let head = ids(scan_all(&ns, ScanOptions::default().until("d00099")).await);
    assert_eq!(head.len(), 100);
    assert_eq!(head.last().map(String::as_str), Some("d00099"));
    let middle = ids(scan_all(&ns, ScanOptions::default().after("d00099").until("d00199")).await);
    assert_eq!(middle.first().map(String::as_str), Some("d00100"));
    assert_eq!(middle.len(), 100);
    for (after, until) in [("d00050", "d00050"), ("z", "a")] {
        let empty = scan_all(&ns, ScanOptions::default().after(after).until(until)).await;
        assert!(empty.is_empty(), "({after}, {until}]");
    }
}

#[tokio::test]
async fn scan_splits_refuses_a_bad_count_before_any_storage_call() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", typed())
        .await
        .unwrap();
    store.reset();
    for n in [0, 1_025] {
        let err = ns.scan_splits(n).await.expect_err("refused");
        assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{n}: {err:?}");
    }
    assert_eq!((store.requests(), store.lists()), (0, 0));
    let empty = ns.scan_splits(4).await.unwrap();
    assert_eq!(empty, [itzma_core::scan::ScanRange::default()]);
}

#[tokio::test]
async fn ranges_scanned_at_once_add_up_to_the_whole() {
    let ns = Arc::new(
        Namespace::create(common::memory(), "docs", typed())
            .await
            .unwrap(),
    );
    let mut lcg = Lcg(16);
    ns.upsert((0..3_000).map(|n| full_doc(&mut lcg, n)).collect())
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let whole: Vec<String> = scan_all(&ns, ScanOptions::default())
        .await
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let tasks: Vec<_> = ns
        .scan_splits(4)
        .await
        .unwrap()
        .into_iter()
        .map(|range| {
            let stream = ns.scan(ScanOptions::default().range(&range)).unwrap();
            tokio::spawn(async move { stream.try_collect::<Vec<_>>().await })
        })
        .collect();
    let mut got = Vec::new();
    for task in tasks {
        for batch in task.await.unwrap().unwrap() {
            got.extend(batch.ids);
        }
    }
    assert_eq!(got, whole);
}

/// The export measurement: 1,000,000 rows at dimension 128 read by
/// `scan` and by paging `filter`, timed. Not part of the suite; run with
/// `cargo test --release -p itzma-core --test scan -- --ignored --nocapture
/// a_million_row_export`.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "a measurement, about a minute in release"]
async fn a_million_row_export() {
    const WIDE: usize = 128;
    let schema = Schema::new(WIDE, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("bucket", AttrType::Number)
            .field("active", AttrType::Bool),
    );
    let ns = Namespace::create(common::memory(), "docs", schema)
        .await
        .unwrap();
    let mut lcg = Lcg(21);
    for chunk in 0..100 {
        let docs = (chunk * 10_000..(chunk + 1) * 10_000)
            .map(|n| Document {
                id: format!("doc-{n:08}"),
                vector: lcg.vector(WIDE),
                attrs: Some(json!({ "bucket": n % 100, "active": n % 2 == 0 })),
                sparse: None,
                payload: None,
                named: Default::default(),
            })
            .collect();
        ns.upsert(docs).await.unwrap();
    }
    ns.compact(&itzma_core::CompactionOptions::default())
        .await
        .unwrap();

    let time_scan = |columns: Columns| {
        let ns = &ns;
        async move {
            let start = std::time::Instant::now();
            let mut stream = ns.scan(ScanOptions::default().columns(columns)).unwrap();
            let mut rows = 0;
            while let Some(batch) = stream.try_next().await.unwrap() {
                rows += batch.ids.len();
            }
            (rows, start.elapsed())
        }
    };
    let (rows, all) = time_scan(Columns::default()).await;
    assert_eq!(rows, 1_000_000);
    let (_, lean) = time_scan(Columns::default().vectors(false).sparse(false)).await;
    let (_, ids) = time_scan(Columns::ids_only()).await;

    let always = Predicate::or(vec![
        Predicate::is_true("active"),
        Predicate::is_false("active"),
    ]);
    let start = std::time::Instant::now();
    let mut paged = 0;
    let mut options = FilterOptions::default().limit(10_000);
    loop {
        let page = ns.filter(&always, &options).await.unwrap();
        paged += page.rows.len();
        match page.next {
            Some(next) => options = options.after(next),
            None => break,
        }
    }
    let filter = start.elapsed();
    assert_eq!(paged, 1_000_000);
    eprintln!(
        "1M rows, dim 128: scan all {all:?}, scan ids+attrs {lean:?}, scan ids {ids:?}, \
         paging filter (ids+attrs, limit 10000) {filter:?}"
    );
}

/// Three segments of `per` documents each, written through `store`.
async fn three_folds(store: Arc<dyn ObjectStore>, per: usize) {
    let ns = Namespace::create(store, "docs", typed()).await.unwrap();
    let mut lcg = Lcg(31);
    for f in 0..3 {
        ns.upsert(
            (f * per..(f + 1) * per)
                .map(|n| full_doc(&mut lcg, n))
                .collect(),
        )
        .await
        .unwrap();
        ns.compact(&itzma_core::CompactionOptions {
            max_segments: 64,
            ..ROOMY
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn a_scan_under_a_one_request_gate_finishes() {
    let inner: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    three_folds(inner.clone(), 10_000).await;
    // `InMemory` answers within one poll; a store that yields at every
    // operation leaves reads half done between polls, as a real one does.
    let yielding = common::faulty::FaultyStore::new(inner);
    yielding.yield_each_op(true);
    let smallest = itzma_core::GateOptions::default()
        .max_requests(1)
        .max_bytes(1);
    let gated: Arc<dyn ObjectStore> =
        Arc::new(itzma_core::GatedStore::new(yielding, smallest).unwrap());
    // A 2 MiB budget makes each window a few blocks, so every source reads
    // several windows while the batches fetch vectors through the same gate.
    let ns = Namespace::open(gated, "docs")
        .await
        .unwrap()
        .with_read_budget(2 << 20);
    let scan = async {
        let batches: Vec<_> = ns
            .scan(ScanOptions::default().batch_rows(512))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        batches.iter().map(|b| b.ids.len()).sum::<usize>()
    };
    let rows = tokio::time::timeout(std::time::Duration::from_secs(20), scan)
        .await
        .expect("the scan waited on a read permit it could not get");
    assert_eq!(rows, 30_000);
}

#[tokio::test]
async fn a_selective_filter_scans_a_namespace_bigger_than_the_budget() {
    let ns = Namespace::create(common::memory(), "docs", typed())
        .await
        .unwrap();
    let docs = (0..20_000)
        .map(|n| {
            item(
                &format!("d{n:05}"),
                json!({ "price": if n == 12_345 { 1.0 } else { 99.0 }, "name": format!("a fairly long name {n}") }),
            )
        })
        .collect();
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    // About 1 MB of ids and attributes, all of which a filter that matches
    // one document has to read, under a 256 KiB budget per batch. `local()`
    // reads what is asked; `object_store()` rounds each section of a window
    // up to 64 KiB, which a budget this small cannot carry.
    let ns = ns
        .with_read_budget(256 << 10)
        .with_fetch_policy(itzma_core::FetchPolicy::local());
    let rows = scan_all(
        &ns,
        ScanOptions::default().filter(Predicate::number("price", Compare::Lt, 20.0)),
    )
    .await;
    assert_eq!(
        rows.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
        ["d12345"]
    );
}

fn indexed() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("active", AttrType::Bool)
            .indexed_field("price", AttrType::Number)
            .field("name", AttrType::Text)
            .field("tags", AttrType::TextSet),
    )
}

#[tokio::test]
async fn an_attribute_index_never_changes_a_scan_at_any_stage() {
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", indexed())
            .await
            .unwrap();
        let mut lcg = Lcg(17);
        ns.upsert(batch(&mut lcg, 0, 300)).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
            .await
            .unwrap();
        check_stage(&ns, &b.store, "one indexed segment").await;
        ns.upsert(batch(&mut lcg, 200, 300)).await.unwrap();
        ns.delete(vec!["d00007".to_string(), "d00250".to_string()])
            .await
            .unwrap();
        check_stage(&ns, &b.store, "indexed segment and a shadowing tail").await;
        ns.compact(&ROOMY).await.unwrap();
        ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
            .await
            .unwrap();
        check_stage(&ns, &b.store, "two indexed segments").await;
        ns.upsert(batch(&mut lcg, 100, 100)).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        check_stage(&ns, &b.store, "a newer unindexed segment over indexed ones").await;
    }
}

#[tokio::test]
async fn a_scan_does_not_read_attribute_indexes() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", indexed())
        .await
        .unwrap();
    ns.upsert(batch(&mut Lcg(18), 0, 2_000)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();
    store.reset();
    let rows = scan_all(
        &ns,
        ScanOptions::default().filter(Predicate::number("price", Compare::Lt, 20.0)),
    )
    .await;
    assert!(!rows.is_empty());
    assert!(
        store.paths().iter().all(|p| !p.contains("attr-idx")),
        "{:?}",
        store.paths()
    );
}

/// A one-segment namespace of 2,000 documents, every one with a sparse
/// vector, where exactly the rows in `cheap` have a price under 20.
async fn sparse_segment(cheap: &[usize]) -> (Arc<CountingStore>, Namespace) {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", typed())
        .await
        .unwrap()
        .with_fetch_policy(itzma_core::FetchPolicy::local());
    let docs = (0..2_000)
        .map(|n| {
            let mut d = item(
                &format!("d{n:05}"),
                json!({ "price": if cheap.contains(&n) { 1.0 } else { 99.0 } }),
            );
            d.sparse = Some(vec![(n as u32, 1.0), (n as u32 + 1, 2.0)]);
            d
        })
        .collect();
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    (store, ns)
}

#[tokio::test]
async fn sparse_vectors_are_fetched_for_kept_rows_only() {
    let cheap = ScanOptions::default()
        .filter(Predicate::number("price", Compare::Lt, 20.0))
        .columns(Columns::default().vectors(false));
    let (near_store, near) = sparse_segment(&[0, 1]).await;
    let (near_bytes, rows) = bytes_of_scan(&near_store, &near, cheap.clone()).await;
    assert_eq!(rows, 2);
    let (far_store, far) = sparse_segment(&[0, 1_999]).await;
    let (far_bytes, rows) = bytes_of_scan(&far_store, &far, cheap).await;
    assert_eq!(rows, 2);
    // Two rows each; the rows between the far pair cost nothing.
    assert!(
        far_bytes.abs_diff(near_bytes) < 512,
        "two rows far apart read {far_bytes} bytes, two adjacent ones {near_bytes}"
    );
}

#[tokio::test]
async fn a_zero_limit_or_an_empty_range_makes_no_storage_call() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", typed())
        .await
        .unwrap();
    ns.upsert(batch(&mut Lcg(19), 0, 10)).await.unwrap();
    for options in [
        ScanOptions::default().limit(0),
        ScanOptions::default().after("m").until("a"),
    ] {
        store.reset();
        let batches: Vec<_> = ns.scan(options).unwrap().try_collect().await.unwrap();
        assert!(batches.is_empty());
        assert_eq!((store.requests(), store.lists()), (0, 0));
    }
}

#[tokio::test]
async fn a_scan_reads_nothing_past_until() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", typed())
        .await
        .unwrap()
        .with_fetch_policy(itzma_core::FetchPolicy::local())
        .with_read_budget(256 << 10);
    ns.upsert(batch(&mut Lcg(20), 0, 300)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    // A second segment of tombstones, all past "d00299": a scan that kept
    // going past its bound would read every one of their windows.
    ns.delete((0..20_000).map(|n| format!("e{n:05}")).collect::<Vec<_>>())
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();

    let requests = |options: ScanOptions| {
        let (ns, store) = (&ns, &store);
        async move {
            store.reset();
            let batches: Vec<_> = ns.scan(options).unwrap().try_collect().await.unwrap();
            assert_eq!(batches.iter().map(|b| b.ids.len()).sum::<usize>(), 300);
            store.requests()
        }
    };
    let bounded = requests(ScanOptions::default().until("d00299")).await;
    let limited = requests(ScanOptions::default().limit(300)).await;
    assert!(
        bounded <= limited + 1,
        "until read {bounded} requests, a limit to the same rows {limited}"
    );
}

/// The latency measurement: 200,000 rows at dimension 128 in four
/// segments, read through a store that waits 10 ms before every request (a
/// stand-in for S3's time to first byte), by `scan` and by paging `filter`.
/// Not part of the suite; run with `cargo test --release -p itzma-core
/// --test scan -- --ignored --nocapture scan_and_filter_under_latency`.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "a measurement, about half a minute in release"]
async fn scan_and_filter_under_latency() {
    const WIDE: usize = 128;
    let schema = Schema::new(WIDE, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("bucket", AttrType::Number)
            .field("active", AttrType::Bool),
    );
    let inner: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let writer = Namespace::create(inner.clone(), "docs", schema)
        .await
        .unwrap();
    let mut lcg = Lcg(22);
    for segment in 0..4 {
        for chunk in 0..5 {
            let first = segment * 50_000 + chunk * 10_000;
            let docs = (first..first + 10_000)
                .map(|n| Document {
                    id: format!("doc-{n:08}"),
                    vector: lcg.vector(WIDE),
                    attrs: Some(json!({ "bucket": n % 100, "active": n % 2 == 0 })),
                    sparse: None,
                    payload: None,
                    named: Default::default(),
                })
                .collect();
            writer.upsert(docs).await.unwrap();
        }
        writer
            .compact(&itzma_core::CompactionOptions {
                max_segments: 64,
                ..ROOMY
            })
            .await
            .unwrap();
    }
    let slow = common::latency::Latency::new(inner, std::time::Duration::from_millis(10));
    let ns = Namespace::open(slow, "docs").await.unwrap();

    let time_scan = |columns: Columns| {
        let ns = &ns;
        async move {
            let start = std::time::Instant::now();
            let mut stream = ns.scan(ScanOptions::default().columns(columns)).unwrap();
            let mut rows = 0;
            while let Some(batch) = stream.try_next().await.unwrap() {
                rows += batch.ids.len();
            }
            assert_eq!(rows, 200_000);
            start.elapsed()
        }
    };
    let lean = time_scan(Columns::default().vectors(false).sparse(false)).await;
    let all = time_scan(Columns::default()).await;

    let always = Predicate::or(vec![
        Predicate::is_true("active"),
        Predicate::is_false("active"),
    ]);
    let start = std::time::Instant::now();
    let (mut rows, mut pages) = (0, 0);
    let mut options = FilterOptions::default().limit(10_000);
    loop {
        let page = ns.filter(&always, &options).await.unwrap();
        rows += page.rows.len();
        pages += 1;
        match page.next {
            Some(next) => options = options.after(next),
            None => break,
        }
    }
    let filter = start.elapsed();
    assert_eq!(rows, 200_000);
    eprintln!(
        "200k rows, dim 128, 4 segments, 10 ms a request: scan ids+attrs {lean:?}, \
         scan all {all:?}, paging filter (ids+attrs, {pages} pages of 10000) {filter:?}"
    );
}
