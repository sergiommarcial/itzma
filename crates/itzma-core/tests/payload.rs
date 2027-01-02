//! Record payloads: written into `payload.bin` by compaction, read
//! only by a `get` that asks, never on the way to ranking or filtering.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use futures::TryStreamExt;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::scan::ScanOptions;
use itzma_core::{
    AttrSchema, AttrType, Compaction, CompactionOptions, Compare, Document, FilterOptions,
    GetOptions, ItzmaError, Metric, Namespace, Predicate, Schema, SearchRequest,
    SparseQueryOptions, payload, segment,
};
use object_store::memory::InMemory;
use object_store::{ObjectStore, ObjectStoreExt};

const DIM: usize = 4;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().field("price", AttrType::Number))
}

/// Document `i`: its payload is `size` bytes that name it, so a wrong row
/// shows in the bytes.
fn doc(i: usize, size: usize) -> Document {
    let mut text = format!("chunk {i:05} ").into_bytes();
    while text.len() < size {
        text.extend_from_slice(format!("the text of chunk {i:05} goes on and on ").as_bytes());
    }
    text.truncate(size);
    Document {
        id: format!("d{i:05}"),
        vector: vec![i as f32, 0.0, 1.0, 0.0],
        attrs: Some(serde_json::json!({ "price": i })),
        sparse: Some(vec![(1, 1.0 + i as f32)]),
        payload: Some(text.into()),
        named: Default::default(),
    }
}

async fn namespace(store: Arc<dyn ObjectStore>, rows: usize, size: usize) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    ns.upsert((0..rows).map(|i| doc(i, size)).collect())
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns
}

fn payload_requests(store: &CountingStore) -> Vec<String> {
    store
        .paths()
        .into_iter()
        .filter(|p| p.ends_with("payload.bin"))
        .collect()
}

/// Neighbouring ids share a block, so a `get` of them reads the sidecar's
/// directory and one block, and a `get` that does not ask reads neither.
#[tokio::test]
async fn a_payload_get_reads_one_block_for_neighbouring_ids() {
    let counting = Arc::new(CountingStore::default());
    let ns = namespace(counting.clone(), 600, 200).await;
    let ids = ["d00010", "d00011", "d00012", "d00013"];

    counting.reset();
    let plain = ns.get(&ids, &GetOptions::default()).await.unwrap();
    assert!(plain.records.iter().all(|r| r.payload.is_none()));
    assert!(
        payload_requests(&counting).is_empty(),
        "{:?}",
        counting.paths()
    );

    counting.reset();
    let got = ns
        .get(&ids, &GetOptions::default().payload(true))
        .await
        .unwrap();
    for (record, i) in got.records.iter().zip(10..) {
        assert_eq!(record.payload, doc(i, 200).payload, "{}", record.id);
    }
    // One suffix request for the directory, one for the block.
    assert_eq!(
        payload_requests(&counting).len(),
        2,
        "{:?}",
        counting.paths()
    );
}

/// A segment with no payloads has no `payload.bin`: asking for payloads
/// gives none, and the one request that finds nothing reads no bytes.
#[tokio::test]
async fn a_segment_without_payloads_has_none_and_reads_nothing() {
    let counting = Arc::new(CountingStore::default());
    let ns = Namespace::create(counting.clone(), "docs", schema())
        .await
        .unwrap();
    let mut plain = doc(1, 10);
    plain.payload = None;
    ns.upsert(vec![plain]).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let path = payload::payload_path("docs", &segment::segment_id(1, 1));
    assert!(matches!(
        counting.head(&path).await,
        Err(object_store::Error::NotFound { .. })
    ));
    counting.reset();
    let got = ns
        .get(&["d00001"], &GetOptions::default().payload(true))
        .await
        .unwrap();
    assert_eq!(got.records[0].payload, None);
    // The counting store counts reads that return something.
    assert!(payload_requests(&counting).is_empty());
}

/// Nothing on the way to an answer reads a payload: queries, filters, scans
/// and searches over a namespace of 1 MiB payloads never name `payload.bin`.
#[tokio::test]
async fn queries_filters_scans_and_searches_read_no_payload_bytes() {
    let counting = Arc::new(CountingStore::default());
    let ns = namespace(counting.clone(), 40, 1 << 20).await;
    ns.upsert(vec![doc(100, 1 << 20)]).await.unwrap();
    counting.reset();

    let q = [3.0, 0.0, 1.0, 0.0];
    assert_eq!(ns.query(&q, 5).await.unwrap().len(), 5);
    let sparse = ns
        .query_sparse(&vec![(1, 1.0)], 5, &SparseQueryOptions::default())
        .await
        .unwrap();
    assert_eq!(sparse.len(), 5);
    let cheap = Predicate::number("price", Compare::Lt, 20.0);
    let page = ns
        .filter(&cheap, &FilterOptions::default().limit(50))
        .await
        .unwrap();
    assert_eq!(page.rows.len(), 20);
    let rows: usize = ns
        .scan(ScanOptions::default())
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .iter()
        .map(|batch| batch.ids.len())
        .sum();
    assert_eq!(rows, 41);
    let found = ns
        .search(&SearchRequest::dense(q.to_vec(), 5).filter(Some(cheap.clone())))
        .await
        .unwrap();
    assert_eq!(found.hits.len(), 5);
    let exhaustive = ns
        .search(&SearchRequest::dense(q.to_vec(), 5).exhaustive(true))
        .await
        .unwrap();
    assert_eq!(exhaustive.hits.len(), 5);
    let got = ns.get(&["d00001"], &GetOptions::default()).await.unwrap();
    assert_eq!(got.records.len(), 1);

    assert!(
        payload_requests(&counting).is_empty(),
        "{:?}",
        payload_requests(&counting)
    );
    // 40 MiB of payload sits in the store; the reads above moved a fraction.
    assert!(counting.bytes() < 8 << 20, "{} bytes", counting.bytes());
}

/// A `payload.bin` the manifest lists but the store lost is damage, not "no
/// payloads here"; so is a damaged directory.
#[tokio::test]
async fn a_missing_or_damaged_payload_bin_is_corrupt_segment_never_a_silent_none() {
    let id = segment::segment_id(1, 1);
    let path = payload::payload_path("docs", &id);
    for damage in ["missing", "trailer", "length"] {
        let inner = Arc::new(InMemory::new());
        let ns = namespace(inner.clone(), 300, 100).await;
        match damage {
            "missing" => inner.delete(&path).await.unwrap(),
            _ => {
                let mut bytes = inner
                    .get(&path)
                    .await
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap()
                    .to_vec();
                let end = bytes.len();
                match damage {
                    "trailer" => bytes[end - 1] ^= 0xFF,
                    _ => {
                        bytes.pop();
                    }
                }
                inner.put(&path, bytes.into()).await.unwrap();
            }
        }
        let err = ns
            .get(&["d00001"], &GetOptions::default().payload(true))
            .await
            .unwrap_err();
        assert!(
            matches!(err, ItzmaError::CorruptSegment { .. }),
            "{damage}: {err:?}"
        );
        // The same call without payloads is unaffected.
        let plain = ns.get(&["d00001"], &GetOptions::default()).await.unwrap();
        assert_eq!(plain.records.len(), 1, "{damage}");
    }
}

/// A payload read is charged to the read budget before its body is read, and
/// a refused one leaves the store alone.
#[tokio::test]
async fn a_payload_get_is_charged_to_the_read_budget() {
    let inner = Arc::new(InMemory::new());
    // Incompressible payloads, so the one block is about a megabyte stored.
    let ns = Namespace::create(inner.clone(), "docs", schema())
        .await
        .unwrap();
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let docs: Vec<Document> = (0..300)
        .map(|i| {
            let mut d = doc(i, 0);
            d.payload = Some(
                (0..4000)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect::<Vec<u8>>()
                    .into(),
            );
            d
        })
        .collect();
    let want = docs[10].payload.clone();
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let before = common::snapshot(&*inner).await;
    let ids = ["d00010"];
    let options = GetOptions::default().payload(true);

    // Without payloads this budget is plenty.
    let narrow = Namespace::open(inner.clone(), "docs")
        .await
        .unwrap()
        .with_read_budget(200_000);
    narrow.get(&ids, &GetOptions::default()).await.unwrap();
    let err = narrow.get(&ids, &options).await.unwrap_err();
    assert!(
        matches!(err, ItzmaError::ReadBudgetExceeded { .. }),
        "{err:?}"
    );

    let roomy = Namespace::open(inner.clone(), "docs").await.unwrap();
    let got = roomy.get(&ids, &options).await.unwrap();
    assert_eq!(got.records[0].payload, want);
    assert_eq!(common::snapshot(&*inner).await, before, "a get wrote");
}

/// A payload is a base64 string in the JSON of a `get` and of a search's
/// context, whatever bytes it holds, and the JSON reads back to the same
/// records.
#[tokio::test]
async fn a_payload_is_base64_in_the_json_of_a_record_and_a_context_chunk() {
    let ns = Namespace::create(Arc::new(InMemory::new()), "docs", schema())
        .await
        .unwrap();
    let mut every_byte = doc(1, 0);
    every_byte.payload = Some((0..=255u8).collect::<Vec<u8>>().into());
    let mut empty = doc(2, 0);
    empty.payload = Some(bytes::Bytes::new());
    ns.upsert(vec![every_byte.clone(), empty, doc(3, 40)])
        .await
        .unwrap();
    ns.compact(&ROOMY).await.unwrap();
    let got = ns
        .get(
            &["d00001", "d00002", "d00003"],
            &GetOptions::default().payload(true),
        )
        .await
        .unwrap();
    let json = serde_json::to_value(&got).unwrap();
    assert_eq!(
        json["records"][0]["payload"].as_str().map(str::len),
        Some(344)
    );
    assert_eq!(json["records"][1]["payload"], "");
    assert!(json["records"][2]["payload"].is_string());
    let back: itzma_core::GetResult = serde_json::from_value(json).unwrap();
    assert_eq!(back, got);
    assert_eq!(back.records[0].payload, every_byte.payload);

    // The same in a search's context.
    let ns_ctx = Namespace::create(
        Arc::new(InMemory::new()),
        "ctx",
        schema().with_chunks(itzma_core::ChunkIds::new('#', 4)),
    )
    .await
    .unwrap();
    let mut chunk = doc(0, 0);
    chunk.id = "p#0001".into();
    chunk.payload = every_byte.payload.clone();
    ns_ctx.upsert(vec![chunk]).await.unwrap();
    let response = ns_ctx
        .search(
            &SearchRequest::dense(vec![1.0, 0.0, 1.0, 0.0], 1)
                .assembly(Some(itzma_core::ContextAssembly::new(1))),
        )
        .await
        .unwrap();
    let json = serde_json::to_value(&response).unwrap();
    assert!(
        json["context"][0]["windows"][0]["chunks"][0]["payload"]
            .as_str()
            .is_some()
    );
    let back: itzma_core::SearchResponse = serde_json::from_value(json).unwrap();
    assert_eq!(back, response);
}

/// The manifest says which segments have a `payload.bin`, so a `get`
/// that wants payloads does not ask a segment that has none (a 404 each).
#[tokio::test]
async fn a_payload_get_does_not_ask_a_segment_the_manifest_says_has_none() {
    use common::faulty::FaultyStore;
    let faulty = FaultyStore::new(Arc::new(InMemory::new()));
    let store: Arc<dyn ObjectStore> = faulty.clone();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    for (n, with_payload) in [false, false, true].into_iter().enumerate() {
        let mut d = doc(n, 50);
        if !with_payload {
            d.payload = None;
        }
        ns.upsert(vec![d]).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    let ids = ["d00000", "d00001", "d00002"];
    let ops = |options: GetOptions| {
        let (ns, faulty, ids) = (&ns, &faulty, &ids);
        async move {
            faulty.reset_ops();
            let got = ns.get(ids, &options).await.unwrap();
            (faulty.ops(), got)
        }
    };
    let (plain_ops, _) = ops(GetOptions::default()).await;
    let (payload_ops, got) = ops(GetOptions::default().payload(true)).await;
    assert_eq!(
        got.records
            .iter()
            .map(|r| r.payload.is_some())
            .collect::<Vec<_>>(),
        [false, false, true]
    );
    // The segment with a payload costs its sidecar's directory and block; the
    // two without cost nothing extra.
    assert_eq!(
        payload_ops,
        plain_ops + 2,
        "{payload_ops} against {plain_ops}"
    );
}

#[tokio::test]
async fn a_merge_does_not_ask_a_segment_the_manifest_says_has_no_payloads() {
    use common::faulty::FaultyStore;
    use std::sync::atomic::{AtomicBool, Ordering};
    let faulty = FaultyStore::new(Arc::new(InMemory::new()));
    let store: Arc<dyn ObjectStore> = faulty.clone();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    for i in 0..2 {
        let mut d = doc(i, 50);
        d.payload = None;
        ns.upsert(vec![d]).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    // A request for an object that is not there counts too, so hook the read.
    let asked = Arc::new(AtomicBool::new(false));
    let seen = asked.clone();
    faulty.before_get("payload.bin", async move {
        seen.store(true, Ordering::SeqCst);
    });
    let done = ns
        .compact(&CompactionOptions {
            max_segments: 1,
            ..ROOMY
        })
        .await
        .unwrap();
    assert!(
        matches!(
            done,
            Compaction::Published {
                merged_segments: 2,
                ..
            }
        ),
        "{done:?}"
    );
    assert!(!asked.load(Ordering::SeqCst));
}
