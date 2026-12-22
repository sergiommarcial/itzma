//! Every sidecar a segment can have, through every path that handles one:
//! a namespace whose records carry a sparse vector, a
//! payload and two named vectors, folded, merged, inspected, recovered and
//! collected. A path that forgets a sidecar fails
//! here, since the model is the same documents folded once.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use common::cas_backends;
use common::faulty::{Fault, FaultyStore};
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::manifest;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, GcOptions, ItzmaError, Metric, Namespace,
    Schema, VectorField,
};
use object_store::{ObjectStore, ObjectStoreExt};

const MANY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
const NOW: GcOptions = GcOptions {
    min_age: Duration::ZERO,
    dry_run: false,
    fence_wal: false,
};

fn schema() -> Schema {
    Schema::new(2, Metric::L2)
        .with_attrs(AttrSchema::new().field("tag", AttrType::Text))
        .with_vector_field("title", VectorField::new(3, Metric::Cosine))
        .with_vector_field("body", VectorField::new(2, Metric::L2))
}

/// A record with everything: a sparse vector, a payload, and a vector for
/// `title`, and for `body` unless `n` is odd.
fn full(id: &str, n: usize) -> Document {
    let x = n as f32 + 1.0;
    let mut named = BTreeMap::new();
    named.insert("title".to_owned(), vec![x, 1.0, 0.5]);
    if n.is_multiple_of(2) {
        named.insert("body".to_owned(), vec![x, -x]);
    }
    Document {
        id: id.into(),
        vector: vec![x, 0.0],
        attrs: Some(serde_json::json!({ "tag": format!("t{}", n % 3) })),
        sparse: Some(vec![(n as u32, 1.0)]),
        payload: Some(format!("the body of {id}").into_bytes().into()),
        named,
    }
}

fn batch(from: usize, to: usize) -> Vec<Document> {
    (from..to).map(|n| full(&format!("d{n:03}"), n)).collect()
}

/// The sidecar objects of the namespace's one live segment, by file name.
async fn sidecars_of_one_segment(store: &dyn ObjectStore) -> BTreeMap<String, Bytes> {
    let (m, _) = manifest::load(store, "docs").await.unwrap();
    assert_eq!(m.live_segments.len(), 1, "{:?}", m.live_segments);
    let prefix = format!("docs/segments/{}/", m.live_segments[0]);
    let mut out = BTreeMap::new();
    for name in ["sparse.bin", "payload.bin", "vec-title.bin", "vec-body.bin"] {
        let path = format!("{prefix}{name}");
        if let Ok(got) = store.get(&path.as_str().into()).await {
            out.insert(name.to_owned(), got.bytes().await.unwrap());
        }
    }
    out
}

async fn keys(store: &dyn ObjectStore) -> Vec<String> {
    use futures::TryStreamExt;
    store
        .list(None)
        .map_ok(|m| m.location.to_string())
        .try_collect()
        .await
        .unwrap()
}

#[tokio::test]
async fn compaction_writes_vec_field_bin_only_for_a_field_with_a_vector() {
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", schema())
            .await
            .unwrap();
        // Only title: every record has one, none has a body vector.
        let docs: Vec<Document> = (0..5)
            .map(|n| {
                let mut d = full(&format!("d{n:03}"), 1);
                d.id = format!("d{n:03}");
                d
            })
            .collect();
        ns.upsert(docs).await.unwrap();
        ns.compact(&MANY).await.unwrap();
        let all = keys(&*b.store).await;
        assert!(all.iter().any(|k| k.ends_with("/vec-title.bin")), "{all:?}");
        assert!(!all.iter().any(|k| k.ends_with("/vec-body.bin")), "{all:?}");
        let (m, _) = manifest::load(&*b.store, "docs").await.unwrap();
        let named: Vec<_> = m.named_segments.keys().collect();
        assert_eq!(named, ["title"]);
    }
}

#[tokio::test]
async fn a_merge_carries_every_sidecar_to_the_bytes_of_one_fold() {
    for b in cas_backends() {
        eprintln!("backend: {}", b.name);
        let merged = Namespace::create(b.store.clone(), "docs", schema())
            .await
            .unwrap();
        for (from, to) in [(0, 20), (20, 41), (41, 60)] {
            merged.upsert(batch(from, to)).await.unwrap();
            merged.compact(&MANY).await.unwrap();
        }
        merged.compact(&TIGHT).await.unwrap();
        let got = sidecars_of_one_segment(&*b.store).await;

        let once = common::memory();
        let model = Namespace::create(once.clone(), "docs", schema())
            .await
            .unwrap();
        model.upsert(batch(0, 60)).await.unwrap();
        model.compact(&MANY).await.unwrap();
        let want = sidecars_of_one_segment(&*once).await;
        assert_eq!(
            want.len(),
            4,
            "the model has every sidecar: {:?}",
            want.keys()
        );
        assert_eq!(got, want);
    }
}

#[tokio::test]
async fn a_newer_record_without_a_field_hides_an_older_one_that_had_it() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    // `only` is the one record with a body vector, and a newer copy of it
    // has none.
    let mut only = full("only", 0);
    only.named.insert("body".into(), vec![9.0, 9.0]);
    ns.upsert(vec![only, full("other", 1)]).await.unwrap();
    ns.compact(&MANY).await.unwrap();
    assert!(
        keys(&*store)
            .await
            .iter()
            .any(|k| k.ends_with("/vec-body.bin"))
    );
    let mut newer = full("only", 1);
    newer.named.remove("body");
    ns.upsert(vec![newer]).await.unwrap();
    ns.compact(&MANY).await.unwrap();
    ns.compact(&TIGHT).await.unwrap();
    let got = sidecars_of_one_segment(&*store).await;
    assert!(
        !got.contains_key("vec-body.bin"),
        "the merged segment kept a body vector the newer record dropped"
    );
    assert!(got.contains_key("vec-title.bin"));
}

/// `inspect` lists the named sidecars, and `recover` lists them in the
/// manifest again.
#[tokio::test]
async fn inspect_and_recover_know_the_named_sidecars() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    ns.upsert(batch(0, 12)).await.unwrap();
    ns.compact(&MANY).await.unwrap();
    let (before, _) = manifest::load(&*store, "docs").await.unwrap();
    let id = before.live_segments[0].clone();
    assert_eq!(
        before
            .named_segments
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["body", "title"]
    );

    let inspected = itzma_core::inspect::report(&*store, "docs").await.unwrap();
    assert!(inspected.problems.is_empty(), "{:?}", inspected.problems);
    let seg = inspected.segments.iter().find(|s| s.id == id).unwrap();
    assert_eq!(seg.named_data, ["body", "title"]);

    store
        .delete(&manifest::manifest_path("docs"))
        .await
        .unwrap();
    let (_, _) = Namespace::recover(store.clone(), "docs").await.unwrap();
    let (after, _) = manifest::load(&*store, "docs").await.unwrap();
    assert_eq!(after.named_segments, before.named_segments);
}

/// A sidecar the manifest lists and the store lost is a problem `inspect`
/// names.
#[tokio::test]
async fn a_lost_named_sidecar_is_an_inspect_problem() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    ns.upsert(batch(0, 12)).await.unwrap();
    ns.compact(&MANY).await.unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    let path: object_store::path::Path =
        format!("docs/segments/{}/vec-title.bin", m.live_segments[0])
            .as_str()
            .into();
    store.delete(&path).await.unwrap();
    let inspected = itzma_core::inspect::report(&*store, "docs").await.unwrap();
    assert!(
        inspected
            .problems
            .iter()
            .any(|p| p.contains("vec-title.bin")),
        "{:?}",
        inspected.problems
    );
}

/// A merge that does not find a `vec-<field>.bin` the manifest names stops
/// instead of writing a segment without those vectors.
#[tokio::test]
async fn a_named_sidecar_the_manifest_digests_name_but_the_store_lost_stops_a_merge() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    ns.upsert(batch(0, 6)).await.unwrap();
    ns.compact(&MANY).await.unwrap();
    ns.upsert(batch(6, 12)).await.unwrap();
    ns.compact(&MANY).await.unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    let lost = format!("docs/segments/{}/vec-title.bin", m.live_segments[0]);
    store.delete(&lost.as_str().into()).await.unwrap();
    let err = ns.compact(&TIGHT).await.unwrap_err();
    assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err:?}");
    let after = manifest::load(&*store, "docs").await.unwrap().0;
    assert_eq!(
        after.live_segments, m.live_segments,
        "nothing was published"
    );
}

/// Collection removes a retired segment's named sidecars with its directory.
#[tokio::test]
async fn gc_removes_the_named_sidecars_of_a_retired_segment() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    for (from, to) in [(0, 6), (6, 12)] {
        ns.upsert(batch(from, to)).await.unwrap();
        ns.compact(&MANY).await.unwrap();
    }
    let before = keys(&*store).await;
    assert_eq!(
        before
            .iter()
            .filter(|k| k.contains("/vec-title.bin"))
            .count(),
        2
    );
    ns.compact(&TIGHT).await.unwrap();
    ns.gc(&NOW).await.unwrap();
    let after = keys(&*store).await;
    assert_eq!(
        after
            .iter()
            .filter(|k| k.contains("/vec-title.bin"))
            .count(),
        1,
        "{after:?}"
    );
}

/// A fold and a merge of a namespace with every sidecar, faulted at every
/// operation as a plain error and as a lost ack, then run again until they
/// finish: the sidecars end as the bytes of the same documents folded once.
#[tokio::test]
async fn a_fault_at_every_operation_of_a_fold_and_a_merge_converges_to_the_same_sidecars() {
    let once = common::memory();
    let model = Namespace::create(once.clone(), "docs", schema())
        .await
        .unwrap();
    model.upsert(batch(0, 30)).await.unwrap();
    model.compact(&MANY).await.unwrap();
    let want = sidecars_of_one_segment(&*once).await;

    let build = || async {
        let faulty = FaultyStore::new(common::memory());
        let store: Arc<dyn ObjectStore> = faulty.clone();
        let ns = Namespace::create(store, "docs", schema()).await.unwrap();
        for (from, to) in [(0, 10), (10, 20), (20, 30)] {
            ns.upsert(batch(from, to)).await.unwrap();
        }
        (faulty, ns)
    };
    let run = |ns: Namespace| async move {
        ns.compact(&MANY).await?;
        ns.compact(&TIGHT).await
    };
    let (probe, ns) = build().await;
    probe.reset_ops();
    run(ns).await.unwrap();
    let total = probe.ops();
    assert!(total > 0);

    for fault in [Fault::Generic, Fault::LostAck] {
        for n in 0..total {
            let (faulty, ns) = build().await;
            faulty.reset_ops();
            faulty.fail_nth_op(n, fault);
            let _ = ns.compact(&MANY).await;
            faulty.clear();
            ns.compact(&MANY).await.unwrap();
            ns.compact(&TIGHT).await.unwrap();
            let got = sidecars_of_one_segment(&*faulty).await;
            assert_eq!(got, want, "{fault:?} at op {n} of {total}");
        }
    }
}
