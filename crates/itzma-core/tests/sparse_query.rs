//! `Namespace::query_sparse`: equality with a naive scan at every
//! stage a namespace goes through (tail only, folded, indexed, merged, mixed),
//! shadowing by overwrites and deletes, damage, and the read budget.

mod common;

use common::counting::CountingStore;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::{Lcg, cas_backends, doc, schema};
use itzma_core::{
    CompactionOptions, Document, IndexSparseOptions, ItzmaError, Metric, Namespace,
    SparseQueryOptions, SparseVector, segment,
};
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};

const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 8,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 2,
    max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES,
};

fn sdoc(id: &str, terms: &[(u32, f32)]) -> Document {
    Document {
        id: id.into(),
        vector: vec![1.0],
        attrs: None,
        sparse: Some(terms.to_vec()),
        payload: None,
        named: Default::default(),
    }
}

async fn create(store: Arc<dyn ObjectStore>) -> Namespace {
    let with_title = schema(1, Metric::L2)
        .with_attrs(itzma_core::AttrSchema::new().field("title", itzma_core::AttrType::Text));
    Namespace::create(store, "docs", with_title)
        .await
        .expect("create")
}

async fn ids(ns: &Namespace, query: &SparseVector, k: usize) -> Vec<String> {
    ns.query_sparse(query, k, &SparseQueryOptions::default())
        .await
        .expect("query_sparse")
        .into_iter()
        .map(|hit| hit.id)
        .collect()
}

/// What a naive scan of `model` returns: every document sharing a term, best
/// score first, ties by id.
fn naive(
    model: &BTreeMap<String, Option<SparseVector>>,
    query: &SparseVector,
    k: usize,
) -> Vec<String> {
    let mut scored: Vec<(f32, &str)> = model
        .iter()
        .filter_map(|(id, terms)| {
            let terms = terms.as_ref()?;
            let mut shared = false;
            let mut score = 0.0;
            for (qt, qw) in query {
                for (t, w) in terms {
                    if t == qt {
                        shared = true;
                        score += qw * w;
                    }
                }
            }
            shared.then_some((-score, id.as_str()))
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(k)
        .map(|(_, id)| id.to_string())
        .collect()
}

#[tokio::test]
async fn the_same_answer_in_the_tail_folded_and_indexed() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        ns.upsert(vec![
            sdoc("a", &[(3, 1.0), (9, 0.5)]),
            sdoc("b", &[(3, 0.5)]),
            sdoc("c", &[(9, 2.0)]),
            doc("d", &[1.0]), // no sparse vector at all
        ])
        .await
        .expect("upsert");

        let query: SparseVector = vec![(3, 1.0), (9, 1.0)];
        let want = vec!["c".to_string(), "a".to_string(), "b".to_string()];

        assert_eq!(ids(&ns, &query, 10).await, want, "{} tail", backend.name);
        ns.compact(&ROOMY).await.expect("compact");
        assert_eq!(ids(&ns, &query, 10).await, want, "{} folded", backend.name);
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .expect("index_sparse");
        assert_eq!(ids(&ns, &query, 10).await, want, "{} indexed", backend.name);
    }
}

#[tokio::test]
async fn hits_carry_the_negated_score_and_the_attributes() {
    for indexed in [false, true] {
        let ns = create(common::memory()).await;
        let mut d = sdoc("a", &[(1, 2.0), (2, 1.0)]);
        d.attrs = Some(serde_json::json!({"title": "cats"}));
        ns.upsert(vec![d]).await.expect("upsert");
        ns.compact(&ROOMY).await.expect("compact");
        if indexed {
            ns.index_sparse(&IndexSparseOptions::default())
                .await
                .expect("index_sparse");
        }

        let hits = ns
            .query_sparse(&vec![(1, 1.5), (2, 1.0)], 1, &SparseQueryOptions::default())
            .await
            .expect("query_sparse");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].distance, -4.0, "indexed: {indexed}");
        assert_eq!(hits[0].attrs, Some(serde_json::json!({"title": "cats"})));
    }
}

#[tokio::test]
async fn a_repeated_query_term_counts_as_the_sum_of_its_weights() {
    let ns = create(common::memory()).await;
    ns.upsert(vec![sdoc("a", &[(1, 2.0)])])
        .await
        .expect("upsert");
    let hits = ns
        .query_sparse(&vec![(1, 1.0), (1, 0.5)], 1, &SparseQueryOptions::default())
        .await
        .expect("query_sparse");
    assert_eq!(hits[0].distance, -3.0);
}

#[tokio::test]
async fn top_k_truncates_and_ties_break_by_id() {
    let ns = create(common::memory()).await;
    ns.upsert(vec![
        sdoc("c", &[(1, 1.0)]),
        sdoc("a", &[(1, 1.0)]),
        sdoc("b", &[(1, 1.0)]),
    ])
    .await
    .expect("upsert");
    assert_eq!(ids(&ns, &vec![(1, 1.0)], 2).await, ["a", "b"]);
}

#[tokio::test]
async fn an_overwrite_or_a_delete_shadows_an_older_indexed_match() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        ns.upsert(vec![sdoc("a", &[(3, 1.0)]), sdoc("b", &[(3, 0.5)])])
            .await
            .expect("upsert");
        ns.compact(&ROOMY).await.expect("compact");
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .expect("index_sparse");
        let query: SparseVector = vec![(3, 1.0)];
        assert_eq!(ids(&ns, &query, 10).await, ["a", "b"]);

        // Overwritten by a document with no sparse vector: it must vanish.
        ns.upsert(vec![doc("a", &[2.0])]).await.expect("overwrite");
        assert_eq!(ids(&ns, &query, 10).await, ["b"], "{} tail", backend.name);

        // Deleted in the tail.
        ns.delete(vec!["b".into()]).await.expect("delete");
        assert!(ids(&ns, &query, 10).await.is_empty(), "{}", backend.name);

        // The same once those writes are folded into a newer, unindexed segment.
        ns.compact(&ROOMY).await.expect("fold");
        assert!(
            ids(&ns, &query, 10).await.is_empty(),
            "{} folded",
            backend.name
        );

        // A new sparse vector for "a" replaces the old one, with the new weight.
        ns.upsert(vec![sdoc("a", &[(3, 4.0)])])
            .await
            .expect("upsert");
        let hits = ns
            .query_sparse(&query, 10, &SparseQueryOptions::default())
            .await
            .expect("query_sparse");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].distance, -4.0, "{}", backend.name);
    }
}

#[tokio::test]
async fn a_mix_of_indexed_unindexed_and_tail_sources_agrees_with_a_naive_scan() {
    let ns = create(common::memory()).await;
    let mut model: BTreeMap<String, Option<SparseVector>> = BTreeMap::new();
    let mut put = |id: &str, terms: &[(u32, f32)]| {
        model.insert(id.to_string(), Some(terms.to_vec()));
        sdoc(id, terms)
    };

    ns.upsert(vec![put("a", &[(1, 1.0)]), put("b", &[(1, 2.0), (2, 1.0)])])
        .await
        .expect("upsert");
    ns.compact(&ROOMY).await.expect("first fold");
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .expect("index the first segment");

    ns.upsert(vec![put("c", &[(2, 3.0)]), put("a", &[(2, 0.5)])])
        .await
        .expect("upsert");
    ns.compact(&ROOMY)
        .await
        .expect("second fold, left unindexed");

    ns.upsert(vec![put("d", &[(1, 0.25), (2, 0.25)])])
        .await
        .expect("tail");

    let query: SparseVector = vec![(1, 1.0), (2, 1.0)];
    assert_eq!(ids(&ns, &query, 10).await, naive(&model, &query, 10));
    assert_eq!(ids(&ns, &query, 2).await, naive(&model, &query, 2));
}

/// With `raise_to_3`, the namespace moves to segment format 3
/// partway, so later folds and merges write version 3 beside version 2.
async fn random_history(raise_to_3: bool) {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut rng = Lcg(7);
        let mut model: BTreeMap<String, Option<SparseVector>> = BTreeMap::new();

        for step in 0..60 {
            if raise_to_3 && step == 20 {
                ns.upgrade_segment_format(3).await.expect("raise");
            }
            match rng.below(6) {
                0..=2 => {
                    let docs: Vec<Document> = (0..1 + rng.below(3))
                        .map(|_| {
                            let id = format!("d{:02}", rng.below(12));
                            if rng.below(4) == 0 {
                                doc(&id, &[1.0])
                            } else {
                                let mut terms: SparseVector = Vec::new();
                                for _ in 0..1 + rng.below(4) {
                                    let term = rng.below(10) as u32;
                                    if !terms.iter().any(|(t, _)| *t == term) {
                                        // Quarter steps, so sums are exact in f32 and
                                        // the order they are added in cannot matter.
                                        terms.push((term, (1 + rng.below(8)) as f32 * 0.25));
                                    }
                                }
                                sdoc(&id, &terms)
                            }
                        })
                        .collect();
                    for d in &docs {
                        model.insert(d.id.clone(), d.sparse.clone());
                    }
                    ns.upsert(docs).await.expect("upsert");
                }
                3 => {
                    let id = format!("d{:02}", rng.below(12));
                    model.remove(&id);
                    ns.delete(vec![id]).await.expect("delete");
                }
                4 => {
                    let opts = if rng.below(2) == 0 { ROOMY } else { TIGHT };
                    ns.compact(&opts).await.expect("compact");
                }
                _ => {
                    let rebuild = rng.below(3) == 0;
                    ns.index_sparse(&IndexSparseOptions::default().rebuild(rebuild))
                        .await
                        .expect("index_sparse");
                }
            }

            let query: SparseVector = (0..1 + rng.below(3))
                .map(|_| (rng.below(10) as u32, (1 + rng.below(4)) as f32 * 0.5))
                .collect();
            // Duplicate query terms sum, so merge them the same way in the model.
            let mut merged: BTreeMap<u32, f32> = BTreeMap::new();
            for (t, w) in &query {
                *merged.entry(*t).or_insert(0.0) += w;
            }
            let merged: SparseVector = merged.into_iter().collect();

            for k in [1, 3, 100] {
                assert_eq!(
                    ids(&ns, &query, k).await,
                    naive(&model, &merged, k),
                    "{}: step {step}, k {k}, query {query:?}\nmodel {model:?}\nhits {:?}",
                    backend.name,
                    ns.query_sparse(&query, 100, &SparseQueryOptions::default())
                        .await
                        .unwrap()
                        .iter()
                        .map(|h| (h.id.clone(), h.distance))
                        .collect::<Vec<_>>()
                );
            }
        }
        if raise_to_3 {
            let versions = common::live_segment_versions(&*backend.store).await;
            assert!(versions.contains(&3), "{versions:?}");
        }
    }
}

#[tokio::test]
async fn a_random_history_agrees_with_a_naive_scan_at_every_step() {
    random_history(false).await;
}

#[tokio::test]
async fn a_random_history_across_versions_2_and_3_agrees_with_a_naive_scan() {
    random_history(true).await;
}

#[tokio::test]
async fn an_invalid_query_is_refused_before_any_storage_call() {
    let ns = create(common::memory()).await;
    for (query, k) in [
        (vec![(1, 1.0)], 0),
        (Vec::new(), 1),
        (vec![(1, f32::NAN)], 1),
    ] {
        let err = ns
            .query_sparse(&query, k, &SparseQueryOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
    }
}

#[tokio::test]
async fn an_upsert_with_a_bad_sparse_vector_is_refused_and_writes_nothing() {
    let store = common::memory();
    let ns = create(store.clone()).await;
    let before = common::snapshot(&*store).await;
    let too_many: SparseVector = (0..=itzma_core::document::MAX_SPARSE_TERMS as u32)
        .map(|t| (t, 1.0))
        .collect();
    for terms in [vec![(1, 1.0), (1, 2.0)], vec![(1, f32::NAN)], too_many] {
        let err = ns.upsert(vec![sdoc("a", &terms)]).await.unwrap_err();
        assert!(matches!(err, ItzmaError::InvalidVector(_)), "{err:?}");
    }
    assert_eq!(common::snapshot(&*store).await, before);
}

#[tokio::test]
async fn a_damaged_sparse_index_is_an_error_not_a_flat_fallback() {
    let store = common::memory();
    let ns = create(store.clone()).await;
    ns.upsert(vec![sdoc("a", &[(3, 1.0)])])
        .await
        .expect("upsert");
    ns.compact(&ROOMY).await.expect("compact");
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .expect("index_sparse");

    let id = segment::segment_id(1, 1);
    let path = Path::from(format!("docs/segments/{id}/sparse-idx-1.bin"));
    store
        .put(&path, bytes::Bytes::from_static(b"garbage").into())
        .await
        .expect("damage");

    let err = ns
        .query_sparse(&vec![(3, 1.0)], 1, &SparseQueryOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(err, ItzmaError::CorruptSparseIndex { .. }),
        "{err:?}"
    );

    // Rebuilding replaces it with a new generation, and the query works again.
    ns.index_sparse(&IndexSparseOptions::default().rebuild(true))
        .await
        .expect("rebuild");
    assert_eq!(ids(&ns, &vec![(3, 1.0)], 1).await, ["a"]);
}

#[tokio::test]
async fn a_missing_sparse_index_under_an_unchanged_manifest_is_an_error() {
    let store = common::memory();
    let ns = create(store.clone()).await;
    ns.upsert(vec![sdoc("a", &[(3, 1.0)])])
        .await
        .expect("upsert");
    ns.compact(&ROOMY).await.expect("compact");
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .expect("index_sparse");

    let id = segment::segment_id(1, 1);
    store
        .delete(&Path::from(format!("docs/segments/{id}/sparse-idx-1.bin")))
        .await
        .expect("delete");

    let err = ns
        .query_sparse(&vec![(3, 1.0)], 1, &SparseQueryOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(err, ItzmaError::CorruptSparseIndex { .. }),
        "{err:?}"
    );
}

#[tokio::test]
async fn an_indexed_query_fits_a_budget_that_a_whole_read_does_not() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema(64, Metric::L2))
        .await
        .expect("create")
        .with_fetch_policy(itzma_core::FetchPolicy::local());
    let mut rng = Lcg(3);
    let docs: Vec<Document> = (0..2000)
        .map(|i| Document {
            id: format!("d{i:05}"),
            vector: rng.vector(64),
            attrs: None,
            sparse: Some(vec![(i as u32 % 50, 1.0)]),
            payload: None,
            named: Default::default(),
        })
        .collect();
    ns.upsert(docs).await.expect("upsert");
    ns.compact(&ROOMY).await.expect("compact");
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .expect("index_sparse");

    // The data object alone is about half a megabyte.
    let small = Namespace::open(store.clone(), "docs")
        .await
        .expect("open")
        .with_read_budget(300_000)
        .with_fetch_policy(itzma_core::FetchPolicy::local());
    let hits = small
        .query_sparse(&vec![(7, 1.0)], 5, &SparseQueryOptions::default())
        .await
        .expect("an indexed query must fit");
    assert_eq!(hits.len(), 5);

    // The same namespace unindexed needs the whole sidecar and data object.
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .expect("noop");
    itzma_core::manifest::update(&*store, "docs", |m| m.sparse_indexes.clear())
        .await
        .expect("drop the entry");
    let err = small
        .query_sparse(&vec![(7, 1.0)], 5, &SparseQueryOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(err, ItzmaError::ReadBudgetExceeded { .. }),
        "{err:?}"
    );
}

/// Ids are resolved down the ranking in growing chunks, so a tie at the
/// `top_k`th score has to be followed past the first chunk.
#[tokio::test]
async fn a_tie_at_the_cut_off_is_resolved_by_id_across_chunks() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let mut docs: Vec<Document> = (0..600)
            .map(|i| sdoc(&format!("d{i:03}"), &[(1, 1.0)]))
            .collect();
        docs.push(sdoc("z", &[(1, 2.0)]));
        ns.upsert(docs).await.expect("upsert");
        ns.compact(&ROOMY).await.expect("compact");
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .expect("index_sparse");

        assert_eq!(
            ids(&ns, &vec![(1, 1.0)], 3).await,
            ["z", "d000", "d001"],
            "{}",
            backend.name
        );
    }
}

/// The best-scoring rows of an indexed segment are all overwritten by a newer
/// source, so the answer lies far down the ranking, past several chunks.
#[tokio::test]
async fn a_deeply_shadowed_ranking_still_gives_the_exact_answer() {
    for backend in cas_backends() {
        let ns = create(backend.store.clone()).await;
        let docs: Vec<Document> = (0..300)
            .map(|i| sdoc(&format!("d{i:03}"), &[(1, 1.0 + i as f32 * 0.25)]))
            .collect();
        ns.upsert(docs).await.expect("upsert");
        ns.compact(&ROOMY).await.expect("compact");
        ns.index_sparse(&IndexSparseOptions::default())
            .await
            .expect("index_sparse");
        // The 150 highest scores now hold no term, and the tail says so.
        let replaced: Vec<Document> = (150..300)
            .map(|i| sdoc(&format!("d{i:03}"), &[(2, 1.0)]))
            .collect();
        ns.upsert(replaced).await.expect("overwrite");

        assert_eq!(
            ids(&ns, &vec![(1, 1.0)], 4).await,
            ["d149", "d148", "d147", "d146"],
            "{}",
            backend.name
        );
    }
}

/// A second sparse query over an unchanged tail lists the WAL
/// once and fetches nothing but the manifest.
#[tokio::test]
async fn an_unchanged_tail_is_listed_but_not_fetched_again() {
    let counting = Arc::new(CountingStore::default());
    let ns = create(counting.clone()).await;
    for i in 0..3u32 {
        ns.upsert(vec![sdoc(&format!("d{i}"), &[(i, 1.0), (7, 0.5)])])
            .await
            .unwrap();
    }
    let query: SparseVector = vec![(7, 1.0)];
    let first = ids(&ns, &query, 10).await;
    assert_eq!(first.len(), 3);
    counting.reset();
    assert_eq!(ids(&ns, &query, 10).await, first);
    assert_eq!(counting.lists(), 1);
    let paths = counting.paths();
    assert_eq!(paths.len(), 1, "{paths:?}");
    assert!(paths[0].ends_with("manifest/current.json"), "{paths:?}");
}

/// Float addition is not associative, so the order an indexed query sums a
/// row's terms in is part of its answer. It was the order of a `HashMap`,
/// which differs on every run; it is now ascending term id, the order of a
/// document whose terms are ascending, so the bits equal the flat path's.
#[tokio::test]
async fn an_indexed_query_scores_in_a_fixed_order_and_matches_the_flat_bits() {
    let ns = create(common::memory()).await;
    let weight = |d: u32, t: u32| {
        0.1 + ((d * 7 + t * 13) % 11) as f32 * 0.37 + if t.is_multiple_of(5) { 1e4 } else { 0.0 }
    };
    let docs: Vec<Document> = (0..30u32)
        .map(|d| {
            let terms: Vec<(u32, f32)> = (0..40u32).map(|t| (t, weight(d, t))).collect();
            sdoc(&format!("d{d:02}"), &terms)
        })
        .collect();
    ns.upsert(docs).await.expect("upsert");
    ns.compact(&ROOMY).await.expect("compact");
    let query: SparseVector = (0..40u32)
        .map(|t| {
            (
                t,
                0.05 + ((t * 3) % 7) as f32 * 0.3 + if t.is_multiple_of(4) { 1e3 } else { 0.0 },
            )
        })
        .collect();
    let bits = |hits: Vec<itzma_core::Hit>| -> Vec<(String, u32)> {
        hits.into_iter()
            .map(|h| (h.id, h.distance.to_bits()))
            .collect()
    };
    let flat = bits(
        ns.query_sparse(&query, 30, &SparseQueryOptions::default())
            .await
            .expect("flat"),
    );
    assert_eq!(flat.len(), 30);
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .expect("index_sparse");
    // Every call builds its own `HashMap`, with its own random order.
    for run in 0..60 {
        let indexed = bits(
            ns.query_sparse(&query, 30, &SparseQueryOptions::default())
                .await
                .expect("indexed"),
        );
        assert_eq!(indexed, flat, "run {run}");
    }
}

fn indexed_schema() -> itzma_core::Schema {
    schema(1, Metric::L2).with_attrs(
        itzma_core::AttrSchema::new()
            .indexed_field("price", itzma_core::AttrType::Number)
            .field("filler", itzma_core::AttrType::Text),
    )
}

/// Like `sdoc`, but with `price` (indexed) and a large non-indexed `filler`
/// field, and a term every document shares (at a weight scrambled by `rng`,
/// so the ranking's row order is decorrelated from insertion order the way
/// a real corpus's term weights are, not tied and broken by row number)
/// so a sparse query over the whole segment always has candidates to filter.
fn priced_sdoc(id: &str, price: f64, rng: &mut Lcg) -> Document {
    let weight = 1.0 + rng.next_f32().abs();
    Document {
        id: id.into(),
        vector: vec![1.0],
        attrs: Some(serde_json::json!({"price": price, "filler": "x".repeat(1000)})),
        sparse: Some(vec![(1, weight)]),
        payload: None,
        named: Default::default(),
    }
}

#[tokio::test]
async fn a_filtered_sparse_query_through_an_attribute_index_matches_the_naive_answer() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", indexed_schema())
        .await
        .unwrap();
    let mut rng = Lcg(3);
    let docs: Vec<Document> = (0..300)
        .map(|i| priced_sdoc(&format!("d{i:04}"), f64::from(i % 10), &mut rng))
        .collect();
    ns.upsert(docs.clone()).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();

    let mut matching: Vec<String> = docs
        .iter()
        .filter(|d| d.attrs.as_ref().is_some_and(|a| a["price"] == 7.0))
        .map(|d| d.id.clone())
        .collect();
    matching.sort();
    let predicate = itzma_core::Predicate::number("price", itzma_core::Compare::Eq, 7.0);
    let options = SparseQueryOptions::default().filter(Some(predicate));
    let mut got = ns
        .query_sparse(&vec![(1, 1.0)], 100, &options)
        .await
        .unwrap()
        .into_iter()
        .map(|hit| hit.id)
        .collect::<Vec<_>>();
    got.sort();
    assert_eq!(got, matching);
}

/// Builds and compacts the same 2000-document, heavy-attrs, sparse-indexed
/// namespace over a fresh `CountingStore`, so a test can measure exactly one
/// call's bytes.
async fn heavy_indexed_namespace(store: Arc<CountingStore>) -> Namespace {
    let ns = Namespace::create(store as Arc<dyn ObjectStore>, "docs", indexed_schema())
        .await
        .unwrap()
        .with_fetch_policy(itzma_core::FetchPolicy::local());
    let mut rng = Lcg(9);
    let docs: Vec<Document> = (0..2000)
        .map(|i| priced_sdoc(&format!("d{i:04}"), f64::from(i % 100), &mut rng))
        .collect();
    ns.upsert(docs).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    ns
}

#[tokio::test]
async fn a_filtered_sparse_query_through_an_attribute_index_reads_fewer_bytes_than_without_it() {
    let predicate = itzma_core::Predicate::number("price", itzma_core::Compare::Eq, 7.0);
    let options = SparseQueryOptions::default().filter(Some(predicate));
    let query = vec![(1, 1.0)];

    let without_index = Arc::new(CountingStore::default());
    let ns = heavy_indexed_namespace(without_index.clone()).await;
    without_index.reset();
    let hits = ns.query_sparse(&query, 5, &options).await.unwrap();
    assert_eq!(hits.len(), 5);
    let bytes_without = without_index.bytes();

    let with_index = Arc::new(CountingStore::default());
    let ns = heavy_indexed_namespace(with_index.clone()).await;
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();
    with_index.reset();
    let hits = ns.query_sparse(&query, 5, &options).await.unwrap();
    assert_eq!(hits.len(), 5);
    for hit in &hits {
        assert_eq!(hit.attrs.as_ref().unwrap()["price"], 7.0);
    }
    let bytes_with = with_index.bytes();

    // Every document shares term 1, so the ranking walks far down (in
    // growing chunks) before finding 5 that also match `price` (1/100 of
    // the rows). `ids_of`/unshadowing cost is unaffected by pruning and
    // dominates, so the saving is real but modest: only `attrs_of` shrinks.
    assert!(
        bytes_with < bytes_without * 9 / 10,
        "with an attribute index: {bytes_with} bytes; without: {bytes_without} bytes"
    );
}
