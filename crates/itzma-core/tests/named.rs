//! The `Named` source: a search over a named vector field equals
//! brute force over the records that have the field, at every stage a
//! namespace passes through, with the field's own dimension and metric.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::Lcg;
use common::faulty::FaultyStore;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::predicate::Compare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, Fusion, GroupBy, IndexKind, IndexOptions,
    ItzmaError, Metric, NamedSource, Namespace, Predicate, Schema, SearchRequest, SourceSpec,
    VectorField,
};
use object_store::ObjectStore;

const MANY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(2, Metric::L2)
        .with_attrs(
            AttrSchema::new()
                .field("tag", AttrType::Text)
                .indexed_field("k", AttrType::Number),
        )
        .with_vector_field("title", VectorField::new(3, Metric::Cosine))
        .with_vector_field("body", VectorField::new(4, Metric::L2))
}

/// The model of a namespace: each id's newest document.
#[derive(Default)]
struct Model(BTreeMap<String, Document>);

impl Model {
    fn upsert(&mut self, docs: &[Document]) {
        for d in docs {
            self.0.insert(d.id.clone(), d.clone());
        }
    }

    fn delete(&mut self, ids: &[&str]) {
        for id in ids {
            self.0.remove(*id);
        }
    }

    /// The ids of the `k` nearest records that have `field`, brute force.
    fn nearest(
        &self,
        field: &str,
        query: &[f32],
        k: usize,
        keep: impl Fn(&Document) -> bool,
    ) -> Vec<String> {
        let metric = if field == "title" {
            Metric::Cosine
        } else {
            Metric::L2
        };
        let mut scored: Vec<(f64, &str)> = self
            .0
            .values()
            .filter(|d| keep(d))
            .filter_map(|d| {
                d.named
                    .get(field)
                    .map(|v| (distance(metric, query, v), d.id.as_str()))
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
        scored
            .into_iter()
            .take(k)
            .map(|(_, id)| id.to_owned())
            .collect()
    }
}

fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    match metric {
        Metric::Cosine => {
            let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            1.0 - dot / (na * nb)
        }
        Metric::Dot => -dot,
        _ => a
            .iter()
            .zip(b)
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
            .sum(),
    }
}

/// Record `n`: a vector for `title` unless `n` is a multiple of 5, for
/// `body` unless it is a multiple of 3 (so some have both, some one, a few
/// none), values from `rng`.
fn doc(n: usize, rng: &mut Lcg) -> Document {
    let mut named = BTreeMap::new();
    if !n.is_multiple_of(5) {
        named.insert("title".to_owned(), rng.vector(3));
    }
    if !n.is_multiple_of(3) {
        named.insert("body".to_owned(), rng.vector(4));
    }
    Document {
        id: format!("d{n:04}"),
        vector: rng.vector(2),
        attrs: Some(serde_json::json!({ "tag": format!("t{}", n % 4), "k": n % 50 })),
        sparse: None,
        payload: None,
        named,
    }
}

fn named_request(field: &str, query: Vec<f32>, k: usize) -> SearchRequest {
    let mut request = SearchRequest::dense(vec![0.0, 0.0], k);
    request.sources[0] = SourceSpec::Named(NamedSource::new(field, query).rerank(None));
    request
}

async fn ids(ns: &Namespace, request: &SearchRequest) -> Vec<String> {
    ns.search(request)
        .await
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect()
}

async fn check(ns: &Namespace, model: &Model, stage: &str) {
    let mut rng = Lcg(77);
    for (field, dim) in [("title", 3), ("body", 4)] {
        for round in 0..4 {
            let query = rng.vector(dim);
            for k in [1, 5, 12] {
                let got = ids(ns, &named_request(field, query.clone(), k)).await;
                let want = model.nearest(field, &query, k, |_| true);
                assert_eq!(got, want, "{stage}, {field}, round {round}, k {k}");
            }
        }
    }
}

fn indexed(field: &str) -> IndexOptions {
    IndexOptions::default()
        .min_rows(0)
        .nlist(Some(1))
        .field(Some(field.to_owned()))
}

async fn write(ns: &Namespace, model: &mut Model, rng: &mut Lcg, from: usize, count: usize) {
    let docs: Vec<Document> = (from..from + count).map(|n| doc(n, rng)).collect();
    model.upsert(&docs);
    ns.upsert(docs).await.unwrap();
}

async fn set_level(store: &dyn ObjectStore, level: u32) {
    use object_store::ObjectStoreExt;
    let (mut m, _) = itzma_core::manifest::load(store, "docs").await.unwrap();
    m.wal_format = level;
    store
        .put(
            &itzma_core::manifest::manifest_path("docs"),
            serde_json::to_vec(&m).unwrap().into(),
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn a_named_source_equals_brute_force_at_every_stage() {
    for b in common::cas_backends() {
        eprintln!("backend: {}", b.name);
        let ns = Namespace::create(b.store.clone(), "docs", schema())
            .await
            .unwrap();
        let mut rng = Lcg(5);
        let mut model = Model::default();
        write(&ns, &mut model, &mut rng, 0, 60).await;
        check(&ns, &model, "WAL tail").await;
        ns.compact(&MANY).await.unwrap();
        check(&ns, &model, "folded").await;
        ns.index(&indexed("title")).await.unwrap();
        ns.index(&indexed("body").kind(IndexKind::Hnsw))
            .await
            .unwrap();
        check(&ns, &model, "indexed").await;
        write(&ns, &mut model, &mut rng, 60, 40).await;
        ns.compact(&MANY).await.unwrap();
        check(&ns, &model, "an unindexed segment after an indexed one").await;
        write(&ns, &mut model, &mut rng, 100, 20).await;
        check(&ns, &model, "indexed, unindexed and tail").await;
        ns.compact(&MANY).await.unwrap();
        ns.compact(&TIGHT).await.unwrap();
        check(&ns, &model, "merged").await;
        ns.index(&indexed("title")).await.unwrap();
        check(&ns, &model, "merged and indexed").await;
    }
}

#[tokio::test]
async fn a_record_without_the_field_is_never_a_candidate_and_a_newer_one_hides_an_older() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut rng = Lcg(9);
    let mut model = Model::default();
    write(&ns, &mut model, &mut rng, 1, 30).await;
    ns.compact(&MANY).await.unwrap();
    ns.index(&indexed("title")).await.unwrap();
    // d0001 has a title; replace it by a copy without one: it must vanish
    // from the title source though its older copy is indexed.
    let mut bare = doc(1, &mut rng);
    bare.named.remove("title");
    model.upsert(std::slice::from_ref(&bare));
    ns.upsert(vec![bare]).await.unwrap();
    check(&ns, &model, "newer without the field in the tail").await;
    ns.compact(&MANY).await.unwrap();
    check(&ns, &model, "newer without the field folded").await;
    // A deletion hides it too.
    model.delete(&["d0002"]);
    ns.delete(vec!["d0002".into()]).await.unwrap();
    check(&ns, &model, "deleted").await;
    let hits = ids(&ns, &named_request("title", vec![1.0, 0.0, 0.0], 100)).await;
    assert!(!hits.contains(&"d0001".to_owned()) && !hits.contains(&"d0002".to_owned()));
}

#[tokio::test]
async fn a_named_source_uses_its_fields_metric_not_the_default() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mk = |id: &str, title: Vec<f32>| {
        let mut d = doc(1, &mut Lcg(1));
        d.id = id.into();
        d.named = [("title".to_owned(), title)].into();
        d
    };
    // Under cosine the long vector along the query is the nearest; under L2
    // the short one would be.
    ns.upsert(vec![
        mk("long-aligned", vec![100.0, 0.0, 0.0]),
        mk("short-off", vec![0.9, 0.5, 0.0]),
    ])
    .await
    .unwrap();
    let got = ids(&ns, &named_request("title", vec![1.0, 0.0, 0.0], 2)).await;
    assert_eq!(got, ["long-aligned", "short-off"]);
}

#[tokio::test]
async fn an_unknown_field_or_a_wrong_dimension_is_refused_before_any_read() {
    let faulty = FaultyStore::new(common::memory());
    let store: Arc<dyn ObjectStore> = faulty.clone();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    faulty.reset_ops();
    for request in [
        named_request("nope", vec![1.0, 0.0, 0.0], 3),
        named_request("title", vec![1.0, 0.0], 3),
        named_request("title", vec![0.0, 0.0, 0.0], 3),
        named_request("body", vec![f32::NAN, 0.0, 0.0, 0.0], 3),
    ] {
        let err = ns.search(&request).await.unwrap_err();
        assert!(
            matches!(
                err,
                ItzmaError::InvalidVector(_) | ItzmaError::DimensionMismatch { .. }
            ),
            "{err:?}"
        );
    }
    assert_eq!(faulty.ops(), 0);
}

/// Two fields fuse: a record found by both appears once, with a match for
/// each source, labels and ranks, under RRF and under best rank.
#[tokio::test]
async fn title_and_body_sources_fuse_with_the_shared_record_once() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(3);
    let mut model = Model::default();
    write(&ns, &mut model, &mut rng, 1, 60).await;
    ns.compact(&MANY).await.unwrap();
    let title_q = rng.vector(3);
    let body_q = rng.vector(4);
    for fusion in [
        Fusion::Rrf {
            k: 60,
            weights: None,
        },
        Fusion::BestRank,
    ] {
        let mut request = SearchRequest::dense(vec![0.0, 0.0], 10).fusion(Some(fusion.clone()));
        request.sources[0] = SourceSpec::Named(
            NamedSource::new("title", title_q.clone())
                .rerank(None)
                .label("title"),
        );
        let request = request.source(SourceSpec::Named(
            NamedSource::new("body", body_q.clone())
                .rerank(None)
                .label("body"),
        ));
        let response = ns.search(&request).await.unwrap();
        let by_title = model.nearest("title", &title_q, 20, |_| true);
        let by_body = model.nearest("body", &body_q, 20, |_| true);
        let ids: Vec<&str> = response.hits.iter().map(|h| h.id.as_str()).collect();
        let mut seen = std::collections::BTreeSet::new();
        assert!(
            ids.iter().all(|id| seen.insert(*id)),
            "{fusion:?}: a record twice"
        );
        let shared = by_title
            .iter()
            .find(|id| by_body.contains(id) && ids.contains(&id.as_str()))
            .expect("the fixture shares a record");
        let hit = response.hits.iter().find(|h| &h.id == shared).unwrap();
        assert_eq!(hit.sources.len(), 2, "{fusion:?}");
        let labels: Vec<_> = hit.sources.iter().map(|m| m.label.as_deref()).collect();
        assert_eq!(labels, [Some("title"), Some("body")]);
        let title_rank = by_title.iter().position(|id| id == shared).unwrap() as u32 + 1;
        assert_eq!(hit.sources[0].rank, title_rank);
    }
}

/// A filter applies inside a named source, through the attribute index when
/// it resolves few rows (filter-first), and the answer is the filtered model's.
#[tokio::test]
async fn a_filter_applies_inside_a_named_source_including_filter_first() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(21);
    let mut model = Model::default();
    write(&ns, &mut model, &mut rng, 1, 400).await;
    ns.compact(&MANY).await.unwrap();
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();
    ns.index(&indexed("title")).await.unwrap();
    let query = rng.vector(3);
    for (name, filter) in [
        ("rare", Predicate::number("k", Compare::Eq, 7.0)),
        (
            "loose",
            Predicate::text("tag", itzma_core::TextCompare::Eq, "t1"),
        ),
    ] {
        let keep = |d: &Document| {
            let attrs = d.attrs.as_ref().unwrap();
            match name {
                "rare" => attrs["k"] == 7,
                _ => attrs["tag"] == "t1",
            }
        };
        let request = named_request("title", query.clone(), 8).filter(Some(filter));
        let got = ids(&ns, &request).await;
        assert_eq!(got, model.nearest("title", &query, 8, keep), "{name}");
    }
}

/// Pins and diversity work over a named source the way they do over a dense
/// one.
#[tokio::test]
async fn pins_and_diversity_work_over_a_named_source() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(31);
    let mut model = Model::default();
    write(&ns, &mut model, &mut rng, 1, 80).await;
    ns.compact(&MANY).await.unwrap();
    let query = rng.vector(3);
    let pinned = named_request("title", query.clone(), 10)
        .pin(itzma_core::Pin::Ids(vec!["d0008".to_owned()]));
    assert_eq!(ids(&ns, &pinned).await[0], "d0008");
    let diverse = named_request("title", query, 10).diversity(Some(
        itzma_core::Diversity::new().group_by(GroupBy::new("tag", 2)),
    ));
    let got = ids(&ns, &diverse).await;
    assert!(!got.is_empty() && got.len() <= 8, "{got:?}");
}

/// A named source and a default one in one batch, each as it would be alone.
#[tokio::test]
async fn named_and_default_sources_in_one_batch() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(41);
    let mut model = Model::default();
    write(&ns, &mut model, &mut rng, 1, 50).await;
    ns.compact(&MANY).await.unwrap();
    let requests = vec![
        named_request("title", rng.vector(3), 5),
        SearchRequest::dense(rng.vector(2), 5),
        named_request("body", rng.vector(4), 5),
    ];
    let batch = ns.search_batch(&requests).await.unwrap();
    for (request, got) in requests.iter().zip(&batch) {
        let alone = ids(&ns, request).await;
        let got: Vec<String> = got
            .as_ref()
            .unwrap()
            .hits
            .iter()
            .map(|h| h.id.clone())
            .collect();
        assert_eq!(got, alone);
    }
}

#[tokio::test]
async fn a_named_search_future_is_send() {
    let store = common::memory();
    let ns = Arc::new(Namespace::create(store, "docs", schema()).await.unwrap());
    let again = Arc::clone(&ns);
    let hits = tokio::spawn(async move {
        again
            .search(&named_request("title", vec![1.0, 0.0, 0.0], 3))
            .await
    })
    .await
    .unwrap()
    .unwrap();
    assert!(hits.hits.is_empty());
}

/// A namespace one level under the named vector level refuses a named source
/// before it reads anything.
#[tokio::test]
async fn a_namespace_below_level_14_refuses_a_named_search_before_any_read() {
    let faulty = FaultyStore::new(common::memory());
    let store: Arc<dyn ObjectStore> = faulty.clone();
    Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    set_level(&*store, itzma_core::wal::NAMED_VECTORS_FORMAT_VERSION - 1).await;
    let ns = Namespace::open(store, "docs").await.unwrap();
    faulty.reset_ops();
    let err = ns
        .search(&named_request("title", vec![1.0, 0.0, 0.0], 3))
        .await
        .unwrap_err();
    assert!(matches!(err, ItzmaError::WalFormatTooOld { .. }), "{err:?}");
    assert!(
        faulty.ops() <= 1,
        "only the manifest read: {}",
        faulty.ops()
    );
}

/// A randomized model over upserts, deletes, folds, merges and index builds.
#[tokio::test]
async fn a_random_history_equals_brute_force_after_every_step() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(1234);
    let mut model = Model::default();
    let mut next = 0usize;
    let mut roll = Lcg(99);
    for step in 0..40 {
        match roll.below(7) {
            0 | 1 => {
                let count = 5 + roll.below(20) as usize;
                write(&ns, &mut model, &mut rng, next, count).await;
                next += count;
            }
            2 if next > 0 => {
                // Rewrite an old id, sometimes without its vectors.
                let n = roll.below(next as u64) as usize;
                let mut d = doc(n, &mut rng);
                if roll.below(2) == 0 {
                    d.named.clear();
                }
                model.upsert(std::slice::from_ref(&d));
                ns.upsert(vec![d]).await.unwrap();
            }
            3 if next > 0 => {
                let id = format!("d{:04}", roll.below(next as u64));
                model.delete(&[id.as_str()]);
                ns.delete(vec![id]).await.unwrap();
            }
            4 => {
                ns.compact(&MANY).await.unwrap();
            }
            5 => {
                ns.compact(&TIGHT).await.unwrap();
            }
            _ => {
                let field = if step % 2 == 0 { "title" } else { "body" };
                ns.index(&indexed(field)).await.unwrap();
            }
        }
        check(&ns, &model, &format!("random step {step}")).await;
    }
}

/// The trace shows which sources a named search read: an indexed segment for
/// an indexed field, a flat run for one without an index, and filter-first
/// for a selective filter.
#[tokio::test]
async fn the_trace_shows_the_named_index_a_flat_run_and_filter_first() {
    use itzma_core::{SourceLabel, SourcePlan, TraceLevel};
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(51);
    let mut model = Model::default();
    write(&ns, &mut model, &mut rng, 1, 300).await;
    ns.compact(&MANY).await.unwrap();
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();
    ns.index(&indexed("title")).await.unwrap();
    let traced = |field: &str, dim: usize, filter: Option<Predicate>| {
        named_request(field, Lcg(2).vector(dim), 5)
            .filter(filter)
            .trace(TraceLevel::Counts)
    };
    let title = ns.search(&traced("title", 3, None)).await.unwrap();
    let source = &title.trace.unwrap().sources[0];
    assert!(
        matches!(source.source, SourceLabel::Segment { .. }),
        "{source:?}"
    );
    let body = ns.search(&traced("body", 4, None)).await.unwrap();
    let source = &body.trace.unwrap().sources[0];
    assert!(
        matches!(source.source, SourceLabel::Run { .. }),
        "{source:?}"
    );
    assert_eq!(
        ns.search(&traced("title", 3, None))
            .await
            .unwrap()
            .trace
            .unwrap()
            .sources[0]
            .field
            .as_deref(),
        Some("title")
    );
    let default = SearchRequest::dense(Lcg(2).vector(2), 3).trace(TraceLevel::Counts);
    let trace = ns.search(&default).await.unwrap().trace.unwrap();
    assert!(trace.sources.iter().all(|s| s.field.is_none()));
    assert!(!serde_json::to_string(&trace).unwrap().contains("\"field\""));
    let rare = Predicate::number("k", Compare::Eq, 7.0);
    let first = ns.search(&traced("title", 3, Some(rare))).await.unwrap();
    let source = &first.trace.unwrap().sources[0];
    assert!(
        matches!(source.plan, SourcePlan::FilterFirst { .. }),
        "{source:?}"
    );
}

/// More than 256 records have each field, so the sidecar has several blocks and
/// the index's rows cross block and 64-row bitmap word edges on the way back to
/// segment rows.
#[tokio::test]
async fn a_field_over_several_blocks_equals_brute_force_flat_and_indexed() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut rng = Lcg(808);
    let mut model = Model::default();
    write(&ns, &mut model, &mut rng, 1, 900).await;
    ns.compact(&MANY).await.unwrap();
    check(&ns, &model, "several blocks, flat").await;
    ns.index(&indexed("title")).await.unwrap();
    ns.index(&indexed("body").kind(IndexKind::Hnsw))
        .await
        .unwrap();
    check(&ns, &model, "several blocks, indexed").await;
    let rare = Predicate::number("k", Compare::Eq, 7.0);
    let query = rng.vector(3);
    let got = ids(
        &ns,
        &named_request("title", query.clone(), 6).filter(Some(rare)),
    )
    .await;
    let want = model.nearest("title", &query, 6, |d| d.attrs.as_ref().unwrap()["k"] == 7);
    assert_eq!(got, want);
}
