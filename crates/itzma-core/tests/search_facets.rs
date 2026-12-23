//! Facets with an explicit scope: `Eligible` counts every live
//! record that passes the filter, `Candidates` the fused window, `Page` the
//! returned hits.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use common::counting::CountingStore;
use common::synth;
use itzma_core::predicate::Compare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, FacetScope, FacetSpec, ItzmaError, Metric,
    Namespace, Predicate, Schema, SearchRequest, SearchResponse,
};
use serde_json::json;

const DIM: usize = 4;

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("k", AttrType::Number)
            .field("g", AttrType::Text)
            .field("tags", AttrType::TextSet)
            .field("loc", AttrType::GeoPoint),
    )
}

fn doc(id: &str, k: u64, g: &str) -> Document {
    Document {
        id: id.into(),
        vector: vec![k as f32, 0.0, 0.0, 0.0],
        attrs: Some(json!({ "k": k, "g": g, "tags": [g, "all"] })),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

/// What the namespace should hold after the writes below, by id.
type Model = BTreeMap<String, (u64, String)>;

/// 300 folded records, then updates and deletes folded into a second
/// segment, then a WAL tail with more of both.
async fn written(ns: &Namespace) -> Model {
    let mut model = Model::new();
    let base: Vec<Document> = synth::records(3, "d", 300, DIM, 10)
        .into_iter()
        .map(|d| {
            let k = d.attrs.as_ref().unwrap()["k"].as_u64().unwrap();
            let g = d.attrs.as_ref().unwrap()["g"].as_str().unwrap().to_owned();
            model.insert(d.id.clone(), (k, g.clone()));
            doc(&d.id, k, &g)
        })
        .collect();
    ns.upsert(base).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    // A newer version changes its group; a delete hides an older record.
    let mut changed = Vec::new();
    for i in (0..300).step_by(7) {
        let id = format!("d-{i:04}");
        model.insert(id.clone(), (i as u64 % 10, "moved".into()));
        changed.push(doc(&id, i as u64 % 10, "moved"));
    }
    ns.upsert(changed).await.unwrap();
    let gone: Vec<String> = (0..300).step_by(11).map(|i| format!("d-{i:04}")).collect();
    ns.delete(gone.clone()).await.unwrap();
    gone.iter().for_each(|id| {
        model.remove(id);
    });
    ns.compact(&CompactionOptions::default()).await.unwrap();
    // The tail: one more change and one more delete, not folded.
    ns.upsert(vec![doc("d-0001", 9, "tail"), doc("t-new", 2, "tail")])
        .await
        .unwrap();
    model.insert("d-0001".into(), (9, "tail".into()));
    model.insert("t-new".into(), (2, "tail".into()));
    ns.delete(vec!["d-0002".into()]).await.unwrap();
    model.remove("d-0002");
    model
}

/// A filter and the rule a naive count applies for it.
type Case = (Option<Predicate>, Box<dyn Fn(u64) -> bool>);

fn naive(model: &Model, keep: impl Fn(u64) -> bool) -> Vec<(String, u64)> {
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for (k, g) in model.values() {
        if keep(*k) {
            *counts.entry(g.clone()).or_default() += 1;
        }
    }
    let mut counts: Vec<(String, u64)> = counts.into_iter().collect();
    counts.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    counts
}

fn counts_of(response: &SearchResponse, at: usize) -> Vec<(String, u64)> {
    response.facets[at]
        .counts
        .iter()
        .map(|c| (c.value.as_str().unwrap().to_owned(), c.count))
        .collect()
}

fn facet_request(scope: FacetScope) -> SearchRequest {
    SearchRequest::dense(vec![0.0; DIM], 10).facets(vec![FacetSpec::new("g", scope, 50)])
}

#[tokio::test]
async fn eligible_counts_equal_a_naive_count_over_the_whole_namespace() {
    for backend in common::cas_backends() {
        let ns = Namespace::create(backend.store.clone(), "docs", schema())
            .await
            .unwrap();
        let model = written(&ns).await;
        let all = ns
            .search(&facet_request(FacetScope::Eligible))
            .await
            .unwrap();
        assert_eq!(counts_of(&all, 0), naive(&model, |_| true));
        assert_eq!(all.facets[0].scope, FacetScope::Eligible);
        let filtered = ns
            .search(
                &facet_request(FacetScope::Eligible).filter(Some(Predicate::number(
                    "k",
                    Compare::Lt,
                    5.0,
                ))),
            )
            .await
            .unwrap();
        assert_eq!(counts_of(&filtered, 0), naive(&model, |k| k < 5));
    }
}

#[tokio::test]
async fn eligible_ignores_top_k_and_the_sources_and_works_with_no_hits() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let model = written(&ns).await;
    for top_k in [0, 1, 25] {
        let mut request = facet_request(FacetScope::Eligible);
        request.top_k = top_k;
        let response = ns.search(&request).await.unwrap();
        assert_eq!(response.hits.len(), top_k.min(25));
        assert_eq!(counts_of(&response, 0), naive(&model, |_| true));
    }
}

#[tokio::test]
async fn page_counts_equal_the_returned_hits_and_candidates_the_window() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    written(&ns).await;
    let page = ns.search(&facet_request(FacetScope::Page)).await.unwrap();
    let mut by_hits: BTreeMap<String, u64> = BTreeMap::new();
    for hit in &page.hits {
        let g = hit.attrs.as_ref().unwrap()["g"].as_str().unwrap();
        *by_hits.entry(g.to_owned()).or_default() += 1;
    }
    let total: u64 = by_hits.values().sum();
    assert_eq!(total, page.hits.len() as u64);
    assert_eq!(counts_of(&page, 0).iter().map(|c| c.1).sum::<u64>(), total);
    for (value, count) in counts_of(&page, 0) {
        assert_eq!(by_hits[&value], count);
    }
    assert_eq!(page.facets[0].scope, FacetScope::Page);

    // The window is the source's depth (at least 20 here), so it holds at
    // least the page and says it is not the collection.
    let window = ns
        .search(&facet_request(FacetScope::Candidates))
        .await
        .unwrap();
    assert_eq!(window.facets[0].scope, FacetScope::Candidates);
    let seen: u64 = counts_of(&window, 0).iter().map(|c| c.1).sum();
    assert!(seen >= total);
}

#[tokio::test]
async fn every_facet_names_its_scope_in_the_json() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    written(&ns).await;
    let request = SearchRequest::dense(vec![0.0; DIM], 5).facets(vec![
        FacetSpec::new("g", FacetScope::Page, 3),
        FacetSpec::new("g", FacetScope::Eligible, 3),
        FacetSpec::new("k", FacetScope::Candidates, 3),
    ]);
    let json = serde_json::to_value(ns.search(&request).await.unwrap()).unwrap();
    let scopes: Vec<&str> = json["facets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["scope"].as_str().unwrap())
        .collect();
    assert_eq!(scopes, ["page", "eligible", "candidates"]);
}

/// The same counts on version 2 and version 3 segments, whether the filter is
/// absent, matches some blocks or none, or is a `Not` over a number.
#[tokio::test]
async fn eligible_counts_equal_the_naive_count_on_versions_2_and_3() {
    for level in [2, 3] {
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let ns = Namespace::create(store, "docs", schema()).await.unwrap();
        ns.upgrade_segment_format(level).await.unwrap();
        let model = written(&ns).await;
        let cases: Vec<Case> = vec![
            (None, Box::new(|_| true)),
            (
                Some(Predicate::number("k", Compare::Lt, 5.0)),
                Box::new(|k| k < 5),
            ),
            (
                Some(Predicate::number("k", Compare::Gt, 100.0)),
                Box::new(|_| false),
            ),
            (
                Some(Predicate::Not(Box::new(Predicate::number(
                    "k",
                    Compare::Lt,
                    5.0,
                )))),
                Box::new(|k| k >= 5),
            ),
        ];
        for (filter, keep) in cases {
            let response = ns
                .search(&facet_request(FacetScope::Eligible).filter(filter))
                .await
                .unwrap();
            assert_eq!(
                counts_of(&response, 0),
                naive(&model, keep),
                "level {level}"
            );
        }
    }
}

/// A facet on one field reads that field's column, not the whole attribute
/// block, on a version 3 segment .
#[tokio::test]
async fn an_eligible_facet_on_one_field_reads_less_on_version_3() {
    let mut bytes = Vec::new();
    for level in [2, 3] {
        let counting = Arc::new(CountingStore::default());
        let schema = Schema::new(DIM, Metric::L2).with_attrs(
            AttrSchema::new()
                .field("g", AttrType::Text)
                .field("blob", AttrType::Text),
        );
        let ns = Namespace::create(counting.clone(), "docs", schema)
            .await
            .unwrap()
            .with_fetch_policy(itzma_core::FetchPolicy::local());
        common::set_segment_format(&*counting, level).await;
        let mut state = 7u64;
        let docs: Vec<Document> = (0..2000)
            .map(|i| {
                let blob: String = (0..250)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        format!("{:04x}", (state >> 33) & 0xffff)
                    })
                    .collect();
                Document {
                    id: format!("d-{i:05}"),
                    vector: vec![i as f32, 0.0, 0.0, 0.0],
                    attrs: Some(json!({ "g": format!("g{}", i % 4), "blob": blob })),
                    sparse: None,
                    payload: None,
                    named: Default::default(),
                }
            })
            .collect();
        ns.upsert(docs).await.unwrap();
        ns.compact(&CompactionOptions::default()).await.unwrap();
        counting.reset();
        // Facets alone, so the bytes are the facet pass's.
        let request = SearchRequest::dense(vec![0.0; DIM], 0).facets(vec![FacetSpec::new(
            "g",
            FacetScope::Eligible,
            50,
        )]);
        let response = ns.search(&request).await.unwrap();
        assert_eq!(counts_of(&response, 0).len(), 4, "level {level}");
        assert!(
            counts_of(&response, 0).iter().all(|(_, n)| *n == 500),
            "level {level}"
        );
        bytes.push(counting.bytes());
    }
    assert!(
        bytes[1] * 10 < bytes[0],
        "version 3 read {} bytes, version 2 read {}",
        bytes[1],
        bytes[0]
    );
}

/// A segment's small block reads must not each be widened to the policy's
/// `align` when no cache sits underneath, since nothing would share the
/// widened window: the default policy read about 17 times the facet columns
/// before alignment was tied to a cache.
#[tokio::test]
async fn an_uncached_facet_pass_does_not_align_its_block_reads() {
    let counting = Arc::new(CountingStore::default());
    let schema =
        Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().field("bucket", AttrType::Text));
    let ns = Namespace::create(counting.clone(), "docs", schema)
        .await
        .unwrap();
    let docs: Vec<Document> = (0..20_000)
        .map(|i| Document {
            id: format!("d-{i:06}"),
            vector: vec![i as f32, 0.0, 0.0, 0.0],
            attrs: Some(json!({ "bucket": format!("b{}", i % 50) })),
            sparse: None,
            payload: None,
            named: Default::default(),
        })
        .collect();
    for chunk in docs.chunks(5_000) {
        ns.upsert(chunk.to_vec()).await.unwrap();
    }
    ns.compact(&CompactionOptions::default()).await.unwrap();
    let request = SearchRequest::dense(vec![0.0; DIM], 0).facets(vec![FacetSpec::new(
        "bucket",
        FacetScope::Eligible,
        50,
    )]);
    let mut read = Vec::new();
    for policy in [
        itzma_core::FetchPolicy::default(),
        itzma_core::FetchPolicy::default().align(1),
    ] {
        let ns = Namespace::open(counting.clone(), "docs")
            .await
            .unwrap()
            .with_fetch_policy(policy);
        counting.reset();
        ns.search(&request).await.unwrap();
        read.push(counting.bytes());
    }
    assert_eq!(
        read[0], read[1],
        "the default policy read {} bytes, without alignment {}",
        read[0], read[1]
    );
}

/// With a cache under the handle alignment still applies: nearby reads share
/// a key, so the origin sees fewer requests than unaligned reads would send.
#[tokio::test]
async fn a_cached_facet_pass_still_aligns_its_block_reads() {
    let counting = Arc::new(CountingStore::default());
    let schema =
        Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().field("bucket", AttrType::Text));
    let ns = Namespace::create(counting.clone(), "docs", schema)
        .await
        .unwrap();
    let docs: Vec<Document> = (0..20_000)
        .map(|i| Document {
            id: format!("d-{i:06}"),
            vector: vec![i as f32, 0.0, 0.0, 0.0],
            attrs: Some(json!({ "bucket": format!("b{}", i % 50) })),
            sparse: None,
            payload: None,
            named: Default::default(),
        })
        .collect();
    for chunk in docs.chunks(5_000) {
        ns.upsert(chunk.to_vec()).await.unwrap();
    }
    ns.compact(&CompactionOptions::default()).await.unwrap();
    let request = SearchRequest::dense(vec![0.0; DIM], 0).facets(vec![FacetSpec::new(
        "bucket",
        FacetScope::Eligible,
        50,
    )]);
    let mut requests = Vec::new();
    for policy in [
        itzma_core::FetchPolicy::default(),
        itzma_core::FetchPolicy::default().align(1),
    ] {
        let cache =
            itzma_core::CacheStore::new(counting.clone(), itzma_core::CacheOptions::default())
                .unwrap();
        let ns = Namespace::open(counting.clone(), "docs")
            .await
            .unwrap()
            .with_fetch_policy(policy)
            .with_cache(Arc::new(cache));
        counting.reset();
        ns.search(&request).await.unwrap();
        requests.push(counting.requests());
    }
    assert!(
        requests[0] < requests[1],
        "aligned reads sent {} requests, unaligned {}",
        requests[0],
        requests[1]
    );
}

#[tokio::test]
async fn an_eligible_facet_over_budget_is_read_budget_exceeded() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    written(&ns).await;
    let small = Namespace::open(store, "docs")
        .await
        .unwrap()
        .with_read_budget(256);
    let result = small.search(&facet_request(FacetScope::Eligible)).await;
    assert!(matches!(result, Err(ItzmaError::ReadBudgetExceeded { .. })));
}

#[tokio::test]
async fn facets_never_read_payloads_or_named_vectors() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut docs = synth::records(5, "p", 120, DIM, 5);
    docs.iter_mut()
        .for_each(|d| d.payload = Some(vec![7u8; 64].into()));
    ns.upsert(docs).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    store.reset();
    let mut request = facet_request(FacetScope::Eligible);
    request.top_k = 0;
    ns.search(&request).await.unwrap();
    let paths = store.paths();
    assert!(!paths.is_empty());
    assert!(
        paths
            .iter()
            .all(|p| !p.contains("payload.bin") && !p.contains("vec-")),
        "{paths:?}"
    );
}

#[tokio::test]
async fn eligible_counts_repeat_on_a_cursor_page_and_a_write_expires_it() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let model = written(&ns).await;
    let request = facet_request(FacetScope::Eligible);
    let first = ns.search(&request).await.unwrap();
    assert_eq!(counts_of(&first, 0), naive(&model, |_| true));
    let next = first.next.clone().unwrap();
    let paged = request.clone().cursor(Some(next));
    // The namespace is unchanged: the next page counts the same records.
    let second = ns.search(&paged).await.unwrap();
    assert_eq!(second.facets, first.facets);
    // A write moves the state, so the cursor is expired, and a fresh search
    // counts the new record.
    ns.upsert(vec![doc("late", 1, "late")]).await.unwrap();
    let err = ns.search(&paged).await.unwrap_err();
    assert!(
        matches!(err, itzma_core::ItzmaError::CursorExpired { .. }),
        "{err:?}"
    );
    let fresh = ns.search(&request).await.unwrap();
    assert_ne!(fresh.facets, first.facets);
}

#[tokio::test]
async fn a_facet_on_a_geo_point_or_unknown_field_is_refused_before_any_read() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    store.reset();
    for field in ["loc", "nope"] {
        let request = SearchRequest::dense(vec![0.0; DIM], 3).facets(vec![FacetSpec::new(
            field,
            FacetScope::Eligible,
            5,
        )]);
        assert!(ns.search(&request).await.is_err());
    }
    assert_eq!(store.requests(), 0);
}

#[tokio::test]
async fn a_set_facet_counts_each_element_once_per_record() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let model = written(&ns).await;
    let request = SearchRequest::dense(vec![0.0; DIM], 1).facets(vec![FacetSpec::new(
        "tags",
        FacetScope::Eligible,
        50,
    )]);
    let response = ns.search(&request).await.unwrap();
    let all = response.facets[0]
        .counts
        .iter()
        .find(|c| c.value == "all")
        .unwrap();
    assert_eq!(all.count, model.len() as u64);
}

/// A facet pass over format 3 segments skips blocks the filter rules out by
/// their zone maps. The trace still says how many records are live, and the
/// counts are the filter's.
#[tokio::test]
async fn the_facet_trace_counts_every_live_record_when_zone_maps_skip_blocks() {
    for backend in common::cas_backends() {
        let ns = Namespace::create(backend.store.clone(), "docs", schema())
            .await
            .unwrap();
        ns.upgrade_segment_format(3).await.unwrap();
        let docs: Vec<Document> = (0..1000)
            .map(|i| {
                doc(
                    &format!("d-{i:04}"),
                    i,
                    if i % 2 == 0 { "even" } else { "odd" },
                )
            })
            .collect();
        ns.upsert(docs).await.unwrap();
        ns.compact(&CompactionOptions::default()).await.unwrap();
        let request = facet_request(FacetScope::Eligible)
            .filter(Some(Predicate::number("k", Compare::Lt, 10.0)))
            .trace(itzma_core::TraceLevel::Counts);
        let response = ns.search(&request).await.unwrap();
        assert_eq!(
            counts_of(&response, 0),
            [("even".to_owned(), 5), ("odd".to_owned(), 5)]
        );
        let trace = response.trace.expect("a trace when asked");
        let stage = trace
            .stages
            .iter()
            .find(|s| s.stage == itzma_core::Stage::Facet)
            .expect("a facet stage");
        assert_eq!((stage.input, stage.output), (1000, 10));
    }
}

#[tokio::test]
async fn a_bad_facet_request_is_refused_before_any_read() {
    let store = Arc::new(CountingStore::default());
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    store.reset();
    let one = |field: &str, limit: usize| FacetSpec::new(field, FacetScope::Eligible, limit);
    let requests = [
        // Nine facets.
        (0..9).map(|_| one("g", 5)).collect::<Vec<_>>(),
        // A limit of zero and one over the cap.
        vec![one("g", 0)],
        vec![one("g", itzma_core::MAX_FACET_LIMIT + 1)],
        // Ranges on a text field, and ranges that are not ascending.
        vec![one("g", 5).ranges(Some(vec![1.0, 2.0]))],
        vec![one("k", 5).ranges(Some(vec![2.0, 1.0]))],
        vec![one("k", 5).ranges(Some(vec![]))],
        vec![one("k", 5).ranges(Some(vec![f64::NAN]))],
    ];
    for facets in requests {
        let request = SearchRequest::dense(vec![0.0; DIM], 3).facets(facets);
        let err = ns.search(&request).await.unwrap_err();
        assert!(
            matches!(err, itzma_core::ItzmaError::InvalidQuery(_)),
            "{err:?}"
        );
    }
    assert_eq!(store.requests(), 0, "refused before any storage call");
}
