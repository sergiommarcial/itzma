//! Context assembly: a search returns, beside its hits, each matched
//! chunk's neighbours merged into ordered windows, the parent's record and a
//! budget's worth of payloads, and nothing the request's filter excludes.

mod common;

use std::sync::Arc;

use common::counting::CountingStore;
use common::faulty::FaultyStore;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::{
    AttrSchema, AttrType, Budget, ChunkIds, CompactionOptions, ContextAssembly, ContextHydrate,
    Diversity, Document, GroupBy, ItzmaError, Metric, Namespace, ParentSource, Pin, Predicate,
    Schema, SearchRequest, TextCompare, TraceLevel,
};
use object_store::{ObjectStore, ObjectStoreExt};

const DIM: usize = 4;
const TIGHT: CompactionOptions = CompactionOptions {
    max_segments: 1,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2)
        .with_attrs(
            AttrSchema::new()
                .field("tenant", AttrType::Text)
                .field("tokens", AttrType::Number),
        )
        .with_chunks(ChunkIds::new('#', 4))
}

fn text_of(id: &str) -> String {
    format!("text of {id}")
}

fn chunk(parent: &str, position: u32, distance: f32, tenant: &str) -> Document {
    let id = format!("{parent}#{position:04}");
    Document {
        vector: vec![distance, 0.0, 0.0, 0.0],
        attrs: Some(serde_json::json!({ "tenant": tenant, "tokens": 10 })),
        sparse: None,
        payload: Some(text_of(&id).into_bytes().into()),
        id,
        named: Default::default(),
    }
}

fn parent_record(id: &str, tenant: &str) -> Document {
    Document {
        id: id.into(),
        vector: vec![100.0, 0.0, 0.0, 0.0],
        attrs: Some(serde_json::json!({ "tenant": tenant, "tokens": 3 })),
        sparse: None,
        payload: Some(format!("title of {id}").into_bytes().into()),
        named: Default::default(),
    }
}

/// Parent `doc-17` with chunks 0 to 9, the query near chunks 4 and 6 (ranks 1
/// and 2); chunk 5 belongs to tenant `b`. `doc-9` has chunks 0 to 4, all
/// farther. Each parent has a record of its own, far from everything.
async fn fixture(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    let mut docs = Vec::new();
    for position in 0..10 {
        let distance = match position {
            4 => 0.1,
            6 => 0.2,
            p => 5.0 + p as f32,
        };
        let tenant = if position == 5 { "b" } else { "a" };
        docs.push(chunk("doc-17", position, distance, tenant));
    }
    for position in 0..5 {
        docs.push(chunk("doc-9", position, 50.0 + position as f32, "a"));
    }
    docs.push(parent_record("doc-17", "a"));
    docs.push(parent_record("doc-9", "a"));
    ns.upsert(docs).await.unwrap();
    ns
}

fn request(window: u32) -> SearchRequest {
    SearchRequest::dense(vec![0.0; DIM], 2).assembly(Some(ContextAssembly::new(window)))
}

fn tenant_a() -> Predicate {
    Predicate::text("tenant", TextCompare::Eq, "a")
}

/// Every window of a response as `(parent, first, last, chunk ids)`.
fn windows(response: &itzma_core::SearchResponse) -> Vec<(String, u32, u32, Vec<String>)> {
    response
        .context
        .iter()
        .flat_map(|parent| {
            parent.windows.iter().map(|w| {
                (
                    parent.parent_id.clone(),
                    w.first,
                    w.last,
                    w.chunks.iter().map(|c| c.id.clone()).collect(),
                )
            })
        })
        .collect()
}

fn ids(parent: &str, positions: &[u32]) -> Vec<String> {
    positions
        .iter()
        .map(|p| format!("{parent}#{p:04}"))
        .collect()
}

#[tokio::test]
async fn the_adr_fixture_hits_4_and_6_give_one_window_3_to_7() {
    for b in common::backends() {
        eprintln!("backend: {}", b.name);
        let ns = fixture(b.store.clone()).await;
        let got = ns.search(&request(1)).await.unwrap();
        let hits: Vec<&str> = got.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(hits, ["doc-17#0004", "doc-17#0006"]);
        assert_eq!(
            windows(&got),
            [("doc-17".to_owned(), 3, 7, ids("doc-17", &[3, 4, 5, 6, 7]))]
        );
        let chunks = &got.context[0].windows[0].chunks;
        let evidence: Vec<Option<u32>> =
            chunks.iter().map(|c| c.evidence.map(|e| e.rank)).collect();
        assert_eq!(evidence, [None, Some(1), None, Some(2), None]);
        let positions: Vec<u32> = chunks.iter().map(|c| c.position).collect();
        assert_eq!(positions, [3, 4, 5, 6, 7]);
        for c in chunks {
            assert_eq!(c.payload.as_deref(), Some(text_of(&c.id).as_bytes()));
            assert_eq!(c.attrs.as_ref().unwrap()["tokens"], 10);
        }
        assert_eq!(got.context[0].best_rank, 1);
        assert!(got.context[0].parent.is_none(), "no parents were asked for");
    }
}

#[tokio::test]
async fn a_restricted_chunk_splits_the_window_and_never_appears_in_the_response_bytes() {
    let ns = fixture(common::memory()).await;
    let plain = ns
        .search(&request(1).filter(Some(tenant_a())))
        .await
        .unwrap();
    assert_eq!(
        windows(&plain),
        [
            ("doc-17".to_owned(), 3, 4, ids("doc-17", &[3, 4])),
            ("doc-17".to_owned(), 6, 7, ids("doc-17", &[6, 7])),
        ]
    );
    // The whole response, serialized, says nothing of chunk 5.
    let json = serde_json::to_string(&plain).unwrap();
    assert!(!json.contains("doc-17#0005"), "{json}");
    assert!(!json.contains(&text_of("doc-17#0005")), "{json}");
    assert!(!json.contains("\"position\":5"), "{json}");

    // A trace at the most detailed level names ids, never that one.
    let traced = ns
        .search(&request(1).filter(Some(tenant_a())).trace(TraceLevel::ids()))
        .await
        .unwrap();
    let trace = serde_json::to_string(&traced.trace).unwrap();
    assert!(!trace.contains("doc-17#0005"), "{trace}");
}

#[tokio::test]
async fn a_budget_that_fits_only_the_matches_returns_two_windows() {
    let ns = fixture(common::memory()).await;
    let one = text_of("doc-17#0004").len() as u64;
    let budget = Budget::new().max_bytes(2 * one);
    let got = ns
        .search(
            &SearchRequest::dense(vec![0.0; DIM], 2)
                .assembly(Some(ContextAssembly::new(1).budget(budget))),
        )
        .await
        .unwrap();
    assert_eq!(
        windows(&got),
        [
            ("doc-17".to_owned(), 4, 4, ids("doc-17", &[4])),
            ("doc-17".to_owned(), 6, 6, ids("doc-17", &[6])),
        ]
    );
    // One byte less than the matches need drops the second.
    let tight = ns
        .search(&SearchRequest::dense(vec![0.0; DIM], 2).assembly(Some(
            ContextAssembly::new(1).budget(Budget::new().max_bytes(2 * one - 1)),
        )))
        .await
        .unwrap();
    assert_eq!(
        windows(&tight),
        [("doc-17".to_owned(), 4, 4, ids("doc-17", &[4]))]
    );
}

#[tokio::test]
async fn a_unit_budget_counts_the_attribute_the_application_stored() {
    let ns = fixture(common::memory()).await;
    // 10 tokens a chunk: the two matches and one neighbour fit 30.
    let got = ns
        .search(&SearchRequest::dense(vec![0.0; DIM], 2).assembly(Some(
            ContextAssembly::new(1).budget(Budget::new().max_units("tokens", 30)),
        )))
        .await
        .unwrap();
    let placed: usize = got
        .context
        .iter()
        .flat_map(|p| &p.windows)
        .map(|w| w.chunks.len())
        .sum();
    assert_eq!(placed, 3);
}

#[tokio::test]
async fn parents_from_the_same_namespace_are_read_and_a_restricted_parent_is_not() {
    let ns = fixture(common::memory()).await;
    let with_parents = |filter: Option<Predicate>| {
        SearchRequest::dense(vec![0.0; DIM], 2)
            .filter(filter)
            .assembly(Some(
                ContextAssembly::new(1).parents(ParentSource::SameNamespace),
            ))
    };
    let got = ns.search(&with_parents(None)).await.unwrap();
    let parent = got.context[0].parent.as_ref().expect("a parent record");
    assert_eq!(parent.id, "doc-17");
    assert_eq!(parent.payload.as_deref(), Some(&b"title of doc-17"[..]));
    assert_eq!(parent.attrs.as_ref().unwrap()["tenant"], "a");

    // The parent belongs to tenant b: its eligible chunks still come back,
    // its record does not.
    ns.upsert(vec![parent_record("doc-17", "b")]).await.unwrap();
    let got = ns.search(&with_parents(Some(tenant_a()))).await.unwrap();
    assert!(!got.context.is_empty());
    assert!(got.context[0].parent.is_none());
    let json = serde_json::to_string(&got).unwrap();
    assert!(!json.contains("title of doc-17"), "{json}");
}

#[tokio::test]
async fn parents_from_another_namespace_come_with_their_own_snapshot() {
    let store = common::memory();
    let ns = fixture(store.clone()).await;
    let parents = Arc::new(
        Namespace::create(
            store.clone(),
            "parents",
            Schema::new(DIM, Metric::L2).with_attrs(
                AttrSchema::new()
                    .field("tenant", AttrType::Text)
                    .field("tokens", AttrType::Number),
            ),
        )
        .await
        .unwrap(),
    );
    parents
        .upsert(vec![parent_record("doc-17", "a")])
        .await
        .unwrap();
    // Two writes to the parents, one to the chunks: their states differ.
    parents
        .upsert(vec![parent_record("doc-9", "a")])
        .await
        .unwrap();
    let got = ns
        .search(
            &SearchRequest::dense(vec![0.0; DIM], 2)
                .assembly(Some(ContextAssembly::new(1).parents_in(parents.clone()))),
        )
        .await
        .unwrap();
    let parent = got.context[0].parent.as_ref().expect("a parent record");
    assert_eq!(parent.payload.as_deref(), Some(&b"title of doc-17"[..]));
    let seen = got.parent_snapshot.expect("the parents' snapshot");
    // Its own namespace's state, not the chunks'.
    let own = parents
        .search(&SearchRequest::dense(vec![0.0; DIM], 1))
        .await
        .unwrap()
        .snapshot;
    assert_eq!(seen, own);
    assert_ne!(seen, got.snapshot);
    // No parents asked for, none reported.
    assert!(
        ns.search(&request(1))
            .await
            .unwrap()
            .parent_snapshot
            .is_none()
    );
}

#[tokio::test]
async fn a_context_never_changes_the_hits_their_scores_or_their_order() {
    let ns = fixture(common::memory()).await;
    for window in [0, 1, 3] {
        let plain = SearchRequest::dense(vec![0.0; DIM], 5);
        let with = plain.clone().assembly(Some(
            ContextAssembly::new(window).parents(ParentSource::SameNamespace),
        ));
        let a = ns.search(&plain).await.unwrap();
        let b = ns.search(&with).await.unwrap();
        assert_eq!(a.hits, b.hits, "window {window}");
        assert_eq!(a.snapshot, b.snapshot);
        assert!(a.context.is_empty() && !b.context.is_empty());
    }
}

#[tokio::test]
async fn a_context_is_built_around_the_selected_page_and_a_pin_gets_its_window() {
    let ns = fixture(common::memory()).await;
    // One hit on the page: chunks 6 and 7 are not wanted at all, though
    // chunk 6 is the next best match.
    let capped = SearchRequest::dense(vec![0.0; DIM], 1)
        .diversity(Some(Diversity::new().group_by(GroupBy::new("tenant", 1))))
        .assembly(Some(ContextAssembly::new(1)));
    let got = ns.search(&capped).await.unwrap();
    assert_eq!(got.hits.len(), 1);
    assert_eq!(
        windows(&got),
        [("doc-17".to_owned(), 3, 5, ids("doc-17", &[3, 4, 5]))]
    );
    // A pinned record outside the sources' reach goes first, with its window.
    let pinned = request(1).pin(Pin::Ids(vec!["doc-9#0002".into()]));
    let got = ns.search(&pinned).await.unwrap();
    assert_eq!(got.hits[0].id, "doc-9#0002");
    assert_eq!(got.context[0].parent_id, "doc-9");
    assert_eq!(got.context[0].best_rank, 1);
    assert_eq!(
        windows(&got)[0],
        ("doc-9".to_owned(), 1, 3, ids("doc-9", &[1, 2, 3]))
    );
}

#[tokio::test]
async fn a_namespace_without_chunk_ids_gives_every_hit_its_own_context() {
    let store = common::memory();
    let plain_schema =
        Schema::new(DIM, Metric::L2).with_attrs(AttrSchema::new().field("tenant", AttrType::Text));
    let ns = Namespace::create(store, "flat", plain_schema)
        .await
        .unwrap();
    let docs: Vec<Document> = (0..4)
        .map(|i| Document {
            id: format!("rec-{i}#000{i}"),
            vector: vec![i as f32, 0.0, 0.0, 0.0],
            attrs: Some(serde_json::json!({ "tenant": "a" })),
            sparse: None,
            payload: Some(format!("body {i}").into_bytes().into()),
            named: Default::default(),
        })
        .collect();
    ns.upsert(docs).await.unwrap();
    let got = ns
        .search(&SearchRequest::dense(vec![0.0; DIM], 2).assembly(Some(
            ContextAssembly::new(5).parents(ParentSource::SameNamespace),
        )))
        .await
        .unwrap();
    assert_eq!(got.context.len(), 2);
    for (parent, rank) in got.context.iter().zip(1..) {
        assert_eq!(parent.windows.len(), 1);
        let chunk = &parent.windows[0].chunks[0];
        assert_eq!(parent.windows[0].chunks.len(), 1);
        assert_eq!(
            (chunk.position, chunk.evidence.map(|e| e.rank)),
            (0, Some(rank))
        );
        // The record is the chunk; there is no separate parent to read.
        assert!(parent.parent.is_none());
        assert_eq!(parent.parent_id, chunk.id);
    }
}

#[tokio::test]
async fn an_empty_page_and_top_k_zero_build_no_context_and_read_no_payload() {
    let counting = Arc::new(CountingStore::default());
    let ns = fixture(counting.clone() as Arc<dyn ObjectStore>).await;
    ns.compact(&TIGHT).await.unwrap();
    counting.reset();
    let none = SearchRequest::dense(vec![0.0; DIM], 0).assembly(Some(ContextAssembly::new(2)));
    let got = ns.search(&none).await.unwrap();
    assert!(got.hits.is_empty() && got.context.is_empty());
    // A filter nothing passes: an empty page.
    let nothing = request(2).filter(Some(Predicate::text("tenant", TextCompare::Eq, "nobody")));
    let got = ns.search(&nothing).await.unwrap();
    assert!(got.hits.is_empty() && got.context.is_empty());
    assert!(
        !counting.paths().iter().any(|p| p.ends_with("payload.bin")),
        "{:?}",
        counting.paths()
    );
    // An empty namespace.
    let empty = Namespace::create(common::memory(), "e", schema())
        .await
        .unwrap();
    let got = empty.search(&request(2)).await.unwrap();
    assert!(got.context.is_empty());
}

#[tokio::test]
async fn the_read_budget_covers_neighbour_and_payload_reads() {
    let inner = common::memory();
    let ns = fixture(inner.clone()).await;
    ns.compact(&TIGHT).await.unwrap();
    let before = common::snapshot(&*inner).await;
    // The smallest budget the same search without a context fits in.
    let plain = SearchRequest::dense(vec![0.0; DIM], 2);
    let mut budget = 1_000u64;
    let narrow = loop {
        let handle = Namespace::open(inner.clone(), "docs")
            .await
            .unwrap()
            .with_read_budget(budget);
        if handle.search(&plain).await.is_ok() {
            break handle;
        }
        budget += budget / 8 + 1;
    };
    // The context reads more than that, and says so rather than going over.
    let err = narrow.search(&request(3)).await.unwrap_err();
    assert!(
        matches!(err, ItzmaError::ReadBudgetExceeded { .. }),
        "{err:?}"
    );
    assert_eq!(common::snapshot(&*inner).await, before, "a search wrote");
    // With the default budget it answers.
    let roomy = Namespace::open(inner.clone(), "docs").await.unwrap();
    assert!(!roomy.search(&request(3)).await.unwrap().context.is_empty());
}

/// Neighbouring chunks share a payload block, so a whole context costs the
/// sidecar's directory and one block, and a search without a context never
/// opens it.
#[tokio::test]
async fn a_context_reads_one_payload_block_for_neighbouring_chunks() {
    let counting = Arc::new(CountingStore::default());
    let ns = fixture(counting.clone() as Arc<dyn ObjectStore>).await;
    ns.compact(&TIGHT).await.unwrap();
    let payload_reads = |c: &CountingStore| {
        c.paths()
            .into_iter()
            .filter(|p| p.ends_with("payload.bin"))
            .count()
    };
    counting.reset();
    ns.search(&SearchRequest::dense(vec![0.0; DIM], 2))
        .await
        .unwrap();
    assert_eq!(payload_reads(&counting), 0, "{:?}", counting.paths());
    counting.reset();
    let got = ns.search(&request(1)).await.unwrap();
    assert_eq!(windows(&got).len(), 1);
    assert_eq!(payload_reads(&counting), 2, "{:?}", counting.paths());
}

/// The chunk is updated after the page is ranked and before its neighbours
/// are read: the response holds the version the page was ranked against, and
/// names the state it read.
#[tokio::test]
async fn a_chunk_updated_between_ranking_and_assembly_comes_back_as_the_ranked_version() {
    let inner = common::memory();
    let faulty = FaultyStore::new(inner.clone());
    let ns = fixture(faulty.clone() as Arc<dyn ObjectStore>).await;
    ns.compact(&TIGHT).await.unwrap();
    let before = ns
        .search(&SearchRequest::dense(vec![0.0; DIM], 2))
        .await
        .unwrap()
        .snapshot;
    // The payload sidecar is read only by the context, after ranking.
    let raw = inner.clone();
    faulty.before_get("payload.bin", async move {
        let other = Namespace::open(raw, "docs").await.unwrap();
        other
            .upsert(vec![Document {
                payload: Some(b"rewritten while it read".to_vec().into()),
                ..chunk("doc-17", 5, 5.0, "a")
            }])
            .await
            .unwrap();
    });
    let got = ns.search(&request(1)).await.unwrap();
    assert_eq!(got.snapshot, before);
    let five = got.context[0].windows[0]
        .chunks
        .iter()
        .find(|c| c.id == "doc-17#0005")
        .unwrap();
    assert_eq!(
        five.payload.as_deref(),
        Some(text_of("doc-17#0005").as_bytes())
    );
}

#[tokio::test]
async fn the_search_future_with_a_context_is_send() {
    let ns = Arc::new(fixture(common::memory()).await);
    let task = tokio::spawn({
        let ns = ns.clone();
        async move {
            ns.search(
                &request(1)
                    .assembly(Some(
                        ContextAssembly::new(1)
                            .parents(ParentSource::SameNamespace)
                            .hydrate(ContextHydrate::default()),
                    ))
                    .exhaustive(false),
            )
            .await
        }
    });
    assert!(!task.await.unwrap().unwrap().context.is_empty());
}

fn context_stage(response: &itzma_core::SearchResponse) -> &itzma_core::StageTrace {
    response
        .trace
        .as_ref()
        .expect("a trace")
        .stages
        .iter()
        .find(|s| s.stage == itzma_core::Stage::Context)
        .expect("a context stage")
}

/// The context stage counts what it wanted and placed. A chunk the filter hides
/// and one that does not exist are the same to the trace (one reason, neither
/// named), so subtracting what the trace names from what the request wanted
/// does not name the hidden one; only a chunk left out for the budget is named.
#[tokio::test]
async fn a_context_trace_cannot_tell_a_restricted_chunk_from_a_missing_one() {
    use itzma_core::DropReason;
    let one = text_of("doc-17#0004").len() as u64;
    // Window 2 around the best match wants chunks 2 to 8 (7 of them). The
    // budget fits the two matches and one neighbour.
    let request = SearchRequest::dense(vec![0.0; DIM], 2)
        .filter(Some(tenant_a()))
        .assembly(Some(
            ContextAssembly::new(2).budget(Budget::new().max_bytes(3 * one)),
        ))
        .trace(TraceLevel::ids());
    // Chunk 5 is restricted (tenant b) in the fixture.
    let hidden = fixture(common::memory()).await;
    let hidden = hidden.search(&request).await.unwrap();
    // The same world with chunk 5 deleted instead of restricted.
    let absent = fixture(common::memory()).await;
    absent.delete(vec!["doc-17#0005".into()]).await.unwrap();
    let absent = absent.search(&request).await.unwrap();

    let (a, b) = (context_stage(&hidden), context_stage(&absent));
    assert_eq!(a, b, "the two cases look different to the trace");
    assert_eq!((a.input, a.output), (7, 3));
    assert_eq!(a.dropped.get(&DropReason::Missing), Some(&1));
    assert_eq!(a.dropped.get(&DropReason::OverBudget), Some(&3));
    // Only the chunks left out for the budget are named.
    let listed = serde_json::to_string(&a.ids).unwrap();
    assert!(!listed.contains("doc-17#0005"), "{listed}");
    assert!(
        listed.contains("over_budget") && !listed.contains("\"missing\""),
        "{listed}"
    );
    // Without a context there is no such stage.
    let plain = hidden_plain().await;
    assert!(
        plain
            .trace
            .unwrap()
            .stages
            .iter()
            .all(|s| s.stage != itzma_core::Stage::Context)
    );
}

async fn hidden_plain() -> itzma_core::SearchResponse {
    let ns = fixture(common::memory()).await;
    ns.search(&SearchRequest::dense(vec![0.0; DIM], 2).trace(TraceLevel::Counts))
        .await
        .unwrap()
}

/// A traced context search is the same on every run, whatever order its reads
/// finish in.
#[tokio::test]
async fn a_context_trace_is_the_same_on_every_run() {
    let base = common::memory();
    fixture(base.clone()).await;
    let jittered =
        common::latency::Latency::jittered(base, std::time::Duration::from_millis(3), 17);
    let ns = Arc::new(
        Namespace::open(jittered as Arc<dyn ObjectStore>, "docs")
            .await
            .unwrap(),
    );
    let request = request(1).filter(Some(tenant_a())).trace(TraceLevel::ids());
    let mut first: Option<itzma_core::Trace> = None;
    for concurrent in 1..=6 {
        let runs = (0..concurrent).map(|_| {
            let (ns, request) = (Arc::clone(&ns), request.clone());
            tokio::spawn(async move { ns.search(&request).await.unwrap() })
        });
        for run in futures::future::join_all(runs).await {
            let mut trace = run.unwrap().trace.unwrap();
            for source in &mut trace.sources {
                source.requests = 0;
                source.bytes = 0;
            }
            match &first {
                None => first = Some(trace),
                Some(first) => assert_eq!(&trace, first),
            }
        }
    }
}

/// A hit can be a parent record itself while another hit is a chunk of that
/// parent: the record is both a context of its own (one chunk, position 0) and
/// the parent record of the chunk's context.
#[tokio::test]
async fn a_hit_that_is_also_a_parent_gets_its_context_and_is_still_the_parent() {
    let ns = fixture(common::memory()).await;
    // Near the parent records at [100, 0, 0, 0]: both parent records, then
    // the nearest chunk, which belongs to doc-9.
    let request = SearchRequest::dense(vec![100.0, 0.0, 0.0, 0.0], 3).assembly(Some(
        ContextAssembly::new(1).parents(ParentSource::SameNamespace),
    ));
    let got = ns.search(&request).await.unwrap();
    let hit_ids: Vec<&str> = got.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(hit_ids, ["doc-17", "doc-9", "doc-9#0004"]);
    let by_hit: Vec<(String, u32, Vec<String>, bool)> = got
        .context
        .iter()
        .map(|p| {
            (
                p.parent_id.clone(),
                p.best_rank,
                p.windows
                    .iter()
                    .flat_map(|w| w.chunks.iter().map(|c| c.id.clone()))
                    .collect(),
                p.parent.is_some(),
            )
        })
        .collect();
    assert_eq!(
        by_hit,
        [
            // The record that is a hit, alone: it has no parent of its own.
            ("doc-17".to_owned(), 1, vec!["doc-17".to_owned()], false),
            ("doc-9".to_owned(), 2, vec!["doc-9".to_owned()], false),
            // The chunk's context, whose parent record is the same record.
            ("doc-9".to_owned(), 3, ids("doc-9", &[3, 4]), true),
        ]
    );
    let parent = got.context[2].parent.as_ref().unwrap();
    assert_eq!(parent.id, "doc-9");
    assert_eq!(parent.payload.as_deref(), Some(&b"title of doc-9"[..]));
}

/// Ids can nest: `a#0001` is chunk 1 of `a` and also the parent of
/// `a#0001#0001`. As a neighbour of one hit and the parent of another it is
/// both, and neither role may drop it.
#[tokio::test]
async fn a_neighbour_that_is_also_a_parent_is_a_chunk_and_a_parent() {
    let ns = Namespace::create(common::memory(), "nested", schema())
        .await
        .unwrap();
    let doc = |id: &str, distance: f32| Document {
        id: id.into(),
        vector: vec![distance, 0.0, 0.0, 0.0],
        attrs: Some(serde_json::json!({ "tenant": "a", "tokens": 1 })),
        sparse: None,
        payload: Some(text_of(id).into_bytes().into()),
        named: Default::default(),
    };
    ns.upsert(vec![
        doc("a#0000", 9.0),
        doc("a#0001", 8.0),
        doc("a#0002", 0.1),
        doc("a#0001#0000", 7.0),
        doc("a#0001#0001", 0.2),
        doc("a#0001#0002", 6.0),
    ])
    .await
    .unwrap();
    let request = SearchRequest::dense(vec![0.0; DIM], 2).assembly(Some(
        ContextAssembly::new(1).parents(ParentSource::SameNamespace),
    ));
    let got = ns.search(&request).await.unwrap();
    let hit_ids: Vec<&str> = got.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(hit_ids, ["a#0002", "a#0001#0001"]);
    let of = |parent: &str| got.context.iter().find(|p| p.parent_id == parent).unwrap();
    // Parent `a`: chunks 1 and 2 (1 is the neighbour), and its own record is
    // `a`, which does not exist here.
    let a: Vec<&str> = of("a")
        .windows
        .iter()
        .flat_map(|w| w.chunks.iter().map(|c| c.id.as_str()))
        .collect();
    assert_eq!(a, ["a#0001", "a#0002"]);
    // Parent `a#0001`, which exists as a record: both of its chunks around the
    // hit, and the record itself.
    let nested = of("a#0001");
    let n: Vec<&str> = nested
        .windows
        .iter()
        .flat_map(|w| w.chunks.iter().map(|c| c.id.as_str()))
        .collect();
    assert_eq!(n, ["a#0001#0000", "a#0001#0001", "a#0001#0002"]);
    assert_eq!(
        nested.parent.as_ref().map(|p| p.id.as_str()),
        Some("a#0001")
    );
}

#[tokio::test]
async fn context_applies_to_exhaustive_requests_and_reads_the_handles_own_writes() {
    let ns = fixture(common::memory()).await;
    let exhaustive = ns.search(&request(1).exhaustive(true)).await.unwrap();
    let indexed = ns.search(&request(1)).await.unwrap();
    assert_eq!(windows(&exhaustive), windows(&indexed));

    ns.upsert(vec![Document {
        payload: Some(b"rewritten".to_vec().into()),
        ..chunk("doc-17", 5, 5.0, "a")
    }])
    .await
    .unwrap();
    let now = ns.search(&request(1)).await.unwrap();
    let five = now.context[0].windows[0]
        .chunks
        .iter()
        .find(|c| c.id == "doc-17#0005")
        .and_then(|c| c.payload.clone());
    assert_eq!(five.as_deref(), Some(&b"rewritten"[..]));
}

/// A segment collected under a context in progress is a stale read: the
/// attempt is replanned, and the answer is the new state, whole.
#[tokio::test]
async fn a_stale_read_mid_assembly_replans_the_attempt() {
    let inner = common::memory();
    let faulty = FaultyStore::new(inner.clone());
    let ns = fixture(faulty.clone() as Arc<dyn ObjectStore>).await;
    ns.compact(&TIGHT).await.unwrap();
    let before = ns
        .search(&SearchRequest::dense(vec![0.0; DIM], 2))
        .await
        .unwrap()
        .snapshot;
    let raw = inner.clone();
    faulty.before_get("payload.bin", async move {
        let (old, _) = itzma_core::manifest::load(&*raw, "docs").await.unwrap();
        let other = Namespace::open(raw.clone(), "docs").await.unwrap();
        other
            .upsert(vec![Document {
                payload: Some(b"rewritten while it read".to_vec().into()),
                ..chunk("doc-17", 5, 5.0, "a")
            }])
            .await
            .unwrap();
        other.compact(&TIGHT).await.unwrap();
        // The old segment goes, as a collection would.
        for id in old.live_segments {
            for name in ["data.bin", "payload.bin"] {
                let path = object_store::path::Path::from(format!("docs/segments/{id}/{name}"));
                let _ = raw.delete(&path).await;
            }
        }
    });
    let got = ns.search(&request(1)).await.unwrap();
    assert_ne!(got.snapshot, before, "the attempt was replanned");
    let five = got.context[0].windows[0]
        .chunks
        .iter()
        .find(|c| c.id == "doc-17#0005")
        .unwrap();
    assert_eq!(
        five.payload.as_deref(),
        Some(&b"rewritten while it read"[..])
    );
}
