//! Cursors: a page is the request run `positions + top_k` deep and cut at the
//! cursor, so pages equal one big request. There is no history to read an old
//! state back from, so a write, a compaction or an index build between pages
//! expires the cursor, and a different request is refused.

mod common;

use common::synth;
use itzma_core::predicate::Compare;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Cursor, DenseSource, Diversity, Document, GroupBy,
    ItzmaError, Metric, Namespace, Pin, Predicate, Schema, SearchRequest, SourceSpec, SparseSource,
};
use object_store::ObjectStore;
use std::sync::Arc;

const DIM: usize = 6;
const FOLDED: usize = 120;
const TAIL: usize = 20;
const ALL: usize = FOLDED + TAIL;

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("k", AttrType::Number)
            .field("g", AttrType::Text),
    )
}

/// 120 records folded into a segment and 20 more in the WAL tail.
async fn world(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    ns.upsert(synth::records(5, "d", FOLDED, DIM, 10))
        .await
        .unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.upsert(synth::records(6, "t", TAIL, DIM, 10))
        .await
        .unwrap();
    ns
}

fn query() -> Vec<f32> {
    common::Lcg(77).vector(DIM)
}

fn dense(top_k: usize) -> SearchRequest {
    SearchRequest::dense(query(), top_k)
}

fn sparse(top_k: usize) -> SearchRequest {
    let mut request = dense(top_k);
    request.sources[0] = SourceSpec::Sparse(SparseSource::new(vec![(0, 1.0), (1, 1.0)]));
    request
}

/// Dense and sparse fused, each source deep enough to hold every record so
/// the default depth cannot move between pages.
fn hybrid(top_k: usize) -> SearchRequest {
    let mut request = dense(top_k);
    request.sources[0] = SourceSpec::Dense(DenseSource::new(query()).depth(Some(ALL)));
    request.source(SourceSpec::Sparse(
        SparseSource::new(vec![(0, 1.0), (1, 1.0)]).depth(Some(ALL)),
    ))
}

fn ids(response: &itzma_core::SearchResponse) -> Vec<String> {
    response.hits.iter().map(|h| h.id.clone()).collect()
}

/// Every page of `request` in order, following `next` until it ends.
async fn walk(ns: &Namespace, request: &SearchRequest) -> Vec<Vec<String>> {
    let mut pages = Vec::new();
    let mut at = request.clone();
    loop {
        let response = ns.search(&at).await.unwrap();
        pages.push(ids(&response));
        match response.next {
            Some(next) => at = request.clone().cursor(Some(next)),
            None => return pages,
        }
        assert!(pages.len() < 100, "a walk that does not end");
    }
}

fn flat(pages: &[Vec<String>]) -> Vec<String> {
    pages.iter().flatten().cloned().collect()
}

#[tokio::test]
async fn pages_equal_one_big_request_cut_into_pages() {
    for backend in common::cas_backends() {
        let ns = world(backend.store.clone()).await;
        let even = Predicate::number("k", Compare::Lt, 5.0);
        let kinds: Vec<(&str, SearchRequest)> = vec![
            ("dense", dense(7)),
            ("sparse", sparse(7)),
            ("hybrid", hybrid(7)),
            ("filtered hybrid", hybrid(7).filter(Some(even))),
            (
                "pinned",
                dense(7).pin(Pin::Ids(vec!["d-0100".into(), "t-0003".into()])),
            ),
            ("exhaustive", dense(7).exhaustive(true)),
            (
                "diverse",
                dense(4).diversity(Some(Diversity::new().group_by(GroupBy::new("g", 2)))),
            ),
        ];
        for (name, request) in kinds {
            let mut big = request.clone();
            big.top_k = ALL;
            let want = ids(&ns.search(&big).await.unwrap());
            let pages = walk(&ns, &request).await;
            assert_eq!(flat(&pages), want, "{name} on {}", backend.name);
            for page in &pages[..pages.len().saturating_sub(1)] {
                assert_eq!(
                    page.len(),
                    request.top_k,
                    "{name}: a short page before the end"
                );
            }
        }
    }
}

#[tokio::test]
async fn the_last_page_has_no_next_and_a_full_last_page_offers_one_that_returns_empty() {
    let ns = world(common::memory()).await;
    // 140 records in pages of 7: the last page is full.
    let pages = walk(&ns, &dense(7)).await;
    assert_eq!(flat(&pages).len(), ALL);
    assert!(pages.last().unwrap().is_empty(), "{:?}", pages.last());
    // Pages of 8: the last holds 4, so it has no next.
    let pages = walk(&ns, &dense(8)).await;
    assert_eq!(pages.last().unwrap().len(), ALL % 8);
    // Nothing matches: one empty page, no cursor.
    let none = dense(5).filter(Some(Predicate::number("k", Compare::Gt, 1e9)));
    let response = ns.search(&none).await.unwrap();
    assert!(response.hits.is_empty() && response.next.is_none());
    assert!(
        ns.search(&dense(0)).await.unwrap().next.is_none(),
        "a page of none offers nothing"
    );
}

#[tokio::test]
async fn a_write_a_delete_or_a_compaction_between_pages_expires_the_cursor() {
    for backend in common::cas_backends() {
        let ns = world(backend.store.clone()).await;
        let request = dense(10);
        for change in 0..3 {
            let cursor = ns.search(&request).await.unwrap().next.unwrap();
            // Nothing moved yet: the cursor still pages.
            let page = request.clone().cursor(Some(cursor.clone()));
            assert_eq!(ns.search(&page).await.unwrap().hits.len(), 10);
            match change {
                0 => ns
                    .upsert(synth::records(8, "later", 3, DIM, 10))
                    .await
                    .map(|_| ()),
                1 => ns.delete(vec!["d-0001".into()]).await.map(|_| ()),
                _ => ns.compact(&CompactionOptions::default()).await.map(|_| ()),
            }
            .unwrap();
            let err = ns.search(&page).await.unwrap_err();
            assert!(
                matches!(err, ItzmaError::CursorExpired { .. }),
                "{} change {change}: {err:?}",
                backend.name
            );
        }
    }
}

#[tokio::test]
async fn a_changed_request_is_refused_and_a_changed_top_k_too() {
    let ns = world(common::memory()).await;
    let first = ns.search(&dense(7)).await.unwrap();
    let cursor = first.next.unwrap();
    let refused = |request: SearchRequest| {
        let ns = &ns;
        let cursor = cursor.clone();
        async move {
            let err = ns.search(&request.cursor(Some(cursor))).await.unwrap_err();
            assert!(matches!(err, ItzmaError::InvalidQuery(_)), "{err:?}");
        }
    };
    refused(dense(8)).await;
    refused(sparse(7)).await;
    refused(dense(7).filter(Some(Predicate::number("k", Compare::Lt, 5.0)))).await;
    refused(dense(7).exhaustive(true)).await;
    let mut other = dense(7);
    other.sources[0] = SourceSpec::Dense(DenseSource::new(vec![1.0; DIM]));
    refused(other).await;
    // The same request is accepted.
    let again = dense(7).cursor(Some(cursor));
    assert_eq!(ns.search(&again).await.unwrap().hits.len(), 7);
}

#[tokio::test]
async fn a_forged_or_truncated_cursor_is_invalid_query_never_a_panic() {
    let ns = world(common::memory()).await;
    let cursor = ns.search(&dense(7)).await.unwrap().next.unwrap();
    let text = cursor.as_str().to_owned();
    let mut bad: Vec<String> = (0..text.len()).map(|n| text[..n].to_owned()).collect();
    for at in 0..text.len() {
        let mut flipped = text.clone().into_bytes();
        flipped[at] = if flipped[at] == b'A' { b'B' } else { b'A' };
        bad.push(String::from_utf8(flipped).unwrap());
    }
    bad.extend(["!!!!", "====", "AAAA", "é", "a b", &"A".repeat(5000)].map(str::to_owned));
    for forged in bad {
        let err = ns
            .search(&dense(7).cursor(Some(Cursor::new(forged.clone()))))
            .await
            .unwrap_err();
        assert!(
            matches!(err, ItzmaError::InvalidQuery(_)),
            "{forged:?}: {err:?}"
        );
    }
}

#[tokio::test]
async fn pins_appear_on_page_one_only() {
    let ns = world(common::memory()).await;
    let request = dense(6).pin(Pin::Ids(vec!["d-0100".into(), "d-0101".into()]));
    let pages = walk(&ns, &request).await;
    assert_eq!(&pages[0][..2], ["d-0100", "d-0101"]);
    for later in &pages[1..] {
        assert!(!later.iter().any(|id| id == "d-0100" || id == "d-0101"));
    }
    assert_eq!(flat(&pages).len(), ALL);
}

#[tokio::test]
async fn a_capped_group_stays_capped_across_pages() {
    let ns = world(common::memory()).await;
    let request = dense(2).diversity(Some(Diversity::new().group_by(GroupBy::new("g", 2))));
    let all = flat(&walk(&ns, &request).await);
    // Three groups, two each.
    assert_eq!(all.len(), 6, "{all:?}");
    let groups: Vec<String> = ns
        .filter(
            &Predicate::number("k", Compare::Ge, 0.0),
            &itzma_core::FilterOptions::default().limit(500),
        )
        .await
        .unwrap()
        .rows
        .iter()
        .filter(|row| all.contains(&row.id))
        .map(|row| {
            row.attrs.as_ref().unwrap()["g"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    for g in ["g-0", "g-1", "g-2"] {
        assert_eq!(groups.iter().filter(|x| *x == g).count(), 2, "{g}");
    }
}

#[tokio::test]
async fn a_cursor_inside_a_batch_pages_and_expires_on_its_own() {
    let ns = world(common::memory()).await;
    let cursor = ns.search(&dense(7)).await.unwrap().next.unwrap();
    let batch = ns
        .search_batch(&[dense(7).cursor(Some(cursor.clone())), dense(7)])
        .await
        .unwrap();
    let alone = ns
        .search(&dense(7).cursor(Some(cursor.clone())))
        .await
        .unwrap();
    assert_eq!(ids(batch[0].as_ref().unwrap()), ids(&alone));
    ns.upsert(synth::records(8, "later", 3, DIM, 10))
        .await
        .unwrap();
    let batch = ns
        .search_batch(&[dense(7).cursor(Some(cursor)), dense(7)])
        .await
        .unwrap();
    assert!(
        matches!(batch[0], Err(ItzmaError::CursorExpired { .. })),
        "{:?}",
        batch[0]
    );
    assert!(batch[1].is_ok(), "the other member is not touched");
}

#[tokio::test]
async fn many_identical_scores_page_in_id_order() {
    let ns = Namespace::create(common::memory(), "docs", Schema::new(2, Metric::L2))
        .await
        .unwrap();
    let docs = |range: std::ops::Range<usize>| -> Vec<Document> {
        range
            .rev()
            .map(|i| common::doc(&format!("t-{i:03}"), &[1.0, 1.0]))
            .collect()
    };
    ns.upsert(docs(0..40)).await.unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.upsert(docs(40..60)).await.unwrap();
    let want: Vec<String> = (0..60).map(|i| format!("t-{i:03}")).collect();
    for exhaustive in [false, true] {
        let request = SearchRequest::dense(vec![0.0, 0.0], 3).exhaustive(exhaustive);
        assert_eq!(flat(&walk(&ns, &request).await), want, "{exhaustive}");
    }
}
