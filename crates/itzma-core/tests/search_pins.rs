//! Pins: named records go first when they are eligible, once, in
//! pin order, counted in `top_k`, and skip every threshold. A pin never
//! brings back a record the filter excluded.

mod common;
#[path = "search_rank/world.rs"]
mod world;

use std::sync::Arc;

use common::counting::CountingStore;
use itzma_core::{
    CompactionOptions, DenseSource, Document, IndexAttrsOptions, Namespace, Pin, Predicate,
    SearchRequest, SourceSpec,
};
use object_store::ObjectStore;
use world::{here, ids, query, world, world_on};

fn pin_ids(ids: &[&str]) -> Pin {
    Pin::Ids(ids.iter().map(|id| (*id).to_owned()).collect())
}

fn by_sku(values: &[&str]) -> Pin {
    Pin::Lookup {
        field: "sku".to_owned(),
        values: values.iter().map(|v| (*v).to_owned()).collect(),
    }
}

async fn indexed() -> Namespace {
    let ns = world().await;
    ns.upsert(vec![Document {
        id: "twin".to_owned(),
        vector: vec![0.0, 0.0, 1.0, 0.0],
        attrs: Some(serde_json::json!({ "tag": "x", "stock": true, "sku": "sku-w" })),
        sparse: None,
        payload: None,
        named: Default::default(),
    }])
    .await
    .unwrap();
    ns.compact(&CompactionOptions::default()).await.unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    ns
}

fn threshold(max_distance: f32, top_k: usize) -> SearchRequest {
    let mut request = SearchRequest::dense(query(), top_k);
    request.sources[0] =
        SourceSpec::Dense(DenseSource::new(query()).max_distance(Some(max_distance)));
    request
}

#[tokio::test]
async fn a_pin_goes_first_even_when_a_threshold_removed_it() {
    let ns = world().await;
    let response = ns
        .search(&threshold(0.9, 30).pin(pin_ids(&["far"])).explain(true))
        .await
        .unwrap();
    let far = &response.hits[0];
    assert_eq!(far.id, "far");
    assert_eq!(far.score, None, "no candidate, so no score");
    assert_eq!(far.sources.len(), 1, "the match the threshold removed");
    assert_eq!(far.sources[0].raw.map(|d| (d * 10.0).round()), Some(20.0));
    assert!(far.explanation.as_ref().unwrap().pinned);
    assert_eq!(
        response.hits.iter().filter(|h| h.id == "far").count(),
        1,
        "its organic copy is gone"
    );
}

#[tokio::test]
async fn a_pin_goes_first_even_when_no_source_listed_it() {
    let ns = world().await;
    let response = ns
        .search(
            &SearchRequest::dense(query(), 3)
                .pin(pin_ids(&["f19"]))
                .explain(true),
        )
        .await
        .unwrap();
    let f19 = &response.hits[0];
    assert_eq!(f19.id, "f19");
    assert!(
        f19.sources.is_empty() && f19.score.is_none(),
        "no source listed it"
    );
    assert!(
        f19.attrs.is_some(),
        "its attributes come from the pin's read"
    );
    assert!(f19.explanation.as_ref().unwrap().pinned);
    assert_eq!(response.hits.len(), 3, "pins count toward top_k");
}

#[tokio::test]
async fn a_pin_of_a_record_the_filter_excludes_is_not_returned() {
    let ns = world().await;
    let stocked = Some(Predicate::is_true("stock"));
    let response = ns
        .search(
            &SearchRequest::dense(query(), 5)
                .filter(stocked)
                .pin(pin_ids(&["far"])),
        )
        .await
        .unwrap();
    assert!(!ids(&response).contains(&"far"), "far is out of stock");
    let radius = Some(Predicate::geo_radius("place", here(), 25_000.0));
    let response = ns
        .search(
            &SearchRequest::dense(query(), 5)
                .filter(radius)
                .pin(pin_ids(&["s", "w"])),
        )
        .await
        .unwrap();
    assert_eq!(ids(&response)[0], "w", "s is 30 km away");
    assert!(!ids(&response).contains(&"s"));
}

#[tokio::test]
async fn an_unknown_id_is_skipped_without_an_error() {
    let ns = world().await;
    let response = ns
        .search(&SearchRequest::dense(query(), 3).pin(pin_ids(&["nope", "w"])))
        .await
        .unwrap();
    assert_eq!(ids(&response)[0], "w");
    assert_eq!(response.hits.len(), 3);
}

#[tokio::test]
async fn a_record_named_twice_or_also_ranked_organically_appears_once() {
    let ns = world().await;
    let response = ns
        .search(&SearchRequest::dense(query(), 4).pin(pin_ids(&["w", "s", "w"])))
        .await
        .unwrap();
    let all = ids(&response);
    assert_eq!(all[..2], ["w", "s"]);
    assert_eq!(all.iter().filter(|id| **id == "s").count(), 1);
    assert_eq!(all.iter().filter(|id| **id == "w").count(), 1);
    let organic = &all[2..];
    assert_eq!(organic.len(), 2, "the page is still top_k long");
    assert!(organic.iter().all(|id| *id != "w" && *id != "s"));
}

#[tokio::test]
async fn more_pins_than_top_k_give_the_first_top_k_in_pin_order() {
    let ns = world().await;
    let response = ns
        .search(&SearchRequest::dense(query(), 2).pin(pin_ids(&["f05", "w", "s"])))
        .await
        .unwrap();
    assert_eq!(ids(&response), ["f05", "w"]);
}

#[tokio::test]
async fn a_lookup_pin_is_in_value_order_then_id() {
    let ns = indexed().await;
    let response = ns
        .search(&SearchRequest::dense(query(), 5).pin(by_sku(&["sku-w", "sku-s"])))
        .await
        .unwrap();
    assert_eq!(
        ids(&response)[..3],
        ["twin", "w", "s"],
        "sku-w holds twin and w"
    );
    let reversed = ns
        .search(&SearchRequest::dense(query(), 5).pin(by_sku(&["sku-s", "sku-w"])))
        .await
        .unwrap();
    assert_eq!(ids(&reversed)[..3], ["s", "twin", "w"]);
}

#[tokio::test]
async fn pins_keep_the_order_of_the_pin_list_across_kinds() {
    let ns = indexed().await;
    let request = SearchRequest::dense(query(), 5)
        .pin(by_sku(&["sku-s"]))
        .pin(pin_ids(&["far"]));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response)[..2], ["s", "far"]);
}

#[tokio::test]
async fn a_top_k_of_zero_reads_no_pin() {
    let counting = Arc::new(CountingStore::default());
    let ns = world_on(counting.clone() as Arc<dyn ObjectStore>).await;
    let plain_request = SearchRequest::dense(query(), 0).explain(true);
    ns.search(&plain_request).await.unwrap();
    counting.reset();
    ns.search(&plain_request).await.unwrap();
    let plain = counting.requests();
    counting.reset();
    let response = ns
        .search(&SearchRequest::dense(query(), 0).pin(pin_ids(&["w"])))
        .await
        .unwrap();
    assert!(response.hits.is_empty());
    assert_eq!(counting.requests(), plain);
}

#[tokio::test]
async fn a_pin_skips_the_floors_and_keeps_what_was_computed_for_it() {
    let ns = world().await;
    let request = SearchRequest::dense(query(), 5)
        .boost(world::near(0.1))
        .min_base(Some(0.65))
        .min_final(Some(0.8))
        .pin(pin_ids(&["w"]))
        .explain(true);
    let response = ns.search(&request).await.unwrap();
    assert_eq!(
        ids(&response)[0],
        "w",
        "base 0.6 and final 0.69 are both below the floors"
    );
    let w = &response.hits[0];
    let explained = w.explanation.as_ref().unwrap();
    assert!(explained.pinned);
    assert!((f64::from(explained.base.value.unwrap()) - 0.6).abs() < 1e-5);
    assert_eq!(explained.contributions.len(), 1);
    assert!(w.score.is_some_and(|s| (s - 0.690).abs() < 1e-3));
    assert!(ids(&response)[1..].iter().all(|id| *id != "w"));
}

#[tokio::test]
async fn a_lookup_value_that_found_nothing_does_not_hide_an_id_of_the_same_text() {
    let ns = indexed().await;
    ns.upsert(vec![Document {
        id: "ghost".to_owned(),
        vector: vec![0.0, 0.0, 0.0, 1.0],
        attrs: Some(serde_json::json!({ "tag": "x", "stock": true, "sku": "sku-other" })),
        sparse: None,
        payload: None,
        named: Default::default(),
    }])
    .await
    .unwrap();
    let request = SearchRequest::dense(query(), 3)
        .pin(by_sku(&["ghost"]))
        .pin(pin_ids(&["ghost"]));
    let response = ns.search(&request).await.unwrap();
    assert_eq!(ids(&response)[0], "ghost");
}
