//! The fixture the ranking tests share.

// Each test binary that includes this module uses some of it.
#![allow(dead_code)]

use std::sync::Arc;

use itzma_core::geo::GeoPoint;
use itzma_core::{
    AttrSchema, AttrType, Boost, Decay, Document, Metric, Namespace, Schema, SearchResponse,
};
use object_store::ObjectStore;
use object_store::memory::InMemory;

pub const KM: f64 = 1000.0 / 111_194.926_644_558_73;

pub fn here() -> GeoPoint {
    GeoPoint::new(0.0, 0.0).unwrap()
}

pub fn query() -> Vec<f32> {
    vec![1.0, 0.0, 0.0, 0.0]
}

pub fn schema() -> Schema {
    Schema::new(4, Metric::Cosine).with_attrs(
        AttrSchema::new()
            .field("tag", AttrType::Text)
            .field("place", AttrType::GeoPoint)
            .field("stock", AttrType::Bool)
            .field("listed", AttrType::Number)
            .indexed_field("sku", AttrType::Text),
    )
}

pub fn doc(
    id: &str,
    vector: [f32; 4],
    km: Option<f64>,
    sparse: Option<Vec<(u32, f32)>>,
) -> Document {
    let mut attrs = serde_json::json!({
        "tag": "x",
        "stock": id != "far",
        "listed": 1_000_000 - 86_400 * i64::from(id.len() as u32),
        "sku": format!("sku-{id}"),
    });
    if let Some(km) = km {
        attrs["place"] = serde_json::json!({ "lat": km * KM, "lon": 0.0 });
    }
    Document {
        id: id.to_owned(),
        vector: vector.to_vec(),
        attrs: Some(attrs),
        sparse,
        payload: None,
        named: Default::default(),
    }
}

/// The ADR's fixture: `w` is similar 0.60 at 1 km, `s` 0.90 at 30 km,
/// `nowhere` 0.80 with no location, `far` has distance 2 and no sparse
/// terms, and twenty fillers at similarity 0.5, 555 km away.
pub async fn world() -> Namespace {
    world_on(Arc::new(InMemory::new())).await
}

pub async fn world_on(store: Arc<dyn ObjectStore>) -> Namespace {
    let ns = Namespace::create(store, "shop", schema()).await.unwrap();
    let mut docs = vec![
        doc(
            "w",
            [0.2, 0.979_795_9, 0.0, 0.0],
            Some(1.0),
            Some(vec![(1, 2.0)]),
        ),
        doc("s", [0.8, 0.6, 0.0, 0.0], Some(30.0), None),
        doc("nowhere", [0.6, 0.8, 0.0, 0.0], None, None),
        doc("far", [-1.0, 0.0, 0.0, 0.0], Some(1.0), None),
    ];
    for i in 0..20 {
        docs.push(doc(
            &format!("f{i:02}"),
            [0.0, 1.0, 0.01 * i as f32, 0.0],
            Some(555.0),
            (i == 0).then(|| vec![(1, 1.0)]),
        ));
    }
    ns.upsert(docs).await.unwrap();
    ns
}

pub fn near(weight: f32) -> Boost {
    Boost::Proximity {
        field: "place".to_owned(),
        origin: here(),
        scale_m: 10_000.0,
        decay: Decay::Exponential,
        weight,
        label: None,
    }
}

pub fn ids(response: &SearchResponse) -> Vec<&str> {
    response.hits.iter().map(|h| h.id.as_str()).collect()
}

pub fn score(response: &SearchResponse, id: &str) -> f64 {
    let hit = response.hits.iter().find(|h| h.id == id).unwrap();
    f64::from(hit.score.unwrap())
}
