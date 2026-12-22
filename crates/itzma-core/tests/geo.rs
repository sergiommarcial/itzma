//! Geographic points: the `geo_point` type, its writes, its storage
//! in every segment format, and the gate level it needs.

mod common;

use std::sync::Arc;

use common::cas_backends;
use common::counting::CountingStore;
use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::{
    AttrSchema, AttrType, CompactionOptions, Document, GetOptions, ItzmaError, Metric, Namespace,
    Schema, manifest,
};
use object_store::ObjectStore;
use serde_json::{Value, json};

const DIM: usize = 2;
const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("loc", AttrType::GeoPoint)
            .field("name", AttrType::Text),
    )
}

fn at(id: &str, loc: Value) -> Document {
    Document {
        id: id.into(),
        vector: vec![1.0, 0.0],
        attrs: Some(json!({ "loc": loc, "name": id })),
        sparse: None,
        payload: None,
        named: Default::default(),
    }
}

#[tokio::test]
async fn a_bad_point_is_refused_before_any_storage_call() {
    let counting = Arc::new(CountingStore::default());
    let ns = Namespace::create(counting.clone() as Arc<dyn ObjectStore>, "docs", schema())
        .await
        .unwrap();
    counting.reset();
    let mismatch = [
        json!({ "lat": 1.0 }),
        json!({ "lat": 1.0, "lon": 2.0, "alt": 3.0 }),
        json!("1,2"),
        json!([1.0, 2.0]),
        json!({ "lat": "1", "lon": 2.0 }),
    ];
    for value in mismatch {
        let err = ns.upsert(vec![at("a", value.clone())]).await.unwrap_err();
        assert!(
            matches!(err, ItzmaError::AttrTypeMismatch { .. }),
            "{value}: {err:?}"
        );
    }
    for value in [
        json!({ "lat": 91.0, "lon": 0.0 }),
        json!({ "lat": 0.0, "lon": -181.0 }),
    ] {
        let err = ns.upsert(vec![at("a", value.clone())]).await.unwrap_err();
        assert!(
            matches!(err, ItzmaError::InvalidAttrs(_)),
            "{value}: {err:?}"
        );
    }
    assert_eq!(counting.requests(), 0);
    ns.upsert(vec![at("a", Value::Null)]).await.unwrap();
}

#[tokio::test]
async fn a_geo_field_cannot_be_indexed() {
    let schema = Schema::new(DIM, Metric::L2)
        .with_attrs(AttrSchema::new().indexed_field("loc", AttrType::GeoPoint));
    let Err(err) = Namespace::create(common::memory(), "docs", schema).await else {
        panic!("an indexed geo field was accepted");
    };
    assert!(matches!(err, ItzmaError::InvalidSchema(_)), "{err:?}");
}

#[tokio::test]
async fn a_geo_namespace_is_at_level_12() {
    let store = common::memory();
    Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let (m, _) = manifest::load(&*store, "docs").await.unwrap();
    assert!(m.wal_format >= itzma_core::wal::GEO_FORMAT_VERSION);
    assert_eq!(itzma_core::wal::GEO_FORMAT_VERSION, 12);
}

/// Points come back exactly as written from the tail and from segment
/// formats 2 and 3, integers and 180 included.
#[tokio::test]
async fn points_round_trip_through_every_format() {
    let points = [
        ("ints", json!({ "lat": 1, "lon": -2 })),
        ("floats", json!({ "lat": 48.8566, "lon": 2.3522 })),
        ("east", json!({ "lat": 0.0, "lon": 180.0 })),
        ("west", json!({ "lat": -0.0, "lon": -180.0 })),
        ("pole", json!({ "lat": 90, "lon": 0 })),
        ("none", Value::Null),
    ];
    for b in cas_backends() {
        let store = b.store.clone();
        let ns = Namespace::create(store.clone(), "docs", schema())
            .await
            .unwrap();
        let ids: Vec<&str> = points.iter().map(|(id, _)| *id).collect();
        let docs = || {
            points
                .iter()
                .map(|(id, v)| at(id, v.clone()))
                .collect::<Vec<_>>()
        };
        for level in [None, Some(2), Some(3)] {
            ns.upsert(docs()).await.unwrap();
            if let Some(level) = level {
                common::set_segment_format(&*store, level).await;
                let ns = Namespace::open(store.clone(), "docs").await.unwrap();
                ns.compact(&ROOMY).await.unwrap();
            }
            let ns = Namespace::open(store.clone(), "docs").await.unwrap();
            let got = ns.get(&ids, &GetOptions::default()).await.unwrap();
            for (record, (_, written)) in got.records.iter().zip(&points) {
                assert_eq!(
                    record.attrs.as_ref().unwrap()["loc"],
                    *written,
                    "{}: {:?} {}",
                    b.name,
                    level,
                    record.id
                );
            }
        }
        assert_eq!(common::live_segment_versions(&*store).await, vec![2, 3]);
    }
}

fn geo_columns(lat: Vec<f64>, lon: Vec<f64>, valid: Vec<bool>) -> itzma_core::DocColumns {
    let ids: Vec<String> = (0..lat.len()).map(|i| format!("c{i}")).collect();
    let mut offsets = vec![0u32];
    let mut bytes = Vec::new();
    for id in &ids {
        bytes.extend_from_slice(id.as_bytes());
        offsets.push(bytes.len() as u32);
    }
    let vectors = vec![1.0; lat.len() * DIM];
    itzma_core::DocColumns::new(bytes, offsets, vectors, DIM)
        .unwrap()
        .with_attr("loc", itzma_core::AttrColumn::GeoPoint { valid, lat, lon })
        .unwrap()
}

#[tokio::test]
async fn a_geo_column_writes_what_rows_write() {
    let store = common::memory();
    let ns = Namespace::create(store, "docs", schema()).await.unwrap();
    ns.upsert_columns(&geo_columns(
        vec![48.5, -10.25],
        vec![2.5, 180.0],
        vec![true, false],
    ))
    .await
    .unwrap();
    let got = ns.get(&["c0", "c1"], &GetOptions::default()).await.unwrap();
    assert_eq!(
        got.records[0].attrs,
        Some(json!({ "loc": { "lat": 48.5, "lon": 2.5 } }))
    );
    assert_eq!(got.records[1].attrs, Some(json!({ "loc": null })));
}

#[tokio::test]
async fn a_geo_column_out_of_range_is_refused() {
    let counting = Arc::new(CountingStore::default());
    let ns = Namespace::create(counting.clone() as Arc<dyn ObjectStore>, "docs", schema())
        .await
        .unwrap();
    counting.reset();
    for (lat, lon) in [(95.0, 0.0), (0.0, 190.0), (f64::NAN, 0.0)] {
        let err = ns
            .upsert_columns(&geo_columns(vec![lat], vec![lon], vec![true]))
            .await
            .unwrap_err();
        assert!(
            matches!(err, ItzmaError::InvalidAttrs(_)),
            "{lat}, {lon}: {err:?}"
        );
    }
    assert_eq!(counting.requests(), 0);
}

fn geo_schema() -> Schema {
    Schema::new(4, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("loc", AttrType::GeoPoint)
            .indexed_field("cat", AttrType::Text),
    )
}

/// `n` records spread over the sphere, every tenth with no location.
fn spread(rng: &mut common::Lcg, prefix: &str, n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| {
            let loc = if i % 10 == 9 {
                Value::Null
            } else {
                let lat = f64::from(rng.next_f32()) * 90.0;
                let lon = f64::from(rng.next_f32()) * 180.0;
                json!({ "lat": lat, "lon": lon })
            };
            Document {
                id: format!("{prefix}-{i:04}"),
                vector: rng.vector(4),
                attrs: Some(json!({ "loc": loc, "cat": format!("c{}", i % 10) })),
                sparse: Some(vec![((i % 5) as u32, 1.0)]),
                payload: None,
                named: Default::default(),
            }
        })
        .collect()
}

/// Version 2 and 3 segments, an SQ8 index on the large ones, an attribute
/// index on `cat`, and a tail.
async fn globe(store: Arc<dyn ObjectStore>) -> Namespace {
    Namespace::create(store.clone(), "docs", geo_schema())
        .await
        .unwrap();
    let mut rng = common::Lcg(77);
    for (level, prefix, n) in [(2, "plain", 300), (2, "v2", 1_200), (3, "v3", 1_200)] {
        common::set_segment_format(&*store, level).await;
        let ns = Namespace::open(store.clone(), "docs").await.unwrap();
        ns.upsert(spread(&mut rng, prefix, n)).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    let ns = Namespace::open(store.clone(), "docs").await.unwrap();
    ns.index(
        &itzma_core::IndexOptions::default()
            .min_rows(500)
            .kind(itzma_core::IndexKind::Sq8)
            .nlist(Some(4)),
    )
    .await
    .unwrap();
    ns.index_sparse(&itzma_core::IndexSparseOptions::default())
        .await
        .unwrap();
    ns.index_attrs(&itzma_core::IndexAttrsOptions::default())
        .await
        .unwrap();
    ns.upsert(spread(&mut rng, "tail", 300)).await.unwrap();
    drop(ns);
    Namespace::open(store, "docs").await.unwrap()
}

fn geo_cases(rng: &mut common::Lcg) -> Vec<itzma_core::Predicate> {
    use itzma_core::Predicate;
    use itzma_core::geo::GeoPoint;
    let mut cases = vec![
        Predicate::geo_box("loc", -60.0, 150.0, 60.0, -150.0),
        Predicate::geo_radius("loc", GeoPoint::new(89.0, 0.0).unwrap(), 2_000_000.0),
        Predicate::geo_radius("loc", GeoPoint::new(0.0, 179.5).unwrap(), 1_500_000.0),
        Predicate::geo_box("loc", -90.0, -180.0, 90.0, 180.0),
        Predicate::Not(Box::new(Predicate::geo_radius(
            "loc",
            GeoPoint::new(0.0, 0.0).unwrap(),
            5_000_000.0,
        ))),
        Predicate::And(vec![
            Predicate::geo_radius("loc", GeoPoint::new(10.0, 10.0).unwrap(), 8_000_000.0),
            Predicate::text("cat", itzma_core::predicate::TextCompare::Eq, "c3"),
        ]),
    ];
    for _ in 0..14 {
        let center = GeoPoint::new(
            f64::from(rng.next_f32()) * 89.0,
            f64::from(rng.next_f32()) * 179.0,
        )
        .unwrap();
        let radius = [200_000.0, 1_000_000.0, 3_000_000.0][rng.below(3) as usize];
        cases.push(Predicate::geo_radius("loc", center, radius));
        let south = f64::from(rng.next_f32()) * 80.0;
        let west = f64::from(rng.next_f32()) * 180.0;
        cases.push(Predicate::geo_box(
            "loc",
            south,
            west,
            (south + 30.0).min(90.0),
            if west > 150.0 {
                west - 330.0
            } else {
                west + 30.0
            },
        ));
    }
    cases
}

#[tokio::test]
async fn geo_filters_agree_on_every_path() {
    use futures::TryStreamExt;
    use itzma_core::{FilterOptions, QueryOptions, SearchRequest, SparseQueryOptions};
    for b in cas_backends() {
        let ns = globe(b.store.clone()).await;
        let mut rng = common::Lcg(78);
        for predicate in geo_cases(&mut rng) {
            let filter = Some(predicate.clone());
            let page = ns
                .filter(&predicate, &FilterOptions::default().limit(10_000))
                .await
                .unwrap();
            let by_filter: Vec<String> = page.rows.into_iter().map(|r| r.id).collect();
            let batches: Vec<_> = ns
                .scan(itzma_core::scan::ScanOptions::default().filter(predicate.clone()))
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let by_scan: Vec<String> = batches.into_iter().flat_map(|batch| batch.ids).collect();
            assert_eq!(by_scan, by_filter, "{}: scan {predicate:?}", b.name);
            if predicate == itzma_core::Predicate::geo_box("loc", -90.0, -180.0, 90.0, 180.0) {
                assert_eq!(by_filter.len(), 2_700, "{}: every located record", b.name);
            }

            let query = rng.vector(4);
            let oracle = ns
                .search(
                    &SearchRequest::dense(query.clone(), 25)
                        .filter(filter.clone())
                        .exhaustive(true),
                )
                .await
                .unwrap();
            let oracle: Vec<String> = oracle.hits.into_iter().map(|h| h.id).collect();
            assert!(
                oracle.iter().all(|id| by_filter.binary_search(id).is_ok()),
                "{predicate:?}"
            );
            let every_row = QueryOptions::default().rerank(None).filter(filter.clone());
            let dense = ns.query_with(&query, 25, &every_row).await.unwrap();
            let dense: Vec<String> = dense.into_iter().map(|h| h.id).collect();
            assert_eq!(dense, oracle, "{}: dense {predicate:?}", b.name);

            let terms = vec![(1, 1.0), (3, 0.5)];
            let sparse = ns
                .query_sparse(
                    &terms,
                    25,
                    &SparseQueryOptions::default().filter(filter.clone()),
                )
                .await
                .unwrap();
            let sparse_oracle = ns
                .search(
                    &SearchRequest::sparse(terms, 25)
                        .filter(filter)
                        .exhaustive(true),
                )
                .await
                .unwrap();
            let sparse: Vec<String> = sparse.into_iter().map(|h| h.id).collect();
            let sparse_oracle: Vec<String> = sparse_oracle.hits.into_iter().map(|h| h.id).collect();
            assert_eq!(sparse, sparse_oracle, "{}: sparse {predicate:?}", b.name);
        }
    }
}

/// The 100 records nearest the query in vector space are
/// all more than 25 km from here; five farther ones are inside. The radius
/// filter returns those five on every path.
#[tokio::test]
async fn the_five_inside_the_radius_come_back_on_every_path() {
    use itzma_core::geo::GeoPoint;
    use itzma_core::{DenseSource, Predicate, SearchRequest, SourceSpec};
    let here = GeoPoint::new(40.4168, -3.7038).unwrap();
    for b in cas_backends() {
        let ns = Namespace::create(b.store.clone(), "docs", geo_schema())
            .await
            .unwrap();
        let mut docs = Vec::new();
        for i in 0..100 {
            docs.push(Document {
                id: format!("near-vector-{i:03}"),
                vector: vec![0.01 * i as f32, 0.0, 0.0, 0.0],
                attrs: Some(json!({ "loc": { "lat": 48.85, "lon": 2.35 }, "cat": "x" })),
                sparse: None,
                payload: None,
                named: Default::default(),
            });
        }
        for i in 0..5 {
            docs.push(Document {
                id: format!("local-{i}"),
                vector: vec![5.0 + i as f32, 0.0, 0.0, 0.0],
                attrs: Some(
                    json!({ "loc": { "lat": 40.42 + 0.01 * i as f64, "lon": -3.70 }, "cat": "x" }),
                ),
                sparse: None,
                payload: None,
                named: Default::default(),
            });
        }
        for i in 0..900 {
            docs.push(Document {
                id: format!("far-{i:03}"),
                vector: vec![20.0, i as f32, 0.0, 0.0],
                attrs: Some(json!({ "loc": null, "cat": "x" })),
                sparse: None,
                payload: None,
                named: Default::default(),
            });
        }
        ns.upsert(docs).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
        ns.index(
            &itzma_core::IndexOptions::default()
                .min_rows(0)
                .nlist(Some(4)),
        )
        .await
        .unwrap();
        let radius = Some(Predicate::geo_radius("loc", here, 25_000.0));
        let request = SearchRequest::dense(vec![0.0; 4], 10).filter(radius);
        let mut exact = request.clone();
        exact.sources[0] = SourceSpec::Dense(DenseSource::new(vec![0.0; 4]).exact(true));
        let want: Vec<String> = (0..5).map(|i| format!("local-{i}")).collect();
        for path in [request.clone(), exact, request.clone().exhaustive(true)] {
            let hits = ns.search(&path).await.unwrap().hits;
            let ids: Vec<String> = hits.into_iter().map(|h| h.id).collect();
            assert_eq!(ids, want, "{}: {path:?}", b.name);
        }
    }
}

#[tokio::test]
async fn hits_carry_their_distance_from_an_origin() {
    use itzma_core::geo::{GeoPoint, distance_m};
    use itzma_core::{GeoDistance, Predicate, SearchRequest};
    let ns = Namespace::create(common::memory(), "docs", geo_schema())
        .await
        .unwrap();
    ns.upsert(vec![
        Document {
            id: "a".into(),
            vector: vec![0.0; 4],
            attrs: Some(json!({ "loc": { "lat": 40.0, "lon": -3.0 }, "cat": "x" })),
            sparse: None,
            payload: None,
            named: Default::default(),
        },
        Document {
            id: "b".into(),
            vector: vec![0.1; 4],
            attrs: Some(json!({ "loc": null, "cat": "x" })),
            sparse: None,
            payload: None,
            named: Default::default(),
        },
    ])
    .await
    .unwrap();
    let origin = GeoPoint::new(41.0, -3.5).unwrap();
    let request =
        SearchRequest::dense(vec![0.0; 4], 2).geo_distance(Some(GeoDistance::new("loc", origin)));
    let hits = ns.search(&request).await.unwrap().hits;
    let expected = distance_m(origin, GeoPoint::new(40.0, -3.0).unwrap());
    assert_eq!(
        hits[0].geo_distance_m.map(f64::to_bits),
        Some(expected.to_bits())
    );
    assert_eq!(
        hits[1].geo_distance_m, None,
        "an unlocated hit has no distance"
    );
    let plain = ns
        .search(&SearchRequest::dense(vec![0.0; 4], 2))
        .await
        .unwrap()
        .hits;
    assert!(plain.iter().all(|h| h.geo_distance_m.is_none()));

    // Measured from one point while filtered around another.
    let filtered = SearchRequest::dense(vec![0.0; 4], 2)
        .filter(Some(Predicate::geo_radius(
            "loc",
            GeoPoint::new(40.0, -3.0).unwrap(),
            1.0,
        )))
        .geo_distance(Some(GeoDistance::new("loc", origin)));
    let hits = ns.search(&filtered).await.unwrap().hits;
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].geo_distance_m.map(f64::to_bits),
        Some(expected.to_bits())
    );

    for field in ["cat", "nope"] {
        let bad = SearchRequest::dense(vec![0.0; 4], 2)
            .geo_distance(Some(GeoDistance::new(field, origin)));
        assert!(ns.search(&bad).await.is_err(), "{field}");
    }
}

/// A stored point exactly on a radius or a box edge is inside, a hair
/// tighter is outside, and a record with a null or absent location matches
/// no geo predicate but does match its negation: in every segment format and
/// the tail, through `filter` and the exhaustive search.
#[tokio::test]
async fn stored_edges_are_inclusive_and_unlocated_records_never_match() {
    use itzma_core::geo::{GeoPoint, distance_m};
    use itzma_core::{FilterOptions, Predicate, SearchRequest};
    let center = GeoPoint::new(40.0, -3.0).unwrap();
    let edge = GeoPoint::new(40.2, -3.1).unwrap();
    let d = distance_m(center, edge);
    let records = |prefix: &str| {
        vec![
            Document {
                id: format!("{prefix}-edge"),
                vector: vec![0.0; 4],
                attrs: Some(json!({ "loc": { "lat": edge.lat, "lon": edge.lon }, "cat": "x" })),
                sparse: None,
                payload: None,
                named: Default::default(),
            },
            Document {
                id: format!("{prefix}-null"),
                vector: vec![0.1; 4],
                attrs: Some(json!({ "loc": null, "cat": "x" })),
                sparse: None,
                payload: None,
                named: Default::default(),
            },
            Document {
                id: format!("{prefix}-absent"),
                vector: vec![0.2; 4],
                attrs: Some(json!({ "cat": "x" })),
                sparse: None,
                payload: None,
                named: Default::default(),
            },
        ]
    };
    for b in cas_backends() {
        let store = b.store.clone();
        Namespace::create(store.clone(), "docs", geo_schema())
            .await
            .unwrap();
        for level in [2, 3] {
            common::set_segment_format(&*store, level).await;
            let ns = Namespace::open(store.clone(), "docs").await.unwrap();
            ns.upsert(records(&format!("v{level}"))).await.unwrap();
            ns.compact(&ROOMY).await.unwrap();
        }
        let ns = Namespace::open(store.clone(), "docs").await.unwrap();
        ns.upsert(records("tail")).await.unwrap();
        let prefixes = ["tail", "v2", "v3"];
        let with = |suffix: &str| -> Vec<String> {
            let mut ids: Vec<String> = prefixes.iter().map(|p| format!("{p}-{suffix}")).collect();
            ids.sort();
            ids
        };
        let mut unlocated: Vec<String> = with("null").into_iter().chain(with("absent")).collect();
        unlocated.sort();
        let radius = |r: f64| Predicate::geo_radius("loc", center, r);
        let cases = [
            (radius(d), with("edge")),
            (radius(d.next_down()), vec![]),
            (
                Predicate::geo_box("loc", edge.lat, edge.lon, 41.0, -2.0),
                with("edge"),
            ),
            (
                Predicate::geo_box("loc", edge.lat.next_up(), edge.lon, 41.0, -2.0),
                vec![],
            ),
            (
                Predicate::geo_box("loc", -90.0, -180.0, 90.0, 180.0),
                with("edge"),
            ),
            (Predicate::Not(Box::new(radius(d))), unlocated),
        ];
        for (predicate, want) in cases {
            let page = ns
                .filter(&predicate, &FilterOptions::default().limit(100))
                .await
                .unwrap();
            let got: Vec<String> = page.rows.into_iter().map(|r| r.id).collect();
            assert_eq!(got, want, "{}: filter {predicate:?}", b.name);
            let hits = ns
                .search(
                    &SearchRequest::dense(vec![0.0; 4], 100)
                        .filter(Some(predicate.clone()))
                        .exhaustive(true),
                )
                .await
                .unwrap()
                .hits;
            let mut got: Vec<String> = hits.into_iter().map(|h| h.id).collect();
            got.sort();
            assert_eq!(got, want, "{}: search {predicate:?}", b.name);
        }
        assert_eq!(
            common::live_segment_versions(&*store).await,
            vec![2, 3],
            "{}",
            b.name
        );
    }
}
