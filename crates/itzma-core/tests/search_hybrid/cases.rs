//! The hybrid fixtures both the main hybrid tests and the pool-size tests
//! share, and the determinism case the pool-size binaries run (each under its
//! own pool sizes: `configure_cpu` is once per process).

// Each test binary that includes this module uses some of it.
#![allow(dead_code)]

use std::sync::Arc;

use itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES;
use itzma_core::geo::GeoPoint;
use itzma_core::predicate::TextCompare;
use itzma_core::{
    AttrSchema, AttrType, Boost, CompactionOptions, Decay, DenseSource, Document,
    IndexAttrsOptions, IndexOptions, IndexSparseOptions, LookupSource, Metric, Namespace,
    Predicate, Schema, SearchRequest, SourceSpec, SparseSource,
};
use object_store::ObjectStore;

use crate::common::{self, Lcg};

pub const DIM: usize = 8;
pub const DEPTH: usize = itzma_core::DEFAULT_SOURCE_DEPTH_MIN;
pub const ROOMY: CompactionOptions = CompactionOptions {
    max_segments: 64,
    max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
};
pub const TERMS: [(u32, f32); 2] = [(1, 1.0), (3, 0.5)];

pub fn schema() -> Schema {
    Schema::new(DIM, Metric::L2).with_attrs(
        AttrSchema::new()
            .field("tag", AttrType::Text)
            .indexed_field("sku", AttrType::Text)
            .field("loc", AttrType::GeoPoint),
    )
}

pub fn docs(rng: &mut Lcg, prefix: &str, n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| Document {
            id: format!("{prefix}-{i:04}"),
            vector: rng.vector(DIM),
            attrs: Some(serde_json::json!({
                "tag": if i % 2 == 0 { "even" } else { "odd" },
                "sku": format!("{prefix}-sku-{i}"),
                "loc": {
                    "lat": 40.0 + f64::from(rng.next_f32()).abs(),
                    "lon": -4.0 + f64::from(rng.next_f32()).abs(),
                },
            })),
            sparse: Some(vec![
                ((i % 7) as u32, 1.0 + (i % 3) as f32),
                (7 + (i % 5) as u32, 0.25 * (1 + i % 4) as f32),
            ]),
            payload: None,
            named: Default::default(),
        })
        .collect()
}

/// A version 2 segment, an indexed segment (SQ8, sparse and attribute
/// indexes), an unindexed fold and a tail.
pub async fn world(store: Arc<dyn ObjectStore>) -> Namespace {
    Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let mut rng = Lcg(5);
    for (level, prefix, n) in [(2, "v2", 150), (3, "v3", 500)] {
        common::set_segment_format(&*store, level).await;
        let ns = Namespace::open(store.clone(), "docs").await.unwrap();
        ns.upsert(docs(&mut rng, prefix, n)).await.unwrap();
        ns.compact(&ROOMY).await.unwrap();
    }
    let ns = Namespace::open(store.clone(), "docs").await.unwrap();
    ns.index(
        &IndexOptions::default()
            .min_rows(300)
            .kind(itzma_core::IndexKind::Sq8)
            .nlist(Some(1)),
    )
    .await
    .unwrap();
    ns.index_sparse(&IndexSparseOptions::default())
        .await
        .unwrap();
    ns.index_attrs(&IndexAttrsOptions::default()).await.unwrap();
    ns.upsert(docs(&mut rng, "fold", 100)).await.unwrap();
    ns.compact(&ROOMY).await.unwrap();
    ns.upsert(docs(&mut rng, "tail", 40)).await.unwrap();
    drop(ns);
    Namespace::open(store, "docs").await.unwrap()
}

pub fn dense_source(query: &[f32]) -> SourceSpec {
    SourceSpec::Dense(DenseSource::new(query.to_vec()).rerank(None))
}

pub fn sparse_source() -> SourceSpec {
    SourceSpec::Sparse(SparseSource::new(TERMS.to_vec()))
}

pub fn hybrid(query: &[f32], top_k: usize) -> SearchRequest {
    SearchRequest::dense(query.to_vec(), top_k)
        .source(sparse_source())
        .fusion(None)
        .with_first(dense_source(query))
}

pub trait WithFirst {
    fn with_first(self, source: SourceSpec) -> Self;
}

impl WithFirst for SearchRequest {
    /// Replace the first source (the default-options dense one).
    fn with_first(mut self, source: SourceSpec) -> Self {
        self.sources[0] = source;
        self
    }
}

pub fn filters() -> Vec<Option<Predicate>> {
    vec![
        None,
        Some(Predicate::Text {
            field: "tag".into(),
            op: TextCompare::Eq,
            value: "even".into(),
        }),
        Some(Predicate::geo_radius(
            "loc",
            GeoPoint::new(40.5, -3.5).unwrap(),
            40_000.0,
        )),
    ]
}

/// The fingerprint of the baseline answers below: sha256 of each filter's
/// ids and score bits.
const EXPECTED: u64 = 0x9a5a481fbb47e909;

/// One answer as (id, score bits, [(which source, raw bits, rank)]) with the
/// sources named by identity, so a permuted request compares equal.
type Shape = Vec<(String, u32, Vec<(usize, Option<u32>, u32)>)>;

fn filter_again(filter: &Option<Predicate>) -> Option<Predicate> {
    filter.clone()
}

fn shape(hits: &[itzma_core::SearchHit], order: &[usize]) -> Shape {
    hits.iter()
        .map(|hit| {
            let mut sources: Vec<(usize, Option<u32>, u32)> = hit
                .sources
                .iter()
                .map(|m| (order[m.source], m.raw.map(f32::to_bits), m.rank))
                .collect();
            sources.sort_unstable();
            (hit.id.clone(), hit.score.unwrap().to_bits(), sources)
        })
        .collect()
}

/// The fused answer is the same in every order of the sources, on the
/// default path and on the exhaustive reference, and (through the pool-size
/// binaries) on any pool size, down to the score bits.
pub async fn hybrid_is_the_same_on_every_pool_size_and_source_order() {
    let ns = world(common::memory()).await;
    let query = Lcg(41).vector(DIM);
    let sources = [
        dense_source(&query),
        sparse_source(),
        SourceSpec::Lookup(LookupSource::new(
            "sku",
            &["v2-sku-3", "v2-sku-9", "fold-sku-1", "tail-sku-2"],
        )),
    ];
    let weights = [1.0, 0.7, 1.3];
    let even = Some(Predicate::Text {
        field: "tag".into(),
        op: TextCompare::Eq,
        value: "even".into(),
    });
    let mut text = String::new();
    for filter in [None, even.clone()] {
        let mut baseline: Option<Shape> = None;
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut request = SearchRequest::dense(query.clone(), 10).filter(filter.clone());
            request.sources = order.iter().map(|&i| sources[i].clone()).collect();
            request.fusion = Some(itzma_core::Fusion::Rrf {
                k: 7,
                weights: Some(order.iter().map(|&i| weights[i]).collect()),
            });
            let hits = ns.search(&request).await.unwrap().hits;
            let reference = ns
                .search(&request.clone().exhaustive(true))
                .await
                .unwrap()
                .hits;
            let got = shape(&hits, &order);
            assert!(got.len() >= 5, "{order:?}: {} hits", got.len());
            assert_eq!(got, shape(&reference, &order), "{order:?}: the reference");
            match &baseline {
                None => baseline = Some(got),
                Some(first) => assert_eq!(&got, first, "{order:?}"),
            }
        }
        // The ranking stages on top: boosts and a floor change nothing about
        // which order the sources came in, or between the paths.
        let mut ranked_baseline: Option<Shape> = None;
        for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0]] {
            let mut request = SearchRequest::dense(query.clone(), 10)
                .filter(filter_again(&filter))
                .boost(Boost::Proximity {
                    field: "loc".to_owned(),
                    origin: GeoPoint::new(40.5, -3.5).unwrap(),
                    scale_m: 50_000.0,
                    decay: Decay::Gaussian,
                    weight: 0.05,
                    label: None,
                })
                .boost(Boost::Match {
                    predicate: Predicate::Text {
                        field: "tag".into(),
                        op: TextCompare::Eq,
                        value: "even".into(),
                    },
                    weight: 0.01,
                    label: None,
                })
                .min_base(Some(0.01));
            request.sources = order.iter().map(|&i| sources[i].clone()).collect();
            request.fusion = Some(itzma_core::Fusion::Rrf {
                k: 7,
                weights: Some(order.iter().map(|&i| weights[i]).collect()),
            });
            let hits = ns.search(&request).await.unwrap().hits;
            let reference = ns
                .search(&request.clone().exhaustive(true))
                .await
                .unwrap()
                .hits;
            let got = shape(&hits, &order);
            assert!(!got.is_empty(), "{order:?}: ranked answer");
            assert_eq!(
                got,
                shape(&reference, &order),
                "{order:?}: ranked reference"
            );
            match &ranked_baseline {
                None => ranked_baseline = Some(got),
                Some(first) => assert_eq!(&got, first, "ranked {order:?}"),
            }
        }
        for (id, bits, _) in baseline.unwrap() {
            text.push_str(&format!("{id}:{bits:08x} "));
        }
        text.push('\n');
    }
    let digest = text.bytes().fold(0xcbf29ce484222325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    assert_eq!(
        digest, EXPECTED,
        "digest {digest:#018x}; the answers:\n{text}"
    );
}
