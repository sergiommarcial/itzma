//! Tuned boosts against a fitted linear reranker on labelled synthetic
//! queries.
//!
//! ```text
//! cargo run --release --example rerank_eval -- --docs 5000 --train 200 --test 200 \
//!   --csv rerank.csv --label demo \
//!   --save synthetic/rerank
//! ```
//!
//! Documents have a unit vector, a place and a rating. For each query a
//! hidden utility (similarity, closeness to the query's origin, rating and an
//! interaction between the first two, plus noise) sets a grade from 0 to 3.
//! Both methods see the same candidates: the 200 nearest by vector.
//!
//! - `base`: the vector's relevance alone, no boosts;
//! - `boosts`: a proximity boost and a rating boost, their weights chosen by
//!   a grid on the training queries' NDCG@10;
//! - `linear`: a [`LinearReranker`] fitted by least squares on the training
//!   queries' feature rows (base relevance, both boost columns, the raw
//!   distance and the rating), then run through the engine;
//! - `both`: tuned boosts select the rerank window, with a model fitted on
//!   feature rows collected using those same boost weights.
//!
//! Use `--compare ltr|boosts|both` to compare the base with one method.
//! Use `--window 50` to see how the first-stage order selects a shortlist.
//!
//! The mean NDCG@10 of the test queries is printed and, with `--csv`,
//! appended to a file. The data are made from a seed, so a run repeats. With
//! `--save <dir>` the documents, queries and non-zero grades are written as
//! TSV, plus a README, for anything that wants the same data. Not part of
//! `make ci`; `cargo test --example rerank_eval` runs a smoke test.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use itzma_core::geo::GeoPoint;
use itzma_core::{
    AttrSchema, AttrType, Boost, Compare, Decay, DepthPolicy, Document, Feature, GeoDistance,
    LinearReranker, Metric, MissingRule, Namespace, Predicate, RerankBatch, RerankSpec, Reranker,
    Result, Schema, SearchRequest,
};
use object_store::memory::InMemory;

const DIM: usize = 8;
const POOL: usize = 200;
const TOP_K: usize = 10;
const SCALE_M: f64 = 5_000.0;
const M_PER_DEGREE: f64 = 111_194.926_644_558_73;

/// The generator the benches use, so the data do not depend on a `rand`
/// version.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }

    fn vector(&mut self) -> Vec<f32> {
        let raw: Vec<f64> = (0..DIM).map(|_| self.normal()).collect();
        let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
        raw.iter().map(|x| (x / norm) as f32).collect()
    }
}

struct Item {
    id: String,
    vector: Vec<f32>,
    lat: f64,
    lon: f64,
    rating: f64,
}

struct Query {
    vector: Vec<f32>,
    lat: f64,
    lon: f64,
    /// Grade 0 to 3 of every item, by item index.
    grades: Vec<u8>,
}

fn items(count: usize, rng: &mut Lcg) -> Vec<Item> {
    (0..count)
        .map(|n| Item {
            id: format!("d{n:06}"),
            vector: rng.vector(),
            lat: (rng.unit() - 0.5) * 0.2,
            lon: (rng.unit() - 0.5) * 0.2,
            rating: 1.0 + 4.0 * rng.unit(),
        })
        .collect()
}

fn queries(count: usize, items: &[Item], rng: &mut Lcg) -> Vec<Query> {
    (0..count)
        .map(|_| {
            let vector = rng.vector();
            let (lat, lon) = ((rng.unit() - 0.5) * 0.2, (rng.unit() - 0.5) * 0.2);
            let mut utility: Vec<(f64, usize)> = items
                .iter()
                .enumerate()
                .map(|(at, item)| {
                    let sim: f64 = vector
                        .iter()
                        .zip(&item.vector)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let metres =
                        ((item.lat - lat).powi(2) + (item.lon - lon).powi(2)).sqrt() * M_PER_DEGREE;
                    let near = libm::exp(-metres / SCALE_M);
                    let u = 2.0 * sim
                        + 1.5 * near
                        + 0.8 * (item.rating - 1.0) / 4.0
                        + 1.2 * sim * near
                        + 0.1 * rng.normal();
                    (u, at)
                })
                .collect();
            utility.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut grades = vec![0u8; items.len()];
            for (rank, (_, at)) in utility.iter().enumerate() {
                grades[*at] = match rank {
                    0..=9 => 3,
                    10..=49 => 2,
                    50..=199 => 1,
                    _ => 0,
                };
            }
            Query {
                vector,
                lat,
                lon,
                grades,
            }
        })
        .collect()
}

fn ndcg(ranked: &[usize], grades: &[u8]) -> f64 {
    let gain = |grade: u8| f64::from(2u32.pow(u32::from(grade)) - 1);
    let dcg: f64 = ranked
        .iter()
        .take(TOP_K)
        .enumerate()
        .map(|(i, at)| gain(grades[*at]) / (i as f64 + 2.0).log2())
        .sum();
    let mut best: Vec<u8> = grades.to_vec();
    best.sort_unstable_by(|a, b| b.cmp(a));
    let ideal: f64 = best
        .iter()
        .take(TOP_K)
        .enumerate()
        .map(|(i, g)| gain(*g) / (i as f64 + 2.0).log2())
        .sum();
    if ideal == 0.0 { 0.0 } else { dcg / ideal }
}

fn point(lat: f64, lon: f64) -> GeoPoint {
    GeoPoint::new(lat, lon).expect("a point in range")
}

fn near(origin: GeoPoint, weight: f32) -> Boost {
    Boost::Proximity {
        field: "place".to_owned(),
        origin,
        scale_m: SCALE_M,
        decay: Decay::Exponential,
        weight,
        label: Some("near".to_owned()),
    }
}

fn good(weight: f32) -> Boost {
    Boost::Match {
        predicate: Predicate::number("rating", Compare::Ge, 4.0),
        weight,
        label: Some("good".to_owned()),
    }
}

fn features() -> Vec<Feature> {
    vec![
        Feature::BaseRelevance,
        Feature::BoostContribution("near".to_owned()),
        Feature::BoostContribution("good".to_owned()),
        Feature::GeoDistance,
        Feature::Attr("rating".to_owned()),
    ]
}

/// A model that keeps every batch it is shown and returns the base relevance,
/// so the request keeps its order and the example gets the feature rows.
/// Each batch's ids and feature rows.
type Seen = Vec<(Vec<String>, Vec<Vec<Option<f32>>>)>;

struct Recorder {
    features: Vec<Feature>,
    seen: Mutex<Seen>,
}

impl Reranker for Recorder {
    fn rerank<'a>(&'a self, batch: &'a RerankBatch) -> BoxFuture<'a, Result<Vec<f32>>> {
        Box::pin(async move {
            let rows: Vec<Vec<Option<f32>>> = (0..batch.ids.len())
                .map(|row| batch.features.row(row).unwrap_or_default().to_vec())
                .collect();
            let scores = rows.iter().map(|row| row[0].unwrap_or(0.0)).collect();
            if let Ok(mut seen) = self.seen.lock() {
                seen.push((batch.ids.clone(), rows));
            }
            Ok(scores)
        })
    }

    fn features(&self) -> &[Feature] {
        &self.features
    }

    fn name(&self) -> &str {
        "recorder"
    }
}

fn request(query: &Query) -> SearchRequest {
    SearchRequest::dense(query.vector.clone(), TOP_K)
        .depth_policy(Some(DepthPolicy::new(1, POOL)))
        .geo_distance(Some(GeoDistance::new("place", point(query.lat, query.lon))))
}

fn index_of(id: &str) -> usize {
    id[1..].parse().expect("an id this example made")
}

async fn build(items: &[Item]) -> Namespace {
    let schema = Schema::new(DIM, Metric::Cosine).with_attrs(
        AttrSchema::new()
            .field("place", AttrType::GeoPoint)
            .field("rating", AttrType::Number),
    );
    let ns = Namespace::create(Arc::new(InMemory::new()), "rerank-eval", schema)
        .await
        .expect("create");
    for chunk in items.chunks(2_000) {
        let docs = chunk
            .iter()
            .map(|item| Document {
                id: item.id.clone(),
                vector: item.vector.clone(),
                attrs: Some(serde_json::json!({
                    "rating": item.rating,
                    "place": { "lat": item.lat, "lon": item.lon },
                })),
                sparse: None,
                payload: None,
                named: Default::default(),
            })
            .collect();
        ns.upsert(docs).await.expect("upsert");
    }
    ns
}

/// The feature rows of one query's candidates, with each one's grade.
struct Pool {
    rows: Vec<Vec<f64>>,
    grades: Vec<u8>,
}

async fn harvest(ns: &Namespace, query: &Query, weights: (f32, f32)) -> Pool {
    let model = Arc::new(Recorder {
        features: features(),
        seen: Mutex::new(Vec::new()),
    });
    let spec = RerankSpec::with_model(model.clone()).window(POOL);
    let asked = boosted_request(query, weights).rerank_with(spec);
    ns.search(&asked).await.expect("harvest");
    let seen = model.seen.lock().expect("lock");
    let (ids, rows) = &seen[0];
    Pool {
        rows: rows
            .iter()
            .map(|row| row.iter().map(|v| f64::from(v.unwrap_or(0.0))).collect())
            .collect(),
        grades: ids.iter().map(|id| query.grades[index_of(id)]).collect(),
    }
}

/// Solve `(XᵀX + ridge) w = Xᵀy` for the rows of `pools` with a constant
/// column in front.
fn fit(pools: &[Pool]) -> Vec<f64> {
    let width = features().len() + 1;
    let mut a = vec![vec![0.0f64; width + 1]; width];
    for pool in pools {
        for (row, grade) in pool.rows.iter().zip(&pool.grades) {
            let x: Vec<f64> = std::iter::once(1.0).chain(row.iter().copied()).collect();
            for i in 0..width {
                for j in 0..width {
                    a[i][j] += x[i] * x[j];
                }
                a[i][width] += x[i] * f64::from(*grade);
            }
        }
    }
    for (i, line) in a.iter_mut().enumerate() {
        line[i] += 1e-6;
    }
    for col in 0..width {
        let pivot = (col..width)
            .max_by(|x, y| a[*x][col].abs().total_cmp(&a[*y][col].abs()))
            .expect("a column");
        a.swap(col, pivot);
        let pivot_row = a[col].clone();
        for (row, line) in a.iter_mut().enumerate() {
            if row != col {
                let factor = line[col] / pivot_row[col];
                for (cell, base) in line.iter_mut().zip(&pivot_row).skip(col) {
                    *cell -= factor * base;
                }
            }
        }
    }
    (0..width).map(|i| a[i][width] / a[i][i]).collect()
}

fn tuned(pools: &[Pool]) -> (f32, f32) {
    let steps = |top: f32, n: u32| (0..=n).map(move |i| top * i as f32 / n as f32);
    let mut best = (f64::MIN, (0.0, 0.0));
    for w_near in steps(2.0, 8) {
        for w_good in steps(1.0, 10) {
            let mean = pools
                .iter()
                .map(|pool| {
                    let mut order: Vec<usize> = (0..pool.rows.len()).collect();
                    let score = |i: usize| {
                        pool.rows[i][0]
                            + f64::from(w_near) * pool.rows[i][1]
                            + f64::from(w_good) * pool.rows[i][2]
                    };
                    order.sort_by(|a, b| score(*b).total_cmp(&score(*a)).then(a.cmp(b)));
                    let grades: Vec<u8> = pool.grades.clone();
                    ndcg(&order, &grades)
                })
                .sum::<f64>()
                / pools.len() as f64;
            if mean > best.0 {
                best = (mean, (w_near, w_good));
            }
        }
    }
    best.1
}

fn linear_from(weights: &[f64]) -> Arc<LinearReranker> {
    let declared = features();
    let by_feature = declared
        .iter()
        .cloned()
        .zip(weights[1..].iter().copied())
        .collect();
    Arc::new(
        LinearReranker::new(
            "linear-fit",
            weights[0],
            declared,
            by_feature,
            std::iter::empty::<(Feature, MissingRule)>().collect(),
        )
        .expect("a model"),
    )
}

async fn mean_ndcg(
    ns: &Namespace,
    queries: &[Query],
    ask: impl Fn(&Query) -> SearchRequest,
) -> f64 {
    let mut sum = 0.0;
    for query in queries {
        let response = ns.search(&ask(query)).await.expect("search");
        let ranked: Vec<usize> = response.hits.iter().map(|hit| index_of(&hit.id)).collect();
        sum += ndcg(&ranked, &query.grades);
    }
    sum / queries.len() as f64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Base,
    Boosts,
    Linear,
    Both,
}

impl Method {
    fn label(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Boosts => "boosts",
            Self::Linear => "linear",
            Self::Both => "both",
        }
    }
}

const ALL_METHODS: &[Method] = &[Method::Base, Method::Boosts, Method::Linear, Method::Both];

fn boosted_request(query: &Query, weights: (f32, f32)) -> SearchRequest {
    request(query)
        .boost(near(point(query.lat, query.lon), weights.0))
        .boost(good(weights.1))
}

async fn harvest_training(ns: &Namespace, queries: &[Query], weights: (f32, f32)) -> Vec<Pool> {
    let mut pools = Vec::with_capacity(queries.len());
    for query in queries {
        pools.push(harvest(ns, query, weights).await);
    }
    pools
}

async fn evaluate(
    docs: usize,
    train: usize,
    test: usize,
    window: usize,
    methods: &[Method],
) -> Vec<(Method, f64)> {
    let mut rng = Lcg(0x5EED_CAFE);
    let items = items(docs, &mut rng);
    let training = queries(train, &items, &mut rng);
    let testing = queries(test, &items, &mut rng);
    let ns = build(&items).await;
    // Unit weights expose the unscaled boost features for tuning and the LTR baseline.
    let unit = (1.0, 1.0);
    let pools = harvest_training(&ns, &training, unit).await;
    let tuned_weights = if methods.contains(&Method::Boosts) || methods.contains(&Method::Both) {
        tuned(&pools)
    } else {
        unit
    };
    let mut scores = Vec::with_capacity(methods.len());
    for &method in methods {
        let score = match method {
            Method::Base => mean_ndcg(&ns, &testing, request).await,
            Method::Boosts => mean_ndcg(&ns, &testing, |q| boosted_request(q, tuned_weights)).await,
            Method::Linear | Method::Both => {
                let (weights, fitted) = if method == Method::Both {
                    let pools = harvest_training(&ns, &training, tuned_weights).await;
                    (tuned_weights, fit(&pools))
                } else {
                    (unit, fit(&pools))
                };
                let model = linear_from(&fitted);
                mean_ndcg(&ns, &testing, |q| {
                    boosted_request(q, weights)
                        .rerank_with(RerankSpec::with_model(model.clone()).window(window))
                })
                .await
            }
        };
        scores.push((method, score));
    }
    scores
}

fn save(dir: &Path, docs: usize, train: usize, test: usize) -> std::io::Result<()> {
    let mut rng = Lcg(0x5EED_CAFE);
    let items = items(docs, &mut rng);
    let mut all = queries(train, &items, &mut rng);
    all.extend(queries(test, &items, &mut rng));
    fs::create_dir_all(dir)?;
    let mut text = String::new();
    for item in &items {
        let vector: Vec<String> = item.vector.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            text,
            "{}\t{}\t{}\t{}\t{}",
            item.id,
            item.lat,
            item.lon,
            item.rating,
            vector.join(",")
        );
    }
    fs::write(dir.join("docs.tsv"), text)?;
    let (mut asked, mut grades) = (String::new(), String::new());
    for (n, query) in all.iter().enumerate() {
        let vector: Vec<String> = query.vector.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            asked,
            "q{n}\t{}\t{}\t{}",
            query.lat,
            query.lon,
            vector.join(",")
        );
        for (at, grade) in query.grades.iter().enumerate() {
            if *grade > 0 {
                let _ = writeln!(grades, "q{n}\t{}\t{grade}", items[at].id);
            }
        }
    }
    fs::write(dir.join("queries.tsv"), asked)?;
    fs::write(dir.join("grades.tsv"), grades)?;
    fs::write(
        dir.join("README.md"),
        format!(
            "Synthetic reranking data from `rerank_eval` (seed 0x5EED_CAFE): {docs} documents, \
             {train} training then {test} test queries.\n\n\
             - `docs.tsv`: id, lat, lon, rating, an 8-d unit vector.\n\
             - `queries.tsv`: id, origin lat, origin lon, an 8-d unit vector.\n\
             - `grades.tsv`: query, doc, grade 1 to 3 (every other pair is 0).\n"
        ),
    )
}

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|at| args.get(at + 1).cloned())
}

fn count(name: &str, default: usize) -> usize {
    arg(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[tokio::main]
async fn main() -> ExitCode {
    let (docs, train, test) = (
        count("--docs", 5_000),
        count("--train", 200),
        count("--test", 200),
    );
    let methods: &[Method] = match arg("--compare").as_deref() {
        None => ALL_METHODS,
        Some("ltr") => &[Method::Base, Method::Linear],
        Some("boosts") => &[Method::Base, Method::Boosts],
        Some("both") => &[Method::Base, Method::Both],
        Some(_) => {
            eprintln!("--compare expects ltr, boosts, or both");
            return ExitCode::FAILURE;
        }
    };
    let window = count("--window", POOL);
    if !(TOP_K..=POOL).contains(&window) || docs == 0 || train == 0 || test == 0 {
        eprintln!("use positive dataset counts and a rerank window in {TOP_K}..={POOL}");
        return ExitCode::FAILURE;
    }
    let label = arg("--label").unwrap_or_else(|| "eval".to_owned());
    if let Some(dir) = arg("--save") {
        if let Err(e) = save(&PathBuf::from(dir), docs, train, test) {
            eprintln!("cannot save: {e}");
            return ExitCode::FAILURE;
        }
    }
    let scores = evaluate(docs, train, test, window, methods).await;
    println!("candidate depth {POOL}; rerank window {window}");
    let mut table = String::new();
    for (method, value) in scores {
        let method = method.label();
        println!("{method:<7} ndcg@{TOP_K} {value:.4}");
        let _ = writeln!(
            table,
            "{label},{docs},{train},{test},{POOL},{method},{value:.4}"
        );
    }
    if let Some(path) = arg("--csv") {
        let mut out = String::new();
        if !PathBuf::from(&path).exists() {
            out.push_str("label,docs,train_queries,test_queries,candidates,method,ndcg_at_10\n");
        }
        out.push_str(&table);
        use std::io::Write;
        let appended = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut f| f.write_all(out.as_bytes()));
        if let Err(e) = appended {
            eprintln!("cannot write {path}: {e}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_small_run_scores_each_method_and_repeats() {
        let first = evaluate(600, 12, 8, 50, ALL_METHODS).await;
        assert_eq!(first.len(), ALL_METHODS.len());
        for ((method, value), expected) in first.iter().zip(ALL_METHODS) {
            assert_eq!(method, expected);
            assert!(*value > 0.0 && *value <= 1.0, "{value}");
        }
        let again = evaluate(600, 12, 8, 50, ALL_METHODS).await;
        assert_eq!(first, again);
    }

    #[test]
    fn the_ideal_page_scores_one_and_the_worst_zero() {
        let grades = [3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert!((ndcg(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], &grades) - 1.0).abs() < 1e-12);
        assert_eq!(ndcg(&[3, 4, 5, 6, 7, 8, 9, 10, 11], &grades), 0.0);
    }

    #[test]
    fn least_squares_recovers_an_exact_line() {
        let rows: Vec<Vec<f64>> = (0..60)
            .map(|i| {
                let i = f64::from(i);
                vec![i % 7.0, (i * 3.0) % 5.0, (i * 5.0) % 11.0, i % 3.0, i % 2.0]
            })
            .collect();
        let grades: Vec<u8> = rows.iter().map(|r| 1 + r[0] as u8).collect();
        let weights = fit(&[Pool { rows, grades }]);
        let expected = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        for (got, want) in weights.iter().zip(expected) {
            assert!((got - want).abs() < 1e-3, "{weights:?}");
        }
    }
}
