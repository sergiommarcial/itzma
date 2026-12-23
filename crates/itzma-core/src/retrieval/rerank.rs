//! The reranking interface: the types a model and a request share.
//!
//! A [`Reranker`] is called once per request with the candidate window as a
//! [`RerankBatch`] and returns one score per candidate. It can reorder what it
//! was given and nothing else.

// The engine helpers below are called by the wiring that follows this change;
// until then only the tests reach them.
#![allow(dead_code)]

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::boost::Boost;
use super::rank::{Parts, Ranked};
use super::request::SearchHit;
use crate::document::SparseVector;
use crate::error::{ItzmaError, Result};

/// The most candidates one rerank call takes (a guess).
pub const MAX_RERANK_WINDOW: usize = 1_000;

/// The window a [`RerankSpec`] starts with.
pub const DEFAULT_RERANK_WINDOW: usize = 100;

/// A named input of a reranking model, computed by the engine for every
/// candidate from what the pipeline already has.
///
/// The string form (`source_raw:1`, `source_rank:0`, `fused_score`,
/// `base_relevance`, `boost:<label>`, `geo_distance`, `attr:<field>`) is how a
/// feature is written in JSON, in a log and in a model's weight table, so a
/// model trained offline on logged names reads the same columns at query time.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Feature {
    /// The candidate's raw score from request source `n`; missing
    /// when that source did not return it.
    SourceRaw(usize),
    /// The candidate's rank in request source `n`, counting from 1; missing
    /// when that source did not return it.
    SourceRank(usize),
    /// The fused score. Needs a fused request.
    FusedScore,
    /// The base relevance in `[0, 1]`.
    BaseRelevance,
    /// What the boost with this label added. The label must name
    /// exactly one boost of the request.
    BoostContribution(String),
    /// The distance in metres from the request's `geo_distance` origin
    ///; missing for a record with no location.
    GeoDistance,
    /// A `number`, `integer` or `bool` attribute (`1.0` or `0.0`); missing
    /// when the record has none.
    Attr(String),
}

impl fmt::Display for Feature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceRaw(n) => write!(f, "source_raw:{n}"),
            Self::SourceRank(n) => write!(f, "source_rank:{n}"),
            Self::FusedScore => f.write_str("fused_score"),
            Self::BaseRelevance => f.write_str("base_relevance"),
            Self::BoostContribution(label) => write!(f, "boost:{label}"),
            Self::GeoDistance => f.write_str("geo_distance"),
            Self::Attr(field) => write!(f, "attr:{field}"),
        }
    }
}

impl FromStr for Feature {
    type Err = ItzmaError;

    fn from_str(text: &str) -> Result<Self> {
        let index = |digits: &str| {
            (!digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()))
                .then(|| digits.parse::<usize>().ok())
                .flatten()
                .ok_or(ItzmaError::InvalidQuery(
                    "a source feature needs a source number",
                ))
        };
        let named = |name: &str, what: &'static str| {
            if name.is_empty() {
                Err(ItzmaError::InvalidQuery(what))
            } else {
                Ok(name.to_owned())
            }
        };
        match text {
            "fused_score" => return Ok(Self::FusedScore),
            "base_relevance" => return Ok(Self::BaseRelevance),
            "geo_distance" => return Ok(Self::GeoDistance),
            _ => {}
        }
        if let Some(n) = text.strip_prefix("source_raw:") {
            return index(n).map(Self::SourceRaw);
        }
        if let Some(n) = text.strip_prefix("source_rank:") {
            return index(n).map(Self::SourceRank);
        }
        if let Some(label) = text.strip_prefix("boost:") {
            return named(label, "a boost feature needs a label").map(Self::BoostContribution);
        }
        if let Some(field) = text.strip_prefix("attr:") {
            return named(field, "an attribute feature needs a field").map(Self::Attr);
        }
        Err(ItzmaError::InvalidQuery("unknown rerank feature"))
    }
}

impl Serialize for Feature {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Feature {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(|error: ItzmaError| {
            serde::de::Error::custom(match error {
                ItzmaError::InvalidQuery(why) => why.to_owned(),
                other => other.to_string(),
            })
        })
    }
}

/// What a reranker does when it fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OnError {
    /// The request fails with [`RerankFailed`](ItzmaError::RerankFailed) and
    /// returns nothing.
    #[default]
    Fail,
    /// Keep the boosted order and say so in [`RerankReport::fell_back`].
    Fallback,
}

/// A table of per-candidate feature values: one row per candidate, one column
/// per feature the model declared, `None` where the value is missing.
///
/// Missing is not zero: a record with no location has no `GeoDistance`, a
/// record at the origin has `Some(0.0)`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FeatureMatrix {
    columns: Vec<Feature>,
    rows: usize,
    values: Vec<Option<f32>>,
}

impl FeatureMatrix {
    /// A matrix of `rows` candidates holding `values` row by row.
    ///
    /// # Panics
    ///
    /// Panics if `values` is not `rows * columns.len()` long: a matrix is
    /// only ever built by the engine from its own plan.
    #[must_use]
    pub(crate) fn new(columns: Vec<Feature>, rows: usize, values: Vec<Option<f32>>) -> Self {
        assert_eq!(
            values.len(),
            rows * columns.len(),
            "a ragged feature matrix"
        );
        Self {
            columns,
            rows,
            values,
        }
    }

    /// The features, in the order of each row's values.
    #[must_use]
    pub fn columns(&self) -> &[Feature] {
        &self.columns
    }

    /// How many candidates.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Candidate `row`'s values in column order, or `None` past the last
    /// candidate.
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&[Option<f32>]> {
        let width = self.columns.len();
        (row < self.rows).then(|| &self.values[row * width..(row + 1) * width])
    }

    /// The value of `column` for candidate `row`: `None` when it is missing
    /// or out of range.
    #[must_use]
    pub fn get(&self, row: usize, column: usize) -> Option<f32> {
        self.row(row)?.get(column).copied().flatten()
    }
}

/// One query vector a request source carried, in source order.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum QueryVector {
    /// A dense source's vector.
    Dense(Vec<f32>),
    /// A named source's vector and the field it searches.
    Named {
        /// The vector field.
        field: String,
        /// The vector.
        vector: Vec<f32>,
    },
    /// A sparse source's terms.
    Sparse(SparseVector),
    /// A source with no query vector of its own (lookup, similar, geo).
    None,
}

/// What a model may know of the request. Nothing else of it goes in, so a
/// model never sees the filter or the log context.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RerankQuery {
    /// The sources' query vectors, in request order.
    pub sources: Vec<QueryVector>,
    /// The `geo_distance` origin as (latitude, longitude), if the request has
    /// one.
    pub origin: Option<(f64, f64)>,
    /// The request's `now`, the freshness origin, in epoch seconds.
    pub now: i64,
    /// [`RerankSpec::query_text`]: the question a cross-encoder needs and
    /// Itzma does not hold.
    pub text: Option<String>,
}

/// The candidate window handed to a [`Reranker`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RerankBatch {
    /// The request's own inputs.
    pub query: RerankQuery,
    /// The candidates' ids, best boosted first. The model returns one score
    /// per id, in this order.
    pub ids: Vec<String>,
    /// The values of [`Reranker::features`] for each id.
    pub features: FeatureMatrix,
    /// The attributes [`RerankSpec::attrs`] named, one JSON object per id
    /// (`None` for a record without any of them), if asked.
    pub attrs: Option<Vec<Option<serde_json::Value>>>,
    /// Each id's payload (`None` for a record without one), if asked.
    pub payloads: Option<Vec<Option<Bytes>>>,
}

/// A scoring model the application supplies.
///
/// It is called once per request with the whole window and returns exactly
/// one finite score per candidate, in the order given, higher first. The
/// engine refuses anything else with [`RerankFailed`](ItzmaError::RerankFailed)
/// and sorts by score then id, so a deterministic model gives a deterministic
/// page. Determinism across calls is the model's contract: a cursor walk and
/// a diversity expansion call it again.
pub trait Reranker: Send + Sync {
    /// Score `batch`'s candidates.
    ///
    /// # Errors
    ///
    /// Any error fails the request, or falls back to the boosted order under
    /// [`OnError::Fallback`].
    fn rerank<'a>(&'a self, batch: &'a RerankBatch) -> BoxFuture<'a, Result<Vec<f32>>>;

    /// The columns the engine must compute, in order. Declared up front.
    fn features(&self) -> &[Feature];

    /// The model's name and version, reported in the response.
    fn name(&self) -> &str;
}

/// A reranker on a request, compared by identity and printed by name. It is
/// not part of the request's JSON.
#[derive(Clone)]
pub struct ModelHandle(pub(crate) Arc<dyn Reranker>);

impl fmt::Debug for ModelHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ModelHandle({})", self.0.name())
    }
}

impl PartialEq for ModelHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// How a request reranks its candidates.
///
/// The data is JSON; the model is not. A request read from JSON has no model
/// until [`RerankSpec::with_model`] gives it one, and a search without one is
/// [`InvalidQuery`](ItzmaError::InvalidQuery).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RerankSpec {
    /// How many of the best boosted candidates the model sees, at least the
    /// page (`top_k`, and a cursor's earlier pages) and at most
    /// [`MAX_RERANK_WINDOW`]. Candidates below keep their boosted order after
    /// the reranked ones.
    #[serde(default = "default_window")]
    pub window: usize,
    /// What a failing model does.
    #[serde(default)]
    pub on_error: OnError,
    /// Attributes to hand the model beside the features.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attrs: Vec<String>,
    /// Whether to hand the model each candidate's payload.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub payloads: bool,
    /// The question, for a model that reads text. The model gets it as
    /// given; the engine does nothing else with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_text: Option<String>,
    /// The model. Not serialized.
    #[serde(skip)]
    pub(crate) model: Option<ModelHandle>,
}

fn default_window() -> usize {
    DEFAULT_RERANK_WINDOW
}

impl Default for RerankSpec {
    fn default() -> Self {
        Self {
            window: DEFAULT_RERANK_WINDOW,
            on_error: OnError::Fail,
            attrs: Vec::new(),
            payloads: false,
            query_text: None,
            model: None,
        }
    }
}

impl RerankSpec {
    /// A spec for `model` with the default window and [`OnError::Fail`].
    #[must_use]
    pub fn with_model(model: Arc<dyn Reranker>) -> Self {
        Self {
            model: Some(ModelHandle(model)),
            ..Self::default()
        }
    }

    /// Set the model, for a spec read from JSON.
    #[must_use]
    pub fn model(mut self, model: Arc<dyn Reranker>) -> Self {
        self.model = Some(ModelHandle(model));
        self
    }

    /// Set [`window`](Self::window).
    #[must_use]
    pub fn window(mut self, window: usize) -> Self {
        self.window = window;
        self
    }

    /// Set [`on_error`](Self::on_error).
    #[must_use]
    pub fn on_error(mut self, on_error: OnError) -> Self {
        self.on_error = on_error;
        self
    }

    /// Set [`attrs`](Self::attrs).
    #[must_use]
    pub fn attrs(mut self, attrs: Vec<String>) -> Self {
        self.attrs = attrs;
        self
    }

    /// Set [`payloads`](Self::payloads).
    #[must_use]
    pub fn payloads(mut self, payloads: bool) -> Self {
        self.payloads = payloads;
        self
    }

    /// Set [`query_text`](Self::query_text).
    #[must_use]
    pub fn query_text(mut self, text: Option<String>) -> Self {
        self.query_text = text;
        self
    }

    /// The model, if one was given.
    pub(crate) fn handle(&self) -> Option<&Arc<dyn Reranker>> {
        self.model.as_ref().map(|handle| &handle.0)
    }
}

/// What the rerank stage did, on [`SearchResponse::rerank`](crate::SearchResponse::rerank).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RerankReport {
    /// The model's [`name`](Reranker::name).
    pub name: String,
    /// The window the request asked for. Hits past it keep their boosted
    /// score, which is not comparable with a reranked one.
    pub window: usize,
    /// How many candidates the model scored (the window, or fewer when there
    /// were fewer candidates); 0 after a fallback.
    pub scored: usize,
    /// Whether the model failed and the boosted order stands
    /// ([`OnError::Fallback`]).
    pub fell_back: bool,
}

/// The window `plan_batch` cut from the ranked candidates.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Planned {
    /// The window's ids, best first.
    pub(crate) ids: Vec<String>,
    /// One row per id, one column per declared feature.
    pub(crate) features: FeatureMatrix,
    /// How many candidates the window holds (`ids.len()`).
    pub(crate) window: usize,
}

/// Take the top `window` of `ranked.hits` and compute `features` for each,
/// from what ranking already kept (`ranked.parts` must be filled, which
/// `RankSpec::keep_parts` does) and the hit itself.
///
/// Pure: no storage and no model. Values are `f32` cut once from the engine's
/// own numbers, and a value a record does not have is `None`, never `0`.
pub(crate) fn plan_batch(
    ranked: &Ranked,
    features: &[Feature],
    boosts: &[Boost],
    window: usize,
) -> Planned {
    let take = window.min(ranked.hits.len());
    // A feature's boost is found once, not per candidate.
    let boost_at: Vec<Option<usize>> = features
        .iter()
        .map(|feature| match feature {
            Feature::BoostContribution(label) => boosts
                .iter()
                .position(|b| b.label() == Some(label.as_str())),
            _ => None,
        })
        .collect();
    let mut values = Vec::with_capacity(take * features.len());
    for (at, hit) in ranked.hits.iter().take(take).enumerate() {
        let parts = ranked.parts.get(at);
        for (feature, boost) in features.iter().zip(&boost_at) {
            values.push(match feature {
                Feature::SourceRaw(n) => hit
                    .sources
                    .iter()
                    .find(|m| m.source == *n)
                    .and_then(|m| m.raw),
                Feature::SourceRank(n) => hit
                    .sources
                    .iter()
                    .find(|m| m.source == *n)
                    .map(|m| m.rank as f32),
                Feature::FusedScore => parts.and_then(|p| p.fused),
                Feature::BaseRelevance => parts.and_then(|p| p.base),
                Feature::BoostContribution(_) => boost
                    .and_then(|i| parts.and_then(|p| p.contributions.get(i)))
                    .copied()
                    .flatten(),
                Feature::GeoDistance => hit.geo_distance_m.map(|m| m as f32),
                Feature::Attr(field) => match hit.attrs.as_ref().and_then(|a| a.get(field)) {
                    Some(serde_json::Value::Bool(flag)) => Some(f32::from(u8::from(*flag))),
                    Some(serde_json::Value::Number(n)) => n.as_f64().map(|v| v as f32),
                    _ => None,
                },
            });
        }
    }
    Planned {
        ids: ranked
            .hits
            .iter()
            .take(take)
            .map(|h| h.id.clone())
            .collect(),
        features: FeatureMatrix::new(features.to_vec(), take, values),
        window: take,
    }
}

/// What a model may know of `request`: its source vectors in order, the
/// `geo_distance` origin, `now` and the spec's text.
pub(crate) fn query_of(
    request: &super::request::SearchRequest,
    now: i64,
    text: Option<&str>,
) -> RerankQuery {
    use super::request::SourceSpec;
    RerankQuery {
        sources: request
            .sources
            .iter()
            .map(|source| match source {
                SourceSpec::Dense(dense) => QueryVector::Dense(dense.vector.clone()),
                SourceSpec::Named(named) => QueryVector::Named {
                    field: named.field.clone(),
                    vector: named.vector.clone(),
                },
                SourceSpec::Sparse(sparse) => QueryVector::Sparse(sparse.vector.clone()),
                _ => QueryVector::None,
            })
            .collect(),
        origin: request
            .geo_distance
            .as_ref()
            .map(|geo| (geo.origin.lat, geo.origin.lon)),
        now,
        text: text.map(str::to_owned),
    }
}

/// The attributes `fields` name, one JSON object per window hit, `None` for a
/// hit with none of them.
pub(crate) fn project_attrs(
    hits: &[SearchHit],
    fields: &[String],
) -> Vec<Option<serde_json::Value>> {
    hits.iter()
        .map(|hit| {
            let all = hit.attrs.as_ref()?.as_object()?;
            let picked: serde_json::Map<String, serde_json::Value> = fields
                .iter()
                .filter_map(|field| all.get(field).map(|v| (field.clone(), v.clone())))
                .collect();
            (!picked.is_empty()).then_some(serde_json::Value::Object(picked))
        })
        .collect()
}

/// Refuse a model's answer that is not one finite score per candidate.
///
/// `-0.0`, subnormals and very large finite values pass; a wrong length, a
/// NaN or an infinity is [`RerankFailed`](ItzmaError::RerankFailed), naming the
/// model and the first bad position.
pub(crate) fn check_scores(name: &str, scores: &[f32], window: usize) -> Result<()> {
    if scores.len() != window {
        return Err(ItzmaError::RerankFailed(format!(
            "{name} returned {} scores for {window} candidates",
            scores.len()
        )));
    }
    if let Some(at) = scores.iter().position(|s| !s.is_finite()) {
        return Err(ItzmaError::RerankFailed(format!(
            "{name} returned a score that is not finite at position {at}"
        )));
    }
    Ok(())
}

/// Order the first `scores.len()` hits by the model's score, highest first and
/// ties by id, and give each its score. Hits below the window keep their
/// boosted order after it, with the score they had.
///
/// `scores` must have passed [`check_scores`] for this window. It indexes by
/// position, so the model cannot name a record that was not in the window.
/// `-0.0` and `0.0` tie.
pub(crate) fn apply_scores(ranked: &mut Ranked, scores: &[f32]) {
    let window = scores.len().min(ranked.hits.len());
    let mut order: Vec<usize> = (0..window).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ranked.hits[a].id.cmp(&ranked.hits[b].id))
    });
    let mut slots: Vec<Option<SearchHit>> = ranked.hits.drain(..window).map(Some).collect();
    let mut parts: Vec<Option<Parts>> = if ranked.parts.is_empty() {
        Vec::new()
    } else {
        ranked.parts.drain(..window).map(Some).collect()
    };
    let mut hits = Vec::with_capacity(window + ranked.hits.len());
    let mut kept = Vec::with_capacity(parts.len());
    for &at in &order {
        if let Some(mut hit) = slots[at].take() {
            hit.score = Some(scores[at]);
            if let Some(explanation) = &mut hit.explanation {
                explanation.reranked = Some(scores[at]);
            }
            hits.push(hit);
        }
        if let Some(part) = parts.get_mut(at).and_then(Option::take) {
            kept.push(part);
        }
    }
    hits.append(&mut ranked.hits);
    kept.append(&mut ranked.parts);
    ranked.hits = hits;
    ranked.parts = kept;
}

/// Apply what the model returned, or decide what its failure means.
///
/// A good answer reorders the window ([`apply_scores`]). A failed call or a
/// bad answer is the request's error under [`OnError::Fail`]; under
/// [`OnError::Fallback`] the hits are left exactly as they came, the report
/// says so and the failure's text comes back beside it, for the trace only.
pub(crate) fn settle(
    ranked: &mut Ranked,
    name: &str,
    window: usize,
    configured: usize,
    answer: Result<Vec<f32>>,
    on_error: OnError,
) -> Result<(RerankReport, Option<String>)> {
    let checked = answer
        .map_err(|err| match err {
            failed @ ItzmaError::RerankFailed(_) => failed,
            other => ItzmaError::RerankFailed(format!("{name}: {other}")),
        })
        .and_then(|scores| check_scores(name, &scores, window).map(|()| scores));
    match checked {
        Ok(scores) => {
            apply_scores(ranked, &scores);
            let report = RerankReport {
                name: name.to_owned(),
                window: configured,
                scored: window,
                fell_back: false,
            };
            Ok((report, None))
        }
        Err(err) if on_error == OnError::Fallback => {
            let report = RerankReport {
                name: name.to_owned(),
                window: configured,
                scored: 0,
                fell_back: true,
            };
            Ok((report, Some(err.to_string())))
        }
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Vec<Feature> {
        vec![
            Feature::SourceRaw(0),
            Feature::SourceRank(7),
            Feature::FusedScore,
            Feature::BaseRelevance,
            Feature::BoostContribution("near".into()),
            Feature::GeoDistance,
            Feature::Attr("price".into()),
        ]
    }

    #[test]
    fn a_feature_round_trips_through_its_string_form() {
        for feature in all().into_iter().chain([
            Feature::BoostContribution("a:b:c".into()),
            Feature::Attr("prix café:€".into()),
            Feature::BoostContribution(" ".into()),
        ]) {
            let text = feature.to_string();
            assert_eq!(text.parse::<Feature>().unwrap(), feature, "{text}");
            let json = serde_json::to_string(&feature).unwrap();
            assert_eq!(serde_json::from_str::<String>(&json).unwrap(), text);
            assert_eq!(serde_json::from_str::<Feature>(&json).unwrap(), feature);
        }
    }

    #[test]
    fn the_string_forms_are_the_documented_ones() {
        let texts: Vec<String> = all().iter().map(ToString::to_string).collect();
        assert_eq!(
            texts,
            [
                "source_raw:0",
                "source_rank:7",
                "fused_score",
                "base_relevance",
                "boost:near",
                "geo_distance",
                "attr:price",
            ]
        );
    }

    #[test]
    fn a_malformed_feature_name_is_refused() {
        for text in [
            "source_raw:x",
            "source_raw:",
            "source_rank:-1",
            "source_rank:1.5",
            "boost:",
            "attr:",
            "fused_score:1",
            "Fused_Score",
            "geo_distance:",
            "nope",
            "",
        ] {
            assert!(
                matches!(text.parse::<Feature>(), Err(ItzmaError::InvalidQuery(_))),
                "{text:?}"
            );
            assert!(
                serde_json::from_str::<Feature>(&format!("{text:?}")).is_err(),
                "{text:?}"
            );
        }
    }

    #[test]
    fn features_order_by_kind_then_value() {
        let mut features = vec![
            Feature::Attr("b".into()),
            Feature::SourceRank(1),
            Feature::SourceRaw(2),
            Feature::SourceRaw(1),
            Feature::Attr("a".into()),
        ];
        features.sort();
        assert_eq!(
            features,
            [
                Feature::SourceRaw(1),
                Feature::SourceRaw(2),
                Feature::SourceRank(1),
                Feature::Attr("a".into()),
                Feature::Attr("b".into()),
            ]
        );
    }

    struct Stub(Vec<Feature>);

    impl Reranker for Stub {
        fn rerank<'a>(&'a self, batch: &'a RerankBatch) -> BoxFuture<'a, Result<Vec<f32>>> {
            Box::pin(async move { Ok(vec![0.0; batch.ids.len()]) })
        }
        fn features(&self) -> &[Feature] {
            &self.0
        }
        fn name(&self) -> &str {
            "stub-1"
        }
    }

    #[test]
    fn a_spec_serializes_without_its_model_and_reads_back_without_one() {
        let model: Arc<dyn Reranker> = Arc::new(Stub(vec![]));
        let spec = RerankSpec::with_model(model)
            .window(20)
            .on_error(OnError::Fallback)
            .attrs(vec!["price".into()])
            .payloads(true)
            .query_text(Some("cheap".into()));
        assert!(spec.handle().is_some());
        let json = serde_json::to_value(&spec).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "window": 20,
                "on_error": "fallback",
                "attrs": ["price"],
                "payloads": true,
                "query_text": "cheap",
            })
        );
        let back: RerankSpec = serde_json::from_value(json).unwrap();
        assert!(back.handle().is_none());
        assert_eq!(back.window, 20);
        assert_eq!(back.on_error, OnError::Fallback);
        assert_ne!(back, spec, "a handle is part of what a spec is");
    }

    #[test]
    fn a_spec_without_fields_gets_the_defaults() {
        let spec: RerankSpec = serde_json::from_str("{}").unwrap();
        assert_eq!(spec, RerankSpec::default());
        assert_eq!(spec.window, DEFAULT_RERANK_WINDOW);
        assert_eq!(spec.on_error, OnError::Fail);
        assert_eq!(
            serde_json::to_string(&spec).unwrap(),
            r#"{"window":100,"on_error":"fail"}"#
        );
    }

    #[test]
    fn handles_compare_by_identity_and_print_the_model_name() {
        let one: Arc<dyn Reranker> = Arc::new(Stub(vec![]));
        let other: Arc<dyn Reranker> = Arc::new(Stub(vec![]));
        let a = RerankSpec::with_model(Arc::clone(&one));
        assert_eq!(a, RerankSpec::with_model(one));
        assert_ne!(a, RerankSpec::with_model(other));
        assert!(format!("{a:?}").contains("ModelHandle(stub-1)"));
    }

    #[test]
    fn a_matrix_keeps_missing_apart_from_zero() {
        let matrix = FeatureMatrix::new(
            vec![Feature::GeoDistance, Feature::FusedScore],
            2,
            vec![None, Some(0.5), Some(0.0), None],
        );
        assert_eq!(matrix.rows(), 2);
        assert_eq!(matrix.get(0, 0), None);
        assert_eq!(matrix.get(1, 0), Some(0.0));
        assert_eq!(matrix.row(1), Some(&[Some(0.0), None][..]));
        assert_eq!(matrix.row(2), None);
        assert_eq!(matrix.get(0, 9), None);
    }
    mod plan {
        use std::collections::BTreeSet;

        use serde_json::json;

        use super::*;
        use crate::geo::GeoPoint;
        use crate::predicate::Predicate;
        use crate::retrieval::boost::{BaseScore, Boost, ContributionInput, Decay};
        use crate::retrieval::fuse::{ListedHit, ResolvedFusion, SourceKind, SourceList};
        use crate::retrieval::rank::{self, RankSpec, Ranked};

        fn listed(id: &str, raw: f32, attrs: serde_json::Value) -> ListedHit {
            ListedHit {
                id: id.to_owned(),
                raw: Some(raw),
                attrs: Some(attrs),
            }
        }

        fn list(kind: SourceKind, hits: Vec<ListedHit>) -> SourceList {
            SourceList {
                kind,
                hits,
                truncated: false,
            }
        }

        fn boosts() -> Vec<Boost> {
            vec![
                Boost::Proximity {
                    field: "place".to_owned(),
                    origin: GeoPoint::new(0.0, 0.0).unwrap(),
                    scale_m: 10_000.0,
                    decay: Decay::Exponential,
                    weight: 0.5,
                    label: Some("near".to_owned()),
                },
                Boost::Match {
                    predicate: Predicate::is_true("stock"),
                    weight: 0.25,
                    label: Some("brand".to_owned()),
                },
            ]
        }

        /// `a` came from both sources and has a place and stock, `b` only
        /// from the dense one with no place and no stock, `c` only from the
        /// sparse one, on the origin itself.
        fn lists() -> Vec<SourceList> {
            vec![
                list(
                    SourceKind::Dense,
                    vec![
                        listed(
                            "a",
                            0.1,
                            json!({"place": {"lat": 0.0, "lon": 0.0}, "stock": true, "price": 9.5, "new": true}),
                        ),
                        listed("b", 0.4, json!({"stock": false, "new": false})),
                    ],
                ),
                list(
                    SourceKind::Sparse,
                    vec![
                        listed(
                            "c",
                            7.0,
                            json!({"place": {"lat": 0.0, "lon": 0.0}, "stock": false}),
                        ),
                        listed("a", 3.0, json!({})),
                    ],
                ),
            ]
        }

        fn fusion() -> ResolvedFusion {
            ResolvedFusion {
                k: 60,
                weights: vec![1.0, 1.0],
                best_rank: false,
            }
        }

        fn ranked(boosts: &[Boost], keep_parts: bool, explain: bool) -> Ranked {
            let pinned = BTreeSet::new();
            let spec = RankSpec {
                boosts,
                base: Some(BaseScore::Rrf),
                min_base: None,
                min_final: None,
                now: 0,
                pinned: &pinned,
                explain,
                keep_parts,
            };
            rank::rank(&lists(), Some(&fusion()), &spec)
        }

        fn column(planned: &Planned, at: usize) -> Vec<Option<f32>> {
            (0..planned.features.rows())
                .map(|row| planned.features.get(row, at))
                .collect()
        }

        fn row_of(planned: &Planned, id: &str) -> usize {
            planned.ids.iter().position(|i| i == id).unwrap()
        }

        #[test]
        fn a_source_that_did_not_return_a_record_is_missing_not_zero() {
            let boosts = boosts();
            let ranked = ranked(&boosts, true, false);
            let planned = plan_batch(
                &ranked,
                &[
                    Feature::SourceRaw(0),
                    Feature::SourceRaw(1),
                    Feature::SourceRank(0),
                    Feature::SourceRank(1),
                ],
                &boosts,
                10,
            );
            assert_eq!(planned.ids.len(), 3);
            let (a, b, c) = (
                row_of(&planned, "a"),
                row_of(&planned, "b"),
                row_of(&planned, "c"),
            );
            assert_eq!(column(&planned, 0)[a], Some(0.1));
            assert_eq!(column(&planned, 1)[a], Some(3.0));
            assert_eq!(column(&planned, 1)[b], None, "b only came from source 0");
            assert_eq!(column(&planned, 0)[c], None, "c only came from source 1");
            assert_eq!(column(&planned, 2)[a], Some(1.0), "rank counts from 1");
            assert_eq!(column(&planned, 2)[b], Some(2.0));
            assert_eq!(column(&planned, 3)[c], Some(1.0));
            assert_eq!(column(&planned, 3)[a], Some(2.0));
        }

        #[test]
        fn a_boost_with_no_value_is_missing_and_one_that_scored_zero_is_zero() {
            let boosts = boosts();
            let ranked = ranked(&boosts, true, false);
            let planned = plan_batch(
                &ranked,
                &[
                    Feature::BoostContribution("near".to_owned()),
                    Feature::BoostContribution("brand".to_owned()),
                ],
                &boosts,
                10,
            );
            let (a, b, c) = (
                row_of(&planned, "a"),
                row_of(&planned, "b"),
                row_of(&planned, "c"),
            );
            assert_eq!(
                column(&planned, 0)[a],
                Some(0.5),
                "on the origin, full weight"
            );
            assert_eq!(column(&planned, 0)[b], None, "no location is not zero");
            assert_eq!(column(&planned, 0)[c], Some(0.5));
            assert_eq!(column(&planned, 1)[a], Some(0.25));
            assert_eq!(
                column(&planned, 1)[b],
                Some(0.0),
                "the predicate failed: zero"
            );
        }

        #[test]
        fn geo_distance_keeps_no_location_apart_from_the_origin() {
            let boosts = boosts();
            let mut ranked = ranked(&boosts, true, false);
            for hit in &mut ranked.hits {
                hit.geo_distance_m = match hit.id.as_str() {
                    "a" => Some(0.0),
                    "c" => Some(1500.5),
                    _ => None,
                };
            }
            let planned = plan_batch(&ranked, &[Feature::GeoDistance], &boosts, 10);
            let (a, b, c) = (
                row_of(&planned, "a"),
                row_of(&planned, "b"),
                row_of(&planned, "c"),
            );
            let metres = column(&planned, 0);
            assert_eq!(metres[a], Some(0.0));
            assert_eq!(metres[b], None);
            assert_eq!(metres[c], Some(1500.5));
        }

        #[test]
        fn attributes_are_numbers_or_one_and_zero_and_a_missing_field_is_missing() {
            let boosts = boosts();
            let ranked = ranked(&boosts, true, false);
            let planned = plan_batch(
                &ranked,
                &[
                    Feature::Attr("price".to_owned()),
                    Feature::Attr("new".to_owned()),
                ],
                &boosts,
                10,
            );
            let (a, b, c) = (
                row_of(&planned, "a"),
                row_of(&planned, "b"),
                row_of(&planned, "c"),
            );
            assert_eq!(column(&planned, 0)[a], Some(9.5));
            assert_eq!(column(&planned, 0)[b], None);
            assert_eq!(column(&planned, 1)[a], Some(1.0));
            assert_eq!(column(&planned, 1)[b], Some(0.0));
            assert_eq!(column(&planned, 1)[c], None);
        }

        #[test]
        fn the_window_takes_the_best_of_the_ranked_hits_and_columns_keep_their_order() {
            let boosts = boosts();
            let ranked = ranked(&boosts, true, false);
            let features = [Feature::BaseRelevance, Feature::FusedScore];
            let all = plan_batch(&ranked, &features, &boosts, 10);
            let two = plan_batch(&ranked, &features, &boosts, 2);
            assert_eq!(all.features.columns(), features);
            assert_eq!(two.ids, all.ids[..2]);
            assert_eq!(two.features.rows(), 2);
            assert_eq!(two.window, 2);
            assert_eq!(all.window, 3, "a window past the candidates takes them all");
            let ids: Vec<&str> = ranked.hits.iter().map(|h| h.id.as_str()).collect();
            assert_eq!(all.ids, ids);
        }

        /// What `Explanation` says per hit is what the matrix holds.
        #[test]
        fn the_matrix_equals_the_explanation_on_random_requests() {
            let mut state = 0x2545_f491_4f6c_dd1d_u64;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let boosts = boosts();
            let features = [
                Feature::BaseRelevance,
                Feature::FusedScore,
                Feature::BoostContribution("near".to_owned()),
                Feature::BoostContribution("brand".to_owned()),
            ];
            for round in 0..200 {
                let count = 1 + (next() % 12) as usize;
                let mut hits = |start: usize| -> Vec<ListedHit> {
                    (0..count)
                        .filter(|_| next_bool(&mut next))
                        .map(|at| {
                            let km = (at + start) as f64 * 3.0;
                            let attrs = if at % 3 == 0 {
                                json!({"stock": at % 2 == 0})
                            } else {
                                json!({"place": {"lat": km / 111.2, "lon": 0.0}, "stock": at % 2 == 1})
                            };
                            listed(&format!("r{at}"), at as f32 * 0.37, attrs)
                        })
                        .collect()
                };
                let lists = vec![
                    list(SourceKind::Dense, hits(0)),
                    list(SourceKind::Sparse, hits(1)),
                ];
                let pinned = BTreeSet::new();
                let spec = RankSpec {
                    boosts: &boosts,
                    base: Some(BaseScore::Rrf),
                    min_base: None,
                    min_final: None,
                    now: 0,
                    pinned: &pinned,
                    explain: true,
                    keep_parts: true,
                };
                let ranked = rank::rank(&lists, Some(&fusion()), &spec);
                let planned = plan_batch(&ranked, &features, &boosts, 1_000);
                assert_eq!(planned.ids.len(), ranked.hits.len(), "round {round}");
                for (row, hit) in ranked.hits.iter().enumerate() {
                    let explained = hit.explanation.as_ref().unwrap();
                    let cells = planned.features.row(row).unwrap();
                    assert_eq!(cells[0], explained.base.value, "round {round} base");
                    for (at, line) in explained.contributions.iter().enumerate() {
                        let want = (line.input != ContributionInput::Missing).then_some(line.value);
                        assert_eq!(cells[2 + at], want, "round {round} {}", line.label);
                    }
                }
            }
        }

        fn next_bool(next: &mut impl FnMut() -> u64) -> bool {
            !next().is_multiple_of(3)
        }

        #[test]
        fn keeping_parts_leaves_the_order_and_scores_alone() {
            let boosts = boosts();
            let with = ranked(&boosts, true, true);
            let without = ranked(&boosts, false, true);
            assert_eq!(with.hits, without.hits);
            assert_eq!(with.parts.len(), with.hits.len());
            assert!(without.parts.is_empty(), "nothing is kept unless asked");
        }
    }

    mod apply {
        use super::*;
        use crate::retrieval::boost::{BaseExplain, Explanation};

        fn hit(id: &str, score: f32) -> SearchHit {
            SearchHit {
                id: id.into(),
                score: Some(score),
                sources: Vec::new(),
                attrs: None,
                geo_distance_m: None,
                explanation: Some(Explanation {
                    base: BaseExplain {
                        kind: None,
                        value: Some(score),
                    },
                    contributions: Vec::new(),
                    final_score: Some(score),
                    reranked: None,
                    pinned: false,
                }),
                group: None,
            }
        }

        fn ranked(ids: &[&str]) -> Ranked {
            let n = ids.len();
            Ranked {
                hits: ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| hit(id, (n - i) as f32))
                    .collect(),
                parts: (0..n)
                    .map(|i| Parts {
                        fused: Some(i as f32),
                        base: None,
                        contributions: Vec::new(),
                    })
                    .collect(),
                ..Ranked::default()
            }
        }

        fn ids(ranked: &Ranked) -> Vec<&str> {
            ranked.hits.iter().map(|h| h.id.as_str()).collect()
        }

        #[test]
        fn a_wrong_length_nan_or_infinity_is_refused() {
            for scores in [
                vec![1.0, 2.0],
                vec![1.0, 2.0, 3.0, 4.0],
                vec![],
                vec![1.0, f32::NAN, 3.0],
                vec![f32::INFINITY, 2.0, 3.0],
                vec![1.0, 2.0, f32::NEG_INFINITY],
            ] {
                let err = check_scores("m", &scores, 3).unwrap_err();
                assert!(matches!(err, ItzmaError::RerankFailed(_)), "{scores:?}");
            }
        }

        #[test]
        fn zero_subnormals_and_huge_finite_scores_pass() {
            let scores = [-0.0, f32::MIN_POSITIVE / 2.0, f32::MAX, f32::MIN];
            check_scores("m", &scores, 4).unwrap();
            check_scores("m", &[], 0).unwrap();
        }

        #[test]
        fn the_error_names_the_model_and_the_position() {
            let err = check_scores("ltr", &[0.0, f32::NAN], 2).unwrap_err();
            let text = err.to_string();
            assert!(
                text.contains("ltr") && text.contains("position 1"),
                "{text}"
            );
        }

        #[test]
        fn the_window_is_ordered_by_score_then_id_and_the_rest_follows() {
            let mut r = ranked(&["a", "b", "c", "d", "e"]);
            apply_scores(&mut r, &[0.5, 0.9, 0.5]);
            assert_eq!(ids(&r), ["b", "a", "c", "d", "e"]);
            let scores: Vec<Option<f32>> = r.hits.iter().map(|h| h.score).collect();
            assert_eq!(
                scores,
                [Some(0.9), Some(0.5), Some(0.5), Some(2.0), Some(1.0)]
            );
        }

        #[test]
        fn the_explanation_keeps_the_boosted_score_and_adds_the_model_s() {
            let mut r = ranked(&["a", "b", "c"]);
            apply_scores(&mut r, &[0.1, 0.7]);
            let first = r.hits[0].explanation.as_ref().unwrap();
            assert_eq!(r.hits[0].id, "b");
            assert_eq!(first.reranked, Some(0.7));
            assert_eq!(first.final_score, Some(2.0));
            let outside = r.hits[2].explanation.as_ref().unwrap();
            assert_eq!(outside.reranked, None);
        }

        #[test]
        fn zero_and_negative_zero_tie_and_fall_back_to_the_id() {
            let mut r = ranked(&["b", "a"]);
            apply_scores(&mut r, &[-0.0, 0.0]);
            assert_eq!(ids(&r), ["a", "b"]);
        }

        #[test]
        fn parts_stay_aligned_with_hits() {
            let mut r = ranked(&["a", "b", "c", "d"]);
            apply_scores(&mut r, &[0.1, 0.9, 0.5]);
            assert_eq!(ids(&r), ["b", "c", "a", "d"]);
            let fused: Vec<Option<f32>> = r.parts.iter().map(|p| p.fused).collect();
            assert_eq!(fused, [Some(1.0), Some(2.0), Some(0.0), Some(3.0)]);
        }

        #[test]
        fn a_zero_window_changes_nothing() {
            let mut r = ranked(&["a", "b"]);
            let before = ranked(&["a", "b"]);
            apply_scores(&mut r, &[]);
            assert_eq!(r, before);
        }

        #[test]
        fn it_matches_a_naive_sort_on_random_cases_with_heavy_ties() {
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            for _ in 0..1_000 {
                let n = (next() % 12) as usize;
                let window = (next() % (n as u64 + 1)) as usize;
                let names: Vec<String> = (0..n).map(|i| format!("id{:02}", (i * 7) % 50)).collect();
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                let pool = [-0.0_f32, 0.0, 1.0, 2.5, -3.0, f32::MAX];
                let scores: Vec<f32> = (0..window)
                    .map(|_| pool[(next() % pool.len() as u64) as usize])
                    .collect();
                let mut got = ranked(&refs);
                apply_scores(&mut got, &scores);

                let mut head: Vec<(f32, String)> = refs[..window]
                    .iter()
                    .zip(&scores)
                    .map(|(id, s)| (*s, (*id).to_owned()))
                    .collect();
                head.sort_by(|a, b| {
                    if a.0 > b.0 {
                        std::cmp::Ordering::Less
                    } else if a.0 < b.0 {
                        std::cmp::Ordering::Greater
                    } else {
                        a.1.cmp(&b.1)
                    }
                });
                let mut want: Vec<String> = head.into_iter().map(|(_, id)| id).collect();
                want.extend(refs[window..].iter().map(|s| (*s).to_owned()));
                assert_eq!(ids(&got), want, "scores {scores:?}");
                assert_eq!(got.parts.len(), got.hits.len());
            }
        }

        #[test]
        fn a_failure_falls_back_with_the_input_unchanged() {
            let mut r = ranked(&["a", "b", "c"]);
            let before = ranked(&["a", "b", "c"]);
            let bad: [Result<Vec<f32>>; 3] = [
                Err(ItzmaError::RerankFailed("down".into())),
                Ok(vec![1.0]),
                Ok(vec![1.0, f32::NAN, 2.0]),
            ];
            for answer in bad {
                let (report, why) = settle(&mut r, "m", 3, 100, answer, OnError::Fallback).unwrap();
                assert!(report.fell_back);
                assert!(why.is_some());
                assert_eq!((report.scored, report.window), (0, 100));
                assert_eq!(r, before);
            }
        }

        #[test]
        fn a_models_own_error_becomes_rerank_failed_naming_it() {
            let mut r = ranked(&["a", "b"]);
            let err = settle(
                &mut r,
                "m-2",
                2,
                2,
                Err(ItzmaError::InvalidQuery("down")),
                OnError::Fail,
            )
            .unwrap_err();
            match err {
                ItzmaError::RerankFailed(text) => {
                    assert!(text.contains("m-2") && text.contains("down"), "{text}");
                }
                other => panic!("{other:?}"),
            }
        }

        #[test]
        fn a_failure_is_the_requests_error_under_fail() {
            let mut r = ranked(&["a", "b"]);
            let before = ranked(&["a", "b"]);
            let err = settle(
                &mut r,
                "m",
                2,
                2,
                Err(ItzmaError::RerankFailed("down".into())),
                OnError::Fail,
            )
            .unwrap_err();
            assert!(matches!(err, ItzmaError::RerankFailed(_)));
            let err = settle(&mut r, "m", 2, 2, Ok(vec![1.0]), OnError::Fail).unwrap_err();
            assert!(matches!(err, ItzmaError::RerankFailed(_)));
            assert_eq!(r, before);
        }

        #[test]
        fn a_good_answer_reorders_and_reports() {
            let mut r = ranked(&["a", "b", "c"]);
            let (report, why) =
                settle(&mut r, "m", 2, 50, Ok(vec![0.0, 1.0]), OnError::Fail).unwrap();
            assert_eq!(why, None);
            assert_eq!(ids(&r), ["b", "a", "c"]);
            assert_eq!(
                report,
                RerankReport {
                    name: "m".into(),
                    window: 50,
                    scored: 2,
                    fell_back: false
                }
            );
        }
    }
}
