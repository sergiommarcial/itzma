//! A reranker that is a weighted sum of its features.
//!
//! The model a team can fit offline with least squares on logged feature
//! columns and read back as a table of numbers. It is also the check that the
//! interface carries enough: with weight 1 on the base relevance and on each
//! boost's column it reproduces the boosted order exactly.

use std::collections::BTreeMap;

use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};

use super::rerank::{Feature, RerankBatch, Reranker};
use crate::error::{ItzmaError, Result};

/// What a feature is worth to a [`LinearReranker`] when a candidate has no
/// value for it: `default * weight + indicator`. The indicator lets a model
/// tell "no location" from "at the origin" even where the default is 0.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MissingRule {
    /// The value used in place of a missing one.
    #[serde(default)]
    pub default: f64,
    /// Added once when the value is missing.
    #[serde(default)]
    pub indicator: f64,
}

/// `score = bias + sum of (weight * value)` over the declared features in
/// declaration order, in `f64`, cast to `f32` once.
///
/// A feature's weight is its entry in `weights` (0 when it only has a
/// [`MissingRule`]). Every declared feature needs an entry in `weights` or
/// `missing`, and every entry must name a declared feature, so a typo cannot
/// silently weigh nothing. In JSON the maps are keyed by the feature's string
/// form (`base_relevance`, `boost:near`, `attr:price`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Table", into = "Table")]
pub struct LinearReranker {
    name: String,
    bias: f64,
    features: Vec<Feature>,
    weights: BTreeMap<Feature, f64>,
    missing: BTreeMap<Feature, MissingRule>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    name: String,
    #[serde(default)]
    bias: f64,
    features: Vec<Feature>,
    #[serde(default)]
    weights: BTreeMap<Feature, f64>,
    #[serde(default)]
    missing: BTreeMap<Feature, MissingRule>,
}

impl TryFrom<Table> for LinearReranker {
    type Error = ItzmaError;

    fn try_from(table: Table) -> Result<Self> {
        Self::new(
            table.name,
            table.bias,
            table.features,
            table.weights,
            table.missing,
        )
    }
}

impl From<LinearReranker> for Table {
    fn from(model: LinearReranker) -> Self {
        Self {
            name: model.name,
            bias: model.bias,
            features: model.features,
            weights: model.weights,
            missing: model.missing,
        }
    }
}

impl LinearReranker {
    /// A model called `name` (recorded in the retrieval log) over `features`.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidQuery`] if a number is not finite, a declared
    /// feature has no weight and no missing rule, a feature is declared
    /// twice, or a weight or rule names a feature that is not declared.
    pub fn new(
        name: impl Into<String>,
        bias: f64,
        features: Vec<Feature>,
        weights: BTreeMap<Feature, f64>,
        missing: BTreeMap<Feature, MissingRule>,
    ) -> Result<Self> {
        let refuse = |what: &'static str| Err(ItzmaError::InvalidQuery(what));
        let finite = bias.is_finite()
            && weights.values().all(|w| w.is_finite())
            && missing
                .values()
                .all(|rule| rule.default.is_finite() && rule.indicator.is_finite());
        if !finite {
            return refuse("a linear reranker's numbers must be finite");
        }
        for (index, feature) in features.iter().enumerate() {
            if features[..index].contains(feature) {
                return refuse("a linear reranker declares a feature twice");
            }
            if !weights.contains_key(feature) && !missing.contains_key(feature) {
                return refuse("a linear reranker feature has no weight and no missing rule");
            }
        }
        let stray = weights
            .keys()
            .chain(missing.keys())
            .find(|feature| !features.contains(feature));
        if stray.is_some() {
            return refuse("a linear reranker weight or rule names a feature it does not declare");
        }
        Ok(Self {
            name: name.into(),
            bias,
            features,
            weights,
            missing,
        })
    }
}

impl Reranker for LinearReranker {
    fn rerank<'a>(&'a self, batch: &'a RerankBatch) -> BoxFuture<'a, Result<Vec<f32>>> {
        Box::pin(async move {
            let terms: Vec<(f64, MissingRule)> = self
                .features
                .iter()
                .map(|feature| {
                    (
                        self.weights.get(feature).copied().unwrap_or(0.0),
                        self.missing.get(feature).copied().unwrap_or_default(),
                    )
                })
                .collect();
            (0..batch.ids.len())
                .map(|row| {
                    let values = batch
                        .features
                        .row(row)
                        .filter(|values| values.len() == terms.len())
                        .ok_or_else(|| {
                            ItzmaError::RerankFailed(format!(
                                "{} was given columns it did not declare",
                                self.name
                            ))
                        })?;
                    let sum =
                        terms
                            .iter()
                            .zip(values)
                            .fold(self.bias, |sum, ((weight, rule), value)| match value {
                                Some(value) => sum + weight * f64::from(*value),
                                None => sum + rule.default * weight + rule.indicator,
                            });
                    let score = sum as f32;
                    score.is_finite().then_some(score).ok_or_else(|| {
                        ItzmaError::RerankFailed(format!("{} scored a candidate {sum}", self.name))
                    })
                })
                .collect()
        })
    }

    fn features(&self) -> &[Feature] {
        &self.features
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use futures::executor::block_on;

    use super::*;
    use crate::error::ItzmaError;
    use crate::retrieval::rerank::{Feature, FeatureMatrix, RerankBatch, RerankQuery, Reranker};

    fn map<T>(pairs: Vec<(Feature, T)>) -> BTreeMap<Feature, T> {
        pairs.into_iter().collect()
    }

    fn batch(columns: Vec<Feature>, rows: &[&[Option<f32>]]) -> RerankBatch {
        let values: Vec<Option<f32>> = rows.iter().flat_map(|row| row.iter().copied()).collect();
        RerankBatch {
            query: RerankQuery::default(),
            ids: (0..rows.len()).map(|i| format!("r{i}")).collect(),
            features: FeatureMatrix::new(columns, rows.len(), values),
            attrs: None,
            payloads: None,
        }
    }

    fn near() -> Feature {
        Feature::BoostContribution("near".into())
    }

    fn model() -> LinearReranker {
        LinearReranker::new(
            "linear-1",
            1.5,
            vec![Feature::BaseRelevance, Feature::GeoDistance],
            map(vec![
                (Feature::BaseRelevance, 2.0),
                (Feature::GeoDistance, -0.001),
            ]),
            map(vec![(
                Feature::GeoDistance,
                MissingRule {
                    default: 5_000.0,
                    indicator: -0.25,
                },
            )]),
        )
        .unwrap()
    }

    #[test]
    fn the_sum_is_the_f64_reference_in_feature_order() {
        let m = model();
        let b = batch(
            m.features().to_vec(),
            &[&[Some(0.5), Some(100.0)], &[Some(0.25), Some(0.0)]],
        );
        let scores = block_on(m.rerank(&b)).unwrap();
        let reference =
            |base: f32, km: f32| (1.5_f64 + 2.0 * f64::from(base) + -0.001 * f64::from(km)) as f32;
        assert_eq!(scores, vec![reference(0.5, 100.0), reference(0.25, 0.0)]);
    }

    #[test]
    fn a_missing_value_is_the_default_times_the_weight_plus_the_indicator() {
        let m = model();
        let b = batch(
            m.features().to_vec(),
            &[&[Some(0.5), None], &[Some(0.5), Some(0.0)]],
        );
        let scores = block_on(m.rerank(&b)).unwrap();
        let missing = 1.5_f64 + 2.0 * 0.5 + (5_000.0 * -0.001 + -0.25);
        assert_eq!(scores[0], missing as f32);
        assert_eq!(scores[1], (1.5_f64 + 2.0 * 0.5) as f32);
        assert_ne!(scores[0], scores[1], "missing is not the zero distance");
    }

    #[test]
    fn a_feature_with_no_weight_and_no_missing_rule_is_refused() {
        let error = LinearReranker::new(
            "m",
            0.0,
            vec![Feature::BaseRelevance, near()],
            map(vec![(Feature::BaseRelevance, 1.0)]),
            BTreeMap::new(),
        )
        .unwrap_err();
        assert!(matches!(error, ItzmaError::InvalidQuery(_)), "{error:?}");
    }

    #[test]
    fn a_weight_for_a_feature_nobody_declared_is_refused() {
        let error = LinearReranker::new(
            "m",
            0.0,
            vec![Feature::BaseRelevance],
            map(vec![(Feature::BaseRelevance, 1.0), (near(), 1.0)]),
            BTreeMap::new(),
        )
        .unwrap_err();
        assert!(matches!(error, ItzmaError::InvalidQuery(_)), "{error:?}");
    }

    #[test]
    fn a_weight_that_is_not_finite_is_refused() {
        let error = LinearReranker::new(
            "m",
            0.0,
            vec![Feature::BaseRelevance],
            map(vec![(Feature::BaseRelevance, f64::NAN)]),
            BTreeMap::new(),
        )
        .unwrap_err();
        assert!(matches!(error, ItzmaError::InvalidQuery(_)), "{error:?}");
    }

    #[test]
    fn an_overflowing_sum_is_a_failed_rerank() {
        let m = LinearReranker::new(
            "m",
            0.0,
            vec![Feature::BaseRelevance],
            map(vec![(Feature::BaseRelevance, 1.0e38)]),
            BTreeMap::new(),
        )
        .unwrap();
        let b = batch(m.features().to_vec(), &[&[Some(f32::MAX)]]);
        let error = block_on(m.rerank(&b)).unwrap_err();
        assert!(matches!(error, ItzmaError::RerankFailed(_)), "{error:?}");
    }

    #[test]
    fn it_round_trips_through_json_keyed_by_the_feature_strings() {
        let m = model();
        let json = serde_json::to_value(&m).unwrap();
        assert_eq!(json["weights"]["base_relevance"], 2.0);
        assert_eq!(json["missing"]["geo_distance"]["indicator"], -0.25);
        assert_eq!(json["name"], "linear-1");
        let back: LinearReranker = serde_json::from_value(json).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.features(), m.features());
        assert_eq!(back.name(), "linear-1");
    }

    #[test]
    fn json_with_a_typo_in_a_feature_name_is_refused() {
        let text = r#"{"name":"m","bias":0,"features":["base_relevence"],
            "weights":{"base_relevence":1},"missing":{}}"#;
        assert!(serde_json::from_str::<LinearReranker>(text).is_err());
    }
}
