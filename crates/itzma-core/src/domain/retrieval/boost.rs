//! What a search adds to similarity: boosts, pins and the explanation of
//! every score.

use serde::{Deserialize, Serialize};

use crate::document::geo_point::GeoPoint;
use crate::document::predicate::Predicate;

/// The most boosts one search takes.
pub const MAX_BOOSTS: usize = 16;

/// How a boost falls off with `x`, the distance divided by the boost's
/// scale: 1 at `x` = 0 and towards 0 beyond it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Decay {
    /// `exp(-x)`.
    Exponential,
    /// `exp(-x * x)`.
    Gaussian,
    /// `max(0, 1 - x)`.
    Linear,
}

/// A term added to a candidate's base relevance. Boosts apply to
/// the records the sources returned, never to others, and never bring back
/// a record the filter excluded.
///
/// A boost whose field is missing or `null` on a record adds 0 and is
/// explained as missing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Boost {
    /// Adds `weight` to a record the predicate is true for; a negative
    /// weight buries it.
    Match {
        /// The condition, checked against the schema before any read.
        predicate: Predicate,
        /// What a match adds. Finite.
        weight: f32,
        /// The name the explanation gives the term; "match" when `None`.
        #[serde(default)]
        label: Option<String>,
    },
    /// Adds `weight * 0.5^(age / half_life_secs)`, age in seconds from
    /// `origin` back to the record's time (a time after `origin` has age 0).
    Freshness {
        /// A `number` field holding epoch seconds.
        field: String,
        /// Epoch seconds the age is measured from. `None` is the request's
        /// [`now`](crate::SearchRequest::now).
        #[serde(default)]
        origin: Option<i64>,
        /// The age at which the term halves. Finite and above 0.
        half_life_secs: f64,
        /// What a brand new record adds. Finite.
        weight: f32,
        /// The name the explanation gives the term; the field's name when
        /// `None`.
        #[serde(default)]
        label: Option<String>,
    },
    /// Adds `weight * decay(distance_m / scale_m)`, the distance from
    /// `origin` by great-circle distance.
    Proximity {
        /// A `geo_point` field.
        field: String,
        /// The point to measure from.
        origin: GeoPoint,
        /// The distance at which `x` is 1. Finite and above 0.
        scale_m: f64,
        /// The fall-off.
        decay: Decay,
        /// What a record at the origin adds. Finite.
        weight: f32,
        /// The name the explanation gives the term; the field's name when
        /// `None`.
        #[serde(default)]
        label: Option<String>,
    },
}

impl Boost {
    /// The label the request gave, if any. A reranker's `boost:<label>`
    /// feature names a boost by it.
    pub(crate) fn label(&self) -> Option<&str> {
        match self {
            Self::Match { label, .. }
            | Self::Freshness { label, .. }
            | Self::Proximity { label, .. } => label.as_deref(),
        }
    }

    /// Whether the boost measures from the request's `now`.
    pub(crate) fn uses_now(&self) -> bool {
        matches!(self, Self::Freshness { origin: None, .. })
    }
}

/// Records a search puts first, when they are eligible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Pin {
    /// These ids, in this order.
    Ids(Vec<String>),
    /// The records holding one of `values` in an indexed key `field`, in
    /// value order, then id.
    Lookup {
        /// The field.
        field: String,
        /// The values.
        values: Vec<String>,
    },
}

/// The scale a candidate's relevance is put on before boosts are added.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BaseScore {
    /// `1 - distance / 2` for one dense cosine source: absolute, comparable
    /// across queries.
    Similarity,
    /// The window's best score is 1 and its worst 0 (all equal: 1):
    /// relative to this query's candidates.
    MinMax,
    /// The fused score over its largest possible value.
    Rrf,
}

/// Where a hit's score came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Explanation {
    /// The relevance boosts were added to.
    pub base: BaseExplain,
    /// One entry per boost, in the order the boosts were given.
    pub contributions: Vec<Contribution>,
    /// The hit's final score: the base plus every contribution.
    pub final_score: Option<f32>,
    /// With a [`rerank`](crate::SearchRequest::rerank) stage, the model's
    /// score for the hit; `None` for a hit outside the window. `final_score`
    /// keeps the boosted value the model started from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reranked: Option<f32>,
    /// Whether a pin put the hit where it is.
    pub pinned: bool,
}

/// The base relevance of one hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BaseExplain {
    /// The normalization used; `None` when the request asked for none, in
    /// which case `value` is the hit's plain score.
    pub kind: Option<BaseScore>,
    /// The base, `None` for a hit no source scored.
    pub value: Option<f32>,
}

/// One boost's term for one hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Contribution {
    /// The boost's label.
    pub label: String,
    /// What the term was computed from.
    pub input: ContributionInput,
    /// What it added.
    pub value: f32,
}

/// What a boost's term was computed from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContributionInput {
    /// A [`Boost::Match`]: whether the predicate held.
    Matched(bool),
    /// A [`Boost::Proximity`]: the distance in metres.
    DistanceM(f64),
    /// A [`Boost::Freshness`]: the age in seconds.
    AgeSecs(f64),
    /// The record has no value in the boost's field.
    Missing,
}
