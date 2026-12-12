//! The request `Namespace::search` takes and the response it gives.

use serde::{Deserialize, Serialize};

use crate::document::{Schema, SparseVector};
use crate::error::{ItzmaError, Result};
use crate::predicate::{self, Predicate};
use crate::query::DEFAULT_RERANK;
use crate::sparse_query;

/// How many ids [`TraceLevel::ids`] keeps per stage.
pub const DEFAULT_TRACE_IDS: usize = 1_000;

/// One search: a candidate source, the predicate every candidate must pass,
/// the state to read, and what to report about how the answer was found.
///
/// A search takes one source.
/// Build one with [`SearchRequest::dense`] or [`SearchRequest::sparse`] and
/// the setters.
///
/// # Examples
///
/// ```
/// use itzma_core::{SearchRequest, TraceLevel};
///
/// let request = SearchRequest::dense(vec![0.1, 0.2], 10).trace(TraceLevel::Counts);
/// assert_eq!(request.top_k, 10);
/// assert!(!request.exhaustive);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SearchRequest {
    /// How many hits to return at most.
    pub top_k: usize,
    /// Where candidates come from. Exactly one source.
    pub sources: Vec<SourceSpec>,
    /// Keep only records whose attributes match. Checked against
    /// the attribute schema before any read; no record that fails it is ever
    /// returned.
    #[serde(default)]
    pub filter: Option<Predicate>,
    /// Answer through every live record of the snapshot, reading no index,
    /// instead of through the query engine: the reference other paths are
    /// measured against. Slow by design, bounded by the read budget. Ignores
    /// the source's `rerank`, `nprobe` and `exact`.
    #[serde(default)]
    pub exhaustive: bool,
    /// What to report about candidates. [`TraceLevel::Off`] by default.
    #[serde(default)]
    pub trace: TraceLevel,
    /// Experimental. Give every hit its distance in metres from a point, as
    /// [`SearchHit::geo_distance_m`]. Independent of any geo filter: a
    /// request can filter one area and measure from another point.
    #[serde(default)]
    pub geo_distance: Option<GeoDistance>,
}

/// Which `geo_point` field to measure each hit's distance on, and from where.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GeoDistance {
    /// The field, a declared `geo_point`.
    pub field: String,
    /// The point to measure from.
    pub origin: crate::geo::GeoPoint,
}

impl GeoDistance {
    /// Measure on `field` from `origin`.
    #[must_use]
    pub fn new(field: impl Into<String>, origin: crate::geo::GeoPoint) -> Self {
        Self {
            field: field.into(),
            origin,
        }
    }
}

impl SearchRequest {
    /// A search for the `top_k` records nearest `vector`.
    #[must_use]
    pub fn dense(vector: Vec<f32>, top_k: usize) -> Self {
        Self::with_source(SourceSpec::Dense(DenseSource::new(vector)), top_k)
    }

    /// A search for the `top_k` best sparse matches of `vector`.
    #[must_use]
    pub fn sparse(vector: SparseVector, top_k: usize) -> Self {
        Self::with_source(SourceSpec::Sparse(SparseSource { vector }), top_k)
    }

    /// A search for the first `top_k` records holding one of `values` in the
    /// indexed key `field`, in lookup order.
    #[must_use]
    pub fn lookup(field: impl Into<String>, values: &[&str], top_k: usize) -> Self {
        Self::with_source(SourceSpec::Lookup(LookupSource::new(field, values)), top_k)
    }

    fn with_source(source: SourceSpec, top_k: usize) -> Self {
        Self {
            top_k,
            sources: vec![source],
            filter: None,
            exhaustive: false,
            trace: TraceLevel::Off,
            geo_distance: None,
        }
    }

    /// Set [`filter`](Self::filter).
    #[must_use]
    pub fn filter(mut self, filter: Option<Predicate>) -> Self {
        self.filter = filter;
        self
    }

    /// Set [`exhaustive`](Self::exhaustive).
    #[must_use]
    pub fn exhaustive(mut self, exhaustive: bool) -> Self {
        self.exhaustive = exhaustive;
        self
    }

    /// Set [`trace`](Self::trace).
    #[must_use]
    pub fn trace(mut self, trace: TraceLevel) -> Self {
        self.trace = trace;
        self
    }

    /// Set [`geo_distance`](Self::geo_distance).
    #[must_use]
    pub fn geo_distance(mut self, geo_distance: Option<GeoDistance>) -> Self {
        self.geo_distance = geo_distance;
        self
    }

    /// Check everything that can be checked without a read, in the order
    /// `query_with` and `query_sparse` check it.
    pub(crate) fn check(&self, schema: &Schema) -> Result<()> {
        let [source] = self.sources.as_slice() else {
            return Err(ItzmaError::InvalidQuery(
                "search takes one source until hybrid search",
            ));
        };
        match source {
            SourceSpec::Dense(dense) => {
                schema.validate(&dense.vector)?;
                dense.validate()?;
            }
            SourceSpec::Sparse(sparse) => sparse_query::validate(&sparse.vector, self.top_k)?,
            SourceSpec::Lookup(lookup) => {
                let values: Vec<&str> = lookup.values.iter().map(String::as_str).collect();
                super::get::check_lookup(&schema.attrs, &lookup.field, &values)?;
            }
        }
        if let Some(geo) = &self.geo_distance {
            let ty = schema
                .attrs
                .get(&geo.field)
                .ok_or_else(|| ItzmaError::UnknownAttr {
                    field: geo.field.clone(),
                })?;
            if ty != crate::attrs::AttrType::GeoPoint {
                return Err(ItzmaError::AttrTypeMismatch {
                    field: geo.field.clone(),
                    expected: crate::attrs::AttrType::GeoPoint.name(),
                    found: ty.name(),
                });
            }
            crate::geo::GeoPoint::new(geo.origin.lat, geo.origin.lon).map_err(|_| {
                ItzmaError::InvalidQuery("geo distance: the origin is not a valid point")
            })?;
        }
        if let TraceLevel::Ids { max_per_stage: 0 } = self.trace {
            return Err(ItzmaError::InvalidQuery("max_per_stage must be at least 1"));
        }
        predicate::check_filter(schema, &self.filter)
    }
}

/// Where a search's candidates come from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SourceSpec {
    /// Nearest dense vectors, through each segment's index where it has one.
    Dense(DenseSource),
    /// Best sparse matches by dot product.
    Sparse(SparseSource),
    /// Records holding one of these values in an indexed key field, in
    /// lookup order; their hits carry no distance.
    Lookup(LookupSource),
}

/// A lookup candidate source: an indexed `string` or `set<string>` field and
/// the values to find, compared byte for byte.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LookupSource {
    /// The field.
    pub field: String,
    /// The values, in the order their records come back.
    pub values: Vec<String>,
}

impl LookupSource {
    /// A source for `values` of `field`.
    #[must_use]
    pub fn new(field: impl Into<String>, values: &[&str]) -> Self {
        Self {
            field: field.into(),
            values: values.iter().map(|v| (*v).to_owned()).collect(),
        }
    }
}

/// A dense candidate source: the query vector and how hard the indexes work,
/// with [`QueryOptions`](crate::QueryOptions)'s meanings and defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DenseSource {
    /// The query vector, of the namespace's dimension.
    pub vector: Vec<f32>,
    /// Candidates an index proposes per hit wanted. `None` proposes every
    /// row. At least 1.
    #[serde(default = "default_rerank")]
    pub rerank: Option<usize>,
    /// Partitions to probe (SQ8) or the `ef_search` multiplier (HNSW).
    /// `None` lets the kind choose. At least 1.
    #[serde(default)]
    pub nprobe: Option<usize>,
    /// Ignore every index and scan flat.
    #[serde(default)]
    pub exact: bool,
}

// Serde's `default = "..."` needs a function.
#[allow(clippy::unnecessary_wraps)]
fn default_rerank() -> Option<usize> {
    Some(DEFAULT_RERANK)
}

impl DenseSource {
    /// A source for `vector` with the default options.
    #[must_use]
    pub fn new(vector: Vec<f32>) -> Self {
        Self {
            vector,
            rerank: default_rerank(),
            nprobe: None,
            exact: false,
        }
    }

    /// Set [`rerank`](Self::rerank).
    #[must_use]
    pub fn rerank(mut self, rerank: Option<usize>) -> Self {
        self.rerank = rerank;
        self
    }

    /// Set [`nprobe`](Self::nprobe).
    #[must_use]
    pub fn nprobe(mut self, nprobe: Option<usize>) -> Self {
        self.nprobe = nprobe;
        self
    }

    /// Set [`exact`](Self::exact).
    #[must_use]
    pub fn exact(mut self, exact: bool) -> Self {
        self.exact = exact;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.rerank == Some(0) {
            return Err(ItzmaError::InvalidQuery("rerank must be at least 1"));
        }
        if self.nprobe == Some(0) {
            return Err(ItzmaError::InvalidQuery("nprobe must be at least 1"));
        }
        Ok(())
    }
}

/// A sparse candidate source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SparseSource {
    /// The query's (term id, weight) pairs; a repeated term sums.
    pub vector: SparseVector,
}

impl SparseSource {
    /// A source for `vector`.
    #[must_use]
    pub fn new(vector: SparseVector) -> Self {
        Self { vector }
    }
}

/// What a search found, and the state it read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SearchResponse {
    /// Closest first; equal distances in id order.
    pub hits: Vec<SearchHit>,
    /// The manifest generation and WAL seq every returned byte came from.
    pub snapshot: Snapshot,
    /// How the answer was found, when [`SearchRequest::trace`] asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<super::trace::Trace>,
}

/// One record a search returned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SearchHit {
    /// The record's id.
    pub id: String,
    /// Distance from the query: the metric's distance for a dense source, the
    /// negated dot product for a sparse one. Lower is closer. `None` for a
    /// lookup hit, which has no distance.
    pub distance: Option<f32>,
    /// The record's attributes, as stored at the snapshot.
    pub attrs: Option<serde_json::Value>,
    /// With [`SearchRequest::geo_distance`], the hit's distance in metres
    /// from its origin; `None` for a hit with no location, never 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_distance_m: Option<f64>,
}

/// A search hit as a query's [`Hit`](crate::search::Hit): every hit but a
/// lookup's, which has no distance and gives itself back.
impl TryFrom<SearchHit> for crate::search::Hit {
    type Error = SearchHit;

    fn try_from(hit: SearchHit) -> std::result::Result<Self, SearchHit> {
        match hit.distance {
            Some(distance) => Ok(Self {
                id: hit.id,
                distance,
                attrs: hit.attrs,
            }),
            None => Err(hit),
        }
    }
}

impl From<crate::search::Hit> for SearchHit {
    fn from(hit: crate::search::Hit) -> Self {
        Self {
            id: hit.id,
            distance: Some(hit.distance),
            attrs: hit.attrs,
            geo_distance_m: None,
        }
    }
}

impl SearchHit {
    /// Fill in [`geo_distance_m`](Self::geo_distance_m) from `geo`.
    pub(crate) fn measure(&mut self, geo: &GeoDistance) {
        self.geo_distance_m = crate::geo::point_in(self.attrs.as_ref(), &geo.field)
            .map(|point| crate::geo::distance_m(geo.origin, point));
    }
}

/// The state a search read: the manifest generation the answering attempt
/// planned on and the last WAL seq its tail folded.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Snapshot {
    /// The manifest generation, or zero for a manifest without a counter.
    /// Recovery of a lost manifest starts the counter again at one.
    pub generation: u64,
    /// The last WAL seq read.
    pub seq: u64,
}

/// What a search reports about its candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TraceLevel {
    /// Nothing, at no cost.
    #[default]
    Off,
    /// Counts per source and per stage.
    Counts,
    /// Counts, and up to `max_per_stage` ids per source and per stage.
    Ids {
        /// Ids kept per source and per stage; at least 1.
        max_per_stage: usize,
    },
}

impl TraceLevel {
    /// [`TraceLevel::Ids`] keeping [`DEFAULT_TRACE_IDS`] per stage.
    #[must_use]
    pub fn ids() -> Self {
        Self::Ids {
            max_per_stage: DEFAULT_TRACE_IDS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ItzmaError, Metric, Predicate, Schema};

    fn schema() -> Schema {
        Schema::new(2, Metric::L2)
    }

    #[test]
    fn a_request_with_no_source_or_two_is_refused() {
        let mut none = SearchRequest::dense(vec![1.0, 0.0], 3);
        none.sources.clear();
        assert!(matches!(
            none.check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));

        let mut two = SearchRequest::dense(vec![1.0, 0.0], 3);
        two.sources
            .push(SourceSpec::Dense(DenseSource::new(vec![0.0, 1.0])));
        assert!(matches!(
            two.check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));
    }

    #[test]
    fn a_dense_vector_of_the_wrong_dim_is_refused() {
        let request = SearchRequest::dense(vec![1.0, 0.0, 0.0], 3);
        assert!(matches!(
            request.check(&schema()),
            Err(ItzmaError::DimensionMismatch {
                expected: 2,
                got: 3
            })
        ));
    }

    #[test]
    fn zero_rerank_nprobe_or_max_per_stage_is_refused() {
        let dense = |source: DenseSource| SearchRequest {
            sources: vec![SourceSpec::Dense(source)],
            ..SearchRequest::dense(vec![1.0, 0.0], 3)
        };
        let zero_rerank = dense(DenseSource::new(vec![1.0, 0.0]).rerank(Some(0)));
        let zero_nprobe = dense(DenseSource::new(vec![1.0, 0.0]).nprobe(Some(0)));
        let zero_ids =
            SearchRequest::dense(vec![1.0, 0.0], 3).trace(TraceLevel::Ids { max_per_stage: 0 });
        for request in [zero_rerank, zero_nprobe, zero_ids] {
            assert!(matches!(
                request.check(&schema()),
                Err(ItzmaError::InvalidQuery(_))
            ));
        }
        assert!(
            SearchRequest::dense(vec![1.0, 0.0], 3)
                .trace(TraceLevel::ids())
                .check(&schema())
                .is_ok()
        );
    }

    #[test]
    fn a_sparse_request_is_checked_like_query_sparse() {
        let empty = SearchRequest::sparse(Vec::new(), 3);
        let zero_k = SearchRequest::sparse(vec![(1, 1.0)], 0);
        for request in [empty, zero_k] {
            assert!(matches!(
                request.check(&schema()),
                Err(ItzmaError::InvalidQuery(_))
            ));
        }
        assert!(
            SearchRequest::sparse(vec![(1, 1.0)], 3)
                .check(&schema())
                .is_ok()
        );
    }

    #[test]
    fn a_filter_on_an_undeclared_field_is_refused() {
        let request =
            SearchRequest::dense(vec![1.0, 0.0], 3).filter(Some(Predicate::IsNull("x".into())));
        assert!(matches!(
            request.check(&schema()),
            Err(ItzmaError::UnknownAttr { .. })
        ));
    }

    #[test]
    fn the_wire_forms_round_trip() {
        let request = SearchRequest::dense(vec![1.0, 0.0], 3)
            .filter(Some(Predicate::IsNull("tag".into())))
            .exhaustive(true)
            .trace(TraceLevel::ids());
        let back: SearchRequest =
            serde_json::from_str(&serde_json::to_string(&request).unwrap()).unwrap();
        assert_eq!(back, request);

        let response = SearchResponse {
            hits: vec![SearchHit {
                id: "a".into(),
                distance: Some(0.5),
                attrs: None,
                geo_distance_m: Some(12.5),
            }],
            snapshot: Snapshot {
                generation: 41,
                seq: 902,
            },
            trace: None,
        };
        let back: SearchResponse =
            serde_json::from_str(&serde_json::to_string(&response).unwrap()).unwrap();
        assert_eq!(back, response);
        assert_eq!(
            serde_json::to_value(Snapshot {
                generation: 41,
                seq: 902
            })
            .unwrap(),
            serde_json::json!({"generation": 41, "seq": 902})
        );
    }
}
