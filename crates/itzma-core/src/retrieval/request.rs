//! The request `Namespace::search` takes and the response it gives.

use serde::{Deserialize, Serialize};

use crate::document::{Schema, SparseVector};
use crate::error::{ItzmaError, Result};
use crate::predicate::{self, Predicate};
use crate::query::DEFAULT_RERANK;
use crate::sparse_query;

/// How many ids [`TraceLevel::ids`] keeps per stage.
pub const DEFAULT_TRACE_IDS: usize = 1_000;

/// The `k` of reciprocal rank fusion when a request does not choose one
/// (Cormack, Clarke and Buettcher, 2009).
pub const DEFAULT_RRF_K: u32 = 60;

/// The most sources one search takes. Each source is a query's worth of
/// reads at its depth, so more than this is a mistake.
pub const MAX_SOURCES: usize = 8;

/// The fewest records a source returns for fusion when a request gives no
/// depth: a source's default depth is `max(2 * top_k, DEFAULT_SOURCE_DEPTH_MIN)`.
pub const DEFAULT_SOURCE_DEPTH_MIN: usize = 20;

/// How many of its best eligible records a source returns for fusion:
/// `depth`, or `max(2 * top_k, 20)` when a request gives none.
#[must_use]
pub fn source_depth(top_k: usize, depth: Option<usize>) -> usize {
    depth.unwrap_or_else(|| top_k.saturating_mul(2).max(DEFAULT_SOURCE_DEPTH_MIN))
}

/// One search: a candidate source, the predicate every candidate must pass,
/// the state to read, and what to report about how the answer was found.
///
/// Build one with [`SearchRequest::dense`], [`SearchRequest::sparse`] or
/// [`SearchRequest::lookup`], add sources with [`SearchRequest::source`] and
/// choose how their lists combine with [`SearchRequest::fusion`].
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
    /// Where candidates come from: one to [`MAX_SOURCES`].
    pub sources: Vec<SourceSpec>,
    /// How several sources' lists become one. `None` is [`Fusion::Single`]
    /// for one source and reciprocal rank fusion for several.
    #[serde(default)]
    pub fusion: Option<Fusion>,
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
        Self::with_source(SourceSpec::Sparse(SparseSource::new(vector)), top_k)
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
            fusion: None,
            filter: None,
            exhaustive: false,
            trace: TraceLevel::Off,
            geo_distance: None,
        }
    }

    /// Add a candidate source.
    #[must_use]
    pub fn source(mut self, source: SourceSpec) -> Self {
        self.sources.push(source);
        self
    }

    /// Set [`fusion`](Self::fusion).
    #[must_use]
    pub fn fusion(mut self, fusion: Option<Fusion>) -> Self {
        self.fusion = fusion;
        self
    }

    /// Whether the answer is fused: several sources, or reciprocal rank
    /// fusion asked for by name.
    pub(crate) fn fused(&self) -> bool {
        self.sources.len() > 1 || matches!(self.fusion, Some(Fusion::Rrf { .. }))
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
        if self.sources.is_empty() {
            return Err(ItzmaError::InvalidQuery("search needs a source"));
        }
        if self.sources.len() > MAX_SOURCES {
            return Err(ItzmaError::InvalidQuery("search takes at most 8 sources"));
        }
        for source in &self.sources {
            match source {
                SourceSpec::Dense(dense) => {
                    schema.validate(&dense.vector)?;
                    dense.validate()?;
                    check_depth(dense.depth)?;
                }
                SourceSpec::Sparse(sparse) => {
                    sparse_query::validate(&sparse.vector, self.top_k)?;
                    check_depth(sparse.depth)?;
                }
                SourceSpec::Lookup(lookup) => {
                    let values: Vec<&str> = lookup.values.iter().map(String::as_str).collect();
                    super::get::check_lookup(&schema.attrs, &lookup.field, &values)?;
                    check_depth(lookup.depth)?;
                }
            }
        }
        if let Some(fusion) = &self.fusion {
            fusion.check(self.sources.len())?;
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

impl SourceSpec {
    /// The source's own `depth`, if it has one.
    pub(crate) fn depth(&self) -> Option<usize> {
        match self {
            Self::Dense(dense) => dense.depth,
            Self::Sparse(sparse) => sparse.depth,
            Self::Lookup(lookup) => lookup.depth,
        }
    }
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
    /// How many of its first records the source returns for fusion; see
    /// [`DenseSource::depth`].
    #[serde(default)]
    pub depth: Option<usize>,
}

impl LookupSource {
    /// A source for `values` of `field`.
    #[must_use]
    pub fn new(field: impl Into<String>, values: &[&str]) -> Self {
        Self {
            field: field.into(),
            values: values.iter().map(|v| (*v).to_owned()).collect(),
            depth: None,
        }
    }

    /// Set [`depth`](Self::depth).
    #[must_use]
    pub fn depth(mut self, depth: Option<usize>) -> Self {
        self.depth = depth;
        self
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
    /// How many of its best eligible records the source returns for fusion.
    /// `None` is [`source_depth`]'s default. Used only under
    /// [`Fusion::Rrf`]; at least 1.
    #[serde(default)]
    pub depth: Option<usize>,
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
            depth: None,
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

    /// Set [`depth`](Self::depth).
    #[must_use]
    pub fn depth(mut self, depth: Option<usize>) -> Self {
        self.depth = depth;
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
    /// How many of its best eligible records the source returns for fusion;
    /// see [`DenseSource::depth`].
    #[serde(default)]
    pub depth: Option<usize>,
}

impl SparseSource {
    /// A source for `vector`.
    #[must_use]
    pub fn new(vector: SparseVector) -> Self {
        Self {
            vector,
            depth: None,
        }
    }

    /// Set [`depth`](Self::depth).
    #[must_use]
    pub fn depth(mut self, depth: Option<usize>) -> Self {
        self.depth = depth;
        self
    }
}

fn check_depth(depth: Option<usize>) -> Result<()> {
    if depth == Some(0) {
        return Err(ItzmaError::InvalidQuery(
            "a source's depth must be at least 1",
        ));
    }
    Ok(())
}

/// How several sources' lists become one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Fusion {
    /// One source's own order and score. The default for one source;
    /// refused for several.
    Single,
    /// Reciprocal rank fusion: a record's score is the sum over the sources
    /// that returned it of `weight / (k + rank)`, rank counted from 1.
    Rrf {
        /// The constant `k`, at least 1. [`DEFAULT_RRF_K`] by default.
        #[serde(default = "default_k")]
        k: u32,
        /// One weight per source, each finite and above 0. `None` weighs
        /// every source 1.0.
        #[serde(default)]
        weights: Option<Vec<f64>>,
    },
}

fn default_k() -> u32 {
    DEFAULT_RRF_K
}

impl Fusion {
    /// Reciprocal rank fusion with [`DEFAULT_RRF_K`] and equal weights.
    #[must_use]
    pub fn rrf() -> Self {
        Self::Rrf {
            k: DEFAULT_RRF_K,
            weights: None,
        }
    }

    pub(crate) fn check(&self, sources: usize) -> Result<()> {
        match self {
            Self::Single if sources > 1 => Err(ItzmaError::InvalidQuery(
                "single fusion takes one source; use Fusion::Rrf for several",
            )),
            Self::Single => Ok(()),
            Self::Rrf { k, weights } => {
                if *k == 0 {
                    return Err(ItzmaError::InvalidQuery("rrf k must be at least 1"));
                }
                if let Some(weights) = weights {
                    if weights.len() != sources {
                        return Err(ItzmaError::InvalidQuery("rrf takes one weight per source"));
                    }
                    if weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
                        return Err(ItzmaError::InvalidQuery(
                            "rrf weights must be finite and above 0",
                        ));
                    }
                }
                Ok(())
            }
        }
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
    /// How well it matched, higher is better: `-distance` for one dense
    /// source, the dot product for one sparse source, the fused score when
    /// the request fused its sources. `None` for the hit of a single lookup
    /// source, whose order is the lookup's.
    pub score: Option<f32>,
    /// One per source that returned the record, in source order.
    pub sources: Vec<SourceMatch>,
    /// The record's attributes, as stored at the snapshot.
    pub attrs: Option<serde_json::Value>,
    /// With [`SearchRequest::geo_distance`], the hit's distance in metres
    /// from its origin; `None` for a hit with no location, never 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_distance_m: Option<f64>,
}

/// What one source said of one record.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SourceMatch {
    /// Which source, by position in [`SearchRequest::sources`].
    pub source: usize,
    /// The source's own value: a distance for a dense source (lower is
    /// closer), a dot product for a sparse one (higher is better), `None` for
    /// a lookup, which has none.
    pub raw: Option<f32>,
    /// The record's place in the source's list, counted from 1.
    pub rank: u32,
}

impl SearchHit {
    /// The hit of one dense (`sparse` false) or sparse source's `hit`, at
    /// `rank`: both engines return the distance, which is the negated score.
    pub(crate) fn of_engine_hit(hit: crate::search::Hit, rank: u32, sparse: bool) -> Self {
        Self {
            id: hit.id,
            score: Some(-hit.distance),
            sources: vec![SourceMatch {
                source: 0,
                raw: Some(if sparse { -hit.distance } else { hit.distance }),
                rank,
            }],
            attrs: hit.attrs,
            geo_distance_m: None,
        }
    }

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
    /// The manifest generation, or zero on an older manifest. Recovery starts at one.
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
    fn a_request_with_no_source_is_refused_and_several_are_checked() {
        let mut none = SearchRequest::dense(vec![1.0, 0.0], 3);
        none.sources.clear();
        assert!(matches!(
            none.check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));

        let two = SearchRequest::dense(vec![1.0, 0.0], 3)
            .source(SourceSpec::Dense(DenseSource::new(vec![0.0, 1.0])));
        assert!(two.check(&schema()).is_ok());
        let wrong_dim = SearchRequest::dense(vec![1.0, 0.0], 3)
            .source(SourceSpec::Dense(DenseSource::new(vec![0.0])));
        assert!(
            wrong_dim.check(&schema()).is_err(),
            "every source is checked"
        );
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
            .trace(TraceLevel::ids())
            .source(SourceSpec::Sparse(
                SparseSource::new(vec![(1, 0.5)]).depth(Some(9)),
            ))
            .fusion(Some(Fusion::Rrf {
                k: 30,
                weights: Some(vec![1.0, 2.0]),
            }));
        let back: SearchRequest =
            serde_json::from_str(&serde_json::to_string(&request).unwrap()).unwrap();
        assert_eq!(back, request);

        let response = SearchResponse {
            hits: vec![SearchHit {
                id: "a".into(),
                score: Some(-0.5),
                sources: vec![SourceMatch {
                    source: 0,
                    raw: Some(0.5),
                    rank: 1,
                }],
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
