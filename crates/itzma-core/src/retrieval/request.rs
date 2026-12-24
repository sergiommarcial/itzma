//! The request `Namespace::search` takes and the response it gives.

use serde::{Deserialize, Serialize};

use super::boost::{BaseScore, Boost, Explanation, MAX_BOOSTS, Pin};
use super::context::{ContextAssembly, MAX_CONTEXT_WINDOW, ParentContext, ParentSource};
use super::cursor::Cursor;
use super::diversity::{Bound, Diversity, Fingerprint, GroupCount};
use super::facet::{FacetResult, FacetSpec};
use super::rerank::{Feature, MAX_RERANK_WINDOW, RerankSpec};
use crate::document::{Schema, SparseVector, validate_id};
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
/// depth: the default [`DepthPolicy`]'s `min`.
pub const DEFAULT_SOURCE_DEPTH_MIN: usize = 20;

/// The default [`DepthPolicy`]'s `factor`: a source returns this many times
/// `top_k` records.
pub const DEFAULT_SOURCE_DEPTH_FACTOR: usize = 2;

/// How many records a source returns for fusion or ranking when it names no
/// `depth` of its own: `max(factor * top_k, min)`.
///
/// The default is `max(2 * top_k, 20)`. On BEIR scifact (5,183 documents,
/// MiniLM embeddings and BM25, top 10) the nDCG@10 of the fused answer was
/// best at depth 10 and 20 and no better deeper, while the cost grew; the
/// factor keeps room for boosts and pins on larger pages (a boost can only
/// promote what a source returned). One dataset says little about another:
/// measure with `examples/hybrid_recall.rs` and set the policy, or a
/// source's own `depth`, to match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DepthPolicy {
    /// Records per hit asked for. At least 1.
    pub factor: usize,
    /// The fewest records a source returns. At least 1.
    pub min: usize,
}

impl Default for DepthPolicy {
    fn default() -> Self {
        Self::new(DEFAULT_SOURCE_DEPTH_FACTOR, DEFAULT_SOURCE_DEPTH_MIN)
    }
}

impl DepthPolicy {
    /// A policy of `max(factor * top_k, min)`.
    #[must_use]
    pub const fn new(factor: usize, min: usize) -> Self {
        Self { factor, min }
    }

    /// The depth for a page of `top_k` hits.
    #[must_use]
    pub fn depth(&self, top_k: usize) -> usize {
        top_k.saturating_mul(self.factor).max(self.min)
    }

    fn check(&self) -> Result<()> {
        if self.factor == 0 || self.min == 0 {
            return Err(ItzmaError::InvalidQuery(
                "a depth policy's factor and min must be at least 1",
            ));
        }
        Ok(())
    }
}

/// How many of its best eligible records a source returns for fusion:
/// `depth`, or the default [`DepthPolicy`]'s `max(2 * top_k, 20)` when a
/// request gives none.
#[must_use]
pub fn source_depth(top_k: usize, depth: Option<usize>) -> usize {
    depth.unwrap_or_else(|| DepthPolicy::default().depth(top_k))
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
    /// Terms added to each candidate's base relevance, in this order
    ///. Boosts reach only the records the sources returned; a
    /// record outside every source's depth cannot be promoted, however close
    /// or fresh. At most [`MAX_BOOSTS`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boosts: Vec<Boost>,
    /// Records to put first when they are eligible, in this order, counted
    /// in `top_k` and exempt from every threshold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pins: Vec<Pin>,
    /// The scale boosts are added to. `None` picks one by the sources:
    /// [`BaseScore::Similarity`] for one cosine source, [`BaseScore::MinMax`]
    /// for one L2, dot or sparse source, [`BaseScore::Rrf`] when fused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<BaseScore>,
    /// Drop a candidate whose base relevance (0 to 1) is below this, before
    /// boosts, so a boost cannot rescue it. Pins are exempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_base: Option<f32>,
    /// Drop a candidate whose final score is below this. Pins are exempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_final: Option<f32>,
    /// Give every hit an [`Explanation`] of its score.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub explain: bool,
    /// Epoch seconds a [`Boost::Freshness`] with no origin measures from.
    /// `None` is the wall clock when the search starts, and the response
    /// says what it was in [`SearchResponse::now`]; pass that back to
    /// repeat the ranking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<i64>,
    /// How deep a source goes when it names no `depth` of its own, for a
    /// fused or scored request (otherwise a source returns `top_k`). `None`
    /// is [`DepthPolicy::default`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_policy: Option<DepthPolicy>,
    /// Cap hits per group, drop duplicate content, order by MMR and extend
    /// the sources when that leaves the page short. Applied after
    /// pins; a pinned record is never dropped by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diversity: Option<Diversity>,
    /// Return, beside the hits, a context built from them: each matched
    /// chunk's neighbours merged into ordered windows, the parent record, a
    /// budget. It never changes which hits are on the page, their
    /// order or their scores, and everything it adds passes the request's
    /// filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assembly: Option<ContextAssembly>,
    /// Where the page starts: the `next` of the previous response, with the
    /// same request. It works only while the namespace is unchanged since
    /// that response; otherwise the search fails with `CursorExpired`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<Cursor>,
    /// Hand the best candidates to a model that reorders them, after boosts
    /// and floors and before pins and diversity. `None` is the order boosts
    /// give.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank: Option<RerankSpec>,
    /// Counts of attribute values to return beside the hits, each stating
    /// what it counts. At most [`MAX_FACETS`](super::MAX_FACETS).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub facets: Vec<FacetSpec>,
    /// How many leading hits a cursor's page drops: the request a cursor
    /// expands to runs `positions + top_k` deep, and the first `positions` hits
    /// were returned already. Set only when a cursor is opened.
    #[serde(skip)]
    pub(crate) skip: usize,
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

    /// A search for the `top_k` records that mention what a bounded walk over
    /// edge records reaches, ranked against the source's vector.
    #[must_use]
    pub fn graph(source: super::graph::GraphSource, top_k: usize) -> Self {
        Self::with_source(SourceSpec::Graph(source), top_k)
    }

    /// A search for the `top_k` eligible records whose `geo_point` `field`
    /// is nearest `origin`.
    #[must_use]
    pub fn geo_nearest(
        field: impl Into<String>,
        origin: crate::geo::GeoPoint,
        top_k: usize,
    ) -> Self {
        Self::with_source(
            SourceSpec::GeoNearest(GeoNearestSource::new(field, origin)),
            top_k,
        )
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
            boosts: Vec::new(),
            pins: Vec::new(),
            base: None,
            min_base: None,
            min_final: None,
            explain: false,
            now: None,
            depth_policy: None,
            diversity: None,
            assembly: None,
            cursor: None,
            rerank: None,
            facets: Vec::new(),
            skip: 0,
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
        self.sources.len() > 1 || matches!(self.fusion, Some(Fusion::Rrf { .. } | Fusion::BestRank))
    }

    /// Put each source's label on the matches the sources made. Done once, on
    /// the finished response, so no engine or ranking stage handles labels.
    pub(crate) fn stamp_labels(&self, response: &mut SearchResponse) {
        let label_of = |at: usize| {
            self.sources
                .get(at)
                .and_then(SourceSpec::label)
                .map(str::to_owned)
        };
        let field_of = |at: usize| match self.sources.get(at) {
            Some(SourceSpec::Named(named)) => Some(named.field.clone()),
            Some(SourceSpec::Similar(similar)) => similar.field.clone(),
            _ => None,
        };
        if let Some(trace) = &mut response.trace {
            for source in &mut trace.sources {
                source.label = label_of(source.request_source);
                source.field = field_of(source.request_source);
            }
        }
        if self.sources.iter().all(|source| source.label().is_none()) {
            return;
        }
        for hit in &mut response.hits {
            for found in &mut hit.sources {
                found.label = label_of(found.source);
            }
        }
    }

    /// How many records source `at` returns: its own `depth`, or the default
    /// depth, when the answer is fused or scored and so needs candidates
    /// beyond the page; otherwise `top_k`.
    pub(crate) fn depth_of(&self, at: usize) -> usize {
        if self.fused() || self.scored() || self.is_diverse() {
            self.sources[at]
                .depth()
                .unwrap_or_else(|| self.depth_policy.unwrap_or_default().depth(self.top_k))
        } else {
            self.top_k
        }
    }

    /// How many records source `at` returns in expansion round `round`
    ///: its depth doubled each round, never past
    /// `Expansion::max_candidates` and never below the depth it started at.
    pub(crate) fn depth_in_round(&self, at: usize, round: u32) -> usize {
        let mut depth = self.depth_of(at);
        let cap = self
            .diversity
            .as_ref()
            .map_or(depth, |d| d.expansion.max_candidates.max(depth));
        for _ in 0..round {
            depth = depth.saturating_mul(2).min(cap);
        }
        depth
    }

    /// This request with every source asking for its depth in `round`; the
    /// request itself in round 0.
    pub(crate) fn at_round(&self, round: u32) -> std::borrow::Cow<'_, Self> {
        if round == 0 {
            return std::borrow::Cow::Borrowed(self);
        }
        let mut deeper = self.clone();
        for at in 0..deeper.sources.len() {
            let depth = Some(self.depth_in_round(at, round));
            match &mut deeper.sources[at] {
                SourceSpec::Dense(source) => source.depth = depth,
                SourceSpec::Sparse(source) => source.depth = depth,
                SourceSpec::Lookup(source) => source.depth = depth,
                SourceSpec::Named(source) => source.depth = depth,
                SourceSpec::Similar(source) => source.depth = depth,
                SourceSpec::GeoNearest(source) => source.depth = depth,
                SourceSpec::Graph(source) => source.depth = depth,
            }
        }
        std::borrow::Cow::Owned(deeper)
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

    /// Add a boost to [`boosts`](Self::boosts).
    #[must_use]
    pub fn boost(mut self, boost: Boost) -> Self {
        self.boosts.push(boost);
        self
    }

    /// Add a pin to [`pins`](Self::pins).
    #[must_use]
    pub fn pin(mut self, pin: Pin) -> Self {
        self.pins.push(pin);
        self
    }

    /// Set [`base`](Self::base).
    #[must_use]
    pub fn base(mut self, base: Option<BaseScore>) -> Self {
        self.base = base;
        self
    }

    /// Set [`min_base`](Self::min_base).
    #[must_use]
    pub fn min_base(mut self, min_base: Option<f32>) -> Self {
        self.min_base = min_base;
        self
    }

    /// Set [`min_final`](Self::min_final).
    #[must_use]
    pub fn min_final(mut self, min_final: Option<f32>) -> Self {
        self.min_final = min_final;
        self
    }

    /// Set [`explain`](Self::explain).
    #[must_use]
    pub fn explain(mut self, explain: bool) -> Self {
        self.explain = explain;
        self
    }

    /// Set [`depth_policy`](Self::depth_policy).
    #[must_use]
    pub fn depth_policy(mut self, depth_policy: Option<DepthPolicy>) -> Self {
        self.depth_policy = depth_policy;
        self
    }

    /// Set [`diversity`](Self::diversity).
    #[must_use]
    pub fn diversity(mut self, diversity: Option<Diversity>) -> Self {
        self.diversity = diversity;
        self
    }

    /// Set [`rerank`](Self::rerank).
    #[must_use]
    pub fn rerank(mut self, rerank: Option<RerankSpec>) -> Self {
        self.rerank = rerank;
        self
    }

    /// Rerank with `spec`: [`rerank`](Self::rerank) set to `Some(spec)`.
    #[must_use]
    pub fn rerank_with(self, spec: RerankSpec) -> Self {
        self.rerank(Some(spec))
    }

    /// Set [`assembly`](Self::assembly).
    #[must_use]
    pub fn assembly(mut self, assembly: Option<ContextAssembly>) -> Self {
        self.assembly = assembly;
        self
    }

    /// Set [`facets`](Self::facets).
    #[must_use]
    pub fn facets(mut self, facets: Vec<FacetSpec>) -> Self {
        self.facets = facets;
        self
    }

    /// Set [`cursor`](Self::cursor).
    #[must_use]
    pub fn cursor(mut self, cursor: Option<Cursor>) -> Self {
        self.cursor = cursor;
        self
    }

    /// Set [`now`](Self::now).
    #[must_use]
    pub fn now(mut self, now: Option<i64>) -> Self {
        self.now = now;
        self
    }

    /// Whether scores are put on a base scale and boosted: any boost, a
    /// named `base`, `min_base` or `min_final`. Then `score` is the final
    /// score; otherwise it keeps the plain meaning.
    pub(crate) fn scored(&self) -> bool {
        !self.boosts.is_empty()
            || self.base.is_some()
            || self.min_base.is_some()
            || self.min_final.is_some()
            // A model needs the base relevance and the boosts' terms, and
            // its score replaces the final one.
            || self.rerank.is_some()
    }

    /// Whether the page is kept diverse, and so needs candidates
    /// past the page.
    pub(crate) fn is_diverse(&self) -> bool {
        self.diversity.is_some()
    }

    /// Whether the answer goes through the ranking stages: scored, or any
    /// pin, explanation or source threshold, or a context to assemble from
    /// the page (which needs the attempt's one manifest and tail; it adds no
    /// scoring).
    pub(crate) fn ranked(&self) -> bool {
        self.scored()
            || self.is_diverse()
            || self.assembly.is_some()
            || self.rerank.is_some()
            || !self.facets.is_empty()
            || !self.pins.is_empty()
            || self.explain
            || self
                .sources
                .iter()
                .any(|source| source.max_bytes().is_some())
            // A named source answers through the ranked path: its engine
            // runs per request source, beside the default vector's.
            || self
                .sources
                .iter()
                .any(|source| matches!(
                    source,
                    SourceSpec::Named(_)
                        | SourceSpec::Similar(_)
                        | SourceSpec::GeoNearest(_)
                        | SourceSpec::Graph(_)
                ))
            || self.sources.iter().any(|source| match source {
                SourceSpec::Dense(dense) => dense.max_distance.is_some(),
                SourceSpec::Sparse(sparse) => sparse.min_score.is_some(),
                SourceSpec::Named(named) => named.max_distance.is_some(),
                SourceSpec::Similar(similar) => similar.max_distance.is_some(),
                SourceSpec::Graph(graph) => graph.max_distance.is_some(),
                SourceSpec::Lookup(_) | SourceSpec::GeoNearest(_) => false,
            })
    }

    /// The position of the source the graph source at `at` takes its seeds
    /// from, if it does.
    pub(crate) fn waits_on(&self, at: usize) -> Option<usize> {
        match self.sources.get(at)? {
            SourceSpec::Graph(graph) => graph.seeds.depends_on(),
            _ => None,
        }
    }

    /// A graph source whose seeds come from another source needs that source
    /// to exist and to be a plain one: a graph source cannot wait for another.
    fn check_seed_sources(&self) -> Result<()> {
        for (at, source) in self.sources.iter().enumerate() {
            let SourceSpec::Graph(graph) = source else {
                continue;
            };
            let Some(from) = graph.seeds.depends_on() else {
                continue;
            };
            if from == at || from >= self.sources.len() {
                return Err(ItzmaError::InvalidQuery(
                    "a graph source's seeds come from another source of the request",
                ));
            }
            if matches!(self.sources[from], SourceSpec::Graph(_)) {
                return Err(ItzmaError::InvalidQuery(
                    "a graph source's seeds cannot come from a graph source",
                ));
            }
        }
        Ok(())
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
        check_labels(&self.sources)?;
        self.check_seed_sources()?;
        for source in &self.sources {
            check_max_bytes(source.max_bytes())?;
            if self.exhaustive && source.max_bytes().is_some() {
                return Err(ItzmaError::InvalidQuery(
                    "an exhaustive search is the reference and takes no max_bytes",
                ));
            }
            match source {
                SourceSpec::Dense(dense) => {
                    schema.validate(&dense.vector)?;
                    dense.validate()?;
                    check_depth(dense.depth)?;
                    check_threshold(dense.max_distance)?;
                }
                SourceSpec::Sparse(sparse) => {
                    sparse_query::validate(&sparse.vector, self.top_k)?;
                    check_depth(sparse.depth)?;
                    check_threshold(sparse.min_score)?;
                }
                SourceSpec::Named(named) => {
                    schema.validate_field(&named.field, &named.vector)?;
                    named.validate()?;
                    check_depth(named.depth)?;
                    check_threshold(named.max_distance)?;
                    if self.exhaustive {
                        return Err(ItzmaError::InvalidQuery(
                            "an exhaustive search of a named vector source is not built yet",
                        ));
                    }
                }
                SourceSpec::Similar(similar) => {
                    similar.check(schema)?;
                    check_depth(similar.depth)?;
                    check_threshold(similar.max_distance)?;
                    if self.exhaustive {
                        return Err(ItzmaError::InvalidQuery(
                            "an exhaustive search of a similar source is not built yet",
                        ));
                    }
                }
                SourceSpec::GeoNearest(nearest) => {
                    nearest.check(schema)?;
                    check_depth(nearest.depth)?;
                }
                SourceSpec::Graph(graph) => {
                    if self
                        .sources
                        .iter()
                        .filter(|s| matches!(s, SourceSpec::Graph(_)))
                        .count()
                        > 1
                    {
                        return Err(ItzmaError::InvalidQuery(
                            "a request has at most one graph source",
                        ));
                    }
                    graph.check()?;
                    graph.check_schemas(&schema.attrs)?;
                    schema.validate(&graph.vector)?;
                    check_depth(graph.depth)?;
                    check_threshold(graph.max_distance)?;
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
            expect_geo(schema, &geo.field)?;
            valid_point(geo.origin, "geo distance: the origin is not a valid point")?;
        }
        if let Some(policy) = &self.depth_policy {
            policy.check()?;
        }
        self.check_ranking(schema)?;
        self.check_diversity(schema)?;
        self.check_assembly(schema)?;
        self.check_navigation(schema)?;
        self.check_rerank(schema)?;
        if let TraceLevel::Ids { max_per_stage: 0 } = self.trace {
            return Err(ItzmaError::InvalidQuery("max_per_stage must be at least 1"));
        }
        predicate::check_filter(schema, &self.filter)
    }
}

impl SearchRequest {
    /// The cursor and the facets, before any read.
    fn check_navigation(&self, schema: &Schema) -> Result<()> {
        if let Some(cursor) = &self.cursor {
            if cursor.as_str().len() > super::cursor::MAX_CURSOR_BYTES {
                return Err(ItzmaError::InvalidQuery("the cursor is too long"));
            }
        }
        if self.facets.len() > super::MAX_FACETS {
            return Err(ItzmaError::InvalidQuery("search takes at most 8 facets"));
        }
        for facet in &self.facets {
            if facet.limit == 0 || facet.limit > super::MAX_FACET_LIMIT {
                return Err(ItzmaError::InvalidQuery("a facet limit must be 1 to 1,000"));
            }
            let ty = schema
                .attrs
                .get(&facet.field)
                .ok_or_else(|| ItzmaError::UnknownAttr {
                    field: facet.field.clone(),
                })?;
            if ty == crate::attrs::AttrType::GeoPoint {
                return Err(ItzmaError::InvalidQuery(
                    "a geo point cannot be counted as a facet",
                ));
            }
            if let Some(ranges) = &facet.ranges {
                if !matches!(
                    ty,
                    crate::attrs::AttrType::Number | crate::attrs::AttrType::NumberSet
                ) {
                    return Err(ItzmaError::InvalidQuery(
                        "ranges apply to a number or set<number> facet",
                    ));
                }
                if ranges.is_empty()
                    || ranges.iter().any(|edge| !edge.is_finite())
                    || ranges.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err(ItzmaError::InvalidQuery(
                        "facet ranges must be finite, ascending and not empty",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Whether any facet counts every eligible record, which reads the
    /// namespace and not just the sources' answers.
    pub(crate) fn has_eligible_facets(&self) -> bool {
        self.facets
            .iter()
            .any(|facet| facet.scope == super::FacetScope::Eligible)
    }

    /// Boosts, pins, the base and the floors, before any read.
    fn check_ranking(&self, schema: &Schema) -> Result<()> {
        if self.boosts.len() > MAX_BOOSTS {
            return Err(ItzmaError::InvalidQuery("search takes at most 16 boosts"));
        }
        for boost in &self.boosts {
            check_boost(boost, schema)?;
        }
        match self.base {
            Some(BaseScore::Similarity)
                if self.fused()
                    || !matches!(self.sources.as_slice(), [SourceSpec::Dense(_)])
                    || schema.metric != crate::Metric::Cosine =>
            {
                return Err(ItzmaError::InvalidQuery(
                    "similarity needs one dense source on a cosine namespace, not fused",
                ));
            }
            Some(BaseScore::Rrf)
                if !self.fused() && !matches!(self.sources.as_slice(), [SourceSpec::Lookup(_)]) =>
            {
                return Err(ItzmaError::InvalidQuery(
                    "an rrf base needs several sources or reciprocal rank fusion",
                ));
            }
            _ => {}
        }
        if [self.min_base, self.min_final]
            .into_iter()
            .flatten()
            .any(|floor| !floor.is_finite())
        {
            return Err(ItzmaError::InvalidQuery(
                "min_base and min_final must be finite",
            ));
        }
        let mut pinned = 0usize;
        for pin in &self.pins {
            match pin {
                Pin::Ids(ids) => {
                    let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
                    super::get::check_ids(&ids)?;
                    pinned += ids.len();
                }
                Pin::Lookup { field, values } => {
                    let values: Vec<&str> = values.iter().map(String::as_str).collect();
                    super::get::check_lookup(&schema.attrs, field, &values)?;
                    pinned += values.len();
                }
            }
        }
        if pinned > super::get::MAX_GET_IDS {
            return Err(ItzmaError::InvalidQuery(
                "pins name at most 1,000 ids and values in all",
            ));
        }
        Ok(())
    }
}

impl SearchRequest {
    /// The reranker, its window and the features it asks for,
    /// before any read: a model is never fed a column the request cannot fill.
    fn check_rerank(&self, schema: &Schema) -> Result<()> {
        let Some(spec) = &self.rerank else {
            return Ok(());
        };
        let Some(model) = spec.handle() else {
            return Err(ItzmaError::InvalidQuery(
                "a reranker needs a model (RerankSpec::with_model)",
            ));
        };
        if spec.window == 0 || spec.window > MAX_RERANK_WINDOW {
            return Err(ItzmaError::InvalidQuery(
                "a rerank window is 1 to 1,000 candidates",
            ));
        }
        if spec.window < self.top_k {
            return Err(ItzmaError::InvalidQuery(
                "a rerank window must hold at least the page (top_k)",
            ));
        }
        if !spec.attrs.is_empty() {
            if schema.attrs.is_free_form() {
                return Err(ItzmaError::InvalidQuery(
                    "this namespace has no attribute schema, so there are no fields to hand a reranker",
                ));
            }
            for field in &spec.attrs {
                if schema.attrs.get(field).is_none() {
                    return Err(ItzmaError::UnknownAttr {
                        field: field.clone(),
                    });
                }
            }
        }
        let features = model.features();
        for (at, feature) in features.iter().enumerate() {
            if features[..at].contains(feature) {
                return Err(ItzmaError::InvalidQuery(
                    "a reranker declares each feature once",
                ));
            }
            self.check_feature(feature, schema)?;
        }
        Ok(())
    }

    fn check_feature(&self, feature: &Feature, schema: &Schema) -> Result<()> {
        match feature {
            Feature::SourceRaw(at) | Feature::SourceRank(at) => {
                if *at >= self.sources.len() {
                    return Err(ItzmaError::InvalidQuery(
                        "a source feature names a source the request does not have",
                    ));
                }
            }
            Feature::FusedScore => {
                if !self.fused() {
                    return Err(ItzmaError::InvalidQuery(
                        "fused_score needs a fused request (several sources or a fusion)",
                    ));
                }
            }
            Feature::BaseRelevance => {}
            Feature::BoostContribution(label) => {
                let named = self
                    .boosts
                    .iter()
                    .filter(|boost| boost.label() == Some(label.as_str()))
                    .count();
                if named != 1 {
                    return Err(ItzmaError::InvalidQuery(
                        "a boost feature must name exactly one labelled boost of the request",
                    ));
                }
            }
            Feature::GeoDistance => {
                if self.geo_distance.is_none() {
                    return Err(ItzmaError::InvalidQuery(
                        "geo_distance needs the request's geo_distance origin",
                    ));
                }
            }
            Feature::Attr(field) => {
                let ty = schema
                    .attrs
                    .get(field)
                    .ok_or_else(|| ItzmaError::UnknownAttr {
                        field: field.clone(),
                    })?;
                if !matches!(
                    ty,
                    crate::attrs::AttrType::Number | crate::attrs::AttrType::Bool
                ) {
                    return Err(ItzmaError::AttrTypeMismatch {
                        field: field.clone(),
                        expected: "number or bool",
                        found: ty.name(),
                    });
                }
            }
        }
        Ok(())
    }

    /// The context assembly's fields, before any read.
    fn check_assembly(&self, schema: &Schema) -> Result<()> {
        let Some(assembly) = &self.assembly else {
            return Ok(());
        };
        if assembly.window > MAX_CONTEXT_WINDOW {
            return Err(ItzmaError::InvalidQuery(
                "a context window is at most 32 chunks on each side",
            ));
        }
        if let Some(units) = assembly
            .budget
            .as_ref()
            .and_then(|budget| budget.max_units.as_ref())
        {
            expect_type(schema, &units.field, crate::attrs::AttrType::Number)?;
        }
        crate::scan::check_projection(&assembly.hydrate.attrs, &schema.attrs)?;
        if assembly.parents == ParentSource::Namespace {
            let Some(handle) = &assembly.parent_namespace else {
                return Err(ItzmaError::InvalidQuery(
                    "parents from another namespace need a handle (ContextAssembly::parents_in)",
                ));
            };
            // The filter is evaluated on the parent records too, so it must
            // mean something against their schema.
            predicate::check_filter(handle.0.schema(), &self.filter)?;
            crate::scan::check_projection(&assembly.hydrate.attrs, &handle.0.schema().attrs)?;
        }
        Ok(())
    }

    /// The diversity stage's fields, before any read.
    fn check_diversity(&self, schema: &Schema) -> Result<()> {
        let Some(diversity) = &self.diversity else {
            return Ok(());
        };
        if let Some(group) = &diversity.group_by {
            if group.cap == 0 {
                return Err(ItzmaError::InvalidQuery("a group cap must be at least 1"));
            }
            let ty = schema
                .attrs
                .get(&group.field)
                .ok_or_else(|| ItzmaError::UnknownAttr {
                    field: group.field.clone(),
                })?;
            if !matches!(
                ty,
                crate::attrs::AttrType::Text
                    | crate::attrs::AttrType::Number
                    | crate::attrs::AttrType::Bool
            ) {
                return Err(ItzmaError::InvalidQuery(
                    "a group field must be a string, number or bool attribute",
                ));
            }
        }
        match &diversity.fingerprint {
            Some(Fingerprint::Field(field)) => {
                expect_type(schema, field, crate::attrs::AttrType::Text)?;
            }
            Some(Fingerprint::NearDuplicate { .. }) if schema.metric == crate::Metric::Dot => {
                return Err(ItzmaError::InvalidQuery(
                    "near-duplicate vectors are not defined on a dot-product namespace",
                ));
            }
            Some(Fingerprint::NearDuplicate { max_distance })
                if !max_distance.is_finite() || *max_distance < 0.0 =>
            {
                return Err(ItzmaError::InvalidQuery(
                    "a near-duplicate distance must be finite and not negative",
                ));
            }
            _ => {}
        }
        if diversity
            .mmr
            .and_then(|mmr| mmr.lambda)
            .is_some_and(|lambda| !(0.0..=1.0).contains(&lambda))
        {
            return Err(ItzmaError::InvalidQuery("lambda must be in 0 to 1"));
        }
        if diversity.expansion.max_candidates < self.top_k {
            return Err(ItzmaError::InvalidQuery(
                "max_candidates must be at least top_k",
            ));
        }
        Ok(())
    }
}

fn check_boost(boost: &Boost, schema: &Schema) -> Result<()> {
    let finite = |weight: f32| {
        weight
            .is_finite()
            .then_some(())
            .ok_or(ItzmaError::InvalidQuery("a boost's weight must be finite"))
    };
    let positive = |value: f64, what: &'static str| {
        (value.is_finite() && value > 0.0)
            .then_some(())
            .ok_or(ItzmaError::InvalidQuery(what))
    };
    match boost {
        Boost::Match {
            predicate, weight, ..
        } => {
            finite(*weight)?;
            predicate::check_predicate(schema, predicate)
        }
        Boost::Freshness {
            field,
            half_life_secs,
            weight,
            ..
        } => {
            finite(*weight)?;
            positive(
                *half_life_secs,
                "a freshness half life must be finite and above 0",
            )?;
            expect_type(schema, field, crate::attrs::AttrType::Number)
        }
        Boost::Proximity {
            field,
            origin,
            scale_m,
            weight,
            ..
        } => {
            finite(*weight)?;
            positive(*scale_m, "a proximity scale must be finite and above 0")?;
            expect_geo(schema, field)?;
            valid_point(*origin, "proximity: the origin is not a valid point")
        }
    }
}

fn expect_geo(schema: &Schema, field: &str) -> Result<()> {
    expect_type(schema, field, crate::attrs::AttrType::GeoPoint)
}

fn expect_type(schema: &Schema, field: &str, want: crate::attrs::AttrType) -> Result<()> {
    let ty = schema
        .attrs
        .get(field)
        .ok_or_else(|| ItzmaError::UnknownAttr {
            field: field.to_owned(),
        })?;
    if ty != want {
        return Err(ItzmaError::AttrTypeMismatch {
            field: field.to_owned(),
            expected: want.name(),
            found: ty.name(),
        });
    }
    Ok(())
}

fn valid_point(point: crate::geo::GeoPoint, what: &'static str) -> Result<()> {
    crate::geo::GeoPoint::new(point.lat, point.lon)
        .map(|_| ())
        .map_err(|_| ItzmaError::InvalidQuery(what))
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
    /// Nearest vectors of a named vector field, through each
    /// segment's index over that field where it has one. A record without a
    /// vector for the field is never a candidate of this source.
    Named(NamedSource),
    /// Records like one already stored: the seed's own vector, read at the
    /// request's snapshot, searched as a dense or named source with the seed
    /// left out.
    Similar(SimilarSource),
    /// The eligible records nearest to a point on the globe, by great-circle
    /// distance, exact. Block statistics of a format 3 segment skip what
    /// cannot beat the best found so far.
    GeoNearest(GeoNearestSource),
    /// Records that mention what a bounded walk over edge records reaches,
    /// ranked like a dense source.
    Graph(super::graph::GraphSource),
}

impl SourceSpec {
    /// Whether the last record of `list` is already beyond this source's own
    /// threshold, so no record deeper down can pass it: a dense list runs
    /// from near to far, a sparse one from high to low.
    pub(crate) fn past_threshold(&self, list: &super::fuse::SourceList) -> bool {
        let last = list.hits.last().and_then(|hit| hit.raw);
        match (self, last) {
            (Self::Dense(dense), Some(raw)) => dense.max_distance.is_some_and(|max| raw > max),
            (Self::Named(named), Some(raw)) => named.max_distance.is_some_and(|max| raw > max),
            (Self::Similar(similar), Some(raw)) => {
                similar.max_distance.is_some_and(|max| raw > max)
            }
            (Self::Graph(graph), Some(raw)) => graph.max_distance.is_some_and(|max| raw > max),
            (Self::Sparse(sparse), Some(raw)) => sparse.min_score.is_some_and(|min| raw < min),
            _ => false,
        }
    }

    /// The source's label, if it has one.
    pub(crate) fn label(&self) -> Option<&str> {
        match self {
            Self::Dense(dense) => dense.label.as_deref(),
            Self::Sparse(sparse) => sparse.label.as_deref(),
            Self::Lookup(lookup) => lookup.label.as_deref(),
            Self::Named(named) => named.label.as_deref(),
            Self::Similar(similar) => similar.label.as_deref(),
            Self::GeoNearest(nearest) => nearest.label.as_deref(),
            Self::Graph(graph) => graph.label.as_deref(),
        }
    }

    /// The source's byte cap, if it has one (a lookup reads no vectors and
    /// has none).
    pub(crate) fn max_bytes(&self) -> Option<u64> {
        match self {
            Self::Dense(dense) => dense.max_bytes,
            Self::Sparse(sparse) => sparse.max_bytes,
            Self::Named(named) => named.max_bytes,
            Self::Similar(similar) => similar.max_bytes,
            Self::Graph(graph) => graph.max_bytes,
            Self::Lookup(_) | Self::GeoNearest(_) => None,
        }
    }

    /// The source's own `depth`, if it has one.
    pub(crate) fn depth(&self) -> Option<usize> {
        match self {
            Self::Dense(dense) => dense.depth,
            Self::Sparse(sparse) => sparse.depth,
            Self::Lookup(lookup) => lookup.depth,
            Self::Named(named) => named.depth,
            Self::Similar(similar) => similar.depth,
            Self::GeoNearest(nearest) => nearest.depth,
            Self::Graph(graph) => graph.depth,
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
    /// A name for the source; see [`DenseSource::label`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl LookupSource {
    /// A source for `values` of `field`.
    #[must_use]
    pub fn new(field: impl Into<String>, values: &[&str]) -> Self {
        Self {
            field: field.into(),
            values: values.iter().map(|v| (*v).to_owned()).collect(),
            depth: None,
            label: None,
        }
    }

    /// Set [`label`](Self::label).
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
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
    /// `None` is the request's [`DepthPolicy`]. Used only under
    /// [`Fusion::Rrf`]; at least 1.
    #[serde(default)]
    pub depth: Option<usize>,
    /// Drop a match whose distance is above this, before fusion.
    /// In the metric's own units; equal passes. Finite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f32>,
    /// A name for the source, carried into every [`SourceMatch`] it makes, so
    /// provenance reads "question" and "hyde" rather than 0 and 1. At most
    /// 64 bytes, no control characters, unique in the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// A cap on the bytes this source reads within the request's budget. A
    /// source that reaches it stops where it is and answers with what it has,
    /// and is named in [`SearchResponse::truncated_sources`]; unlike the
    /// request's budget, which still fails. At least 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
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
            max_distance: None,
            label: None,
            max_bytes: None,
        }
    }

    /// Set [`label`](Self::label).
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Set [`max_bytes`](Self::max_bytes).
    #[must_use]
    pub fn max_bytes(mut self, max_bytes: Option<u64>) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Set [`max_distance`](Self::max_distance).
    #[must_use]
    pub fn max_distance(mut self, max_distance: Option<f32>) -> Self {
        self.max_distance = max_distance;
        self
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

/// A candidate source over a named vector field: the query vector
/// and how hard the field's indexes work, with the meanings and defaults of
/// [`DenseSource`]. The vector has the field's dimension, and the field's
/// metric ranks it, whatever the default vector's are.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NamedSource {
    /// The field the schema declared.
    pub field: String,
    /// The query vector, of the field's dimension.
    pub vector: Vec<f32>,
    /// As [`DenseSource::rerank`].
    #[serde(default = "default_rerank")]
    pub rerank: Option<usize>,
    /// As [`DenseSource::nprobe`].
    #[serde(default)]
    pub nprobe: Option<usize>,
    /// As [`DenseSource::exact`].
    #[serde(default)]
    pub exact: bool,
    /// As [`DenseSource::depth`].
    #[serde(default)]
    pub depth: Option<usize>,
    /// As [`DenseSource::max_distance`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f32>,
    /// As [`DenseSource::label`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// As [`DenseSource::max_bytes`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
}

impl NamedSource {
    /// A source for `vector` over `field` with the default options.
    #[must_use]
    pub fn new(field: impl Into<String>, vector: Vec<f32>) -> Self {
        Self {
            field: field.into(),
            vector,
            rerank: default_rerank(),
            nprobe: None,
            exact: false,
            depth: None,
            max_distance: None,
            label: None,
            max_bytes: None,
        }
    }

    /// Set [`label`](Self::label).
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Set [`max_bytes`](Self::max_bytes).
    #[must_use]
    pub fn max_bytes(mut self, max_bytes: Option<u64>) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Set [`max_distance`](Self::max_distance).
    #[must_use]
    pub fn max_distance(mut self, max_distance: Option<f32>) -> Self {
        self.max_distance = max_distance;
        self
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

/// A similar-items source: the records nearest to one already stored, found
/// by reading the seed's vector at the request's snapshot and ranking it like
/// a [`DenseSource`] (or a [`NamedSource`] when `field` is set). The seed
/// itself is never returned. A seed that is missing, fails the request's
/// filter or has no vector for the field gives an empty source, and the trace
/// says so.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SimilarSource {
    /// The seed record's id.
    pub id: String,
    /// The named vector field to compare by; `None` is the default vector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    /// As [`DenseSource::rerank`].
    #[serde(default = "default_rerank")]
    pub rerank: Option<usize>,
    /// As [`DenseSource::nprobe`].
    #[serde(default)]
    pub nprobe: Option<usize>,
    /// As [`DenseSource::exact`].
    #[serde(default)]
    pub exact: bool,
    /// As [`DenseSource::depth`].
    #[serde(default)]
    pub depth: Option<usize>,
    /// As [`DenseSource::max_distance`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f32>,
    /// As [`DenseSource::label`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// As [`DenseSource::max_bytes`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
}

impl SimilarSource {
    /// A source of the records like `id`, by the default vector.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            field: None,
            rerank: default_rerank(),
            nprobe: None,
            exact: false,
            depth: None,
            max_distance: None,
            label: None,
            max_bytes: None,
        }
    }

    /// Compare by the named vector field `field`.
    #[must_use]
    pub fn field(mut self, field: impl Into<String>) -> Self {
        self.field = Some(field.into());
        self
    }

    /// Set [`label`](Self::label).
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Set [`max_bytes`](Self::max_bytes).
    #[must_use]
    pub fn max_bytes(mut self, max_bytes: Option<u64>) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Set [`max_distance`](Self::max_distance).
    #[must_use]
    pub fn max_distance(mut self, max_distance: Option<f32>) -> Self {
        self.max_distance = max_distance;
        self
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

    fn check(&self, schema: &Schema) -> Result<()> {
        validate_id(&self.id)?;
        if let Some(field) = &self.field {
            if !schema.vector_fields.contains_key(field) {
                return Err(ItzmaError::InvalidVector("unknown named vector field"));
            }
        }
        if self.rerank == Some(0) {
            return Err(ItzmaError::InvalidQuery("rerank must be at least 1"));
        }
        if self.nprobe == Some(0) {
            return Err(ItzmaError::InvalidQuery("nprobe must be at least 1"));
        }
        Ok(())
    }
}

/// A nearest-first geo source: the eligible records whose
/// `geo_point` field `field` is nearest to `origin`, in metres, ties by id.
/// A record without a valid point is never a candidate. There is no
/// threshold; a radius is the `GeoRadius` filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GeoNearestSource {
    /// The `geo_point` field.
    pub field: String,
    /// The point distances are measured from.
    pub origin: crate::geo::GeoPoint,
    /// How many of its nearest eligible records the source returns for
    /// fusion; see [`DenseSource::depth`].
    #[serde(default)]
    pub depth: Option<usize>,
    /// A name for the source; see [`DenseSource::label`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl GeoNearestSource {
    /// A source of the records nearest to `origin` by `field`.
    #[must_use]
    pub fn new(field: impl Into<String>, origin: crate::geo::GeoPoint) -> Self {
        Self {
            field: field.into(),
            origin,
            depth: None,
            label: None,
        }
    }

    /// Set [`depth`](Self::depth).
    #[must_use]
    pub fn depth(mut self, depth: Option<usize>) -> Self {
        self.depth = depth;
        self
    }

    /// Set [`label`](Self::label).
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    fn check(&self, schema: &Schema) -> Result<()> {
        expect_geo(schema, &self.field)?;
        valid_point(self.origin, "geo nearest: the origin is not a valid point")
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
    /// Drop a match whose dot product is below this, before fusion
    ///. Equal passes. Finite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_score: Option<f32>,
    /// A name for the source; see [`DenseSource::label`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// A cap on the bytes the source reads; see [`DenseSource::max_bytes`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
}

impl SparseSource {
    /// A source for `vector`.
    #[must_use]
    pub fn new(vector: SparseVector) -> Self {
        Self {
            vector,
            depth: None,
            min_score: None,
            label: None,
            max_bytes: None,
        }
    }

    /// Set [`label`](Self::label).
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Set [`max_bytes`](Self::max_bytes).
    #[must_use]
    pub fn max_bytes(mut self, max_bytes: Option<u64>) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Set [`min_score`](Self::min_score).
    #[must_use]
    pub fn min_score(mut self, min_score: Option<f32>) -> Self {
        self.min_score = min_score;
        self
    }

    /// Set [`depth`](Self::depth).
    #[must_use]
    pub fn depth(mut self, depth: Option<usize>) -> Self {
        self.depth = depth;
        self
    }
}

/// The longest label, in bytes.
pub const MAX_LABEL_BYTES: usize = 64;

fn check_max_bytes(max_bytes: Option<u64>) -> Result<()> {
    if max_bytes == Some(0) {
        return Err(ItzmaError::InvalidQuery(
            "a source's max_bytes must be at least 1",
        ));
    }
    Ok(())
}

/// Labels are short, printable and unique, so provenance names one source.
fn check_labels(sources: &[SourceSpec]) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    for label in sources.iter().filter_map(SourceSpec::label) {
        if label.is_empty() || label.len() > MAX_LABEL_BYTES || label.chars().any(char::is_control)
        {
            return Err(ItzmaError::InvalidQuery(
                "a source label is 1 to 64 bytes with no control characters",
            ));
        }
        if !seen.insert(label) {
            return Err(ItzmaError::InvalidQuery("source labels must be unique"));
        }
    }
    Ok(())
}

fn check_threshold(threshold: Option<f32>) -> Result<()> {
    if threshold.is_some_and(|t| !t.is_finite()) {
        return Err(ItzmaError::InvalidQuery("a threshold must be finite"));
    }
    Ok(())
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
    /// A record's rank is its best rank in any source, and its score is the
    /// reciprocal of that rank. Ties go to the record more sources returned,
    /// then to the smaller id. Suits several phrasings of one question
    /// better than summing, which rewards a record for being found twice.
    BestRank,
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
            Self::Single | Self::BestRank => Ok(()),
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
                    if !weights.iter().sum::<f64>().is_finite() {
                        return Err(ItzmaError::InvalidQuery(
                            "rrf weights must not sum past the largest number",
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
    /// The epoch seconds a freshness boost with no origin measured from,
    /// when the request had one; pass it as [`SearchRequest::now`] to
    /// repeat the ranking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<i64>,
    /// With [`SearchRequest::diversity`] capping a group, how many candidates
    /// each returned group had in the window the sources gave. A window
    /// count, not a count over the collection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_counts: Vec<GroupCount>,
    /// Set when expansion stopped on a bound with the page still short, so a
    /// short page is not mistaken for "no more eligible records".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<Bound>,
    /// How many rounds of expansion ran. Each doubled every source's depth,
    /// never past `Expansion::max_candidates`, so a source's final depth is
    /// its first depth doubled this many times, capped there.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub rounds: u32,
    /// With [`SearchRequest::assembly`], what was built around the hits: one
    /// entry per parent, by the best rank among its hits.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context: Vec<ParentContext>,
    /// With parents read from another namespace, the state of that
    /// namespace the parent records came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_snapshot: Option<Snapshot>,
    /// With a graph source, the state of the edges namespace its walk read. A
    /// request with several graph sources reports the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_snapshot: Option<Snapshot>,
    /// The positions (ascending) of the sources that stopped at their
    /// [`max_bytes`](DenseSource::max_bytes) and answered with what they had.
    /// A short or different answer from such a source is not an error, so
    /// callers must read this.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub truncated_sources: Vec<usize>,
    /// The cursor of the next page, set when this page is full and the
    /// request has a `top_k`. Pass it back with the same request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<Cursor>,
    /// The requested facets' counts, in request order, each stating what it
    /// counted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub facets: Vec<FacetResult>,
    /// What the rerank stage did, when the request has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank: Option<super::rerank::RerankReport>,
}

fn is_zero(rounds: &u32) -> bool {
    *rounds == 0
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
    /// With [`SearchRequest::explain`], where the score came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explanation: Option<Explanation>,
    /// With a capped group in [`SearchRequest::diversity`], the value of the
    /// group field the hit was counted under; `None` for a hit with no
    /// value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<serde_json::Value>,
}

/// What one source said of one record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceMatch {
    /// Which source, by position in [`SearchRequest::sources`].
    pub source: usize,
    /// The source's own value: a distance for a dense source (lower is
    /// closer), a dot product for a sparse one (higher is better), `None` for
    /// a lookup, which has none.
    pub raw: Option<f32>,
    /// The record's place in the source's list, counted from 1.
    pub rank: u32,
    /// The source's [`label`](DenseSource::label), when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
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
                label: None,
            }],
            attrs: hit.attrs,
            geo_distance_m: None,
            explanation: None,
            group: None,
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

    /// A context is built from the attempt's one manifest and tail, so the
    /// request goes down the ranking path, but it adds no scoring and no depth
    #[test]
    fn a_context_is_routed_as_ranked_and_changes_neither_score_nor_depth() {
        let plain = SearchRequest::dense(vec![1.0, 0.0], 10);
        let assembled = plain
            .clone()
            .assembly(Some(super::super::context::ContextAssembly::new(1)));
        assert!(assembled.ranked());
        assert!(!assembled.scored() && !assembled.is_diverse() && !assembled.fused());
        assert_eq!(assembled.depth_of(0), plain.depth_of(0));
        assert!(!plain.ranked());
    }

    #[test]
    fn a_diverse_request_is_routed_as_ranked_and_gets_the_default_depth() {
        use super::super::diversity::{Diversity, GroupBy};
        let plain = SearchRequest::dense(vec![1.0, 0.0], 3);
        assert!(!plain.is_diverse() && !plain.ranked());
        assert_eq!(plain.depth_of(0), 3);
        let diversity = Diversity::new().group_by(GroupBy::new("tag", 1));
        let diverse = plain.clone().diversity(Some(diversity.clone()));
        assert!(diverse.is_diverse() && diverse.ranked());
        assert_eq!(diverse.depth_of(0), 20);
        let deep = SearchRequest::dense(vec![1.0, 0.0], 30).diversity(Some(diversity));
        assert_eq!(deep.depth_of(0), 60);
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

    fn labelled(label: &str, vector: Vec<f32>) -> SourceSpec {
        SourceSpec::Dense(DenseSource::new(vector).label(label))
    }

    #[test]
    fn a_label_is_carried_to_the_source_match_and_omitted_from_json_when_none() {
        let plain = SourceMatch {
            source: 0,
            raw: Some(1.0),
            rank: 1,
            label: None,
        };
        assert!(!serde_json::to_string(&plain).unwrap().contains("label"));
        let named = SourceMatch {
            label: Some("hyde".to_owned()),
            ..plain
        };
        let json = serde_json::to_string(&named).unwrap();
        assert!(json.contains(r#""label":"hyde""#));
        assert_eq!(serde_json::from_str::<SourceMatch>(&json).unwrap(), named);

        let mut response = SearchResponse {
            hits: vec![SearchHit::of_engine_hit(
                crate::search::Hit {
                    id: "a".to_owned(),
                    distance: 0.5,
                    attrs: None,
                },
                1,
                false,
            )],
            snapshot: Snapshot::default(),
            trace: None,
            now: None,
            group_counts: Vec::new(),
            truncated: None,
            rounds: 0,
            context: Vec::new(),
            parent_snapshot: None,
            graph_snapshot: None,
            truncated_sources: Vec::new(),
            next: None,
            facets: Vec::new(),
            rerank: None,
        };
        let mut request = SearchRequest::dense(vec![1.0, 0.0], 1);
        request.stamp_labels(&mut response);
        assert_eq!(response.hits[0].sources[0].label, None);
        request.sources[0] = labelled("question", vec![1.0, 0.0]);
        request.stamp_labels(&mut response);
        assert_eq!(
            response.hits[0].sources[0].label.as_deref(),
            Some("question")
        );
    }

    fn model(features: Vec<Feature>) -> std::sync::Arc<dyn super::super::rerank::Reranker> {
        use super::super::rerank::{RerankBatch, Reranker};
        struct Fixed(Vec<Feature>);
        impl Reranker for Fixed {
            fn rerank<'a>(
                &'a self,
                batch: &'a RerankBatch,
            ) -> futures::future::BoxFuture<'a, Result<Vec<f32>>> {
                Box::pin(async move { Ok(vec![0.0; batch.ids.len()]) })
            }
            fn features(&self) -> &[Feature] {
                &self.0
            }
            fn name(&self) -> &str {
                "fixed"
            }
        }
        std::sync::Arc::new(Fixed(features))
    }

    fn reranked(features: Vec<Feature>) -> SearchRequest {
        SearchRequest::dense(vec![1.0, 0.0], 3).rerank_with(RerankSpec::with_model(model(features)))
    }

    fn rerank_schema() -> Schema {
        use crate::attrs::{AttrSchema, AttrType};
        Schema::new(2, Metric::L2).with_attrs(
            AttrSchema::new()
                .field("price", AttrType::Number)
                .field("open", AttrType::Bool)
                .field("name", AttrType::Text)
                .field("loc", AttrType::GeoPoint),
        )
    }

    #[test]
    fn a_request_without_rerank_serializes_as_before_and_a_reranked_one_is_ranked() {
        let plain = SearchRequest::dense(vec![1.0, 0.0], 3);
        assert!(
            !serde_json::to_value(&plain)
                .unwrap()
                .as_object()
                .unwrap()
                .contains_key("rerank")
        );
        assert!(!plain.ranked());
        assert!(reranked(vec![]).ranked());
    }

    #[test]
    fn a_rerank_with_no_model_is_refused_before_any_read() {
        let from_json: SearchRequest = serde_json::from_value(serde_json::json!({
            "top_k": 3,
            "sources": [{"dense": {"vector": [1.0, 0.0]}}],
            "rerank": {"window": 10},
        }))
        .unwrap();
        assert!(from_json.rerank.is_some());
        assert!(matches!(
            from_json.check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));
        assert!(reranked(vec![]).check(&schema()).is_ok());
    }

    #[test]
    fn the_window_is_one_to_a_thousand_and_holds_the_page() {
        let with = |window: usize, top_k: usize| {
            let mut request = reranked(vec![]);
            request.top_k = top_k;
            request.rerank = request.rerank.map(|spec| spec.window(window));
            request.check(&schema())
        };
        assert!(with(3, 3).is_ok());
        assert!(with(1_000, 3).is_ok());
        assert!(with(1_000, 1_000).is_ok());
        for (window, top_k) in [(0, 0), (2, 3), (1_001, 3), (usize::MAX, 3)] {
            assert!(
                matches!(with(window, top_k), Err(ItzmaError::InvalidQuery(_))),
                "window {window} top_k {top_k}"
            );
        }
    }

    #[test]
    fn a_source_feature_names_a_source_the_request_has() {
        for feature in [Feature::SourceRaw(0), Feature::SourceRank(0)] {
            assert!(reranked(vec![feature]).check(&schema()).is_ok());
        }
        for feature in [Feature::SourceRaw(1), Feature::SourceRank(7)] {
            assert!(matches!(
                reranked(vec![feature]).check(&schema()),
                Err(ItzmaError::InvalidQuery(_))
            ));
        }
        let two = reranked(vec![Feature::SourceRaw(1)])
            .source(SourceSpec::Dense(DenseSource::new(vec![0.0, 1.0])));
        assert!(two.check(&schema()).is_ok());
    }

    #[test]
    fn fused_score_needs_a_fused_request() {
        assert!(matches!(
            reranked(vec![Feature::FusedScore]).check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));
        let fused = reranked(vec![Feature::FusedScore])
            .source(SourceSpec::Dense(DenseSource::new(vec![0.0, 1.0])));
        assert!(fused.check(&schema()).is_ok());
        let rrf = reranked(vec![Feature::FusedScore]).fusion(Some(Fusion::rrf()));
        assert!(rrf.check(&schema()).is_ok());
        assert!(
            reranked(vec![Feature::BaseRelevance])
                .check(&schema())
                .is_ok()
        );
    }

    #[test]
    fn a_boost_feature_names_exactly_one_labelled_boost() {
        let boost = |label: Option<&str>| Boost::Match {
            predicate: Predicate::is_true("open"),
            weight: 0.1,
            label: label.map(str::to_owned),
        };
        let with = |boosts: Vec<Boost>, wanted: &str| {
            let mut request = reranked(vec![Feature::BoostContribution(wanted.into())]);
            request.boosts = boosts;
            request.check(&rerank_schema())
        };
        assert!(with(vec![boost(Some("open"))], "open").is_ok());
        assert!(with(vec![boost(Some("a")), boost(Some("open"))], "open").is_ok());
        for (boosts, wanted) in [
            (vec![], "open"),
            (vec![boost(None)], "match"),
            (vec![boost(Some("a"))], "open"),
            (vec![boost(Some("open")), boost(Some("open"))], "open"),
        ] {
            assert!(
                matches!(with(boosts, wanted), Err(ItzmaError::InvalidQuery(_))),
                "{wanted}"
            );
        }
    }

    #[test]
    fn geo_distance_needs_the_requests_origin() {
        let origin = crate::geo::GeoPoint::new(10.0, 20.0).unwrap();
        assert!(matches!(
            reranked(vec![Feature::GeoDistance]).check(&rerank_schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));
        let with_origin = reranked(vec![Feature::GeoDistance])
            .geo_distance(Some(GeoDistance::new("loc", origin)));
        assert!(with_origin.check(&rerank_schema()).is_ok());
    }

    #[test]
    fn an_attribute_feature_is_a_declared_number_or_bool() {
        let on = |field: &str| reranked(vec![Feature::Attr(field.into())]).check(&rerank_schema());
        assert!(on("price").is_ok());
        assert!(on("open").is_ok());
        assert!(matches!(on("nope"), Err(ItzmaError::UnknownAttr { .. })));
        for field in ["name", "loc"] {
            assert!(
                matches!(on(field), Err(ItzmaError::AttrTypeMismatch { .. })),
                "{field}"
            );
        }
        assert!(matches!(
            reranked(vec![Feature::Attr("price".into())]).check(&schema()),
            Err(ItzmaError::UnknownAttr { .. })
        ));
    }

    #[test]
    fn a_model_declares_each_feature_once() {
        assert!(matches!(
            reranked(vec![Feature::BaseRelevance, Feature::BaseRelevance]).check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));
    }

    #[test]
    fn projected_attributes_are_declared_fields() {
        let with = |attrs: Vec<&str>, schema: &Schema| {
            let mut request = reranked(vec![]);
            request.rerank = request
                .rerank
                .map(|spec| spec.attrs(attrs.into_iter().map(str::to_owned).collect()));
            request.check(schema)
        };
        assert!(with(vec!["price", "name"], &rerank_schema()).is_ok());
        assert!(matches!(
            with(vec!["nope"], &rerank_schema()),
            Err(ItzmaError::UnknownAttr { .. })
        ));
        assert!(matches!(
            with(vec!["price"], &schema()),
            Err(ItzmaError::InvalidQuery(_) | ItzmaError::UnknownAttr { .. })
        ));
    }

    #[test]
    fn a_request_without_labels_or_caps_serializes_as_before() {
        let json = serde_json::to_string(&SearchRequest::dense(vec![1.0, 0.0], 3)).unwrap();
        assert!(!json.contains("label") && !json.contains("max_bytes"));
        let back: SearchRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(back.sources[0].label(), None);
        assert_eq!(back.sources[0].max_bytes(), None);
    }

    #[test]
    fn max_bytes_zero_is_refused_and_one_is_not() {
        let mut request = SearchRequest::dense(vec![1.0, 0.0], 3);
        request.sources[0] = SourceSpec::Dense(DenseSource::new(vec![1.0, 0.0]).max_bytes(Some(0)));
        assert!(matches!(
            request.check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));
        request.sources[0] = SourceSpec::Dense(DenseSource::new(vec![1.0, 0.0]).max_bytes(Some(1)));
        assert!(request.check(&schema()).is_ok());
    }

    #[test]
    fn an_exhaustive_request_with_a_cap_is_refused() {
        let mut request = SearchRequest::dense(vec![1.0, 0.0], 3).exhaustive(true);
        request.sources[0] =
            SourceSpec::Dense(DenseSource::new(vec![1.0, 0.0]).max_bytes(Some(10)));
        assert!(matches!(
            request.check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));
    }

    #[test]
    fn a_capped_source_makes_the_request_ranked() {
        let mut request = SearchRequest::dense(vec![1.0, 0.0], 3);
        assert!(!request.ranked());
        request.sources[0] =
            SourceSpec::Dense(DenseSource::new(vec![1.0, 0.0]).max_bytes(Some(10)));
        assert!(request.ranked());
        assert!(
            !request.scored(),
            "a cap does not change the score or depth"
        );
    }

    #[test]
    fn a_bad_or_repeated_label_is_refused() {
        let with = |first: &str, second: &str| {
            let mut request = SearchRequest::dense(vec![1.0, 0.0], 3);
            request.sources[0] = labelled(first, vec![1.0, 0.0]);
            request.source(labelled(second, vec![0.0, 1.0]))
        };
        assert!(with("question", "hyde").check(&schema()).is_ok());
        for bad in ["", "a\nb", &"x".repeat(MAX_LABEL_BYTES + 1)] {
            assert!(
                matches!(
                    with(bad, "ok").check(&schema()),
                    Err(ItzmaError::InvalidQuery(_))
                ),
                "{bad:?}"
            );
        }
        assert!(
            with("x".repeat(MAX_LABEL_BYTES).as_str(), "y")
                .check(&schema())
                .is_ok()
        );
        assert!(matches!(
            with("same", "same").check(&schema()),
            Err(ItzmaError::InvalidQuery(_))
        ));
    }

    #[test]
    fn best_rank_is_fused_and_checks_for_one_source_or_several() {
        let one = SearchRequest::dense(vec![1.0, 0.0], 3).fusion(Some(Fusion::BestRank));
        assert!(one.fused() && one.check(&schema()).is_ok());
        let two = SearchRequest::dense(vec![1.0, 0.0], 3)
            .source(labelled("b", vec![0.0, 1.0]))
            .fusion(Some(Fusion::BestRank));
        assert!(two.fused() && two.check(&schema()).is_ok());
        let json = serde_json::to_string(&Fusion::BestRank).unwrap();
        assert_eq!(json, r#""best_rank""#);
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
            context: Vec::new(),
            parent_snapshot: None,
            graph_snapshot: None,
            hits: vec![SearchHit {
                id: "a".into(),
                score: Some(-0.5),
                sources: vec![SourceMatch {
                    source: 0,
                    raw: Some(0.5),
                    rank: 1,
                    label: None,
                }],
                attrs: None,
                geo_distance_m: Some(12.5),
                explanation: None,
                group: None,
            }],
            snapshot: Snapshot {
                generation: 41,
                seq: 902,
            },
            trace: None,
            now: None,
            group_counts: Vec::new(),
            truncated: None,
            rounds: 0,
            truncated_sources: Vec::new(),
            next: None,
            facets: Vec::new(),
            rerank: None,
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
