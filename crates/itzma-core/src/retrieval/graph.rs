//! The graph source's request types.
//!
//! A graph is stored as ordinary records: chunks that name the entities they
//! mention in a `set<string>` attribute, entities with a vector, and edges
//! with indexed `src` and `dst` strings. A [`GraphSource`] walks one or two
//! hops over the edges from some seed entities and returns the chunks that
//! mention what the walk reached, ranked against the source's vector.
//!
//! There is no adjacency-set fast path. An exhaustive request walks the edges
//! with `filter` instead, in `graph_scan`.

#![allow(dead_code)] // the walk that uses these types arrives in the next steps

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{ItzmaError, Result};
use crate::namespace::Namespace;

/// The most hops a walk may take.
pub const MAX_HOPS: u8 = 2;

/// The most new entities one hop keeps.
pub const MAX_FAN_OUT: usize = 200;

/// The most seed entities, given or found by vector.
pub const MAX_SEEDS: usize = 64;

/// The most relation types a walk may be restricted to.
pub const MAX_RELATIONS: usize = 16;

/// The default for [`GraphSource::fan_out`].
pub const DEFAULT_FAN_OUT: usize = 50;

/// The default for [`Seeds::Nearest`]'s `k`.
pub const DEFAULT_NEAREST_SEEDS: usize = 3;

/// A handle to a namespace the walk reads, comparable by identity. Not part of
/// a request's JSON: a request deserialized without its handles is refused.
#[derive(Clone)]
pub struct GraphHandle(pub(crate) Arc<Namespace>);

impl std::fmt::Debug for GraphHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GraphHandle({})", self.0.id())
    }
}

impl PartialEq for GraphHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Where a walk starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Seeds {
    /// These entity ids, taken as given. An id with no live record is a seed
    /// that leads nowhere, never an error.
    Ids(Vec<String>),
    /// The `k` entities nearest the source's vector, found in the entities
    /// namespace given to [`GraphSource::entities_in`]. The entities and the
    /// searched records must share an embedding space.
    Nearest {
        /// How many seeds, 1 to [`MAX_SEEDS`].
        #[serde(default = "default_nearest")]
        k: usize,
    },
    /// The entities named by the `link` attribute of the best `k` hits of
    /// another source of the same request, in rank order (at most
    /// [`MAX_SEEDS`] distinct). The walk waits for that source: a dense search
    /// of the chunks finds the passages, and their entities start the walk.
    /// `source` is that source's position in the request; it may not be a
    /// graph source.
    FromSource {
        /// Position of the source the seeds come from.
        source: usize,
        /// How many of its best hits to read, 1 to [`MAX_SEEDS`].
        #[serde(default = "default_nearest")]
        k: usize,
    },
}

impl Seeds {
    /// The position of the source these seeds wait for, if any.
    pub(crate) fn depends_on(&self) -> Option<usize> {
        match self {
            Self::FromSource { source, .. } => Some(*source),
            _ => None,
        }
    }
}

/// The distinct entities a `link` attribute names across `hits`' attributes,
/// first hit first, at most [`MAX_SEEDS`]. A hit with no attributes, no such
/// attribute or a value that is not a list of strings names nothing.
pub(crate) fn seeds_in<'a>(
    hits: impl Iterator<Item = Option<&'a serde_json::Value>>,
    link: &str,
) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut seeds = Vec::new();
    for attrs in hits {
        let names = attrs
            .and_then(|a| a.get(link))
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_str);
        for name in names {
            if seeds.len() < MAX_SEEDS && seen.insert(name) {
                seeds.push(name.to_owned());
            }
        }
    }
    seeds
}

fn default_nearest() -> usize {
    DEFAULT_NEAREST_SEEDS
}

/// Which way an edge is followed from the frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Direction {
    /// From `src` to `dst`.
    Out,
    /// From `dst` to `src`.
    In,
    /// Either way.
    #[default]
    Both,
}

/// Where the edges are and what their fields are called.
///
/// An edge is a record whose indexed `string` attributes `src` and `dst` name
/// two entities. `rel` (a `string`) and `weight` (a `number`) are read when
/// present. The walk reads edges with `lookup`, which costs what it matches;
/// a `filter` would read every id block of the namespace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct EdgeSpec {
    /// The attribute naming an edge's source entity. Indexed `string`.
    #[serde(default = "default_src")]
    pub src: String,
    /// The attribute naming its target entity. Indexed `string`.
    #[serde(default = "default_dst")]
    pub dst: String,
    /// The attribute naming its relation type. A `string`.
    #[serde(default = "default_rel")]
    pub rel: String,
    /// The attribute holding its weight, a `number`. An edge without one, or
    /// with one that is not finite, weighs 0.
    #[serde(default = "default_weight")]
    pub weight: String,
    /// Which edges the walk may cross: a predicate over the edge records'
    /// attributes, evaluated on each edge a hop reads and before the
    /// `fan_out` cut, so the cut counts only edges that pass. A client that
    /// keeps time in attributes asks a historical question this way. `None`
    /// crosses every edge. The fields must exist in the edges namespace's
    /// schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<Box<crate::predicate::Predicate>>,
    /// The edges namespace. Not part of the serialized request.
    #[serde(skip)]
    pub namespace: Option<GraphHandle>,
}

fn default_src() -> String {
    "src".to_owned()
}

fn default_dst() -> String {
    "dst".to_owned()
}

fn default_rel() -> String {
    "rel".to_owned()
}

fn default_weight() -> String {
    "weight".to_owned()
}

impl EdgeSpec {
    /// Edges in `namespace`, with the field names `src`, `dst`, `rel` and
    /// `weight`.
    #[must_use]
    pub fn in_namespace(namespace: Arc<Namespace>) -> Self {
        Self {
            src: default_src(),
            dst: default_dst(),
            rel: default_rel(),
            weight: default_weight(),
            filter: None,
            namespace: Some(GraphHandle(namespace)),
        }
    }

    /// Set the edge `filter` field: cross only the edges that pass it, or
    /// every edge for `None`.
    #[must_use]
    pub fn filter(mut self, filter: Option<crate::predicate::Predicate>) -> Self {
        self.filter = filter.map(Box::new);
        self
    }

    /// Name the source and target attributes.
    #[must_use]
    pub fn ends(mut self, src: impl Into<String>, dst: impl Into<String>) -> Self {
        self.src = src.into();
        self.dst = dst.into();
        self
    }

    /// Name the relation attribute.
    #[must_use]
    pub fn rel(mut self, rel: impl Into<String>) -> Self {
        self.rel = rel.into();
        self
    }

    /// Name the weight attribute.
    #[must_use]
    pub fn weight(mut self, weight: impl Into<String>) -> Self {
        self.weight = weight.into();
        self
    }
}

/// Records that mention what a bounded walk over edge records reaches.
///
/// The walk starts at [`seeds`](Self::seeds), follows edges for
/// [`hops`](Self::hops) steps keeping the [`fan_out`](Self::fan_out) heaviest
/// new entities of each step (weight, then id), and the source is the records
/// whose [`link`](Self::link) set names any entity it visited, ranked against
/// [`vector`](Self::vector) like a dense source. Eligibility is the request's:
/// the request's filter applies to the records returned, and nothing about an
/// edge, an entity or a record the caller may not see is reported.
///
/// Records that are only reachable through the walk rank behind the nearest
/// ones. To bring them in, set the request's `diversity` with a `GroupBy` on
/// a grouping attribute of the searched namespace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GraphSource {
    /// Where the walk starts.
    pub seeds: Seeds,
    /// The edges.
    pub edges: EdgeSpec,
    /// The entities namespace [`Seeds::Nearest`] searches. Not part of the
    /// serialized request.
    #[serde(skip)]
    pub entities: Option<GraphHandle>,
    /// The vector the returned records are ranked against, as for
    /// [`DenseSource::vector`](super::DenseSource::vector). Also what
    /// [`Seeds::Nearest`] searches by.
    pub vector: Vec<f32>,
    /// The `set<string>` attribute of the searched records that names the
    /// entities they mention. Must be indexed.
    pub link: String,
    /// How many hops, 1 to [`MAX_HOPS`]. Default 1.
    #[serde(default = "default_hops")]
    pub hops: u8,
    /// Which way edges are followed. Default [`Direction::Both`].
    #[serde(default)]
    pub direction: Direction,
    /// Follow only edges of these relation types. `None` follows every one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rel: Option<Vec<String>>,
    /// The most new entities each hop keeps, 1 to [`MAX_FAN_OUT`]. Default
    /// [`DEFAULT_FAN_OUT`]. A hop that drops a candidate is reported in the
    /// response's `truncated_sources`.
    #[serde(default = "default_fan_out")]
    pub fan_out: usize,
    /// As [`DenseSource::rerank`](super::DenseSource::rerank).
    #[serde(default = "default_rerank")]
    pub rerank: Option<usize>,
    /// As [`DenseSource::nprobe`](super::DenseSource::nprobe).
    #[serde(default)]
    pub nprobe: Option<usize>,
    /// As [`DenseSource::depth`](super::DenseSource::depth).
    #[serde(default)]
    pub depth: Option<usize>,
    /// As [`DenseSource::max_distance`](super::DenseSource::max_distance).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance: Option<f32>,
    /// As [`DenseSource::label`](super::DenseSource::label).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// As [`DenseSource::max_bytes`](super::DenseSource::max_bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
    /// The state of the edges namespace to walk, set only by a cursor page so
    /// it reads the edges the first page read. Never part of a request as a
    /// caller writes it, and never in its JSON or digest.
    #[serde(skip)]
    pub(crate) edges_at: Option<crate::retrieval::Snapshot>,
}

fn default_hops() -> u8 {
    1
}

fn default_fan_out() -> usize {
    DEFAULT_FAN_OUT
}

#[allow(clippy::unnecessary_wraps)]
fn default_rerank() -> Option<usize> {
    Some(crate::query::DEFAULT_RERANK)
}

impl GraphSource {
    /// A walk from `seeds` over `edges`, returning the records whose `link`
    /// set names a visited entity, ranked against `vector`. One hop, either
    /// direction, every relation, 50 entities per hop.
    #[must_use]
    pub fn new(seeds: Seeds, edges: EdgeSpec, vector: Vec<f32>, link: impl Into<String>) -> Self {
        Self {
            seeds,
            edges,
            entities: None,
            vector,
            link: link.into(),
            hops: default_hops(),
            direction: Direction::default(),
            rel: None,
            fan_out: DEFAULT_FAN_OUT,
            rerank: default_rerank(),
            nprobe: None,
            depth: None,
            max_distance: None,
            label: None,
            max_bytes: None,
            edges_at: None,
        }
    }

    /// Read edges from `edges`, for a request that arrived as JSON (which
    /// names the edge fields but cannot carry a handle).
    #[must_use]
    pub fn edges_in(mut self, edges: Arc<Namespace>) -> Self {
        self.edges.namespace = Some(GraphHandle(edges));
        self
    }

    /// Search `entities` for [`Seeds::Nearest`].
    #[must_use]
    pub fn entities_in(mut self, entities: Arc<Namespace>) -> Self {
        self.entities = Some(GraphHandle(entities));
        self
    }

    /// Set [`hops`](Self::hops).
    #[must_use]
    pub fn hops(mut self, hops: u8) -> Self {
        self.hops = hops;
        self
    }

    /// Set [`direction`](Self::direction).
    #[must_use]
    pub fn direction(mut self, direction: Direction) -> Self {
        self.direction = direction;
        self
    }

    /// Set [`rel`](Self::rel).
    #[must_use]
    pub fn rel(mut self, rel: &[&str]) -> Self {
        self.rel = Some(rel.iter().map(|r| (*r).to_owned()).collect());
        self
    }

    /// Set [`fan_out`](Self::fan_out).
    #[must_use]
    pub fn fan_out(mut self, fan_out: usize) -> Self {
        self.fan_out = fan_out;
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
    pub fn max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = Some(max_bytes);
        self
    }

    /// Check everything the request itself says, before any storage call.
    /// What depends on the namespaces' schemas is checked where they are
    /// known.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidQuery`] for a hop count, fan-out, seed count,
    /// relation list or field name out of range, a missing handle, or a
    /// vector that is empty or not finite.
    pub(crate) fn check(&self) -> Result<()> {
        if self.hops == 0 || self.hops > MAX_HOPS {
            return Err(ItzmaError::InvalidQuery("a graph source takes 1 or 2 hops"));
        }
        if self.fan_out == 0 || self.fan_out > MAX_FAN_OUT {
            return Err(ItzmaError::InvalidQuery(
                "a graph source's fan_out is 1 to 200",
            ));
        }
        match &self.seeds {
            Seeds::Ids(ids) => {
                if ids.is_empty() || ids.len() > MAX_SEEDS {
                    return Err(ItzmaError::InvalidQuery(
                        "a graph source takes 1 to 64 seed ids",
                    ));
                }
                if ids.iter().any(|id| id.is_empty() || id.len() > 512) {
                    return Err(ItzmaError::InvalidQuery(
                        "a graph source's seed ids are 1 to 512 bytes",
                    ));
                }
            }
            Seeds::FromSource { k, .. } => {
                if *k == 0 || *k > MAX_SEEDS {
                    return Err(ItzmaError::InvalidQuery(
                        "a graph source reads 1 to 64 hits of the source its seeds come from",
                    ));
                }
            }
            Seeds::Nearest { k } => {
                if *k == 0 || *k > MAX_SEEDS {
                    return Err(ItzmaError::InvalidQuery(
                        "a graph source finds 1 to 64 nearest seeds",
                    ));
                }
                if self.entities.is_none() {
                    return Err(ItzmaError::InvalidQuery(
                        "nearest seeds need an entities namespace handle",
                    ));
                }
            }
        }
        if self.edges.namespace.is_none() {
            return Err(ItzmaError::InvalidQuery(
                "a graph source needs an edges namespace handle",
            ));
        }
        let names = [
            &self.edges.src,
            &self.edges.dst,
            &self.edges.rel,
            &self.edges.weight,
            &self.link,
        ];
        if names.iter().any(|n| n.is_empty()) {
            return Err(ItzmaError::InvalidQuery(
                "a graph source's field names cannot be empty",
            ));
        }
        if self.edges.src == self.edges.dst {
            return Err(ItzmaError::InvalidQuery(
                "a graph source's src and dst fields must differ",
            ));
        }
        if self.rel.as_ref().is_some_and(|rel| {
            rel.is_empty() || rel.len() > MAX_RELATIONS || rel.iter().any(String::is_empty)
        }) {
            return Err(ItzmaError::InvalidQuery(
                "a graph source's rel list holds 1 to 16 non-empty relation types",
            ));
        }
        if self.vector.is_empty() || self.vector.iter().any(|x| !x.is_finite()) {
            return Err(ItzmaError::InvalidQuery(
                "a graph source's vector must be non-empty and finite",
            ));
        }
        if self.depth == Some(0) {
            return Err(ItzmaError::InvalidQuery(
                "a graph source's depth is at least 1",
            ));
        }
        if self.max_distance.is_some_and(|d| !d.is_finite()) {
            return Err(ItzmaError::InvalidQuery(
                "a graph source's max_distance must be finite",
            ));
        }
        Ok(())
    }

    /// Check the source against the schemas it names, before any read: the
    /// searched namespace's `link` must be an indexed `set<string>`, the
    /// edges' `src` and `dst` indexed `string` fields (what `lookup` needs),
    /// `rel` and `weight` a `string` and a `number` where they are declared
    /// (`rel` must be declared when a relation list is given), and the
    /// entities' dimension the vector's.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::UnknownAttr`], [`ItzmaError::InvalidQuery`] or
    /// [`ItzmaError::DimensionMismatch`].
    pub(crate) fn check_schemas(&self, searched: &crate::attrs::AttrSchema) -> Result<()> {
        use crate::attrs::AttrType;
        let linked = searched
            .get(&self.link)
            .ok_or_else(|| ItzmaError::UnknownAttr {
                field: self.link.clone(),
            })?;
        let indexed = searched.indexed_field_names().any(|name| name == self.link);
        if linked != AttrType::TextSet || !indexed {
            return Err(ItzmaError::InvalidQuery(
                "a graph source's link must be an indexed set<string> field",
            ));
        }
        if let Some(handle) = &self.edges.namespace {
            let attrs = &handle.0.schema().attrs;
            for field in [&self.edges.src, &self.edges.dst] {
                super::get::check_lookup(attrs, field, &[])?;
            }
            match attrs.get(&self.edges.rel) {
                Some(AttrType::Text) => {}
                Some(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "a graph source's rel field must be a string",
                    ));
                }
                None if self.rel.is_some() => {
                    return Err(ItzmaError::UnknownAttr {
                        field: self.edges.rel.clone(),
                    });
                }
                None => {}
            }
            if attrs
                .get(&self.edges.weight)
                .is_some_and(|ty| ty != AttrType::Number)
            {
                return Err(ItzmaError::InvalidQuery(
                    "a graph source's weight field must be a number",
                ));
            }
            if let Some(filter) = &self.edges.filter {
                crate::predicate::check_predicate(handle.0.schema(), filter)?;
            }
        }
        if let (Seeds::Nearest { .. }, Some(handle)) = (&self.seeds, &self.entities) {
            let dim = handle.0.schema().dim;
            if dim != self.vector.len() {
                return Err(ItzmaError::DimensionMismatch {
                    expected: dim,
                    got: self.vector.len(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EdgeRow {
    pub(crate) src: String,
    pub(crate) dst: String,
    pub(crate) rel: Option<String>,
    pub(crate) weight: f64,
}

impl EdgeRow {
    /// Read an edge record's attributes through `spec`'s field names. A record
    /// that names no source or no target is not an edge and is `None`; a
    /// weight that is missing or not finite is 0.
    pub(crate) fn from_attrs(attrs: &serde_json::Value, spec: &EdgeSpec) -> Option<Self> {
        let text = |field: &str| attrs.get(field).and_then(serde_json::Value::as_str);
        Some(Self {
            src: text(&spec.src)?.to_owned(),
            dst: text(&spec.dst)?.to_owned(),
            rel: text(&spec.rel).map(str::to_owned),
            weight: attrs
                .get(&spec.weight)
                .and_then(serde_json::Value::as_f64)
                .filter(|w| w.is_finite())
                .unwrap_or(0.0),
        })
    }
}

/// What a walk found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Walked {
    /// Every entity reached, the seeds included, in id order.
    pub(crate) visited: Vec<String>,
    /// Hops that ran.
    pub(crate) hops: u32,
    /// Edges read over all hops.
    pub(crate) edges_read: usize,
    /// New entities the `fan_out` cut dropped over all hops.
    pub(crate) cut: usize,
    /// The state of the edges namespace the walk read.
    pub(crate) snapshot: crate::retrieval::Snapshot,
}

/// What one hop found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Step {
    /// The entities this hop adds, heaviest first, then by id.
    pub(crate) found: Vec<String>,
    /// How many new entities the cut to `fan_out` dropped.
    pub(crate) cut: usize,
}

/// The entities one hop from `frontier` over `edges`: the other end of every
/// edge that leaves a frontier entity the way `direction` says and passes the
/// `rel` list, not already in `visited`. An entity several edges reach weighs
/// as its heaviest edge. The `fan_out` heaviest are kept, ties by id, so the
/// cut is the same on every run; `cut` counts the rest.
///
/// `visited` must hold the frontier. An edge with both ends in the frontier
/// adds nothing, and a self loop never does.
pub(crate) fn next_frontier(
    edges: &[EdgeRow],
    frontier: &[String],
    visited: &std::collections::BTreeSet<String>,
    direction: Direction,
    rel: Option<&[String]>,
    fan_out: usize,
) -> Step {
    use std::collections::{BTreeMap, BTreeSet};
    let here: BTreeSet<&str> = frontier.iter().map(String::as_str).collect();
    let mut best: BTreeMap<&str, f64> = BTreeMap::new();
    for edge in edges {
        if rel.is_some_and(|wanted| !edge.rel.as_ref().is_some_and(|r| wanted.contains(r))) {
            continue;
        }
        let ends = [
            (matches!(direction, Direction::Out | Direction::Both))
                .then_some((&edge.src, &edge.dst)),
            (matches!(direction, Direction::In | Direction::Both))
                .then_some((&edge.dst, &edge.src)),
        ];
        for (mine, other) in ends.into_iter().flatten() {
            if here.contains(mine.as_str()) && !visited.contains(other) {
                let weight = best.entry(other.as_str()).or_insert(edge.weight);
                if edge.weight > *weight {
                    *weight = edge.weight;
                }
            }
        }
    }
    let mut ranked: Vec<(&str, f64)> = best.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
    let cut = ranked.len().saturating_sub(fan_out);
    ranked.truncate(fan_out);
    Step {
        found: ranked.into_iter().map(|(id, _)| id.to_owned()).collect(),
        cut,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{Metric, Schema};
    use object_store::memory::InMemory;

    async fn namespace(id: &str) -> Arc<Namespace> {
        Arc::new(
            Namespace::create(Arc::new(InMemory::new()), id, Schema::new(1, Metric::L2))
                .await
                .expect("create"),
        )
    }

    /// An edges namespace as the walk needs one: indexed `src` and `dst`
    /// strings, a `rel` string and a `weight` number.
    async fn edges_namespace(attrs: crate::attrs::AttrSchema) -> Arc<Namespace> {
        Arc::new(
            Namespace::create(
                Arc::new(InMemory::new()),
                "edges",
                Schema::new(1, Metric::L2).with_attrs(attrs),
            )
            .await
            .expect("create"),
        )
    }

    fn good_edges() -> crate::attrs::AttrSchema {
        use crate::attrs::{AttrSchema, AttrType};
        AttrSchema::new()
            .indexed_field("src", AttrType::Text)
            .indexed_field("dst", AttrType::Text)
            .field("rel", AttrType::Text)
            .field("weight", AttrType::Number)
    }

    /// The searched namespace's attributes: an indexed `entities` set.
    fn good_searched() -> crate::attrs::AttrSchema {
        use crate::attrs::{AttrSchema, AttrType};
        AttrSchema::new().indexed_field("entities", AttrType::TextSet)
    }

    async fn valid() -> GraphSource {
        GraphSource::new(
            Seeds::Ids(vec!["e1".into()]),
            EdgeSpec::in_namespace(edges_namespace(good_edges()).await),
            vec![0.5, 0.5],
            "entities",
        )
    }

    fn refused(source: &GraphSource, needle: &str) {
        match source.check() {
            Err(ItzmaError::InvalidQuery(why)) => {
                assert!(why.contains(needle), "{why:?} should mention {needle:?}");
            }
            other => panic!("expected InvalidQuery({needle:?}), got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_valid_source_passes_and_has_the_documented_defaults() {
        let source = valid().await;
        source.check().expect("valid");
        assert_eq!(source.hops, 1);
        assert_eq!(source.fan_out, DEFAULT_FAN_OUT);
        assert_eq!(source.direction, Direction::Both);
        assert!(source.rel.is_none());
        assert_eq!(source.edges.src, "src");
        assert_eq!(source.edges.weight, "weight");
    }

    // requirement: CAL-REQ-087
    #[tokio::test]
    async fn hops_and_fan_out_are_bounded() {
        let source = valid().await;
        refused(&source.clone().hops(0), "1 or 2 hops");
        refused(&source.clone().hops(3), "1 or 2 hops");
        source.clone().hops(2).check().expect("two hops");
        refused(&source.clone().fan_out(0), "fan_out");
        refused(&source.clone().fan_out(201), "fan_out");
        source.clone().fan_out(200).check().expect("200");
    }

    #[tokio::test]
    async fn seeds_are_counted_and_nearest_needs_its_namespace() {
        let mut source = valid().await;
        source.seeds = Seeds::Ids(vec![]);
        refused(&source, "seed ids");
        source.seeds = Seeds::Ids((0..65).map(|i| format!("e{i}")).collect());
        refused(&source, "seed ids");
        source.seeds = Seeds::Ids(vec![String::new()]);
        refused(&source, "512 bytes");
        source.seeds = Seeds::Ids(vec!["x".repeat(513)]);
        refused(&source, "512 bytes");

        source.seeds = Seeds::Nearest { k: 3 };
        refused(&source, "entities namespace");
        let with_entities = source.clone().entities_in(namespace("entities").await);
        with_entities.check().expect("nearest with handle");
        let mut zero = with_entities.clone();
        zero.seeds = Seeds::Nearest { k: 0 };
        refused(&zero, "nearest seeds");
        zero.seeds = Seeds::Nearest { k: 65 };
        refused(&zero, "nearest seeds");
    }

    #[tokio::test]
    async fn a_request_without_its_edges_handle_is_refused() {
        let mut source = valid().await;
        source.edges.namespace = None;
        refused(&source, "edges namespace handle");
    }

    #[tokio::test]
    async fn field_names_relations_and_the_vector_are_checked() {
        let mut source = valid().await;
        source.link = String::new();
        refused(&source, "field names");
        let mut same = valid().await;
        same.edges.dst = same.edges.src.clone();
        refused(&same, "must differ");
        refused(&valid().await.rel(&[]), "rel list");
        refused(&valid().await.rel(&[""]), "rel list");
        let many: Vec<String> = (0..17).map(|i| format!("r{i}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        refused(&valid().await.rel(&many), "rel list");
        valid().await.rel(&["cites"]).check().expect("one relation");

        let mut empty = valid().await;
        empty.vector = vec![];
        refused(&empty, "vector");
        empty.vector = vec![f32::NAN];
        refused(&empty, "vector");
        let mut depth = valid().await;
        depth.depth = Some(0);
        refused(&depth, "depth");
        let mut max = valid().await;
        max.max_distance = Some(f32::INFINITY);
        refused(&max, "max_distance");
    }

    #[tokio::test]
    async fn serde_skips_the_handles_and_a_round_trip_is_refused_without_them() {
        let source = valid()
            .await
            .hops(2)
            .direction(Direction::Out)
            .rel(&["cites"])
            .label("walk");
        let json = serde_json::to_value(&source).expect("serialize");
        assert!(json["edges"].get("namespace").is_none());
        assert!(json.get("entities").is_none());
        assert_eq!(json["direction"], "out");
        let back: GraphSource = serde_json::from_value(json).expect("deserialize");
        assert_eq!(back.hops, 2);
        assert_eq!(back.rel, Some(vec!["cites".to_owned()]));
        refused(&back, "edges namespace handle");
    }

    #[test]
    fn a_minimal_json_request_takes_the_defaults() {
        let source: GraphSource = serde_json::from_value(serde_json::json!({
            "seeds": { "ids": ["e1"] },
            "edges": {},
            "vector": [1.0],
            "link": "entities",
        }))
        .expect("minimal");
        assert_eq!(source.hops, 1);
        assert_eq!(source.fan_out, DEFAULT_FAN_OUT);
        assert_eq!(source.edges.rel, "rel");
        let nearest: Seeds = serde_json::from_value(serde_json::json!({ "nearest": {} }))
            .expect("nearest default k");
        assert_eq!(
            nearest,
            Seeds::Nearest {
                k: DEFAULT_NEAREST_SEEDS
            }
        );
    }

    #[tokio::test]
    async fn handles_compare_by_identity() {
        let a = namespace("edges").await;
        let b = namespace("edges").await;
        assert_eq!(GraphHandle(a.clone()), GraphHandle(a.clone()));
        assert_ne!(GraphHandle(a), GraphHandle(b));
    }

    fn request(source: GraphSource) -> crate::retrieval::SearchRequest {
        crate::retrieval::SearchRequest::graph(source, 10)
    }

    #[tokio::test]
    async fn a_request_checks_the_source_and_the_vector_against_the_schema() {
        let schema = Schema::new(2, Metric::L2).with_attrs(good_searched());
        request(valid().await).check(&schema).expect("valid");
        assert!(request(valid().await).ranked(), "a graph source is ranked");

        let wrong = Schema::new(3, Metric::L2).with_attrs(good_searched());
        assert!(matches!(
            request(valid().await).check(&wrong),
            Err(ItzmaError::DimensionMismatch {
                expected: 3,
                got: 2
            })
        ));
        assert!(matches!(
            request(valid().await.hops(3)).check(&schema),
            Err(ItzmaError::InvalidQuery(_))
        ));
    }

    fn invalid_query(request: &crate::retrieval::SearchRequest, needle: &str) {
        let schema = Schema::new(2, Metric::L2).with_attrs(good_searched());
        match request.check(&schema) {
            Err(ItzmaError::InvalidQuery(why)) => {
                assert!(why.contains(needle), "{why:?} should mention {needle:?}");
            }
            other => panic!("expected InvalidQuery({needle:?}), got {other:?}"),
        }
    }

    #[tokio::test]
    async fn seeds_from_a_source_name_another_plain_source() {
        use crate::retrieval::{DenseSource, SourceSpec};
        let mut from_self = valid().await;
        from_self.seeds = Seeds::FromSource { source: 0, k: 3 };
        invalid_query(&request(from_self), "another source");

        let mut past_the_end = valid().await;
        past_the_end.seeds = Seeds::FromSource { source: 5, k: 3 };
        invalid_query(&request(past_the_end), "another source");

        let mut from_graph = valid().await;
        from_graph.seeds = Seeds::FromSource { source: 1, k: 3 };
        let mut two = request(from_graph);
        two.sources.push(SourceSpec::Graph(valid().await));
        invalid_query(&two, "cannot come from a graph source");

        let mut ok = valid().await;
        ok.seeds = Seeds::FromSource { source: 1, k: 3 };
        let mut fine = request(ok);
        fine.sources
            .push(SourceSpec::Dense(DenseSource::new(vec![0.5, 0.5])));
        let schema = Schema::new(2, Metric::L2).with_attrs(good_searched());
        fine.check(&schema).expect("seeds from a dense source");
    }

    #[tokio::test]
    async fn a_request_has_at_most_one_graph_source() {
        let mut two = request(valid().await);
        two.sources
            .push(crate::retrieval::SourceSpec::Graph(valid().await));
        invalid_query(&two, "at most one graph source");
    }

    #[test]
    fn seeds_from_hits_are_distinct_in_rank_order_and_bounded() {
        let one = serde_json::json!({ "entities": ["b", "a"] });
        let two = serde_json::json!({ "entities": ["a", "c"] });
        let wrong = serde_json::json!({ "entities": "a" });
        let other = serde_json::json!({ "group": "g" });
        let hits = [Some(&one), None, Some(&wrong), Some(&other), Some(&two)];
        assert_eq!(
            seeds_in(hits.into_iter(), "entities"),
            vec!["b", "a", "c"],
            "rank order, repeats once, hits naming nothing skipped"
        );
        let many = serde_json::json!({
            "entities": (0..100).map(|i| format!("e{i}")).collect::<Vec<_>>()
        });
        assert_eq!(
            seeds_in([Some(&many)].into_iter(), "entities").len(),
            MAX_SEEDS
        );
    }

    #[tokio::test]
    async fn a_graph_source_takes_the_requests_depth_and_label() {
        let source = valid().await.label("walk");
        let mut request = request(source);
        assert_eq!(request.sources[0].label(), Some("walk"));
        assert_eq!(request.sources[0].depth(), None);
        request = request.depth_policy(None);
        let deeper = request.at_round(1);
        assert!(deeper.sources[0].depth().is_some(), "round 1 asks deeper");
    }

    fn edge(src: &str, dst: &str, rel: Option<&str>, weight: f64) -> EdgeRow {
        EdgeRow {
            src: src.into(),
            dst: dst.into(),
            rel: rel.map(Into::into),
            weight,
        }
    }

    fn visited(ids: &[&str]) -> std::collections::BTreeSet<String> {
        ids.iter().map(|s| (*s).to_owned()).collect()
    }

    fn strings(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn a_hop_follows_the_direction_and_skips_what_was_visited() {
        let edges = [
            edge("a", "b", None, 1.0),
            edge("c", "a", None, 1.0),
            edge("a", "seen", None, 9.0),
        ];
        let f = strings(&["a"]);
        let v = visited(&["a", "seen"]);
        let hop = |d| next_frontier(&edges, &f, &v, d, None, 10).found;
        assert_eq!(hop(Direction::Out), strings(&["b"]));
        assert_eq!(hop(Direction::In), strings(&["c"]));
        assert_eq!(hop(Direction::Both), strings(&["b", "c"]));
    }

    // requirement: CAL-REQ-087
    #[test]
    fn the_cut_keeps_the_heaviest_then_the_smallest_id_and_counts_the_rest() {
        let edges = [
            edge("a", "x", None, 0.5),
            edge("a", "y", None, 0.9),
            edge("a", "z", None, 0.5),
            edge("a", "w", None, 0.1),
        ];
        let step = next_frontier(
            &edges,
            &strings(&["a"]),
            &visited(&["a"]),
            Direction::Out,
            None,
            2,
        );
        assert_eq!(step.found, strings(&["y", "x"]), "0.9, then the tie by id");
        assert_eq!(step.cut, 2);
        let all = next_frontier(
            &edges,
            &strings(&["a"]),
            &visited(&["a"]),
            Direction::Out,
            None,
            4,
        );
        assert_eq!(all.cut, 0);
    }

    #[test]
    fn an_entity_reached_twice_weighs_as_its_heaviest_edge() {
        let edges = [
            edge("a", "x", None, 0.1),
            edge("b", "x", None, 0.8),
            edge("a", "y", None, 0.5),
        ];
        let step = next_frontier(
            &edges,
            &strings(&["a", "b"]),
            &visited(&["a", "b"]),
            Direction::Out,
            None,
            10,
        );
        assert_eq!(step.found, strings(&["x", "y"]));
    }

    #[test]
    fn a_relation_list_keeps_only_listed_edges_and_drops_edges_without_one() {
        let edges = [
            edge("a", "x", Some("cites"), 0.5),
            edge("a", "y", Some("owns"), 0.5),
            edge("a", "z", None, 0.5),
        ];
        let rel = strings(&["cites"]);
        let step = next_frontier(
            &edges,
            &strings(&["a"]),
            &visited(&["a"]),
            Direction::Out,
            Some(&rel),
            10,
        );
        assert_eq!(step.found, strings(&["x"]));
        let none = strings(&["missing"]);
        let nothing = next_frontier(
            &edges,
            &strings(&["a"]),
            &visited(&["a"]),
            Direction::Out,
            Some(&none),
            10,
        );
        assert!(nothing.found.is_empty());
        assert_eq!(nothing.cut, 0);
    }

    #[test]
    fn edges_inside_the_frontier_and_self_loops_add_nothing() {
        let edges = [
            edge("a", "b", None, 1.0),
            edge("b", "a", None, 1.0),
            edge("a", "a", None, 1.0),
        ];
        let step = next_frontier(
            &edges,
            &strings(&["a", "b"]),
            &visited(&["a", "b"]),
            Direction::Both,
            None,
            10,
        );
        assert!(step.found.is_empty());
        assert_eq!(step.cut, 0);
    }

    #[test]
    fn edge_rows_read_through_the_field_names_and_tolerate_missing_weights() {
        let spec = EdgeSpec::in_namespace(Arc::new(
            futures::executor::block_on(Namespace::create(
                Arc::new(InMemory::new()),
                "edges",
                Schema::new(1, Metric::L2),
            ))
            .expect("create"),
        ))
        .ends("from", "to");
        let row = EdgeRow::from_attrs(
            &serde_json::json!({"from": "a", "to": "b", "rel": "cites", "weight": 0.25}),
            &spec,
        )
        .expect("edge");
        assert_eq!(row, edge("a", "b", Some("cites"), 0.25));
        let bare =
            EdgeRow::from_attrs(&serde_json::json!({"from": "a", "to": "b"}), &spec).expect("edge");
        assert_eq!((bare.rel, bare.weight), (None, 0.0));
        let odd = EdgeRow::from_attrs(
            &serde_json::json!({"from": "a", "to": "b", "weight": "heavy"}),
            &spec,
        )
        .expect("edge");
        assert_eq!(odd.weight, 0.0, "a weight that is not a number weighs 0");
        assert!(EdgeRow::from_attrs(&serde_json::json!({"from": "a"}), &spec).is_none());
        assert!(EdgeRow::from_attrs(&serde_json::json!({"src": "a", "dst": "b"}), &spec).is_none());
    }

    /// A slow reference that shares nothing with `next_frontier`: one candidate
    /// at a time, every edge that reaches it, the heaviest.
    fn naive(
        edges: &[EdgeRow],
        frontier: &[String],
        seen: &std::collections::BTreeSet<String>,
        direction: Direction,
        rel: Option<&[String]>,
        fan_out: usize,
    ) -> (Vec<String>, usize) {
        let mut nodes: Vec<&String> = edges.iter().flat_map(|e| [&e.src, &e.dst]).collect();
        nodes.sort();
        nodes.dedup();
        let mut found: Vec<(f64, &String)> = Vec::new();
        for node in nodes {
            if seen.contains(node) {
                continue;
            }
            let mut weights = Vec::new();
            for e in edges {
                let relation_ok = rel.is_none_or(|r| e.rel.as_ref().is_some_and(|x| r.contains(x)));
                let out = direction != Direction::In && frontier.contains(&e.src) && &e.dst == node;
                let inn =
                    direction != Direction::Out && frontier.contains(&e.dst) && &e.src == node;
                if relation_ok && (out || inn) {
                    weights.push(e.weight);
                }
            }
            if let Some(best) = weights.into_iter().reduce(f64::max) {
                found.push((best, node));
            }
        }
        found.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(b.1)));
        let cut = found.len().saturating_sub(fan_out);
        (
            found
                .into_iter()
                .take(fan_out)
                .map(|(_, n)| n.clone())
                .collect(),
            cut,
        )
    }

    // requirement: CAL-REQ-087
    #[test]
    fn next_frontier_agrees_with_a_naive_reference_on_random_graphs() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as usize) % n
        };
        let rels = ["cites", "owns", "part_of"];
        for _ in 0..400 {
            let nodes = 3 + next(10);
            let id = |i: usize| format!("n{i:02}");
            let edges: Vec<EdgeRow> = (0..next(30))
                .map(|_| EdgeRow {
                    src: id(next(nodes)),
                    dst: id(next(nodes)),
                    rel: (next(4) != 0).then(|| rels[next(3)].to_owned()),
                    weight: next(5) as f64 / 4.0,
                })
                .collect();
            let frontier: Vec<String> = (0..1 + next(3)).map(|_| id(next(nodes))).collect();
            let mut seen: std::collections::BTreeSet<String> = frontier.iter().cloned().collect();
            for _ in 0..next(3) {
                seen.insert(id(next(nodes)));
            }
            let direction = [Direction::Out, Direction::In, Direction::Both][next(3)];
            let rel: Option<Vec<String>> = (next(2) == 0).then(|| vec![rels[next(3)].to_owned()]);
            let fan_out = 1 + next(6);
            let got = next_frontier(&edges, &frontier, &seen, direction, rel.as_deref(), fan_out);
            let (want, want_cut) =
                naive(&edges, &frontier, &seen, direction, rel.as_deref(), fan_out);
            assert_eq!(got.found, want, "{edges:?} from {frontier:?} {direction:?}");
            assert_eq!(got.cut, want_cut);
        }
    }

    fn refused_by_schema(source: &GraphSource, searched: &crate::attrs::AttrSchema) -> ItzmaError {
        source
            .check_schemas(searched)
            .expect_err("the schemas should refuse it")
    }

    #[tokio::test]
    async fn the_link_must_be_an_indexed_set_of_strings_of_the_searched_namespace() {
        use crate::attrs::{AttrSchema, AttrType};
        let source = valid().await;
        source.check_schemas(&good_searched()).expect("valid");
        assert!(matches!(
            refused_by_schema(&source, &AttrSchema::new()),
            ItzmaError::UnknownAttr { .. }
        ));
        for attrs in [
            AttrSchema::new().field("entities", AttrType::TextSet),
            AttrSchema::new().indexed_field("entities", AttrType::Text),
            AttrSchema::new().indexed_field("entities", AttrType::NumberSet),
        ] {
            assert!(matches!(
                refused_by_schema(&source, &attrs),
                ItzmaError::InvalidQuery(why) if why.contains("indexed set<string>")
            ));
        }
    }

    #[tokio::test]
    async fn the_edge_fields_must_suit_what_a_walk_reads() {
        use crate::attrs::{AttrSchema, AttrType};
        let with = |attrs| async move {
            GraphSource::new(
                Seeds::Ids(vec!["e1".into()]),
                EdgeSpec::in_namespace(edges_namespace(attrs).await),
                vec![0.5, 0.5],
                "entities",
            )
        };
        // src not indexed: a lookup cannot find edges by it.
        let unindexed = AttrSchema::new()
            .field("src", AttrType::Text)
            .indexed_field("dst", AttrType::Text);
        assert!(matches!(
            refused_by_schema(&with(unindexed).await, &good_searched()),
            ItzmaError::InvalidQuery(why) if why.contains("lookup")
        ));
        // dst not declared at all.
        let missing = AttrSchema::new().indexed_field("src", AttrType::Text);
        assert!(matches!(
            refused_by_schema(&with(missing).await, &good_searched()),
            ItzmaError::UnknownAttr { .. }
        ));
        // The optional fields may be absent, but not the wrong type.
        let bare = AttrSchema::new()
            .indexed_field("src", AttrType::Text)
            .indexed_field("dst", AttrType::Text);
        with(bare.clone())
            .await
            .check_schemas(&good_searched())
            .expect("rel and weight are optional");
        let relation_needed = with(bare.clone()).await.rel(&["cites"]);
        assert!(matches!(
            refused_by_schema(&relation_needed, &good_searched()),
            ItzmaError::UnknownAttr { .. }
        ));
        let bad_rel = bare.clone().field("rel", AttrType::Number);
        assert!(matches!(
            refused_by_schema(&with(bad_rel).await, &good_searched()),
            ItzmaError::InvalidQuery(why) if why.contains("rel")
        ));
        let bad_weight = bare.field("weight", AttrType::Text);
        assert!(matches!(
            refused_by_schema(&with(bad_weight).await, &good_searched()),
            ItzmaError::InvalidQuery(why) if why.contains("weight")
        ));
    }

    #[tokio::test]
    async fn nearest_seeds_must_share_the_vectors_dimension() {
        let mut source = valid().await.entities_in(namespace("entities").await);
        source.seeds = Seeds::Nearest { k: 2 };
        // `namespace` makes dimension 1; the vector has 2 components.
        assert!(matches!(
            refused_by_schema(&source, &good_searched()),
            ItzmaError::DimensionMismatch {
                expected: 1,
                got: 2
            }
        ));
        source.vector = vec![0.5];
        source
            .check_schemas(&good_searched())
            .expect("same dimension");
    }
}
