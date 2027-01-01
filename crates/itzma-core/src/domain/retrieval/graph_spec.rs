//! The graph source's request types.
//!
//! A graph is stored as ordinary records: chunks that name the entities they
//! mention in a `set<string>` attribute, entities with a vector, and edges
//! with indexed `src` and `dst` strings. A [`GraphSource`] walks one or two
//! hops over the edges from some seed entities and returns the chunks that
//! mention what the walk reached, ranked against the source's vector.
//!
//! An adjacency-set fast path is decided against. An exhaustive
//! request walks the edges with `filter` instead, in `graph_scan`.

use serde::{Deserialize, Serialize};

use super::handle::NamespaceHandle;
use crate::error::{ItzmaError, Result};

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
    pub filter: Option<Box<crate::document::predicate::Predicate>>,
    /// The edges namespace. Not part of the serialized request.
    #[serde(skip)]
    pub namespace: Option<NamespaceHandle>,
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
    pub fn in_namespace(namespace: impl Into<NamespaceHandle>) -> Self {
        Self {
            src: default_src(),
            dst: default_dst(),
            rel: default_rel(),
            weight: default_weight(),
            filter: None,
            namespace: Some(namespace.into()),
        }
    }

    /// Set the edge `filter` field: cross only the edges that pass it, or
    /// every edge for `None`.
    #[must_use]
    pub fn filter(mut self, filter: Option<crate::document::predicate::Predicate>) -> Self {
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
/// a grouping attribute of the searched namespace; on the spike's
/// fixture a cap of 10 per group did not lower NDCG.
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
    pub entities: Option<NamespaceHandle>,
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
    Some(crate::dense::DEFAULT_RERANK)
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
    pub fn edges_in(mut self, edges: impl Into<NamespaceHandle>) -> Self {
        self.edges.namespace = Some(edges.into());
        self
    }

    /// Search `entities` for [`Seeds::Nearest`].
    #[must_use]
    pub fn entities_in(mut self, entities: impl Into<NamespaceHandle>) -> Self {
        self.entities = Some(entities.into());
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
    pub(crate) fn check_schemas(
        &self,
        searched: &crate::document::attrs::AttrSchema,
    ) -> Result<()> {
        use crate::document::attrs::AttrType;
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
                crate::document::predicate::check_predicate(handle.0.schema(), filter)?;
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
