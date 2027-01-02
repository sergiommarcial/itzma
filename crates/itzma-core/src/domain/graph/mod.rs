//! The walk over edge records: one edge as it is read, what a walk
//! found, and the cut of one hop. The request's words are in `graph_spec`.

pub(crate) mod graph_scan;

use crate::retrieval::graph_spec::{Direction, EdgeSpec};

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
    use std::sync::Arc;

    use super::*;
    use crate::document::{Metric, Schema};
    use crate::error::ItzmaError;
    use crate::namespace::Namespace;
    use crate::retrieval::graph_spec::*;
    use crate::retrieval::handle::NamespaceHandle;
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
    async fn edges_namespace(attrs: crate::document::attrs::AttrSchema) -> Arc<Namespace> {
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

    fn good_edges() -> crate::document::attrs::AttrSchema {
        use crate::document::attrs::{AttrSchema, AttrType};
        AttrSchema::new()
            .indexed_field("src", AttrType::Text)
            .indexed_field("dst", AttrType::Text)
            .field("rel", AttrType::Text)
            .field("weight", AttrType::Number)
    }

    /// The searched namespace's attributes: an indexed `entities` set.
    fn good_searched() -> crate::document::attrs::AttrSchema {
        use crate::document::attrs::{AttrSchema, AttrType};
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
        assert_eq!(NamespaceHandle(a.clone()), NamespaceHandle(a.clone()));
        assert_ne!(NamespaceHandle(a), NamespaceHandle(b));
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

    fn refused_by_schema(
        source: &GraphSource,
        searched: &crate::document::attrs::AttrSchema,
    ) -> ItzmaError {
        source
            .check_schemas(searched)
            .expect_err("the schemas should refuse it")
    }

    #[tokio::test]
    async fn the_link_must_be_an_indexed_set_of_strings_of_the_searched_namespace() {
        use crate::document::attrs::{AttrSchema, AttrType};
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
        use crate::document::attrs::{AttrSchema, AttrType};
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
