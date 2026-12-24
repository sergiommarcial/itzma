//! The exhaustive reference for a graph walk.
//!
//! The engine reads a hop with two `lookup` calls and cuts it with
//! [`next_frontier`](super::graph::next_frontier). This walk reads the same
//! hop with a paged `filter` over the edge namespace (every row that touches
//! the frontier, the scan merge and no attribute shortcut a bug could share)
//! and cuts it with arithmetic of its own, so a disagreement between the two
//! is a bug in one of them.

use std::collections::{BTreeSet, HashSet};
use std::future::Future;
use std::sync::Arc;

use object_store::ObjectStore;

use crate::budget::ReadBudget;
use crate::error::Result;
use crate::filter::FilterOptions;
use crate::layer::Layer;
use crate::manifest::Manifest;
use crate::namespace::{Namespace, SharedTail};
use crate::predicate::Predicate;
use crate::retrieval::graph::Walked;
use crate::retrieval::{Direction, GraphSource, Snapshot};

/// Rows a page of the scan asks for.
const PAGE: usize = 10_000;

impl Namespace {
    /// The entities `graph`'s walk reaches from `seeds`, by scanning this
    /// namespace's edge records on `manifest` and `tail`.
    pub(crate) async fn scan_walk<F, Fut>(
        &self,
        graph: &GraphSource,
        seeds: &[String],
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        store: &dyn ObjectStore,
    ) -> Result<Walked>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let spec = &graph.edges;
        let mut reached: BTreeSet<String> = seeds.iter().cloned().collect();
        let mut frontier: HashSet<String> = reached.iter().cloned().collect();
        let (mut hops, mut edges_read, mut cut) = (0, 0, 0);
        for _ in 0..graph.hops {
            if frontier.is_empty() {
                break;
            }
            hops += 1;
            let names: Vec<String> = frontier.iter().cloned().collect();
            let mut touching = Vec::new();
            if graph.direction != Direction::In {
                touching.push(Predicate::TextIn {
                    field: spec.src.clone(),
                    values: names.clone(),
                });
            }
            if graph.direction != Direction::Out {
                touching.push(Predicate::TextIn {
                    field: spec.dst.clone(),
                    values: names,
                });
            }
            let mut wanted = Predicate::Or(touching);
            if let Some(own) = &spec.filter {
                wanted = Predicate::And(vec![wanted, (**own).clone()]);
            }
            // (weight, entity at the far end) for every edge leaving the frontier.
            let mut reachable: Vec<(f64, String)> = Vec::new();
            let mut after: Option<String> = None;
            loop {
                let mut options = FilterOptions::default().limit(PAGE);
                if let Some(id) = &after {
                    options = options.after(id.clone());
                }
                let page = self
                    .filter_once(store, &wanted, &options, manifest, tail.get(), budget)
                    .await?;
                for row in page.rows {
                    let Some(attrs) = row.attrs else { continue };
                    let name = |field: &str| attrs.get(field).and_then(|v| v.as_str());
                    let (Some(from), Some(to)) = (name(&spec.src), name(&spec.dst)) else {
                        continue;
                    };
                    edges_read += 1;
                    let allowed = graph.rel.as_ref().is_none_or(|rels| {
                        name(&spec.rel).is_some_and(|r| rels.iter().any(|w| w == r))
                    });
                    if !allowed {
                        continue;
                    }
                    let weight = attrs
                        .get(&spec.weight)
                        .and_then(|w| w.as_f64())
                        .filter(|w| w.is_finite())
                        .unwrap_or(0.0);
                    if graph.direction != Direction::In && frontier.contains(from) {
                        reachable.push((weight, to.to_owned()));
                    }
                    if graph.direction != Direction::Out && frontier.contains(to) {
                        reachable.push((weight, from.to_owned()));
                    }
                }
                match page.next {
                    Some(id) => after = Some(id),
                    None => break,
                }
            }
            // Heaviest first, ties by id; an entity counts once, at its heaviest edge.
            reachable.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut found: Vec<String> = Vec::new();
            let mut taken: HashSet<&str> = HashSet::new();
            for (_, id) in &reachable {
                if !reached.contains(id) && taken.insert(id) {
                    found.push(id.clone());
                }
            }
            cut += found.len().saturating_sub(graph.fan_out);
            found.truncate(graph.fan_out);
            reached.extend(found.iter().cloned());
            frontier = found.into_iter().collect();
        }
        Ok(Walked {
            visited: reached.into_iter().collect(),
            hops,
            edges_read,
            cut,
            snapshot: Snapshot::default(),
        })
    }
}
