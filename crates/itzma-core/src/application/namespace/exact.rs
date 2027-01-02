//! The exhaustive pass of a search.

use super::*;

impl Namespace {
    /// The lists of an exhaustive hybrid search against `manifest` and the
    /// one folded `tail`: one pass over the namespace scores every dense and
    /// sparse source, and the lookup sources run on the same state.
    pub(super) async fn exhaustive_lists<F, Fut>(
        &self,
        request: &SearchRequest,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Vec<SourceList>>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let mut scorers = Vec::new();
        let mut depths = Vec::new();
        for (at, source) in request.sources.iter().enumerate() {
            let (scorer, depth) = match source {
                SourceSpec::Dense(_) => (Some(self.scorer_of(source)?), request.depth_of(at)),
                SourceSpec::Sparse(_) => (Some(self.scorer_of(source)?), request.depth_of(at)),
                SourceSpec::Lookup(_) => (None, 0),
                SourceSpec::Named(_) | SourceSpec::Similar(_) => (Some(self.scorer_of(source)?), 0),
                SourceSpec::GeoNearest(_) => (Some(self.scorer_of(source)?), request.depth_of(at)),
                // A graph source scans on its own, in `graph_exhaustive`.
                SourceSpec::Graph(_) => (None, 0),
            };
            if let Some(scorer) = scorer {
                scorers.push(scorer);
                depths.push(depth);
            }
        }
        let with_sparse = scorers
            .iter()
            .any(|scorer| matches!(**scorer, exhaustive::Scorer::Sparse(_)));
        // Every scorer shares one pass, so one recorder: the first scorer
        // source's tracing is the pass's.
        let pass_tracing = tracings.and_then(|t| {
            request
                .sources
                .iter()
                .position(|source| !matches!(source, SourceSpec::Lookup(_) | SourceSpec::Graph(_)))
                .map(|at| &t[at])
        });
        let open = self.exhaustive_open(manifest, budget, with_sparse, pass_tracing);
        let passes = async {
            if scorers.is_empty() {
                return Ok(Vec::new());
            }
            exhaustive::run(
                &open,
                manifest,
                tail.get(),
                request.filter.clone(),
                &scorers,
                &depths,
                pass_tracing.map(|t| t.recorder),
            )
            .await
        };
        let lookups = futures::future::try_join_all(request.sources.iter().enumerate().map(
            |(at, source)| async move {
                match source {
                    SourceSpec::Lookup(_) => self
                        .source_once(
                            request,
                            at,
                            manifest,
                            tail.get(),
                            budget,
                            tracings.map(|t| &t[at]),
                            &WalkMemo::default(),
                            None,
                        )
                        .await
                        .map(Some),
                    SourceSpec::Graph(graph) if request.waits_on(at).is_none() => self
                        .graph_exhaustive(
                            request,
                            at,
                            graph,
                            manifest,
                            tail.get(),
                            budget,
                            tracings.map(|t| &t[at]),
                            None,
                        )
                        .await
                        .map(Some),
                    _ => Ok(None),
                }
            },
        ));
        let (mut ranked, lookups) = futures::try_join!(passes, lookups)?;
        ranked.reverse();
        let mut lists = Vec::with_capacity(request.sources.len());
        for (source, lookup) in request.sources.iter().zip(lookups) {
            lists.push(match (source, lookup) {
                (_, Some(list)) => list,
                // Answered below, once the source it waits for has its list.
                (SourceSpec::Graph(_), None) => SourceList {
                    kind: SourceKind::Dense,
                    truncated: false,
                    graph: None,
                    hits: Vec::new(),
                },
                (source, None) => {
                    let hits = ranked.pop().unwrap_or_default();
                    let sparse = matches!(source, SourceSpec::Sparse(_));
                    SourceList {
                        graph: None,
                        kind: if sparse {
                            SourceKind::Sparse
                        } else {
                            SourceKind::Dense
                        },
                        truncated: false,
                        hits: hits
                            .into_iter()
                            .map(|hit| ListedHit {
                                id: hit.id,
                                // The scorer's distance: negated for a sparse source.
                                raw: Some(if sparse { -hit.distance } else { hit.distance }),
                                attrs: hit.attrs,
                            })
                            .collect(),
                    }
                }
            });
        }
        for at in 0..request.sources.len() {
            let (Some(from), SourceSpec::Graph(graph)) =
                (request.waits_on(at), &request.sources[at])
            else {
                continue;
            };
            let seeds = seeds_from_list(request, at, lists.get(from));
            lists[at] = self
                .graph_exhaustive(
                    request,
                    at,
                    graph,
                    manifest,
                    tail.get(),
                    budget,
                    tracings.map(|t| &t[at]),
                    Some(&seeds),
                )
                .await?;
        }
        Ok(lists)
    }

    /// What an exhaustive pass reads: every live segment and the tail
    /// through one forward merge, no index and no cache.
    pub(super) fn exhaustive_open<'a>(
        &'a self,
        manifest: &'a Manifest,
        budget: &'a ReadBudget,
        with_sparse: bool,
        tracing: Option<&'a Tracing<'a>>,
    ) -> scan::merge::Open<'a> {
        scan::merge::Open {
            store: tracing.map_or(&*self.query_store, |t| t.store),
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            attr_indexes: &manifest.attr_indexes,
            attrs: &self.schema.attrs,
            decoded: None,
            predicate: None,
            after: None,
            until: None,
            project: None,
            mode: scan::merge::Mode::Forward {
                window_bytes: scan::merge::window_bytes(
                    self.read_budget,
                    manifest.live_segments.len() + 1,
                ),
            },
            with_sparse,
        }
    }
}
