//! The graph source: a walk over edge records, then a search.

use super::*;

impl Namespace {
    /// A graph source's records against `read`'s manifest and `tail`: the
    /// seeds, a walk over the edges namespace on one state of its own, and
    /// then the one dense engine over the records that name what the walk
    /// reached, under the request's own filter.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn graph_once(
        &self,
        request: &SearchRequest,
        at: usize,
        graph: &crate::retrieval::GraphSource,
        read: &SearchRead<'_>,
        tail: impl Future<Output = Result<Arc<Layer>>>,
        tracing: Option<&Tracing<'_>>,
        (memo, given): (&WalkMemo, Option<&[String]>),
    ) -> Result<SourceList> {
        let depth = request.depth_of(at);
        let kept = memo
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        // A later round reuses the walk unless another source's deeper list
        // changed the seeds.
        let (walked, run) = match kept {
            Some((seeds, walked, run)) if seeds.as_deref() == given => (walked, run),
            _ => {
                let done = self
                    .graph_walk(graph, read.budget, (tracing.is_some(), false), given)
                    .await?;
                *memo.0.lock().unwrap_or_else(PoisonError::into_inner) =
                    Some((given.map(<[String]>::to_vec), done.0.clone(), done.1));
                done
            }
        };
        let run = Some(run);
        if walked.visited.is_empty() {
            return Ok(SourceList {
                kind: SourceKind::Dense,
                truncated: false,
                graph: run,
                hits: Vec::new(),
            });
        }
        let options = QueryOptions::default()
            .rerank(graph.rerank)
            .nprobe(graph.nprobe)
            .filter(Some(reached_filter(request, graph, &walked)));
        let hits = self
            .query_once(None, &graph.vector, depth, &options, read, tail)
            .await?;
        Ok(SourceList {
            kind: SourceKind::Dense,
            truncated: read.budget.truncated(),
            graph: run,
            hits: hits
                .into_iter()
                .map(|hit| ListedHit {
                    id: hit.id,
                    raw: Some(hit.distance),
                    attrs: hit.attrs,
                })
                .collect(),
        })
    }

    /// A graph source's seeds and walk: the seeds as the request names them
    /// or as the entities namespace ranks them, then the walk over the edges
    /// on one state of their own.
    pub(super) async fn graph_walk(
        &self,
        graph: &crate::retrieval::GraphSource,
        budget: &ReadBudget,
        (traced, scan): (bool, bool),
        given: Option<&[String]>,
    ) -> Result<(crate::graph::Walked, crate::retrieval::GraphTrace)> {
        use crate::retrieval::Seeds;
        let Some(edges) = graph.edges.namespace.as_ref() else {
            return Err(ItzmaError::InvalidQuery(
                "a graph source needs an edges namespace handle",
            ));
        };
        let seeds: Vec<String> = match &graph.seeds {
            Seeds::Ids(ids) => ids.clone(),
            Seeds::FromSource { .. } => {
                given
                    .map(<[String]>::to_vec)
                    .ok_or(ItzmaError::InvalidQuery(
                        "a graph source's seeds wait for another source",
                    ))?
            }
            Seeds::Nearest { k } => {
                let Some(entities) = graph.entities.as_ref() else {
                    return Err(ItzmaError::InvalidQuery(
                        "nearest seeds need an entities namespace handle",
                    ));
                };
                entities
                    .0
                    .query_with(&graph.vector, *k, &QueryOptions::default().exact(scan))
                    .await?
                    .into_iter()
                    .map(|hit| hit.id)
                    .collect()
            }
        };
        // The walk reads the edges namespace's store, not the chunks', so a
        // traced request counts it on a store of its own.
        let counted = traced.then(|| Counted::over(&edges.0.query_store));
        let walked = edges
            .0
            .walk_edges(graph, &seeds, budget, counted.as_ref(), scan)
            .await?;
        let (requests, bytes) = counted
            .as_ref()
            .map_or((0, 0), |counted| counted.paths.under(""));
        let run = crate::retrieval::GraphTrace {
            hops: walked.hops,
            edges_read: walked.edges_read as u64,
            cut: walked.cut as u64,
            snapshot: walked.snapshot,
            requests,
            bytes,
        };
        Ok((walked, run))
    }

    /// The entities `graph`'s walk reaches from `seeds` over this namespace's
    /// edge records, on one state of it. A stale read replans this walk alone;
    /// the state it ended on is in the answer. A cursor page that finds the
    /// edges at another state than its first page did is
    /// [`CursorExpired`](ItzmaError::CursorExpired): there is no history to
    /// read the old state back from.
    pub(super) async fn walk_edges(
        &self,
        graph: &crate::retrieval::GraphSource,
        seeds: &[String],
        budget: &ReadBudget,
        counted: Option<&Counted>,
        scan: bool,
    ) -> Result<crate::graph::Walked> {
        let store: &dyn ObjectStore = counted.map_or(&*self.query_store, |c| &*c.store);
        let mut plan = self.views.plan(&self.reader(budget)).await?;
        let mut attempts = 1;
        loop {
            if let Some(counted) = counted {
                counted.paths.reset();
            }
            let mut reader = self.reader(budget);
            reader.query_store = store;
            let seq = AtomicU64::new(0);
            let tail = SharedTail::new(|| async {
                let state = self.views.tail_state(&reader, &plan).await?;
                seq.store(state.last_seq, Ordering::Relaxed);
                Ok::<_, ItzmaError>(state.layer.clone())
            });
            match self
                .walk_state(graph, seeds, &plan.manifest, &tail, budget, (store, scan))
                .await
            {
                Err(err) if is_stale_read(&err) && attempts < MAX_READ_ATTEMPTS => {
                    plan = self.views.replan(&self.reader(budget), &plan, err).await?;
                    attempts += 1;
                }
                Ok(mut walked) => {
                    walked.snapshot = Snapshot {
                        generation: plan.manifest.generation,
                        seq: seq.load(Ordering::Relaxed),
                    };
                    match graph.edges_at {
                        Some(first) if first != walked.snapshot => {
                            return Err(ItzmaError::CursorExpired {
                                generation: first.generation,
                            });
                        }
                        _ => return Ok(walked),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// One pass of [`walk_edges`](Self::walk_edges) against one manifest and
    /// tail: each hop is a `lookup` on `src` and one on `dst` (one of them
    /// for a direction), run together. Never a `filter`, which reads every id
    /// block of the namespace, except for the exhaustive reference, which
    /// scans on purpose (`scan`).
    pub(super) async fn walk_state<F, Fut>(
        &self,
        graph: &crate::retrieval::GraphSource,
        seeds: &[String],
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        (store, scan): (&dyn ObjectStore, bool),
    ) -> Result<crate::graph::Walked>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        if scan {
            return self
                .scan_walk(graph, seeds, manifest, tail, budget, store)
                .await;
        }
        use crate::graph::{EdgeRow, Walked, next_frontier};
        use crate::retrieval::Direction;
        let spec = &graph.edges;
        let options = GetOptions::default().attrs(scan::AttrColumns::All);
        let decoded = self.decoded();
        let open = get::GetOpen {
            store,
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let mut visited: BTreeSet<String> = seeds.iter().cloned().collect();
        let mut frontier: Vec<String> = visited.iter().cloned().collect();
        let (mut edges_read, mut cut, mut hops) = (0, 0, 0);
        for _ in 0..graph.hops {
            if frontier.is_empty() {
                break;
            }
            hops += 1;
            let values: Vec<&str> = frontier.iter().map(String::as_str).collect();
            let outgoing = graph.direction != Direction::In;
            let incoming = graph.direction != Direction::Out;
            let (out, inn) = futures::try_join!(
                self.edge_lookup(&open, manifest, tail, &spec.src, &values, outgoing),
                self.edge_lookup(&open, manifest, tail, &spec.dst, &values, incoming),
            )?;
            // An edge with both ends in the frontier comes back from both.
            let mut rows: BTreeMap<String, EdgeRow> = BTreeMap::new();
            for (id, attrs) in out.into_iter().chain(inn) {
                if spec
                    .filter
                    .as_ref()
                    .is_some_and(|f| !f.matches(Some(&attrs)))
                {
                    continue;
                }
                if let Some(row) = EdgeRow::from_attrs(&attrs, spec) {
                    rows.insert(id, row);
                }
            }
            edges_read += rows.len();
            let rows: Vec<EdgeRow> = rows.into_values().collect();
            let step = next_frontier(
                &rows,
                &frontier,
                &visited,
                graph.direction,
                graph.rel.as_deref(),
                graph.fan_out,
            );
            cut += step.cut;
            visited.extend(step.found.iter().cloned());
            frontier = step.found;
        }
        Ok(Walked {
            visited: visited.into_iter().collect(),
            hops,
            edges_read,
            cut,
            snapshot: Snapshot::default(),
        })
    }

    /// The live edge records holding one of `values` in `field`, as
    /// `(id, attributes)`; none when `wanted` is false.
    pub(super) async fn edge_lookup<F, Fut>(
        &self,
        open: &get::GetOpen<'_>,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        field: &str,
        values: &[&str],
        wanted: bool,
    ) -> Result<Vec<(String, serde_json::Value)>>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        if !wanted {
            return Ok(Vec::new());
        }
        get::check_lookup(&self.schema.attrs, field, values)?;
        let found = get::run_wanted(
            open,
            manifest,
            tail.get(),
            &get::Wanted::Lookup { field, values },
        )
        .await?;
        let (records, _missing) = get::lookup_answer(found, field, values, &scan::AttrColumns::All);
        Ok(records
            .into_iter()
            .map(|record| (record.id, record.attrs.unwrap_or_default()))
            .collect())
    }

    /// A graph source as an exhaustive search answers it: the seeds by an
    /// exact scan, the walk by `filter` scans of the edges with arithmetic of
    /// its own (`graph::graph_scan`), and every record naming a reached
    /// entity scored with no index. The reference the engine is checked
    /// against.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn graph_exhaustive(
        &self,
        request: &SearchRequest,
        at: usize,
        graph: &crate::retrieval::GraphSource,
        manifest: &Manifest,
        tail: impl Future<Output = Result<Arc<Layer>>>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
        given: Option<&[String]>,
    ) -> Result<SourceList> {
        let (walked, run) = self
            .graph_walk(graph, budget, (tracing.is_some(), true), given)
            .await?;
        let run = Some(run);
        let mut hits = Vec::new();
        if !walked.visited.is_empty() {
            let scorer = Arc::new(exhaustive::Scorer::Dense {
                metric: self.schema.metric,
                vector: graph.vector.as_slice().into(),
            });
            let open = self.exhaustive_open(manifest, budget, false, tracing);
            let mut lists = exhaustive::run(
                &open,
                manifest,
                tail,
                Some(reached_filter(request, graph, &walked)),
                std::slice::from_ref(&scorer),
                &[request.depth_of(at)],
                tracing.map(|t| t.recorder),
            )
            .await?;
            hits = lists.pop().unwrap_or_default();
        }
        Ok(SourceList {
            kind: SourceKind::Dense,
            truncated: false,
            graph: run,
            hits: hits
                .into_iter()
                .map(|hit| ListedHit {
                    id: hit.id,
                    raw: Some(hit.distance),
                    attrs: hit.attrs,
                })
                .collect(),
        })
    }
}
