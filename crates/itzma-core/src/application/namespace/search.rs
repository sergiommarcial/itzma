//! The search pipeline: its sources, fusion, rounds and finishing.

use super::*;

impl Namespace {
    /// Search one dense or sparse source and report the state that answered.
    ///
    /// The exhaustive mode scans every live record within the read budget.
    /// Optional tracing reports how the search handled candidates.
    ///
    /// # Errors
    ///
    /// Input validation errors and errors reading the namespace, including
    /// [`ItzmaError::ReadBudgetExceeded`]. A request with a cursor fails with
    /// [`ItzmaError::CursorExpired`] when the namespace has changed since the
    /// cursor was made (a write, a compaction or an index build), since there
    /// is no history to read the old state from.
    ///
    /// ```
    /// # async fn example(ns: &itzma_core::Namespace) -> itzma_core::Result<()> {
    /// use itzma_core::SearchRequest;
    /// let response = ns.search(&SearchRequest::dense(vec![0.0], 1)).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn search(&self, request: &SearchRequest) -> Result<SearchResponse> {
        request.check(&self.schema)?;
        let (resume, inner) = match crate::retrieval::cursor::open(request)? {
            Some((resume, inner)) => (Some(resume), Some(inner)),
            None => (None, None),
        };
        let mut response = self
            .search_checked(inner.as_ref().unwrap_or(request))
            .await?;
        request.stamp_labels(&mut response);
        crate::retrieval::cursor::close(request, resume, &mut response)?;
        if !request.facets.is_empty() {
            let counted = std::mem::take(&mut response.facets);
            response.facets = facet::assemble(&request.facets, counted, &response.hits);
        }
        Ok(response)
    }

    pub(super) async fn search_checked(&self, request: &SearchRequest) -> Result<SearchResponse> {
        request.check(&self.schema)?;
        if request
            .sources
            .iter()
            .any(|source| matches!(source, SourceSpec::Named(_)))
        {
            // A namespace below the named vector level cannot hold the
            // sidecars; refuse before reading anything.
            self.ensure_wal_level(wal::NAMED_VECTORS_FORMAT_VERSION)
                .await?;
        }
        if request.fused() || request.ranked() {
            return self.search_hybrid(request).await;
        }
        let [source] = request.sources.as_slice() else {
            return Err(ItzmaError::InvalidQuery("search takes one source"));
        };
        if let SourceSpec::Lookup(lookup) = source {
            return self.search_lookup(request, lookup).await;
        }
        let tracing = (request.trace != TraceLevel::Off).then(|| {
            let paths = Arc::new(PathTally::default());
            let store = TallyStore::new(Arc::clone(&self.query_store), Arc::clone(&paths));
            (paths, store, Recorder::new(request.trace))
        });
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempts = 1;
        let (hits, snapshot) = loop {
            if let Some((paths, _, _)) = &tracing {
                paths.reset();
            }
            let traced = tracing
                .as_ref()
                .map(|(_, store, recorder)| (store as &dyn ObjectStore, recorder));
            let read = SearchRead::new(self, &plan, &budget, traced);
            let mut reader = self.reader(&budget);
            reader.query_store = read.store;
            let seq = AtomicU64::new(0);
            let tail = async {
                let state = self.views.tail_state(&reader, &plan).await?;
                seq.store(state.last_seq, Ordering::Relaxed);
                Ok::<_, ItzmaError>(state.layer.clone())
            };
            let result = if request.top_k == 0 {
                tail.await.map(|_| Vec::new())
            } else {
                self.search_once(request, source, &read, tail).await
            };
            match result {
                Err(err) if is_stale_read(&err) && attempts < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempts += 1;
                }
                result => {
                    break (
                        result?,
                        Snapshot {
                            generation: plan.manifest.generation,
                            seq: seq.load(Ordering::Relaxed),
                        },
                    );
                }
            }
        };
        let trace = tracing.map(|(paths, _, recorder)| {
            recorder.finish(request.top_k, &hits, snapshot, attempts, &paths, &self.id)
        });
        let sparse = matches!(source, SourceSpec::Sparse(_));
        let mut hits: Vec<SearchHit> = hits
            .into_iter()
            .enumerate()
            .map(|(at, hit)| SearchHit::of_engine_hit(hit, at as u32 + 1, sparse))
            .collect();
        if let Some(geo) = &request.geo_distance {
            hits.iter_mut().for_each(|hit| hit.measure(geo));
        }
        Ok(SearchResponse {
            hits,
            snapshot,
            trace,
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
        })
    }

    /// Run several searches on one snapshot, sharing their reads.
    ///
    /// Every request is answered as [`search`](Self::search) would answer it
    /// on the state the batch starts from: one manifest and one WAL tail, so
    /// every response carries the same [`Snapshot`]. A write
    /// that lands while the batch runs is not seen by any member. Members run
    /// concurrently and identical fetches (the same object and range) go to
    /// the store once; each member's own read budget and trace stay its own.
    ///
    /// The result has one entry per request, in order. A request that is
    /// invalid, or fails for any reason, gets its own `Err` and the others
    /// still run.
    ///
    /// # Errors
    ///
    /// The whole call fails, before any read, for an empty batch or one over
    /// [`MAX_BATCH`] requests, and on a failed manifest read.
    ///
    /// # Example
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema, SearchRequest};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str, x: f32| Document { id: id.into(), vector: vec![x], attrs: None, sparse: None, payload: None, named: Default::default() };
    /// ns.upsert(vec![doc("a", 1.0), doc("b", 3.0)]).await?;
    ///
    /// let answers = ns
    ///     .search_batch(&[
    ///         SearchRequest::dense(vec![0.0], 1),
    ///         SearchRequest::dense(vec![4.0], 1),
    ///     ])
    ///     .await?;
    /// assert_eq!(answers[0].as_ref().unwrap().hits[0].id, "a");
    /// assert_eq!(answers[1].as_ref().unwrap().hits[0].id, "b");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn search_batch(
        &self,
        requests: &[SearchRequest],
    ) -> Result<Vec<Result<SearchResponse>>> {
        if requests.is_empty() {
            return Err(ItzmaError::InvalidQuery("a batch needs a request"));
        }
        if requests.len() > MAX_BATCH {
            return Err(ItzmaError::InvalidQuery(
                "a batch holds at most 256 requests",
            ));
        }
        let mut results: Vec<Option<Result<SearchResponse>>> =
            requests.iter().map(|_| None).collect();
        let mut attempt = 1;
        // The plan and the tail are read under a budget of their own, renewed
        // for each attempt as a single search renews its.
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        loop {
            let views = match self.views.tail_state(&self.reader(&budget), &plan).await {
                Ok(tail) => view::Views::pinned_to(&plan, tail),
                // A fence or a missing object under the manifest just
                // loaded: the batch was behind. Plan again, or fail with
                // it when the manifest has not moved.
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    match self.views.moved(&self.reader(&budget), &plan).await? {
                        Some(fresh) => {
                            plan = fresh;
                            attempt += 1;
                            continue;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            };
            let fork = self.batch_fork(views);
            let ran: Vec<(usize, Result<SearchResponse>)> =
                futures::stream::iter(0..requests.len())
                    .map(|at| {
                        let fork = &fork;
                        async move { (at, fork.search(&requests[at]).await) }
                    })
                    .buffer_unordered(batch::BATCH_PARALLEL)
                    .collect()
                    .await;
            for (at, result) in ran {
                results[at] = Some(result);
            }
            let stale = results
                .iter()
                .flatten()
                .any(|r| r.as_ref().is_err_and(is_stale_read));
            if !stale || attempt >= MAX_READ_ATTEMPTS {
                break;
            }
            // A stale read in any member moves the whole batch together; an
            // unchanged manifest means the object really is missing.
            budget = ReadBudget::new(self.read_budget);
            match self.views.moved(&self.reader(&budget), &plan).await? {
                Some(fresh) => plan = fresh,
                None => break,
            }
            attempt += 1;
        }
        Ok(results.into_iter().flatten().collect())
    }

    /// A handle for one attempt of a batch: this one's settings, the views
    /// the batch pinned, and a store that shares identical reads.
    pub(super) fn batch_fork(&self, views: view::Views) -> Namespace {
        Namespace {
            store: Arc::clone(&self.store),
            query_store: Arc::new(batch::BatchStore::new(Arc::clone(&self.query_store))),
            id: self.id.clone(),
            schema: self.schema.clone(),
            // Nothing written by this handle is read through the fork's own
            // hint: the pinned tail is the state the batch answers from.
            next_seq: AtomicU64::new(1),
            wal_level: AtomicU32::new(self.wal_level.load(Ordering::Relaxed)),
            read_budget: self.read_budget,
            fetch_policy: self.fetch_policy,
            read_policy: self.read_policy,
            cached: self.cached,
            upload: Uploader::default(),
            decoded_cache: self.decoded_cache.clone(),
            views,
        }
    }

    /// A `search` whose source is a lookup: the lookup's records in its
    /// order, the request's filter applied to them like to any source, cut
    /// at `top_k`. `exhaustive` changes nothing: a lookup is exact already.
    pub(super) async fn search_lookup(
        &self,
        request: &SearchRequest,
        lookup: &crate::retrieval::LookupSource,
    ) -> Result<SearchResponse> {
        let values: Vec<&str> = lookup.values.iter().map(String::as_str).collect();
        let counted = (request.trace != TraceLevel::Off).then(|| {
            let paths = Arc::new(PathTally::default());
            (
                TallyStore::new(Arc::clone(&self.query_store), paths.clone()),
                paths,
            )
        });
        let traced = counted
            .as_ref()
            .map(|(store, paths)| (store as &dyn ObjectStore, &**paths));
        let (got, attempts) = self
            .lookup_attempts(&lookup.field, &values, &LookupOptions::default(), traced)
            .await?;
        let mut rows = Vec::new();
        let mut hits = Vec::new();
        for record in got.records {
            let eligible = request
                .filter
                .as_ref()
                .is_none_or(|p| p.matches(record.attrs.as_ref()));
            rows.push(crate::retrieval::trace::RowRecord {
                id: record.id.clone(),
                reason: (!eligible).then_some(crate::retrieval::DropReason::Ineligible),
                distance: None,
            });
            if eligible && hits.len() < request.top_k {
                let mut hit = SearchHit {
                    id: record.id,
                    score: None,
                    sources: vec![SourceMatch {
                        source: 0,
                        raw: None,
                        rank: hits.len() as u32 + 1,
                        label: None,
                    }],
                    attrs: record.attrs,
                    geo_distance_m: None,
                    explanation: None,
                    group: None,
                };
                if let Some(geo) = &request.geo_distance {
                    hit.measure(geo);
                }
                hits.push(hit);
            }
        }
        let trace = (request.trace != TraceLevel::Off).then(|| {
            let recorder = Recorder::new(request.trace);
            recorder.begin(
                vec![crate::retrieval::SourceLabel::Lookup {
                    field: lookup.field.clone(),
                }],
                false,
            );
            recorder.batch(
                0,
                crate::retrieval::trace::BatchRecord {
                    rows,
                    rest_lower_bound: None,
                    exhausted: true,
                },
            );
            // The page's cut is by position; the trace's page stage reads
            // only the ids and the count.
            let page: Vec<Hit> = hits
                .iter()
                .map(|hit| Hit {
                    id: hit.id.clone(),
                    distance: 0.0,
                    attrs: None,
                })
                .collect();
            recorder.finish(
                request.top_k,
                &page,
                got.snapshot,
                attempts,
                counted
                    .as_ref()
                    .map_or(&PathTally::default(), |(_, paths)| &**paths),
                &self.id,
            )
        });
        Ok(SearchResponse {
            hits,
            snapshot: got.snapshot,
            trace,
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
        })
    }

    /// A `search` of several sources, or of one under reciprocal rank
    /// fusion: every source on one snapshot, one budget and the
    /// request's filter, each returning its best records, fused.
    pub(super) async fn search_hybrid(&self, request: &SearchRequest) -> Result<SearchResponse> {
        // A traced request gives each engine its own recorder and counting
        // store, so two sources reading one segment do not count each
        // other's requests. The exhaustive pass is one engine for every
        // scorer; each lookup is its own.
        let plan = trace_slots(request);
        let owners: Vec<(Recorder, Counted)> = if request.trace == TraceLevel::Off {
            Vec::new()
        } else {
            plan.iter()
                .map(|_| {
                    (
                        Recorder::new(request.trace),
                        Counted::over(&self.query_store),
                    )
                })
                .collect()
        };
        let tracings: Vec<Tracing<'_>> = if owners.is_empty() {
            Vec::new()
        } else {
            (0..request.sources.len())
                .map(|at| {
                    let slot = plan.iter().position(|slot| slot.contains(&at)).unwrap_or(0);
                    let (recorder, counted) = &owners[slot];
                    Tracing {
                        recorder,
                        store: &*counted.store,
                        paths: &counted.paths,
                    }
                })
                .collect()
        };
        let tracing = (!tracings.is_empty()).then_some(tracings.as_slice());
        // Read once, before any attempt, so a replan measures from the same time.
        let now = request.now.unwrap_or_else(rank::wall_clock_secs);
        let (mut gathered, snapshot, attempts) =
            self.hybrid_attempts(request, now, tracing).await?;
        let finished = match gathered.finished.take() {
            Some(finished) => finished,
            None => finish::finish(request, self.schema.metric, now, &gathered),
        };
        let Finished {
            mut hits,
            group_counts,
            cut_lists,
            mut rank_trace,
            rerank,
        } = finished;
        rank_trace.eligible = gathered.eligible.as_ref().map(|e| (e.live, e.in_scope));
        let facets = facet::counted(&request.facets, gathered.eligible.take(), &cut_lists);
        rank_trace.expansions = (1..=gathered.rounds)
            .map(|round| {
                let total = |round| {
                    (0..request.sources.len())
                        .map(|at| request.depth_in_round(at, round) as u64)
                        .sum::<u64>()
                };
                (total(round - 1), total(round))
            })
            .collect();
        let (rounds, bound) = (gathered.rounds, gathered.bound);
        let (context, parent_snapshot) = match gathered.context.take() {
            Some(built) => {
                rank_trace.context = Some(trace::ContextRecord {
                    placed: built.placed as u64,
                    dropped: built
                        .dropped
                        .into_iter()
                        .map(|(id, why)| {
                            let reason = match why {
                                // Hidden and absent are one reason to the trace.
                                context::Dropped::Restricted | context::Dropped::Missing => {
                                    trace::DropReason::Missing
                                }
                                context::Dropped::OverBudget => trace::DropReason::OverBudget,
                            };
                            (id, reason)
                        })
                        .collect(),
                });
                (built.parents, built.parent_snapshot)
            }
            None => (Vec::new(), None),
        };
        let Gathered { lists, .. } = gathered;
        let walks: Vec<(usize, trace::GraphTrace)> = lists
            .iter()
            .enumerate()
            .filter_map(|(at, list)| list.graph.map(|walk| (at, walk)))
            .collect();
        let graph_snapshot = walks.first().map(|(_, walk)| walk.snapshot);
        let truncated_sources: Vec<usize> = lists
            .iter()
            .enumerate()
            .filter_map(|(at, list)| {
                // A cut walk is reported, but it does not stop the engine's
                // own search of the chunks going deeper.
                let cut = list.graph.is_some_and(|walk| walk.cut > 0);
                (list.truncated || cut).then_some(at)
            })
            .collect();
        // The request as its last round ran it, for the trace's replay.
        let deeper = request.at_round(rounds);
        if let Some(geo) = &request.geo_distance {
            hits.iter_mut().for_each(|hit| hit.measure(geo));
        }
        let trace = (!owners.is_empty()).then(|| {
            let parts = owners
                .into_iter()
                .zip(&plan)
                .map(|((recorder, counted), served)| {
                    // The engine's own list, for the replay's final bound.
                    let (top_k, engine_hits) = match served.as_slice() {
                        [at] if !request.exhaustive && *at < lists.len() => {
                            (deeper.depth_of(*at), engine_hits(&lists[*at]))
                        }
                        _ => (request.top_k, Vec::new()),
                    };
                    recorder.finish_sources(
                        top_k,
                        &engine_hits,
                        &counted.paths,
                        &self.id,
                        &|recorded| served.get(recorded).or(served.last()).copied().unwrap_or(0),
                    )
                })
                .collect();
            trace::hybrid_trace(
                request.trace,
                parts,
                &cut_lists,
                &walks,
                &hits,
                &rank_trace,
                (snapshot, attempts),
            )
        });
        Ok(SearchResponse {
            hits,
            snapshot,
            trace,
            now: request.boosts.iter().any(Boost::uses_now).then_some(now),
            group_counts,
            truncated: bound,
            rounds,
            context,
            parent_snapshot,
            graph_snapshot,
            truncated_sources,
            next: None,
            facets,
            rerank,
        })
    }

    pub(super) async fn hybrid_attempts(
        &self,
        request: &SearchRequest,
        now: i64,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<(Gathered, Snapshot, u32)> {
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempt = 1;
        loop {
            tracings
                .into_iter()
                .flatten()
                .for_each(|trace| trace.paths.reset());
            let mut reader = self.reader(&budget);
            if let Some(first) = tracings.and_then(<[Tracing<'_>]>::first) {
                reader.query_store = first.store;
            }
            let seq = AtomicU64::new(0);
            let tail = SharedTail::new(|| async {
                let state = self.views.tail_state(&reader, &plan).await?;
                seq.store(state.last_seq, Ordering::Relaxed);
                Ok(state.layer.clone())
            });
            let outcome = if request.top_k == 0 && !request.has_eligible_facets() {
                tail.get().await.map(|_| Gathered::default())
            } else {
                self.hybrid_rounds(request, now, &plan.manifest, &tail, &budget, tracings)
                    .await
            };
            match outcome {
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempt += 1;
                }
                done => {
                    return Ok((
                        done?,
                        Snapshot {
                            generation: plan.manifest.generation,
                            seq: seq.load(Ordering::Relaxed),
                        },
                        attempt,
                    ));
                }
            }
        }
    }

    /// The attempt's rounds, and beside them the one pass over every eligible
    /// record when a facet asks for it, on the same manifest, tail and
    /// budget. The pass runs once per attempt, never once per round.
    pub(super) async fn hybrid_rounds<F, Fut>(
        &self,
        request: &SearchRequest,
        now: i64,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Gathered>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let gather = async {
            if request.top_k == 0 {
                return Ok(Gathered::default());
            }
            self.gather_rounds(request, now, manifest, tail, budget, tracings)
                .await
        };
        let (mut gathered, eligible) = futures::try_join!(
            gather,
            self.eligible_facets(request, manifest, tail, budget)
        )?;
        gathered.eligible = eligible;
        Ok(gathered)
    }

    /// The attempt's rounds: the sources and pins once, and when the
    /// diversity stage leaves the page short and a source could say more, again
    /// at twice the depth, on the same manifest, tail and budget. The lists
    /// come back from the last round, so the result is the request at that
    /// depth.
    pub(super) async fn gather_rounds<F, Fut>(
        &self,
        request: &SearchRequest,
        now: i64,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Gathered>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        // One scope per capped source, kept across rounds: a source's
        // `max_bytes` is for the whole request, not for each round.
        let scopes: Vec<Option<ReadBudget>> = request
            .sources
            .iter()
            .map(|source| source.max_bytes().map(|cap| budget.scoped(cap)))
            .collect();
        // A graph source's seeds and walk depend on the attempt's state only,
        // so a later round reuses the first one's.
        let walks: Vec<WalkMemo> = request
            .sources
            .iter()
            .map(|_| WalkMemo::default())
            .collect();
        let mut round = 0u32;
        loop {
            if round > 0 {
                tracings.into_iter().flatten().for_each(|t| t.paths.reset());
            }
            let deeper = request.at_round(round);
            let mut gathered = self
                .hybrid_once(&deeper, manifest, tail, budget, (&scopes, &walks), tracings)
                .await?;
            gathered.rounds = round;
            let Some(diversity) = &request.diversity else {
                return self
                    .attach_context(request, now, manifest, tail, budget, tracings, gathered)
                    .await;
            };
            if request.top_k == 0 {
                return Ok(gathered);
            }
            let finished = self
                .finish_attempt(request, now, &gathered, manifest, tail, budget, tracings)
                .await?;
            // `None` goes on to another round, `Some` stops with that bound.
            let stop = if finished.hits.len() >= request.top_k {
                Some(None)
            } else {
                // A source whose list is shorter than its depth has said
                // everything it has, and one whose last row is already past
                // its own threshold cannot pass it deeper down.
                let open: Vec<usize> = (0..request.sources.len())
                    .filter(|&at| {
                        gathered.lists[at].hits.len() >= request.depth_in_round(at, round)
                            && !gathered.lists[at].truncated
                            && !request.sources[at].past_threshold(&gathered.lists[at])
                    })
                    .collect();
                let grows = open.iter().any(|&at| {
                    request.depth_in_round(at, round + 1) > request.depth_in_round(at, round)
                });
                if open.is_empty() {
                    Some(None)
                } else if round as usize >= diversity.expansion.max_rounds {
                    Some(Some(Bound::Rounds))
                } else if !grows {
                    Some(Some(Bound::Candidates))
                } else {
                    None
                }
            };
            if let Some(bound) = stop {
                gathered.bound = bound;
                gathered.finished = Some(finished);
                return self
                    .attach_context(request, now, manifest, tail, budget, tracings, gathered)
                    .await;
            }
            round += 1;
        }
    }

    /// One attempt: every source at once against `manifest` and the one
    /// folded `tail`, charging one `budget`.
    pub(super) async fn hybrid_once<F, Fut>(
        &self,
        request: &SearchRequest,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        (scopes, walks): (&[Option<ReadBudget>], &[WalkMemo]),
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Gathered>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let lists = async {
            if request.exhaustive {
                return self
                    .exhaustive_lists(request, manifest, tail, budget, tracings)
                    .await;
            }
            // Sources run together, except a graph source whose seeds come
            // from another: it waits for that source's list.
            let waits = |at: usize| request.waits_on(at).is_some();
            let ready =
                futures::future::try_join_all((0..request.sources.len()).map(|at| async move {
                    if waits(at) {
                        return Ok::<_, ItzmaError>(None);
                    }
                    self.source_once(
                        request,
                        at,
                        manifest,
                        tail.get(),
                        scopes[at].as_ref().unwrap_or(budget),
                        tracings.map(|t| &t[at]),
                        &walks[at],
                        None,
                    )
                    .await
                    .map(Some)
                }))
                .await?;
            let mut lists = ready;
            for at in 0..request.sources.len() {
                if let Some(from) = request.waits_on(at) {
                    let seeds = seeds_from_list(request, at, lists[from].as_ref());
                    lists[at] = Some(
                        self.source_once(
                            request,
                            at,
                            manifest,
                            tail.get(),
                            scopes[at].as_ref().unwrap_or(budget),
                            tracings.map(|t| &t[at]),
                            &walks[at],
                            Some(&seeds),
                        )
                        .await?,
                    );
                }
            }
            Ok(lists.into_iter().flatten().collect())
        };
        let pins = self.pins_once(
            request,
            manifest,
            tail,
            budget,
            tracings.and_then(<[Tracing<'_>]>::first),
        );
        let (lists, pins) = futures::try_join!(lists, pins)?;
        let vectors = match &request.diversity {
            Some(diversity) if diversity::needs_vectors(diversity) => {
                self.candidate_vectors(
                    &lists,
                    &pins,
                    manifest,
                    tail,
                    budget,
                    tracings.and_then(<[Tracing<'_>]>::first),
                )
                .await?
            }
            _ => HashMap::new(),
        };
        Ok(Gathered {
            lists,
            pins,
            vectors,
            ..Gathered::default()
        })
    }

    /// [`finish::finish`] with the request's model in the middle: rank, hand
    /// the top of the boosted order to the model, apply what it returned, then
    /// place pins and the page. It runs on the attempt's own manifest and tail
    /// so a projected attribute or payload is read from the same snapshot, and
    /// its payload bytes are charged to the attempt's one budget. A request
    /// with no model is [`finish::finish`] unchanged.
    #[allow(clippy::too_many_arguments)] // the attempt's manifest, tail, budget and tracing
    pub(super) async fn finish_attempt<F, Fut>(
        &self,
        request: &SearchRequest,
        now: i64,
        gathered: &Gathered,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
    ) -> Result<Finished>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let metric = self.schema.metric;
        let Some((spec, model)) = request
            .rerank
            .as_ref()
            .and_then(|spec| spec.handle().map(|model| (spec, model)))
            .filter(|_| request.top_k > 0)
        else {
            return Ok(finish::finish(request, metric, now, gathered));
        };
        let mut staged = finish::rank_stage(request, metric, now, gathered, true);
        let window = spec.window.min(staged.ranked.hits.len());
        if let Some(geo) = &request.geo_distance {
            staged
                .ranked
                .hits
                .iter_mut()
                .take(window)
                .for_each(|hit| hit.measure(geo));
        }
        let planned = rerank::plan_batch(&staged.ranked, model.features(), &request.boosts, window);
        let hits = &staged.ranked.hits[..planned.window];
        let attrs = (!spec.attrs.is_empty()).then(|| rerank::project_attrs(hits, &spec.attrs));
        let payloads = if spec.payloads {
            let options = GetOptions {
                attrs: AttrColumns::None,
                vectors: false,
                payload: true,
                ..GetOptions::default()
            };
            let decoded = self.decoded();
            let open = get::GetOpen {
                store: tracings
                    .and_then(<[Tracing<'_>]>::first)
                    .map_or(&*self.query_store, |t| t.store),
                namespace: &self.id,
                dim: self.schema.dim,
                budget,
                policy: &self.read_policy,
                decoded: decoded.as_ref(),
                options: &options,
            };
            let ids: BTreeSet<String> = planned.ids.iter().cloned().collect();
            let mut found =
                get::run_wanted(&open, manifest, tail.get(), &get::Wanted::Ids(&ids)).await?;
            Some(
                planned
                    .ids
                    .iter()
                    .map(|id| match found.remove(id) {
                        Some(get::Found::Doc(record)) => record.payload,
                        _ => None,
                    })
                    .collect(),
            )
        } else {
            None
        };
        let batch = RerankBatch {
            query: rerank::query_of(request, now, spec.query_text.as_deref()),
            ids: planned.ids,
            features: planned.features,
            attrs,
            payloads,
        };
        let matrix = tracings.is_some().then(|| trace::RerankMatrix {
            features: model.features().iter().map(ToString::to_string).collect(),
            ids: batch.ids.clone(),
            values: (0..batch.features.rows())
                .map(|row| batch.features.row(row).unwrap_or_default().to_vec())
                .collect(),
        });
        let answer = model.rerank(&batch).await;
        let (report, failure) = rerank::settle(
            &mut staged.ranked,
            model.name(),
            planned.window,
            spec.window,
            answer,
            spec.on_error,
        )?;
        staged.rank_trace.rerank = Some(trace::RerankRecord {
            scored: report.scored as u64,
            failure,
            matrix,
        });
        let mut finished = finish::place_stage(request, metric, now, gathered, staged);
        finished.rerank = Some(report);
        Ok(finished)
    }

    /// The exact vectors of every record the lists and pins hold, read once
    /// on the attempt's manifest and tail (MMR and near-duplicates compare
    /// them; a sparse or lookup candidate has none from its source).
    pub(super) async fn candidate_vectors<F, Fut>(
        &self,
        lists: &[SourceList],
        pins: &Pinned,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
    ) -> Result<HashMap<String, Vec<f32>>>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let wanted: BTreeSet<String> = lists
            .iter()
            .flat_map(|list| list.hits.iter().map(|hit| hit.id.clone()))
            .chain(pins.found.iter().map(|hit| hit.id.clone()))
            .collect();
        if wanted.is_empty() {
            return Ok(HashMap::new());
        }
        let options = GetOptions {
            attrs: crate::scan::AttrColumns::None,
            vectors: true,
            ..GetOptions::default()
        };
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: tracing.map_or(&*self.query_store, |t| t.store),
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let found =
            get::run_wanted(&open, manifest, tail.get(), &get::Wanted::Ids(&wanted)).await?;
        Ok(found
            .into_iter()
            .filter_map(|(id, found)| match found {
                get::Found::Doc(record) => record.vector.map(|vector| (id, vector)),
                get::Found::Missing => None,
            })
            .collect())
    }

    /// The records the request's pins name, on the attempt's manifest and
    /// tail: each eligible one once, in pin order (a lookup's in value
    /// order, then id), the filter applied like to any source. Nothing is
    /// read for a page of no hits.
    pub(super) async fn pins_once<F, Fut>(
        &self,
        request: &SearchRequest,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
    ) -> Result<Pinned>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let mut pinned = Pinned::default();
        if request.pins.is_empty() {
            return Ok(pinned);
        }
        let options = GetOptions::default();
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: tracing.map_or(&*self.query_store, |t| t.store),
            namespace: &self.id,
            dim: self.schema.dim,
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        // Ids already placed or refused, and lookup values already missed:
        // a value is not an id, so they are kept apart.
        let mut named = BTreeSet::new();
        let mut missed = BTreeSet::new();
        for pin in &request.pins {
            let (records, missing) = match pin {
                Pin::Ids(ids) => {
                    let wanted: BTreeSet<String> = ids.iter().cloned().collect();
                    let mut found =
                        get::run_wanted(&open, manifest, tail.get(), &get::Wanted::Ids(&wanted))
                            .await?;
                    let mut records = Vec::new();
                    let mut missing = Vec::new();
                    for id in ids {
                        match found.get(id) {
                            Some(get::Found::Doc(_)) => {
                                if let Some(get::Found::Doc(record)) = found.remove(id) {
                                    records.push(record);
                                }
                            }
                            // Named twice: the first mention took it.
                            None => {}
                            Some(get::Found::Missing) => missing.push(id.clone()),
                        }
                    }
                    (records, missing)
                }
                Pin::Lookup { field, values } => {
                    let values: Vec<&str> = values.iter().map(String::as_str).collect();
                    let found = get::run_wanted(
                        &open,
                        manifest,
                        tail.get(),
                        &get::Wanted::Lookup {
                            field,
                            values: &values,
                        },
                    )
                    .await?;
                    get::lookup_answer(found, field, &values, &crate::scan::AttrColumns::All)
                }
            };
            for id in missing {
                let seen = match pin {
                    Pin::Ids(_) => named.insert(id.clone()),
                    Pin::Lookup { .. } => missed.insert(id.clone()),
                };
                if seen {
                    pinned.missing.push(id);
                }
            }
            for record in records {
                if !named.insert(record.id.clone()) {
                    continue;
                }
                let eligible = request
                    .filter
                    .as_ref()
                    .is_none_or(|p| p.matches(record.attrs.as_ref()));
                if eligible {
                    pinned.found.push(ListedHit {
                        id: record.id,
                        raw: None,
                        attrs: record.attrs,
                    });
                } else {
                    pinned.ineligible.push(record.id);
                }
            }
        }
        Ok(pinned)
    }

    /// Source `at` of `request`: its best `source_depth` eligible records,
    /// ranked by exact score.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn source_once(
        &self,
        request: &SearchRequest,
        at: usize,
        manifest: &Manifest,
        tail: impl Future<Output = Result<Arc<Layer>>>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
        walk: &WalkMemo,
        seeds: Option<&[String]>,
    ) -> Result<SourceList> {
        let read = SearchRead {
            manifest,
            budget,
            store: tracing.map_or(&*self.query_store, |trace| trace.store),
            recorder: tracing.map(|trace| trace.recorder),
        };
        match &request.sources[at] {
            SourceSpec::Graph(graph) => {
                self.graph_once(request, at, graph, &read, tail, tracing, (walk, seeds))
                    .await
            }
            SourceSpec::Dense(dense) => {
                let depth = request.depth_of(at);
                let options = QueryOptions::default()
                    .rerank(dense.rerank)
                    .nprobe(dense.nprobe)
                    .exact(dense.exact)
                    .filter(request.filter.clone());
                let hits = self
                    .query_once(None, &dense.vector, depth, &options, &read, tail)
                    .await?;
                Ok(SourceList {
                    graph: None,
                    kind: SourceKind::Dense,
                    truncated: budget.truncated(),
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
            SourceSpec::Named(named) => {
                let depth = request.depth_of(at);
                let options = QueryOptions::default()
                    .rerank(named.rerank)
                    .nprobe(named.nprobe)
                    .exact(named.exact)
                    .filter(request.filter.clone());
                let field = self.vector_field(&named.field)?;
                let hits = self
                    .query_once(
                        Some((named.field.as_str(), field)),
                        &named.vector,
                        depth,
                        &options,
                        &read,
                        tail,
                    )
                    .await?;
                Ok(SourceList {
                    graph: None,
                    kind: SourceKind::Dense,
                    truncated: budget.truncated(),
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
            SourceSpec::Sparse(sparse) => {
                let depth = request.depth_of(at);
                let options = SparseQueryOptions::default().filter(request.filter.clone());
                let hits = self
                    .sparse_once(&sparse.vector, depth, &options, &read, tail)
                    .await?;
                Ok(SourceList {
                    graph: None,
                    kind: SourceKind::Sparse,
                    truncated: budget.truncated(),
                    // The engine's distance is the negated dot product.
                    hits: hits
                        .into_iter()
                        .map(|hit| ListedHit {
                            id: hit.id,
                            raw: Some(-hit.distance),
                            attrs: hit.attrs,
                        })
                        .collect(),
                })
            }
            SourceSpec::Similar(similar) => {
                self.similar_once(request, at, similar, &read, tail).await
            }
            SourceSpec::GeoNearest(nearest) => {
                let depth = request.depth_of(at);
                let hits = self
                    .nearest_once(nearest, depth, request, &read, tail)
                    .await?;
                Ok(SourceList {
                    graph: None,
                    kind: SourceKind::Dense,
                    truncated: false,
                    hits,
                })
            }
            SourceSpec::Lookup(lookup) => self.lookup_once(request, at, lookup, &read, tail).await,
        }
    }

    /// A similar source's seed vector as of `read`'s manifest and `tail`: the
    /// default vector, or the named `field`'s. `None` when the seed is
    /// missing, fails the request's filter or has no such vector.
    pub(super) async fn seed_vector(
        &self,
        request: &SearchRequest,
        similar: &crate::retrieval::SimilarSource,
        field: Option<(&str, crate::document::VectorField)>,
        read: &SearchRead<'_>,
        tail: &Arc<Layer>,
    ) -> Result<Option<Vec<f32>>> {
        let options = GetOptions {
            vectors: field.is_none(),
            named: field.map(|(name, f)| (name.to_owned(), f.dim)),
            ..GetOptions::default()
        };
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: read.store,
            namespace: &self.id,
            dim: self.schema.dim,
            budget: read.budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let ids = BTreeSet::from([similar.id.clone()]);
        let mut found = get::run_wanted(
            &open,
            read.manifest,
            std::future::ready(Ok(tail.clone())),
            &get::Wanted::Ids(&ids),
        )
        .await?;
        Ok(match found.remove(&similar.id) {
            Some(get::Found::Doc(seed))
                if request
                    .filter
                    .as_ref()
                    .is_none_or(|p| p.matches(seed.attrs.as_ref())) =>
            {
                if field.is_some() {
                    seed.named
                } else {
                    seed.vector
                }
            }
            _ => None,
        })
    }

    /// A similar source's records against `manifest` and `tail`: the seed's
    /// vector read there, then its nearest eligible neighbours with the seed
    /// left out. The engine is asked for one more than `depth`, so dropping
    /// the seed still leaves `depth` others.
    pub(super) async fn similar_once(
        &self,
        request: &SearchRequest,
        at: usize,
        similar: &crate::retrieval::SimilarSource,
        read: &SearchRead<'_>,
        tail: impl Future<Output = Result<Arc<Layer>>>,
    ) -> Result<SourceList> {
        let depth = request.depth_of(at);
        let field = match &similar.field {
            Some(name) => Some((name.as_str(), self.vector_field(name)?)),
            None => None,
        };
        let tail = tail.await?;
        let Some(vector) = self
            .seed_vector(request, similar, field, read, &tail)
            .await?
        else {
            if let Some(recorder) = read.recorder {
                recorder.begin(
                    vec![crate::retrieval::SourceLabel::Seed {
                        id: similar.id.clone(),
                    }],
                    false,
                );
                recorder.stop(0, crate::retrieval::SourceStop::SeedMissing);
            }
            return Ok(SourceList {
                graph: None,
                kind: SourceKind::Dense,
                truncated: read.budget.truncated(),
                hits: Vec::new(),
            });
        };
        let options = QueryOptions::default()
            .rerank(similar.rerank)
            .nprobe(similar.nprobe)
            .exact(similar.exact)
            .filter(request.filter.clone());
        let hits = self
            .query_once(
                field,
                &vector,
                depth.saturating_add(1),
                &options,
                read,
                std::future::ready(Ok(tail)),
            )
            .await?;
        Ok(SourceList {
            graph: None,
            kind: SourceKind::Dense,
            truncated: read.budget.truncated(),
            hits: hits
                .into_iter()
                .filter(|hit| hit.id != similar.id)
                .take(depth)
                .map(|hit| ListedHit {
                    id: hit.id,
                    raw: Some(hit.distance),
                    attrs: hit.attrs,
                })
                .collect(),
        })
    }

    /// A nearest-first geo source's records against `read`'s manifest and
    /// `tail`: the `depth` eligible records nearest the origin, with their
    /// distance in metres as `raw`.
    pub(super) async fn nearest_once(
        &self,
        nearest: &crate::retrieval::GeoNearestSource,
        depth: usize,
        request: &SearchRequest,
        read: &SearchRead<'_>,
        tail: impl Future<Output = Result<Arc<Layer>>>,
    ) -> Result<Vec<ListedHit>> {
        let tail = tail.await?;
        let options = GetOptions::default();
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: read.store,
            namespace: &self.id,
            dim: self.schema.dim,
            budget: read.budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let query = crate::attribute::nearest::Query {
            field: &nearest.field,
            origin: nearest.origin,
            depth,
            filter: request.filter.as_ref(),
        };
        let outcome = crate::attribute::nearest::run(&open, read.manifest, tail, &query).await?;
        if let Some(recorder) = read.recorder {
            recorder.begin(
                vec![crate::retrieval::SourceLabel::Nearest {
                    field: nearest.field.clone(),
                }],
                false,
            );
            recorder.batch(
                0,
                crate::retrieval::trace::BatchRecord {
                    rows: outcome.rows,
                    rest_lower_bound: None,
                    exhausted: !outcome.pruned,
                },
            );
            recorder.stop(
                0,
                if outcome.pruned {
                    crate::retrieval::SourceStop::Bound
                } else {
                    crate::retrieval::SourceStop::Exhausted
                },
            );
        }
        Ok(outcome
            .hits
            .into_iter()
            .map(|hit| ListedHit {
                id: hit.id,
                // Metres as `f32`: the list's order is by the exact `f64`.
                raw: Some(hit.distance_m as f32),
                attrs: hit.attrs,
            })
            .collect())
    }

    /// A lookup source's records against `manifest` and `tail`: the request's
    /// filter applied, cut at `depth`, in lookup order.
    pub(super) async fn lookup_once(
        &self,
        request: &SearchRequest,
        at: usize,
        lookup: &crate::retrieval::LookupSource,
        read: &SearchRead<'_>,
        tail: impl Future<Output = Result<Arc<Layer>>>,
    ) -> Result<SourceList> {
        let depth = request.depth_of(at);
        let options = GetOptions::default();
        let decoded = self.decoded();
        let open = get::GetOpen {
            store: read.store,
            namespace: &self.id,
            dim: self.schema.dim,
            budget: read.budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            options: &options,
        };
        let values: Vec<&str> = lookup.values.iter().map(String::as_str).collect();
        let wanted = get::Wanted::Lookup {
            field: &lookup.field,
            values: &values,
        };
        let found = get::run_wanted(&open, read.manifest, tail, &wanted).await?;
        let (records, _missing) = get::lookup_answer(
            found,
            &lookup.field,
            &values,
            &crate::scan::AttrColumns::All,
        );
        let mut hits = Vec::new();
        let mut rows = Vec::new();
        for record in records {
            if hits.len() >= depth {
                break;
            }
            let eligible = request
                .filter
                .as_ref()
                .is_none_or(|p| p.matches(record.attrs.as_ref()));
            rows.push(crate::retrieval::trace::RowRecord {
                id: record.id.clone(),
                reason: (!eligible).then_some(crate::retrieval::DropReason::Ineligible),
                distance: None,
            });
            if eligible {
                hits.push(ListedHit {
                    id: record.id,
                    raw: None,
                    attrs: record.attrs,
                });
            }
        }
        if let Some(recorder) = read.recorder {
            recorder.begin(
                vec![crate::retrieval::SourceLabel::Lookup {
                    field: lookup.field.clone(),
                }],
                false,
            );
            recorder.batch(
                0,
                crate::retrieval::trace::BatchRecord {
                    rows,
                    rest_lower_bound: None,
                    exhausted: true,
                },
            );
        }
        Ok(SourceList {
            graph: None,
            kind: SourceKind::Lookup,
            truncated: false,
            hits,
        })
    }

    /// The declared named vector field `name`.
    pub(super) fn vector_field(&self, name: &str) -> Result<crate::document::VectorField> {
        self.schema
            .vector_fields
            .get(name)
            .copied()
            .ok_or(ItzmaError::InvalidVector("unknown named vector field"))
    }

    /// How an exhaustive search scores a dense or sparse `source`.
    pub(super) fn scorer_of(&self, source: &SourceSpec) -> Result<Arc<exhaustive::Scorer>> {
        Ok(Arc::new(match source {
            SourceSpec::Dense(dense) => exhaustive::Scorer::Dense {
                metric: self.schema.metric,
                vector: dense.vector.as_slice().into(),
            },
            SourceSpec::Sparse(sparse) => {
                exhaustive::Scorer::Sparse(Arc::new(sparse_query::weights_of(&sparse.vector)))
            }
            // A lookup source is answered, exactly, by `search_lookup` or
            // `lookup_once`, never by a scan.
            SourceSpec::Lookup(_) => {
                return Err(ItzmaError::InvalidQuery(
                    "a lookup source has no exhaustive scan",
                ));
            }
            SourceSpec::Named(_) => {
                return Err(ItzmaError::InvalidQuery(
                    "an exhaustive search of a named vector source is not built yet",
                ));
            }
            SourceSpec::Similar(_) => {
                return Err(ItzmaError::InvalidQuery(
                    "an exhaustive search of a similar source is not built yet",
                ));
            }
            SourceSpec::GeoNearest(nearest) => exhaustive::Scorer::Geo {
                field: nearest.field.clone(),
                origin: nearest.origin,
            },
            SourceSpec::Graph(_) => {
                return Err(ItzmaError::InvalidQuery(
                    "a graph source has no exhaustive scan",
                ));
            }
        }))
    }

    pub(super) async fn search_once(
        &self,
        request: &SearchRequest,
        source: &SourceSpec,
        read: &SearchRead<'_>,
        tail: impl std::future::Future<Output = Result<Arc<Layer>>>,
    ) -> Result<Vec<Hit>> {
        if request.exhaustive {
            let scorer = Arc::new(match source {
                SourceSpec::Dense(source) => exhaustive::Scorer::Dense {
                    metric: self.schema.metric,
                    vector: source.vector.clone().into(),
                },
                SourceSpec::Sparse(source) => {
                    exhaustive::Scorer::Sparse(Arc::new(sparse_query::weights_of(&source.vector)))
                }
                SourceSpec::Lookup(_) => {
                    return Err(ItzmaError::InvalidQuery("lookup is already exact"));
                }
                SourceSpec::Named(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "an exhaustive search of a named vector source is not built yet",
                    ));
                }
                SourceSpec::Similar(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "an exhaustive search of a similar source is not built yet",
                    ));
                }
                SourceSpec::GeoNearest(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "this source runs through a hybrid search",
                    ));
                }
                SourceSpec::Graph(_) => {
                    return Err(ItzmaError::InvalidQuery(
                        "this source runs through a hybrid search",
                    ));
                }
            });
            let open = scan::merge::Open {
                store: read.store,
                namespace: &self.id,
                dim: self.schema.dim,
                budget: read.budget,
                policy: &self.read_policy,
                attr_indexes: &read.manifest.attr_indexes,
                attrs: &self.schema.attrs,
                decoded: None,
                predicate: None,
                after: None,
                until: None,
                project: None,
                mode: scan::merge::Mode::Forward {
                    window_bytes: scan::merge::window_bytes(
                        self.read_budget,
                        read.manifest.live_segments.len() + 1,
                    ),
                },
                with_sparse: matches!(*scorer, exhaustive::Scorer::Sparse(_)),
            };
            return exhaustive::run(
                &open,
                read.manifest,
                tail,
                request.filter.clone(),
                &[scorer],
                &[request.top_k],
                read.recorder,
            )
            .await
            .map(|mut lists| lists.pop().unwrap_or_default());
        }
        match source {
            SourceSpec::Dense(source) => {
                let options = QueryOptions::default()
                    .rerank(source.rerank)
                    .nprobe(source.nprobe)
                    .exact(source.exact)
                    .filter(request.filter.clone());
                self.query_once(None, &source.vector, request.top_k, &options, read, tail)
                    .await
            }
            SourceSpec::Sparse(source) => {
                let options = SparseQueryOptions::default().filter(request.filter.clone());
                self.sparse_once(&source.vector, request.top_k, &options, read, tail)
                    .await
            }
            SourceSpec::Lookup(_)
            | SourceSpec::Named(_)
            | SourceSpec::Similar(_)
            | SourceSpec::GeoNearest(_)
            | SourceSpec::Graph(_) => Err(ItzmaError::InvalidQuery(
                "this source runs through a hybrid search",
            )),
        }
    }
}
