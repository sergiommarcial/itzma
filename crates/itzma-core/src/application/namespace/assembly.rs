//! Context assembly around a search's hits.

use super::*;

impl Namespace {
    /// Build the request's context from the page, if it asked for one, on the
    /// attempt's own manifest and tail and its one budget. The page
    /// is ranked here when expansion did not already do it, so the context is
    /// built around exactly the hits the response returns.
    #[allow(clippy::too_many_arguments)] // the attempt's manifest, tail, budget and tracing
    pub(super) async fn attach_context<F, Fut>(
        &self,
        request: &SearchRequest,
        now: i64,
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracings: Option<&[Tracing<'_>]>,
        mut gathered: Gathered,
    ) -> Result<Gathered>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let assembly = request.assembly.as_ref();
        if (assembly.is_none() && request.rerank.is_none()) || request.top_k == 0 {
            return Ok(gathered);
        }
        let finished = match gathered.finished.take() {
            Some(finished) => finished,
            None => {
                self.finish_attempt(request, now, &gathered, manifest, tail, budget, tracings)
                    .await?
            }
        };
        if let Some(assembly) = assembly {
            let built = self
                .context_once(
                    request,
                    assembly,
                    finished.hits.get(request.skip..).unwrap_or_default(),
                    manifest,
                    tail,
                    budget,
                    tracings.and_then(<[Tracing<'_>]>::first),
                )
                .await?;
            gathered.context = Some(built);
        }
        gathered.finished = Some(finished);
        Ok(gathered)
    }

    /// The context around `hits`: group by parent, expand, fetch what the
    /// windows want in one planned read, keep what the request's filter lets
    /// through, fill the budget, cut the windows and attach the parents.
    #[allow(clippy::too_many_arguments)] // the attempt's manifest, tail, budget and tracing
    pub(super) async fn context_once<F, Fut>(
        &self,
        request: &SearchRequest,
        assembly: &ContextAssembly,
        hits: &[SearchHit],
        manifest: &Manifest,
        tail: &SharedTail<F>,
        budget: &ReadBudget,
        tracing: Option<&Tracing<'_>>,
    ) -> Result<context::Built>
    where
        F: Fn() -> Fut,
        Fut: Future<Output = Result<Arc<Layer>>>,
    {
        let chunks = self.schema.chunks.as_ref();
        let page: Vec<context::PageHit> = hits
            .iter()
            .enumerate()
            .map(|(at, hit)| context::PageHit {
                id: hit.id.clone(),
                rank: at as u32 + 1,
                score: hit.score.unwrap_or(0.0),
            })
            .collect();
        let plan = context::plan(&page, chunks, assembly.window);
        let matched: HashSet<&str> = plan
            .parents
            .iter()
            .flat_map(|parent| parent.matched.values().map(|(id, _)| id.as_str()))
            .collect();
        let same_parents: BTreeSet<String> = if assembly.parents == ParentSource::SameNamespace {
            plan.parents
                .iter()
                .filter(|parent| parent.chunked)
                .map(|parent| parent.parent_id.clone())
                .collect()
        } else {
            BTreeSet::new()
        };
        // Everything this namespace holds that the context needs, read once:
        // the page's own chunks, their neighbours and the parents' records.
        let mut ids: BTreeSet<String> = context::wanted_ids(&plan, chunks).into_iter().collect();
        ids.extend(matched.iter().map(|id| (*id).to_owned()));
        ids.extend(same_parents.iter().cloned());
        let limits = assembly
            .budget
            .as_ref()
            .map(Budget::limits)
            .unwrap_or_default();
        let units_field = assembly
            .budget
            .as_ref()
            .and_then(|budget| budget.max_units.as_ref())
            .map(|units| units.field.as_str());
        // Attributes are read in full when the filter or the unit budget
        // needs them, whatever the response carries; payload bytes when they
        // are returned or counted.
        let need_attrs = request.filter.is_some()
            || units_field.is_some()
            || assembly.hydrate.attrs != AttrColumns::None;
        let options = GetOptions {
            attrs: if need_attrs {
                AttrColumns::All
            } else {
                AttrColumns::None
            },
            vectors: assembly.hydrate.vectors,
            payload: assembly.hydrate.payload || limits.bytes.is_some(),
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
        let found = get::run_wanted(&open, manifest, tail.get(), &get::Wanted::Ids(&ids)).await?;
        let passes = |attrs: Option<&serde_json::Value>| {
            request
                .filter
                .as_ref()
                .is_none_or(|filter| filter.matches(attrs))
        };
        let mut fetched: HashMap<String, context::Fetched> = HashMap::new();
        let mut same_records: HashMap<String, Record> = HashMap::new();
        for (id, found) in found {
            match found {
                get::Found::Missing => {
                    fetched.insert(id, context::Fetched::Missing);
                }
                get::Found::Doc(record) => {
                    let is_match = matched.contains(id.as_str());
                    // A record can be both: a hit that is the parent of
                    // another hit's chunks is its own context and their
                    // parent record.
                    if same_parents.contains(&id) && passes(record.attrs.as_ref()) {
                        same_records.insert(
                            id.clone(),
                            context::parent_record(record.clone(), &assembly.hydrate),
                        );
                    }
                    if is_match {
                        // A hit is eligible by construction.
                        fetched.insert(
                            id,
                            context::Fetched::Admitted(context::chunk_info(
                                record,
                                &assembly.hydrate,
                                units_field,
                            )),
                        );
                    } else {
                        // A neighbour has to pass the filter. A record that is
                        // only a parent is never looked up as a chunk, so its
                        // entry here costs nothing.
                        let entry = if passes(record.attrs.as_ref()) {
                            context::Fetched::Admitted(context::chunk_info(
                                record,
                                &assembly.hydrate,
                                units_field,
                            ))
                        } else {
                            context::Fetched::Restricted
                        };
                        fetched.insert(id, entry);
                    }
                }
            }
        }
        let assembled = context::assemble(&plan, chunks, &fetched, limits);

        let mut parent_snapshot = None;
        let mut other_records: HashMap<String, Record> = HashMap::new();
        if assembly.parents == ParentSource::Namespace {
            if let Some(handle) = &assembly.parent_namespace {
                let wanted: Vec<&str> = assembled
                    .parents
                    .iter()
                    .filter(|parent| parent.chunked)
                    .map(|parent| parent.parent_id.as_str())
                    .collect();
                if !wanted.is_empty() {
                    // Its own handle's read budget bounds the read.
                    let options = GetOptions {
                        attrs: AttrColumns::All,
                        vectors: assembly.hydrate.vectors,
                        payload: assembly.hydrate.payload,
                        ..GetOptions::default()
                    };
                    let got = handle.0.get(&wanted, &options).await?;
                    parent_snapshot = Some(got.snapshot);
                    other_records = got
                        .records
                        .into_iter()
                        .filter(|record| passes(record.attrs.as_ref()))
                        .map(|record| {
                            (
                                record.id.clone(),
                                context::parent_record(record, &assembly.hydrate),
                            )
                        })
                        .collect();
                }
            }
        }
        let parents = assembled
            .parents
            .into_iter()
            .map(|parent| {
                let record = if parent.chunked {
                    same_records
                        .remove(&parent.parent_id)
                        .or_else(|| other_records.remove(&parent.parent_id))
                } else {
                    None
                };
                ParentContext {
                    parent_id: parent.parent_id,
                    parent: record,
                    best_rank: parent.best_rank,
                    windows: parent.windows,
                }
            })
            .collect();
        Ok(context::Built {
            parents,
            parent_snapshot,
            placed: assembled.placed,
            dropped: assembled.dropped,
        })
    }
}
