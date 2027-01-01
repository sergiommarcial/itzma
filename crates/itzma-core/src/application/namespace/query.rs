//! Single-source queries: dense and sparse.

use super::*;

impl Namespace {
    /// Find the `top_k` documents closest to `vector`, closest first.
    ///
    /// Steps:
    ///
    /// 1. Validate `vector` against the schema.
    /// 2. Load the manifest (one GET, no cache) and check that its segment
    ///    list is contiguous and ends at `wal_folded_through`.
    /// 3. In parallel, fetch and decode the live segments (16 at a time) and
    ///    read the WAL entries after `wal_folded_through`, checking they are
    ///    contiguous. Each entry is folded into a layer of its own as it
    ///    arrives. Every object is charged to the read budget before its body
    ///    is read.
    /// 4. Scan each source for its closest documents and drop any that a
    ///    newer source holds as a document or a tombstone, so the last op on
    ///    an id wins, including deletes.
    /// 5. Keep the best `top_k` across sources (as [`crate::search::flat_top_k`]
    ///    would over the replayed documents).
    ///
    /// The metric comes from the schema. Distances follow the "lower is closer"
    /// convention documented on [`crate::search::distance`], and ties break by id.
    /// If fewer than `top_k` documents exist, all of them are returned; if
    /// `top_k` is 0 the result is empty.
    ///
    /// A query started after a compaction published sees the same documents as
    /// one started before it. A query racing a compaction works from the
    /// manifest it loaded. If garbage collection has since deleted a segment
    /// that manifest lists, the query loads the manifest again and reads
    /// against the new one, three attempts in all. A segment that is missing
    /// from an unchanged manifest is damage, and the query fails.
    ///
    /// # Cost
    ///
    /// Every call fetches all live segments and the un-compacted WAL tail and
    /// scans every document, so cost is O(live documents) plus one request
    /// per segment and per tail entry. Run [`compact`](Self::compact) to keep
    /// the tail short. Caching and indexes are what remove the rest.
    ///
    /// A query holds every live document in memory, so it reads at most the
    /// handle's read budget (see [`with_read_budget`](Self::with_read_budget)).
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::DimensionMismatch`] / [`ItzmaError::InvalidVector`] for
    ///   a bad query vector.
    /// - [`ItzmaError::CorruptManifest`] if the segment list breaks its
    ///   invariant.
    /// - [`ItzmaError::CorruptSegment`] if a listed segment is missing from
    ///   the current manifest, damaged, or has the wrong dimension.
    /// - [`ItzmaError::WalGap`] if the log has a hole.
    /// - [`ItzmaError::ReadBudgetExceeded`] if the live segments and the tail
    ///   add up to more than the read budget.
    /// - [`ItzmaError::UnsupportedFormat`], [`ItzmaError::Serde`] or
    ///   [`ItzmaError::Storage`] for unreadable objects or backend failures.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{AttrSchema, AttrType, Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let schema = Schema::new(2, Metric::Cosine)
    ///     .with_attrs(AttrSchema::new().field("label", AttrType::Text));
    /// let ns = Namespace::create(store, "docs", schema).await?;
    /// let doc = |id: &str, v: [f32; 2]| Document {
    ///     id: id.into(),
    ///     vector: v.to_vec(),
    ///     attrs: Some(serde_json::json!({ "label": id })),
    ///     sparse: None,
    ///     payload: None,
    ///     named: Default::default(),
    /// };
    /// ns.upsert(vec![doc("east", [1.0, 0.0]), doc("north", [0.0, 1.0])]).await?;
    ///
    /// let hits = ns.query(&[2.0, 0.1], 2).await?;
    /// assert_eq!(hits[0].id, "east");
    /// assert_eq!(hits[0].attrs, Some(serde_json::json!({ "label": "east" })));
    /// assert!(hits[0].distance < hits[1].distance);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn query(&self, vector: &[f32], top_k: usize) -> Result<Vec<Hit>> {
        self.query_with(vector, top_k, &QueryOptions::default())
            .await
    }

    /// [`query`](Self::query) with [`QueryOptions`]: how many candidates an
    /// index proposes per hit wanted ([`QueryOptions::rerank`]), how many of its
    /// partitions to search ([`QueryOptions::nprobe`]), and whether to ignore
    /// indexes and scan flat ([`QueryOptions::exact`]).
    ///
    /// [`QueryOptions::filter`] keeps only documents whose attributes match a
    /// [`Predicate`]. It is checked against the attribute schema
    /// before any read: an undeclared field is [`ItzmaError::UnknownAttr`], an
    /// operator that does not fit its field is [`ItzmaError::AttrTypeMismatch`],
    /// and a namespace with no attribute schema refuses it with
    /// [`ItzmaError::InvalidQuery`]. The answer is the closest `top_k` live
    /// documents that match, and has fewer only when fewer match. The newest
    /// version of an id is the one tested. A selective filter widens the search
    /// until it has enough matches or has read every row, bounded by the read
    /// budget.
    ///
    /// With no live segment holding an index this build can search (an empty
    /// namespace, one whose segments are not indexed, or `exact: true`), this is
    /// exactly the flat scan `query` has always done, and the options change
    /// nothing else.
    ///
    /// Otherwise a live segment with an index is read through it: its algorithm
    /// proposes `rerank * top_k` candidate rows by approximate distance (every
    /// row if `rerank` is `None`, which makes the answer equal the flat scan's),
    /// each is checked against every newer source (a segment or the WAL tail)
    /// and dropped if one holds it as a document or a tombstone, and what
    /// survives is rescored against its exact vector. A segment left short of
    /// `top_k` live candidates by shadowing is asked again for more before the
    /// next source is read. Segments without an index, and the WAL tail, are
    /// read whole and scanned flat, like today. The merge across sources keeps
    /// the closest `top_k` by exact distance, and only then are their attributes
    /// fetched.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidQuery`] for a `rerank` or `nprobe` of zero.
    /// - Everything [`query`](Self::query) can return.
    /// - [`ItzmaError::CorruptIndex`] for a damaged index, or one that proposed
    ///   a row past its segment. Never falls back to a flat scan; retry with
    ///   `exact: true`, or `index` with `rebuild` to replace it.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, QueryOptions, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    ///
    /// let exact = QueryOptions::default().exact(true);
    /// assert_eq!(ns.query(&[0.0], 1).await?, ns.query_with(&[0.0], 1, &exact).await?);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn query_with(
        &self,
        vector: &[f32],
        top_k: usize,
        options: &QueryOptions,
    ) -> Result<Vec<Hit>> {
        self.schema.validate(vector)?;
        options.validate()?;
        self.check_filter(&options.filter)?;
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempt = 1;
        loop {
            let outcome = self
                .query_once(
                    None,
                    vector,
                    top_k,
                    options,
                    &SearchRead::new(self, &plan, &budget, None),
                    self.views.tail(&self.reader(&budget), &plan),
                )
                .await;
            match outcome {
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempt += 1;
                }
                done => return done,
            }
        }
    }

    /// One attempt at a query against `manifest`, through the engine in
    /// `query.rs` (which reads every segment flat for `exact` or a namespace
    /// with no index it can search).
    pub(super) async fn query_once(
        &self,
        field: Option<(&str, crate::document::VectorField)>,
        vector: &[f32],
        top_k: usize,
        options: &QueryOptions,
        read: &SearchRead<'_>,
        tail: impl std::future::Future<Output = Result<Arc<Layer>>>,
    ) -> Result<Vec<Hit>> {
        let decoded = self.decoded();
        // A named field is compared by its own dimension and metric, and
        // `data.bin` is still read with the default vector's.
        let (name, dim, metric) = match field {
            Some((name, f)) => (Some(name), f.dim, f.metric),
            None => (None, self.schema.dim, self.schema.metric),
        };
        let q = dense_query::Query {
            store: read.store,
            namespace: &self.id,
            dim,
            metric,
            field: name,
            seg_dim: self.schema.dim,
            vector,
            top_k,
            options,
            budget: read.budget,
            policy: &self.read_policy,
            registry: &Builtin,
            decoded: decoded.as_ref(),
            attrs: &self.schema.attrs,
            trace: read.recorder,
        };
        dense_query::run(&q, read.manifest, tail).await
    }

    /// Find the `top_k` documents whose sparse vectors score highest against
    /// `query`, best first.
    ///
    /// `query` is a set of `(term id, weight)` pairs in the same vocabulary the
    /// documents' [`sparse`](Document::sparse) vectors use. A document's score
    /// is the dot product over the terms it shares with the query, an exact
    /// sum with no approximation, so there is no rerank step and nothing to
    /// tune. A document that shares no term with the query, or has no sparse
    /// vector, is never a hit. A term repeated in `query` counts as the sum of
    /// its weights.
    ///
    /// Hits are [`Hit`]s like [`query`](Self::query)'s, and follow the same
    /// convention: `distance` is lower for a closer match, so it is the score
    /// negated. Ties break by id.
    ///
    /// [`SparseQueryOptions::filter`] keeps only documents whose attributes
    /// match a [`Predicate`], with the same checks and meaning as
    /// [`QueryOptions::filter`].
    ///
    /// Shadowing works as it does for [`query_with`](Self::query_with): the
    /// newest version of an id decides, so an overwrite or a delete hides the
    /// older document's sparse vector. A segment with a sparse index
    /// ([`index_sparse`](Self::index_sparse)) is read in pieces, fetching only
    /// the postings of the query's own terms. Every other segment, and the WAL
    /// tail, is read whole and scored directly, so an unindexed namespace
    /// gives the same answer, only at a higher cost. Reads go through the
    /// handle's cache if [`with_cache`](Self::with_cache) set one, and are
    /// bounded by the read budget.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidQuery`] for a `top_k` of zero, an empty `query`
    ///   or a non-finite weight in it, before any storage call.
    /// - [`ItzmaError::CorruptSegment`] for a damaged `sparse.bin`.
    /// - [`ItzmaError::CorruptSparseIndex`] for a damaged sparse index, or one
    ///   that named a row past its segment. A query never falls back to a flat
    ///   scan over one; [`index_sparse`](Self::index_sparse) with `rebuild`
    ///   replaces it.
    /// - [`ItzmaError::ReadBudgetExceeded`] and the other errors of
    ///   [`query`](Self::query).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema, SparseQueryOptions};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str, terms: Vec<(u32, f32)>| Document {
    ///     id: id.into(),
    ///     vector: vec![0.0],
    ///     attrs: None,
    ///     sparse: Some(terms),
    ///     payload: None,
    ///     named: Default::default(),
    /// };
    /// ns.upsert(vec![doc("cats", vec![(1, 2.0), (2, 1.0)]), doc("dogs", vec![(3, 2.0)])]).await?;
    ///
    /// let hits = ns.query_sparse(&vec![(1, 1.0), (2, 1.0)], 5, &SparseQueryOptions::default()).await?;
    /// assert_eq!(hits.len(), 1);
    /// assert_eq!(hits[0].id, "cats");
    /// assert_eq!(hits[0].distance, -3.0);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn query_sparse(
        &self,
        query: &SparseVector,
        top_k: usize,
        options: &SparseQueryOptions,
    ) -> Result<Vec<Hit>> {
        sparse_query::validate(query, top_k)?;
        self.check_filter(&options.filter)?;
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempt = 1;
        loop {
            let read = SearchRead::new(self, &plan, &budget, None);
            match self
                .sparse_once(
                    query,
                    top_k,
                    options,
                    &read,
                    self.views.tail(&self.reader(&budget), &plan),
                )
                .await
            {
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempt += 1;
                }
                done => return done,
            }
        }
    }

    pub(super) async fn sparse_once(
        &self,
        query: &SparseVector,
        top_k: usize,
        options: &SparseQueryOptions,
        read: &SearchRead<'_>,
        tail: impl std::future::Future<Output = Result<Arc<Layer>>>,
    ) -> Result<Vec<Hit>> {
        let decoded = self.decoded();
        let q = sparse_query::Query {
            store: read.store,
            namespace: &self.id,
            dim: self.schema.dim,
            query,
            top_k,
            filter: options.filter.as_ref(),
            budget: read.budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            attrs: &self.schema.attrs,
            trace: read.recorder,
        };
        sparse_query::run(&q, read.manifest, tail).await
    }

    /// One attempt at a filter page against `manifest` and `tail`, read
    /// through `store`.
    pub(crate) async fn filter_once(
        &self,
        store: &dyn ObjectStore,
        predicate: &Predicate,
        options: &FilterOptions,
        manifest: &Manifest,
        tail: impl Future<Output = Result<Arc<Layer>>>,
        budget: &ReadBudget,
    ) -> Result<FilterPage> {
        let decoded = self.decoded();
        let scan = filter::Scan {
            store,
            namespace: &self.id,
            dim: self.schema.dim,
            predicate,
            limit: options.limit,
            after: options.after.as_deref(),
            budget,
            policy: &self.read_policy,
            decoded: decoded.as_ref(),
            attr_indexes: &manifest.attr_indexes,
            attrs: &self.schema.attrs,
            project: None,
        };
        filter::run(&scan, manifest, tail).await
    }
}
