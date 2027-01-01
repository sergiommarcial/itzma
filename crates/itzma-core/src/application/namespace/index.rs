//! Building the indexes of segments.

use super::*;

impl Namespace {
    /// Build and publish an index for each live segment that has none.
    /// An index lets a query search a segment without reading it whole
    /// (see [`query`](Self::query)); a segment with no index is read whole, as it
    /// always was, so a namespace never has to be indexed.
    ///
    /// Segments are taken one at a time. For each one that is version 2 and has
    /// at least [`IndexOptions::min_rows`] documents, the data object is read
    /// (under a read budget of its own, so a namespace is not limited by the sum
    /// of its segments, but one segment must fit in it), the index object
    /// `segments/<id>/index-<generation>.bin` is written
    /// with put-if-absent, and one
    /// manifest compare-and-swap lists it. Until that swap the object is an
    /// orphan that changes nothing, and a run that stops there leaves one that the
    /// next run checks and reuses. Any valid index of the segment is accepted, so
    /// two indexers racing on the same segment both succeed and one is counted as
    /// [`already_indexed`](IndexReport::already_indexed).
    ///
    /// A fold or merge (`compact`) never indexes: it leaves the segment it writes
    /// without one, and a merge also drops the entries of the segments it retires.
    /// Call `index` again afterwards. [`IndexOptions::rebuild`] writes generation
    /// `n + 1` for a segment that already has generation `n`, and the old object
    /// is left for [`gc`](Self::gc), which removes index objects that no manifest
    /// names once they are `min_age` old.
    ///
    /// Needs conditional update on the store, like `compact`.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::SegmentFormatTooOld`] if the namespace is below segment
    ///   format 2. Nothing is touched.
    /// - [`ItzmaError::ReadBudgetExceeded`] if one segment is bigger than the
    ///   read budget.
    /// - [`ItzmaError::CorruptSegment`] if a segment is damaged. A segment a
    ///   compaction and a garbage collection removed after this call loaded the
    ///   manifest is counted as [`superseded`](IndexReport::superseded) instead.
    /// - [`ItzmaError::CorruptIndex`] if an object already sits at the new
    ///   index's key and does not fit the segment. Delete it and rerun.
    /// - [`ItzmaError::ManifestContention`] after 32 lost publish rounds.
    /// - Anything [`manifest::load`] can return.
    ///
    /// A failure part way leaves the segments before it indexed. Call again to
    /// finish.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{CompactionOptions, Document, IndexOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(2, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0, 0.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    /// ns.compact(&CompactionOptions::default()).await?;
    ///
    /// // One document is under the default minimum, so nothing is indexed.
    /// let report = ns.index(&IndexOptions::default()).await?;
    /// assert_eq!((report.indexed, report.skipped_small), (0, 1));
    ///
    /// // A minimum of zero indexes it.
    /// let report = ns.index(&IndexOptions::default().min_rows(0)).await?;
    /// assert_eq!(report.indexed, 1);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn index(&self, options: &IndexOptions) -> Result<IndexReport> {
        options.validate()?;
        let field = match &options.field {
            Some(name) => Some((
                name.as_str(),
                *self
                    .schema
                    .vector_fields
                    .get(name)
                    .ok_or(ItzmaError::InvalidQuery("no such named vector field"))?,
            )),
            None => None,
        };
        let manifest = self.load_manifest().await?;
        if manifest.segment_format < MIN_SEGMENT_FORMAT {
            return Err(ItzmaError::SegmentFormatTooOld {
                have: manifest.segment_format,
                need: MIN_SEGMENT_FORMAT,
            });
        }
        let mut report = IndexReport::default();
        for id in &manifest.live_segments {
            let outcome = match field {
                None => {
                    indexer::index_segment(
                        &*self.store,
                        &self.id,
                        self.schema.dim,
                        self.schema.metric,
                        id,
                        manifest.indexes.get(id),
                        options,
                        self.read_budget,
                        &self.read_policy,
                    )
                    .await
                }
                Some((name, vector_field)) => {
                    indexer::index_named_segment(
                        &*self.store,
                        &self.id,
                        name,
                        vector_field,
                        id,
                        manifest.named_indexes.get(name).and_then(|by| by.get(id)),
                        manifest
                            .named_segments
                            .get(name)
                            .is_some_and(|segments| segments.contains(id)),
                        options,
                        self.read_budget,
                        &self.read_policy,
                    )
                    .await
                }
            };
            let outcome = match outcome {
                // The segment is gone because a merge and a collection ran
                // after the manifest was loaded. If the manifest has not
                // moved, it is really missing and that is the error.
                Err(err) if is_stale_read(&err) => {
                    self.reload_if_moved(&manifest, err).await?;
                    Outcome::Superseded
                }
                other => other?,
            };
            report.record(outcome);
        }
        Ok(report)
    }

    /// Build and publish a sparse inverted index for each live segment that
    /// has a `sparse.bin` and no sparse index yet. A segment with
    /// no sparse documents has no `sparse.bin` and is skipped — there is
    /// nothing to index. A segment with a sparse sidecar and no index is
    /// still searchable by [`query_sparse`](Self::query_sparse), read whole;
    /// the index only lets a query fetch the postings of its own terms
    /// instead.
    ///
    /// Mirrors [`index`](Self::index)'s shape: one segment at a time, an
    /// object written with put-if-absent, one manifest compare-and-swap.
    /// [`IndexSparseOptions::rebuild`] writes generation `n + 1` for a
    /// segment that already has generation `n`; the old object is left for
    /// [`gc`](Self::gc), which removes sparse index objects no manifest names
    /// once they are `min_age` old. A fold or merge (`compact`) never builds
    /// one, and a merge drops the entries of the segments it retires.
    ///
    /// Needs conditional update on the store, like `compact`.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::CorruptSegment`] if a `sparse.bin` is damaged. A
    ///   segment a compaction and a garbage collection removed after this
    ///   call loaded the manifest is counted as
    ///   [`superseded`](IndexSparseReport::superseded) instead.
    /// - [`ItzmaError::CorruptSparseIndex`] if an object already sits at the
    ///   new index's key and does not fit the segment. Delete it and rerun.
    /// - [`ItzmaError::ReadBudgetExceeded`] if one `sparse.bin` is bigger
    ///   than the read budget.
    /// - [`ItzmaError::ManifestContention`] after 32 lost publish rounds.
    /// - Anything [`manifest::load`] can return.
    ///
    /// A failure part way leaves the segments before it indexed. Call again
    /// to finish.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{CompactionOptions, Document, IndexSparseOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document {
    ///     id: "a".into(),
    ///     vector: vec![1.0],
    ///     attrs: None,
    ///     sparse: Some(vec![(7, 0.5)]),
    ///     payload: None,
    ///     named: Default::default(),
    /// }])
    /// .await?;
    /// ns.compact(&CompactionOptions::default()).await?;
    ///
    /// let report = ns.index_sparse(&IndexSparseOptions::default()).await?;
    /// assert_eq!(report.indexed, 1);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn index_sparse(&self, options: &IndexSparseOptions) -> Result<IndexSparseReport> {
        let manifest = self.load_manifest().await?;
        let mut report = IndexSparseReport::default();
        for id in &manifest.live_segments {
            let outcome = sparse_indexer::index_segment(
                &*self.store,
                &self.id,
                id,
                manifest.sparse_indexes.get(id),
                options,
                self.read_budget,
                &self.read_policy,
            )
            .await;
            let outcome = match outcome {
                // The segment is gone because a merge and a collection ran
                // after the manifest was loaded. If the manifest has not
                // moved, it is really missing and that is the error.
                Err(err) if is_stale_read(&err) => {
                    self.reload_if_moved(&manifest, err).await?;
                    sparse_indexer::Outcome::Superseded
                }
                other => other?,
            };
            report.record(outcome);
        }
        Ok(report)
    }

    /// Build and publish the attribute index of every live segment, for
    /// every field the schema marks indexed
    /// ([`AttrSchema::indexed_field`](crate::AttrSchema::indexed_field)).
    ///
    /// A namespace with no indexed field costs one manifest load and
    /// nothing else: every segment is `skipped_no_indexed_fields` before any
    /// other storage call. Compaction never builds this index and neither does
    /// [`maintain`](Self::maintain); call this explicitly. It is only as
    /// fresh as its last call, like the dense and sparse indexes.
    ///
    /// # Errors
    ///
    /// Whatever reading a segment gives, and the errors of a manifest
    /// update.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{
    ///     AttrSchema, AttrType, CompactionOptions, Document, IndexAttrsOptions, Metric,
    ///     Namespace, Schema,
    /// };
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let schema = Schema::new(1, Metric::L2)
    ///     .with_attrs(AttrSchema::new().indexed_field("price", AttrType::Number));
    /// let ns = Namespace::create(store, "docs", schema).await?;
    /// ns.upsert(vec![Document {
    ///     id: "a".into(),
    ///     vector: vec![1.0],
    ///     attrs: Some(serde_json::json!({"price": 9.0})),
    ///     sparse: None,
    ///     payload: None,
    ///     named: Default::default(),
    /// }])
    /// .await?;
    /// ns.compact(&CompactionOptions::default()).await?;
    ///
    /// let report = ns.index_attrs(&IndexAttrsOptions::default()).await?;
    /// assert_eq!(report.indexed, 1);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn index_attrs(&self, options: &IndexAttrsOptions) -> Result<IndexAttrsReport> {
        let manifest = self.load_manifest().await?;
        let mut report = IndexAttrsReport::default();
        for id in &manifest.live_segments {
            let outcome = attr_indexer::index_segment(
                &*self.store,
                &self.id,
                self.schema.dim,
                &self.schema.attrs,
                id,
                manifest.attr_indexes.get(id),
                options,
                self.read_budget,
                &self.read_policy,
            )
            .await;
            let outcome = match outcome {
                Err(err) if is_stale_read(&err) => {
                    self.reload_if_moved(&manifest, err).await?;
                    attr_indexer::Outcome::Superseded
                }
                other => other?,
            };
            report.record(outcome);
        }
        Ok(report)
    }
}
