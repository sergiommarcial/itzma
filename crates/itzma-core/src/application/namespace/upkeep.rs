//! Upkeep: recovery, compaction, collection and maintenance.

use super::*;

impl Namespace {
    /// Write a new manifest for a namespace that has lost its own, and return a
    /// handle to it.
    ///
    /// The schema comes from `schema.json`. The live segments are a chain from
    /// seq 1 built from the segment names, taking at each step the segment that
    /// reaches furthest and decodes, and the WAL past its end is left as the
    /// tail. A segment that is missing or does not decode only shortens the
    /// chain: the WAL from there on is read instead, and the next
    /// [`compact`](Self::compact) rebuilds the segment. The new manifest carries
    /// the newest WAL format level this build writes, and as segment level the
    /// newest version any segment object of the namespace was written in, or
    /// [`segment::DEFAULT_FORMAT`] if that is higher (a raise with no segment
    /// written since leaves no trace, so it comes back at the default). A build
    /// that reads less refuses the namespace. Recovering asserts that every
    /// build that touches it reads what this one does. Writers are not held up,
    /// since they never read the manifest.
    ///
    /// Only the manifest is written, and only with put-if-absent. WAL objects,
    /// segments and `schema.json` are read and left as they are, and a segment
    /// the chain does not use is not deleted (that is [`gc`](Self::gc)'s job).
    /// Segments are checked by decoding them one at a time, under the default
    /// read budget, so a run reads every live segment once.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidNamespaceId`] for a malformed id.
    /// - [`ItzmaError::ManifestExists`] if the namespace has a manifest, or
    ///   another recovery wrote one first. Nothing is changed.
    /// - [`ItzmaError::Unrecoverable`] if `schema.json` is missing, or a range
    ///   of seqs has no readable copy (no segment that decodes covers it, and
    ///   its WAL objects are missing or fenced). The error names what to restore
    ///   from a replica, a versioned bucket or a backup, and a rerun can
    ///   succeed once it is back. Nothing is written.
    /// - [`ItzmaError::UnsupportedFormat`] if a segment is of a format this
    ///   build does not read. That is a newer build's data, not damage, so the
    ///   run stops and does not skip it.
    /// - [`ItzmaError::ReadBudgetExceeded`] if a single segment is over the
    ///   default read budget.
    /// - [`ItzmaError::Storage`] for any backend failure.
    pub async fn recover(store: Arc<dyn ObjectStore>, id: &str) -> Result<(Self, RecoverReport)> {
        validate_id(id)?;
        let (manifest, report) = recover::rebuild(&*store, id).await?;
        Ok((Self::from_manifest(store, id, &manifest), report))
    }

    /// Raise the namespace's segment format to at least `level`, so that
    /// compaction writes segments in that version.
    ///
    /// One compare-and-swap on the manifest. It only goes up: a level at or
    /// below the current one changes nothing and writes nothing, and two
    /// callers racing both succeed. Level 2 is the block-addressable layout.
    /// Level 3 stores a typed namespace's attributes as columns with
    /// a zone map per block, and a free-form namespace's as level 2 does. A
    /// namespace created by this build starts at
    /// [`segment::DEFAULT_FORMAT`], and one made before the levels existed is
    /// at 1 and stays there until this is called.
    ///
    /// Nothing is rewritten. The segments already there keep their version, and
    /// each later fold or merge writes the new one, so a namespace can hold
    /// both. **Raise it only once every build that reads or compacts this
    /// namespace reads the new version.** From the next manifest read, a build
    /// that does not is refused with [`ItzmaError::SegmentFormatTooNew`] (the
    /// gate), but the raise cannot be undone: there is no way to lower the
    /// level.
    ///
    /// A compaction that stopped after writing a segment at the old level and
    /// is rerun after the raise builds different bytes for the same key, and
    /// [`compact`](Self::compact) reports [`ItzmaError::CorruptSegment`] rather
    /// than publish over it. Nothing is published. Delete that
    /// orphan segment object (it is listed as an orphan by
    /// [`inspect::report`](crate::inspect::report)) and rerun.
    ///
    /// Needs conditional update on the store, which `LocalFileSystem` does not
    /// implement.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::SegmentFormatTooNew`] if `level` is above what this
    ///   build reads ([`segment::FORMAT_VERSION`]).
    /// - [`ItzmaError::ManifestContention`] after 32 lost rounds.
    /// - Anything [`manifest::load`] can return.
    pub async fn upgrade_segment_format(&self, level: u32) -> Result<()> {
        if level > segment::FORMAT_VERSION {
            return Err(ItzmaError::SegmentFormatTooNew {
                found: level,
                supported: segment::FORMAT_VERSION,
            });
        }
        manifest::update_if(&*self.store, &self.id, |m| {
            if m.segment_format >= level {
                return false;
            }
            m.segment_format = level;
            true
        })
        .await?;
        Ok(())
    }

    /// Fold the un-compacted WAL into a segment, or merge segments when there
    /// are too many, and publish the result.
    ///
    /// What happens depends on the state:
    ///
    /// - WAL tail empty and at most `max_segments` segments: nothing to do.
    /// - Adding one more segment would exceed `max_segments`: every segment
    ///   and the tail are merged into one base segment.
    /// - Otherwise: the tail becomes a new segment beside the existing ones.
    ///
    /// The segment is written with put-if-absent, then listed in the manifest
    /// by one compare-and-swap. Writers are never blocked and never see the
    /// manifest change. Queries running during a compaction are unaffected.
    /// Any process may call this, as often as it likes, concurrently: racing
    /// compactors build the same object, one wins the swap, and the rest get
    /// [`Compaction::Superseded`]. A run that crashes before publishing leaves
    /// an orphan segment that the next run verifies against the bytes it
    /// builds and reuses. An orphan that differs makes `compact` fail with
    /// [`ItzmaError::CorruptSegment`] and publish nothing.
    ///
    /// The swap also drops the manifest's index entries (see
    /// [`index`](Self::index)) of any segment the run retires, so a merge clears
    /// them, a fold keeps them, and the segment written starts without one.
    ///
    /// Compaction never deletes anything: not the WAL objects that were
    /// folded, not superseded segments, not orphans. Superseded segments and
    /// dead orphans are removed by a separate call to [`gc`](Self::gc), and
    /// folded WAL objects are kept until that call fences them. If a
    /// segment the run needs disappears, or a WAL object it reads has become a
    /// fence, because a compaction and a garbage collection ran after it
    /// loaded the manifest, the run reloads the manifest and returns
    /// [`Compaction::Superseded`].
    ///
    /// Publishing needs conditional update on the store, which
    /// `LocalFileSystem` does not implement. There a run fails at the publish
    /// step with a storage error after writing its segment.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::ManifestContention`] after 32 lost publish rounds.
    /// - [`ItzmaError::CorruptManifest`] / [`ItzmaError::CorruptSegment`] if
    ///   the manifest or a segment it lists is damaged.
    /// - [`ItzmaError::CorruptSegment`] also when an object already sits at
    ///   the new segment's key with different bytes.
    /// - [`ItzmaError::WalGap`] if the log has a hole.
    /// - [`ItzmaError::InvalidConfig`] when a merge is due and
    ///   `options.max_segment_bytes` is above the handle's read budget, before
    ///   any segment is read or anything written. A fold does not need the
    ///   check, so a handle with a small query budget still folds.
    /// - [`ItzmaError::ReadBudgetExceeded`] if the tail, or one merge group,
    ///   is more than the read budget: the tail and each group get a budget
    ///   of their own, so a namespace bigger than the budget still
    ///   merges. Nothing is published; groups written before the refused one
    ///   stay as orphans that a rerun reuses or `gc` collects.
    /// - [`ItzmaError::DimensionMismatch`] if a WAL document's vector does not
    ///   match the schema (only possible for a hand-edited WAL).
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
    /// use itzma_core::{Compaction, CompactionOptions, Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    ///
    /// let options = CompactionOptions::default();
    /// let outcome = ns.compact(&options).await?;
    /// assert!(matches!(outcome, Compaction::Published { folded_through: 1, .. }));
    /// assert_eq!(ns.query(&[1.0], 1).await?[0].id, "a");
    ///
    /// // Nothing new has been written, so there is nothing to fold.
    /// assert_eq!(ns.compact(&options).await?, Compaction::Nothing);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn compact(&self, options: &CompactionOptions) -> Result<Compaction> {
        let manifest = self.load_manifest().await?;
        let outcome = compaction::run(
            &*self.store,
            &self.id,
            self.schema.clone(),
            manifest.clone(),
            options,
            self.read_budget,
            &self.read_policy,
            &self.upload,
            &crate::sections(&self.schema.vector_fields),
        )
        .await;
        match outcome {
            // A segment this run needed is gone, or a WAL object it read is now
            // a fence. If the manifest has moved, a merge or a fold and a
            // garbage collection ran after this run planned, which is the same
            // as losing any other race.
            Err(err) if is_stale_read(&err) => {
                self.reload_if_moved(&manifest, err).await?;
                Ok(Compaction::Superseded)
            }
            other => other,
        }
    }

    /// Delete the segments that a merge or a later fold has superseded, and
    /// the orphans that can no longer be reused (phase A). With
    /// [`GcOptions::fence_wal`] it also replaces folded WAL objects with fences
    /// (phase B).
    ///
    /// A segment is dead when it is not in the manifest, its last seq is at or
    /// below `wal_folded_through`, and it is not `1-<wal_folded_through>` (the
    /// id a merge over an empty tail would produce and reuse). Only dead
    /// segments are deleted, and only when both they and the live segment that
    /// replaced them are at least [`GcOptions::min_age`] old. Live segments,
    /// orphans past the fold point and the manifest are never touched. With
    /// [`GcOptions::dry_run`] nothing is deleted or fenced.
    ///
    /// **Fencing** is off unless asked for. A fence is an 8-byte object that
    /// takes the place of a WAL object at the same key, so put-if-absent still
    /// refuses a writer whose hint is stale, and the bytes of the old batch are
    /// gone. An object is fenced when its seq is at or below
    /// `wal_folded_through`, and both it and the live segment that holds its seq
    /// are at least `min_age` old. **After that the segments are the only copy of
    /// what those objects held.** A damaged segment can no longer be rebuilt from
    /// the WAL, and neither can a manifest reset to fold nothing. The namespace
    /// must be at WAL format level 4 (see
    /// [`upgrade_wal_format`](Self::upgrade_wal_format)), and every build that
    /// reads it must know fences, which the gate enforces. A fence has no
    /// idempotency key, so a keyed retry can find its original only until the
    /// object is fenced, at least `min_age` after the write.
    ///
    /// GC is a separate call because deleting has its own cost and failures,
    /// and nothing hosts a background job yet. It reads the manifest and never
    /// writes it, so it needs no conditional update and also works on
    /// `LocalFileSystem`. It may run at any time, from any number of processes
    /// at once, beside writers, compactors and queries. A query that loaded
    /// the manifest before a merge and reads after GC reloads and finishes on
    /// the new one, and so does a compaction (see [`query`](Self::query) and
    /// [`compact`](Self::compact)). That covers a fence in the tail as well as a
    /// missing segment. Roll out readers with that behavior before running GC.
    /// A fencing run lists the WAL only past a small hint object,
    /// `gc/fenced-through`, that it keeps up to date, so the listing
    /// does not grow with the fenced part of the log.
    ///
    /// Inside a live segment's directory it also deletes index objects
    /// that the manifest does not name: an older generation that a
    /// rebuild replaced, or an orphan of a build that never published. Such an
    /// object goes once it and the index that replaced it are `min_age` old (an
    /// orphan with no replacement needs only its own age). The index the
    /// manifest names is never deleted.
    ///
    /// GC deletes segments, so a document's old bytes stay in the store until
    /// the segments that held them are collected, and in the WAL until its
    /// objects are fenced.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::CorruptManifest`] if the manifest's segment list breaks
    ///   its invariant.
    /// - [`ItzmaError::WalFormatTooOld`] if `fence_wal` is set and the namespace
    ///   is below level 4. Nothing is changed.
    /// - [`ItzmaError::UnsupportedFormat`], [`ItzmaError::Serde`] or
    ///   [`ItzmaError::Storage`] for an unreadable manifest or a backend
    ///   failure. A failure part way leaves some dead segments deleted and
    ///   others not, and some objects fenced and others whole; rerunning
    ///   finishes the job.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    /// use std::time::Duration;
    ///
    /// use itzma_core::{CompactionOptions, Document, GcOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str| Document { id: id.into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() };
    ///
    /// // Two folds, then a merge that replaces both segments.
    /// let tight = CompactionOptions { max_segments: 1, max_segment_bytes: itzma_core::compaction::DEFAULT_MAX_SEGMENT_BYTES };
    /// ns.upsert(vec![doc("a")]).await?;
    /// ns.compact(&tight).await?;
    /// ns.upsert(vec![doc("b")]).await?;
    /// ns.compact(&tight).await?;
    ///
    /// // The default keeps anything younger than a day.
    /// assert_eq!(ns.gc(&GcOptions::default()).await?.segments_deleted, 0);
    ///
    /// let now = GcOptions { min_age: Duration::ZERO, ..GcOptions::default() };
    /// assert_eq!(ns.gc(&now).await?.segments_deleted, 1);
    /// assert_eq!(ns.query(&[1.0], 10).await?.len(), 2);
    ///
    /// // The WAL is only touched when asked. Both objects are folded now.
    /// assert_eq!(ns.gc(&now).await?.wal_objects_fenced, 0);
    /// let fencing = GcOptions { fence_wal: true, ..now };
    /// assert_eq!(ns.gc(&fencing).await?.wal_objects_fenced, 2);
    /// assert_eq!(ns.query(&[1.0], 10).await?.len(), 2);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn gc(&self, options: &GcOptions) -> Result<GcReport> {
        let manifest = self.load_manifest().await?;
        gc::run(
            &*self.store,
            &self.id,
            &manifest,
            options,
            crate::INDEX_NAMES,
        )
        .await
    }

    /// Compact if the WAL tail is long enough, then collect, and report what
    /// happened. The caller decides when to call it, from a cron job
    /// or a loop. The library starts no task of its own.
    ///
    /// It lists the WAL tail past `wal_folded_through` (sizes and write times,
    /// no GETs) and runs [`compact`](Self::compact) with
    /// [`MaintenanceOptions::compaction`] if the tail is not empty and any
    /// [`CompactTrigger`](crate::CompactTrigger) threshold is crossed, or if
    /// there are more live segments than `max_segments`. Then, if
    /// [`MaintenanceOptions::gc`] is set, it runs [`gc`](Self::gc), which
    /// happens whether or not a compaction was due. The compaction goes first,
    /// so the segments it replaced are candidates at once.
    ///
    /// It is safe from any number of processes at once, because `compact` and
    /// `gc` are. A compaction that another process won reports
    /// [`Compaction::Superseded`]. A call that stopped part way is finished by
    /// calling it again. It reads the manifest twice, since `compact` loads its
    /// own.
    ///
    /// # Errors
    ///
    /// Those of [`compact`](Self::compact) and [`gc`](Self::gc), including
    /// [`ItzmaError::WalFormatTooNew`] and [`ItzmaError::WalFormatTooOld`]
    /// (`fence_wal` below level 4). A failure in the compaction stops the call
    /// before the collection.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{CompactTrigger, Compaction, Document, MaintenanceOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str| Document { id: id.into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() };
    ///
    /// // Fold once the tail has two objects.
    /// let options = MaintenanceOptions {
    ///     compact_when: CompactTrigger { tail_objects: 2, ..CompactTrigger::default() },
    ///     ..MaintenanceOptions::default()
    /// };
    ///
    /// ns.upsert(vec![doc("a")]).await?;
    /// assert_eq!(ns.maintain(&options).await?.compaction, None);
    ///
    /// ns.upsert(vec![doc("b")]).await?;
    /// let report = ns.maintain(&options).await?;
    /// assert_eq!(report.tail_objects, 2);
    /// assert!(matches!(report.compaction, Some(Compaction::Published { folded_through: 2, .. })));
    /// # Ok(())
    /// # }
    /// ```
    pub async fn maintain(&self, options: &MaintenanceOptions) -> Result<MaintenanceReport> {
        let manifest = self.load_manifest().await?;
        let objects =
            gc::list_wal_after(&*self.store, &self.id, manifest.wal_folded_through).await?;
        let tail = maintain::Tail::of(&objects);
        let compaction = if maintain::due(
            &options.compact_when,
            tail,
            manifest.live_segments.len(),
            options.compaction.max_segments,
            gc::now_millis(),
        ) {
            Some(self.compact(&options.compaction).await?)
        } else {
            None
        };
        let gc = match &options.gc {
            Some(gc_options) => Some(self.gc(gc_options).await?),
            None => None,
        };
        Ok(MaintenanceReport {
            tail_objects: tail.objects,
            tail_bytes: tail.bytes,
            compaction,
            gc,
        })
    }

    /// A maintenance lease on this namespace, for a loop that should maintain
    /// only while no other process does. Nothing is read or written
    /// until the first [`tick`](MaintenanceLease::tick). Each call gives a new
    /// holder, so two leases from one handle compete like two processes.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidConfig`] if `renew` is zero or `ttl` is less than
    /// twice `renew`.
    pub fn maintenance_lease(&self, options: LeaseOptions) -> Result<MaintenanceLease> {
        MaintenanceLease::new(Arc::clone(&self.store), &self.id, options)
    }
}
