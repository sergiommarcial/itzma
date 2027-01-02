//! Writing: upserts, deletes, the WAL append and its format level.

use super::*;

impl Namespace {
    /// Everything `upsert` and `upsert_keyed` check about one document before
    /// any storage call: the id, the vector, the sparse vector and the
    /// attributes.
    pub(super) fn validate_doc(&self, doc: &Document) -> Result<()> {
        doc.validate_id()?;
        self.schema.validate(&doc.vector)?;
        doc.validate_sparse()?;
        doc.validate_payload()?;
        doc.validate_named(&self.schema)?;
        self.schema.attrs.validate(doc.attrs.as_ref())
    }

    /// Insert documents, replacing any that already have the same id.
    ///
    /// The whole slice is committed as one WAL entry, so it becomes visible
    /// atomically: readers see all of it or none of it. Every vector is
    /// checked against the schema first, and one bad document rejects the
    /// entire call with nothing written.
    ///
    /// If the same id appears twice in `docs`, the later one wins. Returns the
    /// WAL sequence number the batch was committed at.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::EmptyBatch`] if `docs` is empty.
    /// - [`ItzmaError::InvalidId`] if a document's `id` is empty or longer than
    ///   [`document::MAX_ID_BYTES`].
    /// - [`ItzmaError::DimensionMismatch`] / [`ItzmaError::InvalidVector`] for
    ///   a bad vector (see [`Schema::validate`]).
    /// - [`ItzmaError::UnknownAttr`], [`ItzmaError::AttrTypeMismatch`] and
    ///   [`ItzmaError::InvalidAttrs`] if a document's `attrs` break the
    ///   namespace's attribute schema. One bad document rejects the
    ///   whole batch. A namespace made before typed attributes checks nothing.
    /// - [`ItzmaError::WriteContention`] if 32 sequence numbers in a row were
    ///   taken by other writers. Nothing was written; retrying is safe.
    /// - [`ItzmaError::Storage`] for any backend failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    ///
    /// let doc = |v: f32| Document { id: "a".into(), vector: vec![v], attrs: None, sparse: None, payload: None, named: Default::default() };
    /// assert_eq!(ns.upsert(vec![doc(1.0)]).await?, 1);
    /// assert_eq!(ns.upsert(vec![doc(5.0)]).await?, 2); // replaces "a"
    ///
    /// let hits = ns.query(&[5.0], 10).await?;
    /// assert_eq!(hits.len(), 1);
    /// assert_eq!(hits[0].distance, 0.0);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn upsert(&self, docs: Vec<Document>) -> Result<u64> {
        for doc in &docs {
            self.validate_doc(doc)?;
        }
        self.append(docs.into_iter().map(WalOp::Upsert).collect())
            .await
    }

    /// Remove documents by id.
    ///
    /// Like `upsert`, the whole call is one atomic WAL entry. Ids that do not
    /// exist are ignored, so deleting is idempotent. Returns the WAL sequence
    /// number the batch was committed at.
    ///
    /// The documents are hidden from queries immediately, but their bytes are
    /// not erased. They stay in the WAL until [`gc`](Self::gc) fences its
    /// objects, which is off unless asked for, and in any segment that
    /// holds them until that segment is superseded and collected.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::EmptyBatch`] if `ids` is empty.
    /// - [`ItzmaError::InvalidId`] if an id is empty or longer than
    ///   [`document::MAX_ID_BYTES`].
    /// - [`ItzmaError::WriteContention`] / [`ItzmaError::Storage`] as for
    ///   [`upsert`](Self::upsert).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    ///
    /// ns.delete(vec!["a".into()]).await?;
    /// assert!(ns.query(&[1.0], 10).await?.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn delete(&self, ids: Vec<String>) -> Result<u64> {
        for id in &ids {
            document::validate_id(id)?;
        }
        self.append(ids.into_iter().map(WalOp::Delete).collect())
            .await
    }

    /// Insert documents under an idempotency key, so that retrying the call
    /// does not write the batch twice.
    ///
    /// Behaves like [`upsert`](Self::upsert), and the batch is committed as one
    /// WAL entry. What is different is the key, in `write`: a first attempt is
    /// [`WriteKey::new`], and a call that may repeat an earlier one is
    /// [`WriteKey::retry`], which looks for the key in the WAL objects from a
    /// seq the caller names before it writes anything. A found key returns the
    /// seq of the original and writes nothing. The rules, and what they do not
    /// cover, are on [`WriteKey`].
    ///
    /// The namespace must be at WAL level 3, which every namespace created by
    /// this build is. One created by an older build has to be raised first with
    /// [`upgrade_wal_format`](Self::upgrade_wal_format). A handle reads the
    /// manifest for the level once, and only if it does not already know the
    /// level is high enough. Unkeyed writes never read it.
    ///
    /// # Errors
    ///
    /// As for [`upsert`](Self::upsert), plus:
    ///
    /// - [`ItzmaError::InvalidKey`] unless the key is 1 to 128 bytes.
    /// - [`ItzmaError::WalFormatTooOld`] if the namespace is below level 3.
    /// - [`ItzmaError::KeyConflict`] if the key was used for a batch of a
    ///   different size.
    /// - [`ItzmaError::WalFormatTooNew`] if the manifest read for the level
    ///   shows a format this build cannot read.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, Metric, Namespace, Schema, WriteKey};
    /// use object_store::memory::InMemory;
    ///
    /// let store = Arc::new(InMemory::new());
    /// let ns = Namespace::create(store, "docs", Schema::new(1, Metric::L2)).await?;
    /// let batch = || vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }];
    ///
    /// let seq = ns.upsert_keyed(&WriteKey::new("load-7/batch-1"), batch()).await?;
    ///
    /// // The acknowledgement never arrived, so the caller tries again from
    /// // the last seq it saw committed (here nothing, so 1).
    /// let retry = WriteKey::retry("load-7/batch-1", 1);
    /// assert_eq!(ns.upsert_keyed(&retry, batch()).await?, seq);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn upsert_keyed(&self, write: &WriteKey, docs: Vec<Document>) -> Result<u64> {
        for doc in &docs {
            self.validate_doc(doc)?;
        }
        self.append_keyed(write, docs.into_iter().map(WalOp::Upsert).collect())
            .await
    }

    /// Insert a columnar batch, one row a document: the same WAL
    /// object, byte for byte, that [`upsert`](Self::upsert) writes for the
    /// same documents, without building them. The batch is checked with
    /// [`DocColumns::validate`] first, and one bad row rejects the whole call
    /// with nothing written.
    ///
    /// # Errors
    ///
    /// The errors of [`upsert`](Self::upsert). An input with one defect gets
    /// exactly `upsert`'s error; with several, the first one reported can
    /// differ (see [`DocColumns::validate`]). A batch with a sparse column
    /// needs WAL level 5 ([`ItzmaError::WalFormatTooOld`]).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{DocColumns, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(2, Metric::L2)).await?;
    /// // Ids "a" and "b", vectors [1, 0] and [0, 1].
    /// let batch = DocColumns::new(b"ab".to_vec(), vec![0, 1, 2], vec![1.0, 0.0, 0.0, 1.0], 2)?;
    /// assert_eq!(ns.upsert_columns(&batch).await?, 1);
    /// assert_eq!(ns.query(&[1.0, 0.0], 1).await?[0].id, "a");
    /// # Ok(())
    /// # }
    /// ```
    pub async fn upsert_columns(&self, cols: &DocColumns) -> Result<u64> {
        cols.validate(&self.schema)?;
        let bytes = wal_codec::encode_columns(cols, wal::MAX_BODY_BYTES)?;
        self.append_bytes(bytes, cols.extras()).await
    }

    /// Load a stream of columnar batches in bounded memory.
    ///
    /// The input is cut into chunks of about
    /// [`StreamOptions::target_bytes`] of encoded body, wherever its own
    /// batches happen to end, so the same rows always make the same chunks.
    /// Each chunk is checked as [`upsert_columns`](Self::upsert_columns)
    /// checks a batch and encoded on the compute pool while the previous one
    /// is being written; exactly one PUT is in flight, so the chunks land in
    /// order and a crash can never leave a hole between them. At most
    /// [`StreamOptions::depth`] encoded chunks wait for the writer, so memory
    /// is about `(depth + 2) * target_bytes` however long the input is.
    ///
    /// Each chunk is its own WAL object, made visible on its own: a reader
    /// can see the first chunks of a load before the rest.
    ///
    /// The batches of one stream must have the same columns: the same `dim`,
    /// the same attribute names, each attribute column of the same kind (an
    /// all-null [`AttrColumn::Null`](crate::AttrColumn::Null) fits any kind; a number column cannot
    /// switch between integers and floats from one batch to the next, which
    /// `upsert` of documents would allow), and all a sparse column or none.
    /// Otherwise the stream stops with [`ItzmaError::InvalidColumns`].
    ///
    /// # Errors
    ///
    /// A [`StreamError`]: the error, and in
    /// [`landed`](StreamError::landed) what was written before it, whole and
    /// in order. Chunks the encoder had already queued when a later chunk
    /// failed its check are written first. The errors are those of
    /// `upsert_columns`, plus an error from the input itself,
    /// [`ItzmaError::EmptyBatch`] for an input with no rows, and
    /// [`ItzmaError::InvalidConfig`] for bad options (before the input is
    /// polled). To resume an unkeyed load, feed the input again from row
    /// [`landed.rows`](StreamReport::rows).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{DocColumns, Metric, Namespace, Schema, StreamOptions};
    /// use object_store::memory::InMemory;
    ///
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(1, Metric::L2)).await?;
    /// let batches = vec![
    ///     DocColumns::new(b"a".to_vec(), vec![0, 1], vec![1.0], 1),
    ///     DocColumns::new(b"b".to_vec(), vec![0, 1], vec![2.0], 1),
    /// ];
    /// let report = ns
    ///     .upsert_stream(futures::stream::iter(batches), &StreamOptions::default())
    ///     .await
    ///     .map_err(|e| e.error)?;
    /// assert_eq!((report.rows, report.objects), (2, 1));
    /// # Ok(())
    /// # }
    /// ```
    pub async fn upsert_stream<S>(
        &self,
        input: S,
        options: &StreamOptions,
    ) -> std::result::Result<StreamReport, StreamError>
    where
        S: futures::Stream<Item = Result<DocColumns>> + Send,
    {
        stream::run(self, input, options, None).await
    }

    /// [`upsert_stream`](Self::upsert_stream) under an idempotency key: chunk
    /// `n` is written under `<key>#<n>`, so the key can be at most 107 bytes
    /// (room for `#` and any chunk number). Those chunk keys share the key
    /// space of [`upsert_keyed`](Self::upsert_keyed): do not give a plain
    /// keyed write a key of the form `<stream key>#<number>`, or the two can
    /// be taken for each other.
    /// A retry with [`WriteKey::retry`] and the same input and
    /// `target_bytes` cuts the same chunks, finds the ones that landed by
    /// their keys and writes only the rest, however the input is
    /// batched the second time. Its `search_from` must be at or before the
    /// first chunk the first attempt may have written: the failed attempt's
    /// [`landed.first_seq`](StreamReport::first_seq), or, when that is `None`
    /// (nothing was acknowledged, though the first put may have landed), the
    /// namespace's next seq before the first attempt. The search reads the
    /// headers from there once; each later chunk is looked for only past the
    /// one before it.
    ///
    /// # Errors
    ///
    /// Those of `upsert_stream` and [`upsert_keyed`](Self::upsert_keyed);
    /// [`ItzmaError::InvalidKey`] for a key over 107 bytes, before the input
    /// is polled.
    pub async fn upsert_stream_keyed<S>(
        &self,
        write: &WriteKey,
        input: S,
        options: &StreamOptions,
    ) -> std::result::Result<StreamReport, StreamError>
    where
        S: futures::Stream<Item = Result<DocColumns>> + Send,
    {
        stream::run(self, input, options, Some(write)).await
    }

    /// [`upsert_columns`](Self::upsert_columns) under an idempotency key, with
    /// the rules of [`upsert_keyed`](Self::upsert_keyed).
    ///
    /// # Errors
    ///
    /// Those of `upsert_columns` and `upsert_keyed`.
    pub async fn upsert_columns_keyed(&self, write: &WriteKey, cols: &DocColumns) -> Result<u64> {
        write.validate()?;
        cols.validate(&self.schema)?;
        let object = wal_codec::encode_columns_keyed(cols, wal::MAX_BODY_BYTES, &write.key)?;
        self.append_bytes_keyed(write, object, cols.extras()).await
    }

    /// Remove documents by id under an idempotency key. The keyed form of
    /// [`delete`](Self::delete), with the rules and errors of
    /// [`upsert_keyed`](Self::upsert_keyed).
    ///
    /// A delete is where a replay does the most harm, since it can undo a
    /// newer upsert of the same id. With a key, the retry finds the delete
    /// already in the log and leaves it alone.
    pub async fn delete_keyed(&self, write: &WriteKey, ids: Vec<String>) -> Result<u64> {
        for id in &ids {
            document::validate_id(id)?;
        }
        self.append_keyed(write, ids.into_iter().map(WalOp::Delete).collect())
            .await
    }

    /// Raise the namespace's WAL format to at least `level`, so that writes
    /// which need it are allowed.
    ///
    /// One compare-and-swap on the manifest. It only goes up: a level at or
    /// below the current one changes nothing and writes nothing, and two
    /// callers racing both succeed. Level 3 is what [`upsert_keyed`](Self::upsert_keyed)
    /// needs, level 4 is what [`gc`](Self::gc) needs to fence WAL objects, and
    /// level 5 is what a sparse-carrying [`upsert`](Self::upsert) or
    /// [`upsert_keyed`](Self::upsert_keyed) needs (WAL object
    /// versions 4 and 5). A namespace created by this build starts at 5.
    ///
    /// **Raise it only once every build that reads or compacts this namespace
    /// reads the new format** (version 3 for level 3, fences for level 4, and
    /// versions 4/5's sparse column for level 5). From the next manifest read, a build that does not is
    /// refused with [`ItzmaError::WalFormatTooNew`] (the gate), which is what
    /// keeps it away, but it cannot be undone: there is no way to lower the
    /// level. Writers that already hold a handle keep writing what they wrote,
    /// which stays readable.
    ///
    /// Needs conditional update on the store, which `LocalFileSystem` does not
    /// implement.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::WalFormatTooNew`] if `level` is above what this build
    ///   reads ([`wal::FORMAT_VERSION`]).
    /// - [`ItzmaError::ManifestContention`] after 32 lost rounds.
    /// - Anything [`manifest::load`] can return.
    pub async fn upgrade_wal_format(&self, level: u32) -> Result<()> {
        wal::check_level(level)?;
        manifest::update_if(&*self.store, &self.id, |m| {
            if m.wal_format >= level {
                return false;
            }
            m.wal_format = level;
            true
        })
        .await?;
        // Raised by this call or already there: either way the level is at
        // least this.
        self.wal_level.fetch_max(level, Ordering::Relaxed);
        Ok(())
    }

    /// Commit ops through [`wal::append`], then advance the hint past the seq
    /// that was won. `fetch_max` keeps the hint from moving backwards when
    /// several tasks share a handle. A batch that carries a sparse vector
    /// needs the namespace at [`wal::SPARSE_FORMAT_VERSION`] first,
    /// checked before anything is written; a plain batch never reads the
    /// level.
    pub(super) async fn append(&self, ops: Vec<WalOp>) -> Result<u64> {
        self.ensure_extras(extras_of(&ops)).await?;
        let hint = self.next_seq.load(Ordering::Relaxed);
        let seq = wal::append(&*self.store, &self.id, hint, ops).await?;
        self.next_seq.fetch_max(seq + 1, Ordering::Relaxed);
        Ok(seq)
    }

    /// Commit an object `wal_codec` already encoded, with [`append`]'s level
    /// check (`extras`: the columns the object has) and hint bookkeeping.
    pub(crate) async fn append_bytes(
        &self,
        bytes: bytes::Bytes,
        extras: crate::columns::Extras,
    ) -> Result<u64> {
        self.ensure_extras(extras).await?;
        let hint = self.next_seq.load(Ordering::Relaxed);
        let seq = wal::put_encoded(&*self.store, &self.id, hint, bytes).await?;
        self.next_seq.fetch_max(seq + 1, Ordering::Relaxed);
        Ok(seq)
    }

    /// [`append_bytes`](Self::append_bytes) for a keyed object, with
    /// [`append_keyed`](Self::append_keyed)'s checks.
    pub(crate) async fn append_bytes_keyed(
        &self,
        write: &WriteKey,
        object: wal_codec::Keyed,
        extras: crate::columns::Extras,
    ) -> Result<u64> {
        write.validate()?;
        self.ensure_wal_level(wal::KEYED_FORMAT_VERSION).await?;
        self.ensure_extras(extras).await?;
        let hint = self.next_seq.load(Ordering::Relaxed);
        let seq = wal::put_encoded_keyed(&*self.store, &self.id, hint, write, object).await?;
        self.next_seq.fetch_max(seq + 1, Ordering::Relaxed);
        Ok(seq)
    }

    /// Commit ops under a key through [`wal::append_keyed`], after checking the
    /// key and the namespace's level (and, for a sparse-carrying batch, the
    /// sparse level too).
    pub(super) async fn append_keyed(&self, write: &WriteKey, ops: Vec<WalOp>) -> Result<u64> {
        write.validate()?;
        if ops.is_empty() {
            return Err(ItzmaError::EmptyBatch);
        }
        self.ensure_wal_level(wal::KEYED_FORMAT_VERSION).await?;
        self.ensure_extras(extras_of(&ops)).await?;
        let hint = self.next_seq.load(Ordering::Relaxed);
        let seq = wal::append_keyed(&*self.store, &self.id, hint, write, ops).await?;
        self.next_seq.fetch_max(seq + 1, Ordering::Relaxed);
        Ok(seq)
    }

    /// Check the levels a batch's extra columns need: sparse, payload and
    /// named vectors. A plain batch reads nothing.
    pub(super) async fn ensure_extras(&self, extras: crate::columns::Extras) -> Result<()> {
        if extras.sparse {
            self.ensure_wal_level(wal::SPARSE_FORMAT_VERSION).await?;
        }
        if extras.payload {
            self.ensure_wal_level(wal::PAYLOAD_FORMAT_VERSION).await?;
        }
        if extras.named {
            self.ensure_wal_level(wal::NAMED_VECTORS_FORMAT_VERSION)
                .await?;
        }
        Ok(())
    }

    /// Check that the namespace's WAL format is at least `need`. A handle
    /// that already knows it is does not read anything. Otherwise the manifest
    /// is read once, because another process may have raised the level since
    /// this handle opened.
    pub(super) async fn ensure_wal_level(&self, need: u32) -> Result<()> {
        if self.wal_level.load(Ordering::Relaxed) >= need {
            return Ok(());
        }
        let (manifest, _version) = manifest::load(&*self.store, &self.id).await?;
        self.wal_level
            .fetch_max(manifest.wal_format, Ordering::Relaxed);
        if manifest.wal_format >= need {
            Ok(())
        } else {
            Err(ItzmaError::WalFormatTooOld {
                have: manifest.wal_format,
                need,
            })
        }
    }
}
