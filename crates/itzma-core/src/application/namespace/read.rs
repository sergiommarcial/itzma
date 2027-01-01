//! Reads that rank nothing: get, lookup, filter and scan.

use super::*;

impl Namespace {
    /// The live records with these ids, newest version first, at one
    /// snapshot.
    ///
    /// Each id is looked up newest source first: the WAL tail, then the live
    /// segments from newest to oldest, through each segment's Bloom filter
    /// and one id block, stopping at the first source that holds it as a
    /// document (returned) or a tombstone (missing). Records come back in the
    /// order asked; an id asked twice comes back twice.
    ///
    /// # Errors
    ///
    /// Before any read: [`ItzmaError::InvalidQuery`] for more than
    /// [`MAX_GET_IDS`](crate::MAX_GET_IDS) ids or for projected fields on a
    /// namespace with no attribute schema, [`ItzmaError::InvalidId`] for an
    /// id a write would refuse, [`ItzmaError::UnknownAttr`] for a projected
    /// field the schema does not declare. Then the read errors of a query.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::{Document, GetOptions, Metric, Namespace, Schema};
    /// use object_store::memory::InMemory;
    ///
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(1, Metric::L2)).await?;
    /// ns.upsert(vec![Document { id: "a".into(), vector: vec![1.0], attrs: None, sparse: None, payload: None, named: Default::default() }]).await?;
    /// let got = ns.get(&["a", "b"], &GetOptions::default()).await?;
    /// assert_eq!(got.records[0].id, "a");
    /// assert_eq!(got.missing, ["b"]);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get(&self, ids: &[&str], options: &GetOptions) -> Result<GetResult> {
        get::check_ids(ids)?;
        scan::check_projection(&options.attrs, &self.schema.attrs)?;
        let wanted = ids.iter().map(|&id| id.to_owned()).collect::<BTreeSet<_>>();
        let attempt = self
            .get_attempts(&get::Wanted::Ids(&wanted), options, None)
            .await?;
        let mut records = Vec::new();
        let mut missing = Vec::new();
        for &id in ids {
            match attempt.found.get(id) {
                Some(get::Found::Doc(record)) => records.push(record.clone()),
                _ => missing.push(id.to_owned()),
            }
        }
        Ok(GetResult {
            records,
            missing,
            snapshot: attempt.snapshot,
        })
    }

    /// The live records holding one of `values` in `field`, an indexed
    /// `string` or `set<string>` attribute, at one snapshot.
    ///
    /// Exact and byte for byte: case folding and normalization are the
    /// application's, which stores a normalized key beside the display
    /// value. Keys are not unique: every live record holding a value comes
    /// back, ordered by the value's position in `values`, then by id; a
    /// record holding two of the values comes back once, under the first.
    /// The newest version of a record decides, so a key changed by an update
    /// no longer finds the record and a deleted record is never found.
    /// `missing` lists the values that found nothing, as often as they were
    /// asked. No values read no segment and find nothing.
    ///
    /// # Errors
    ///
    /// Before any read: [`ItzmaError::UnknownAttr`] for an undeclared field
    /// or a projected field the schema does not declare,
    /// [`ItzmaError::InvalidQuery`] for a field that is not an indexed
    /// `string` or `set<string>`, or for more than
    /// [`MAX_LOOKUP_VALUES`](crate::MAX_LOOKUP_VALUES) values. Then the read
    /// errors of [`get`](Self::get).
    pub async fn lookup(
        &self,
        field: &str,
        values: &[&str],
        options: &LookupOptions,
    ) -> Result<GetResult> {
        get::check_lookup(&self.schema.attrs, field, values)?;
        scan::check_projection(&options.attrs, &self.schema.attrs)?;
        let (result, _) = self.lookup_attempts(field, values, options, None).await?;
        Ok(result)
    }

    pub(super) async fn lookup_attempts(
        &self,
        field: &str,
        values: &[&str],
        options: &LookupOptions,
        traced: Option<(&dyn ObjectStore, &PathTally)>,
    ) -> Result<(GetResult, u32)> {
        let full = options.clone().attrs(scan::AttrColumns::All);
        let attempt = self
            .get_attempts(&get::Wanted::Lookup { field, values }, &full, traced)
            .await?;
        let (records, missing) = get::lookup_answer(attempt.found, field, values, &options.attrs);
        Ok((
            GetResult {
                records,
                missing,
                snapshot: attempt.snapshot,
            },
            attempt.attempts,
        ))
    }

    pub(super) async fn get_attempts(
        &self,
        wanted: &get::Wanted<'_>,
        options: &GetOptions,
        traced: Option<(&dyn ObjectStore, &PathTally)>,
    ) -> Result<GetAttempt> {
        let decoded = self.decoded();
        let store = traced.map_or(&*self.query_store, |(store, _)| store);
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempts = 1;
        loop {
            let mut reader = self.reader(&budget);
            reader.query_store = store;
            if let Some((_, paths)) = traced {
                paths.reset();
            }
            let seq = AtomicU64::new(0);
            let tail = async {
                let state = self.views.tail_state(&reader, &plan).await?;
                seq.store(state.last_seq, Ordering::Relaxed);
                Ok(state.layer.clone())
            };
            let open = get::GetOpen {
                store,
                namespace: &self.id,
                dim: self.schema.dim,
                budget: &budget,
                policy: &self.read_policy,
                decoded: decoded.as_ref(),
                options,
            };
            match get::run_wanted(&open, &plan.manifest, tail, wanted).await {
                Err(err) if is_stale_read(&err) && attempts < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempts += 1;
                }
                result => {
                    return Ok(GetAttempt {
                        found: result?,
                        snapshot: Snapshot {
                            generation: plan.manifest.generation,
                            seq: seq.load(Ordering::Relaxed),
                        },
                        attempts,
                    });
                }
            }
        }
    }

    /// Return the documents whose attributes match `predicate`, in ascending id
    /// order, one page at a time.
    ///
    /// No vector is involved and none is read: a [`Row`](crate::Row) is an id
    /// and its attributes. The predicate is checked against the namespace's
    /// attribute schema first, so a field that is not declared or an operator
    /// that does not fit its type is an error and never an empty result. A
    /// comparison against a null field is false and [`Predicate::Not`] flips it
    /// (see [`Predicate`] for the difference from SQL).
    ///
    /// The newest version of an id decides it, as for every query: an upsert
    /// that no longer matches hides the older copy that did, and a delete hides
    /// it too. Ids are compared in byte order. A page holds at most
    /// [`FilterOptions::limit`] rows, and [`FilterPage::next`] is the id to pass
    /// as [`FilterOptions::after`] for the following one. Paging is not a
    /// snapshot: a write or a compaction between two pages can change what the
    /// second sees, and each page is consistent on its own.
    ///
    /// The cost is linear in the ids and attributes read, and a page stops once
    /// it has `limit` matches, so a loose filter is cheap and a selective one
    /// reads most of the namespace. Reads are bounded by the handle's read
    /// budget and go through its cache if [`with_cache`](Self::with_cache) set
    /// one. A scan that would go over the budget stops with
    /// [`ItzmaError::ReadBudgetExceeded`] and returns no partial page and no
    /// cursor, so a selective filter on a namespace bigger than the budget
    /// cannot be paged through until the budget is raised.
    ///
    /// # Errors
    ///
    /// - [`ItzmaError::InvalidQuery`] for a `limit` of zero or above 10,000, a
    ///   malformed predicate (see [`Predicate`]), or a namespace made before
    ///   typed attributes, which has nothing to filter on.
    /// - [`ItzmaError::UnknownAttr`] and [`ItzmaError::AttrTypeMismatch`] for a
    ///   predicate that does not fit the schema.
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
    /// use itzma_core::{
    ///     AttrSchema, AttrType, Compare, Document, FilterOptions, Metric, Namespace,
    ///     Predicate, Schema,
    /// };
    /// use object_store::memory::InMemory;
    ///
    /// let schema = Schema::new(1, Metric::L2)
    ///     .with_attrs(AttrSchema::new().field("price", AttrType::Number));
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "shop", schema).await?;
    /// let item = |id: &str, price: f64| Document {
    ///     id: id.into(),
    ///     vector: vec![0.0],
    ///     attrs: Some(serde_json::json!({ "price": price })),
    ///     sparse: None,
    ///     payload: None,
    ///     named: Default::default(),
    /// };
    /// ns.upsert(vec![item("a", 5.0), item("b", 50.0), item("c", 12.0)]).await?;
    ///
    /// let cheap = Predicate::number("price", Compare::Lt, 20.0);
    /// let page = ns.filter(&cheap, &FilterOptions::default()).await?;
    /// let ids: Vec<&str> = page.rows.iter().map(|r| r.id.as_str()).collect();
    /// assert_eq!(ids, ["a", "c"]);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn filter(
        &self,
        predicate: &Predicate,
        options: &FilterOptions,
    ) -> Result<FilterPage> {
        options.validate()?;
        if self.schema.attrs.is_free_form() {
            return Err(ItzmaError::InvalidQuery(
                "this namespace has no attribute schema, so there is nothing to filter on",
            ));
        }
        predicate.check(&self.schema.attrs)?;
        let mut budget = ReadBudget::new(self.read_budget);
        let mut plan = self.views.plan(&self.reader(&budget)).await?;
        let mut attempt = 1;
        let decoded = self.decoded();
        loop {
            let scan = filter::Scan {
                store: &*self.query_store,
                namespace: &self.id,
                dim: self.schema.dim,
                predicate,
                limit: options.limit,
                after: options.after.as_deref(),
                budget: &budget,
                policy: &self.read_policy,
                decoded: decoded.as_ref(),
                attr_indexes: &plan.manifest.attr_indexes,
                attrs: &self.schema.attrs,
                project: None,
            };
            let reader = self.reader(&budget);
            let tail = self.views.tail(&reader, &plan);
            match filter::run(&scan, &plan.manifest, tail).await {
                Err(err) if is_stale_read(&err) && attempt < MAX_READ_ATTEMPTS => {
                    budget = ReadBudget::new(self.read_budget);
                    plan = self.views.replan(&self.reader(&budget), &plan, err).await?;
                    attempt += 1;
                }
                done => return done,
            }
        }
    }

    /// Read the whole namespace in id order, as a stream of batches of ids
    /// and, as `options.columns` asks, attributes.
    ///
    /// The manifest is loaded once, the WAL tail folded once and every live
    /// segment opened once; batches then come from one merge kept between
    /// them, so a scan reads each block once however many batches it hands
    /// out. The handle's read budget is renewed for every slice of up to
    /// 1,024 rows a batch draws, so a namespace of any size can be scanned,
    /// even under a filter that matches almost nothing, but a batch whose
    /// vectors need more than the budget fails with
    /// [`ItzmaError::ReadBudgetExceeded`]: lower `batch_rows`.
    ///
    /// The contract:
    /// - Batches come in ascending id order, and no batch is empty.
    /// - A scan is not a snapshot. If a segment it reads is collected under it
    ///   (a merge and a [`gc`](Self::gc) ran), it reloads the manifest and
    ///   carries on after the last id it handed out, so later rows can come
    ///   from a newer state than earlier ones, as with paging
    ///   [`filter`](Self::filter).
    /// - Work advances only while the stream is polled; nothing runs in the
    ///   background. Dropping the stream stops it.
    /// - It reads through the store the handle was opened with, never the
    ///   query store set by [`with_cache`](Self::with_cache) or the decoded
    ///   cache, so a bulk read does not push out what queries keep warm. Its
    ///   CPU work runs on the maintenance pool.
    ///
    /// # Errors
    ///
    /// Before any storage call: [`ItzmaError::InvalidQuery`] for a
    /// `batch_rows` outside 1 to [`MAX_SCAN_BATCH_ROWS`](crate::scan::MAX_SCAN_BATCH_ROWS),
    /// or a filter or [`AttrColumns::Fields`]
    /// on a namespace without an attribute schema; [`ItzmaError::UnknownAttr`]
    /// and [`ItzmaError::AttrTypeMismatch`] for a filter or a field the schema
    /// does not have. As stream items, ending the stream: the errors of
    /// reading segments and the WAL, and [`ItzmaError::ReadBudgetExceeded`].
    ///
    /// ```
    /// # #[tokio::main]
    /// # async fn main() -> itzma_core::Result<()> {
    /// use std::sync::Arc;
    ///
    /// use itzma_core::scan::ScanOptions;
    /// use itzma_core::{Document, Metric, Namespace, Schema};
    /// use futures::TryStreamExt;
    /// use object_store::memory::InMemory;
    ///
    /// let ns = Namespace::create(Arc::new(InMemory::new()), "docs", Schema::new(1, Metric::L2)).await?;
    /// let doc = |id: &str| Document { id: id.into(), vector: vec![0.0], attrs: None, sparse: None, payload: None, named: Default::default() };
    /// ns.upsert(vec![doc("b"), doc("a")]).await?;
    ///
    /// let batches: Vec<_> = ns.scan(ScanOptions::default())?.try_collect().await?;
    /// assert_eq!(batches[0].ids, ["a", "b"]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn scan(&self, options: ScanOptions) -> Result<ScanStream> {
        scan::validate(&options, &self.schema)?;
        self.check_filter(&options.filter)?;
        Ok(scan::start(scan::Owned {
            store: Arc::clone(&self.store),
            namespace: self.id.clone(),
            schema: self.schema.clone(),
            // A scan reads the store itself, never a cache, so alignment only
            // widens its reads.
            policy: self.fetch_policy.align(1),
            read_budget: self.read_budget,
            options,
        }))
    }

    /// Up to `n` contiguous id ranges that together cover the namespace,
    /// each holding about the same number of documents, to scan at the same
    /// time: pass each to [`ScanOptions::range`] and run one
    /// [`scan`](Self::scan) per range.
    ///
    /// The cuts come from the first id of each block in the live version 2
    /// segments' directories, so this reads one header and one directory per
    /// segment and no data. Version 1 segments and the WAL tail add no cuts,
    /// and a namespace with fewer blocks than `n` gets fewer ranges; an empty
    /// one gets a single unbounded range. Each range's scan loads its own
    /// manifest, so the set is not a snapshot, as one scan is not.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidQuery`] for an `n` outside 1 to
    /// [`MAX_SCAN_SPLITS`](crate::scan::MAX_SCAN_SPLITS), before any storage
    /// call; the errors of loading the manifest and opening segments; and
    /// [`ItzmaError::ReadBudgetExceeded`] if the headers and directories do not
    /// fit the handle's read budget.
    pub async fn scan_splits(&self, n: usize) -> Result<Vec<ScanRange>> {
        let budget = ReadBudget::new(self.read_budget);
        scan::split::splits(
            &*self.store,
            &self.id,
            self.schema.dim,
            &budget,
            &self.read_policy,
            n,
        )
        .await
    }
}
