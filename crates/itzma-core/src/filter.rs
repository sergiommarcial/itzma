//! The filter-only query behind [`Namespace::filter`](crate::Namespace::filter)
//!: one page of the id-order merge, read a block at a time, with
//! the predicate tested on each winner.

use std::future::Future;
use std::sync::Arc;

use object_store::ObjectStore;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::attrs::AttrSchema;
use crate::budget::ReadBudget;
use crate::error::{ItzmaError, Result};
use crate::fetch::FetchPolicy;
use crate::layer::Layer;
use crate::manifest::Manifest;
use crate::predicate::Predicate;
use crate::scan::merge::{Merge, Mode, Open};

/// The page size when none is asked for.
pub const DEFAULT_FILTER_LIMIT: usize = 100;
/// The most rows one page may ask for.
pub const MAX_FILTER_LIMIT: usize = 10_000;

/// Settings for [`Namespace::filter`](crate::Namespace::filter).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct FilterOptions {
    /// The most rows to return, 1 to [`MAX_FILTER_LIMIT`]. Default
    /// [`DEFAULT_FILTER_LIMIT`].
    pub limit: usize,
    /// Return only rows whose id is greater than this, in byte order. Pass the
    /// previous page's [`FilterPage::next`] to get the next page.
    pub after: Option<String>,
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self {
            limit: DEFAULT_FILTER_LIMIT,
            after: None,
        }
    }
}

impl FilterOptions {
    /// Set [`limit`](Self::limit).
    #[must_use]
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Set [`after`](Self::after).
    #[must_use]
    pub fn after(mut self, id: impl Into<String>) -> Self {
        self.after = Some(id.into());
        self
    }

    /// Refuse options that cannot be run, before any storage call.
    pub(crate) fn validate(&self) -> Result<()> {
        if !(1..=MAX_FILTER_LIMIT).contains(&self.limit) {
            return Err(ItzmaError::InvalidQuery(
                "filter limit must be between 1 and 10000",
            ));
        }
        Ok(())
    }
}

/// One matching document: its id and its attributes as stored. No vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// The document's id.
    pub id: String,
    /// The document's attributes, exactly as stored.
    pub attrs: Option<Value>,
}

/// One page of a filter query.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterPage {
    /// The matching rows, in ascending id order.
    pub rows: Vec<Row>,
    /// The id to pass as [`FilterOptions::after`] for the next page. `Some` when
    /// the page is full, which means there may be more: a page that ends exactly
    /// at the last match still returns it, and the next page is then empty with
    /// `next` set to `None`. `None` when the scan ran out of documents.
    pub next: Option<String>,
}

/// One filter query against one manifest.
pub(crate) struct Scan<'a> {
    pub(crate) store: &'a dyn ObjectStore,
    pub(crate) namespace: &'a str,
    pub(crate) dim: usize,
    pub(crate) predicate: &'a Predicate,
    pub(crate) limit: usize,
    pub(crate) after: Option<&'a str>,
    pub(crate) budget: &'a ReadBudget,
    pub(crate) policy: &'a FetchPolicy,
    /// Parsed structures kept between queries, if the handle has a
    /// decoded cache.
    pub(crate) decoded: Option<&'a crate::decoded::DecodedRef>,
    /// The manifest's attribute indexes, by segment id.
    pub(crate) attr_indexes:
        &'a std::collections::BTreeMap<String, crate::manifest::AttrIndexEntry>,
    /// The namespace's attribute schema.
    pub(crate) attrs: &'a AttrSchema,
    /// The only attributes besides the predicate's the caller reads, for a
    /// count: a version 3 segment then never fetches whole rows.
    pub(crate) project: Option<&'a [String]>,
}

impl<'a> Scan<'a> {
    /// What the shared merge reads for this page: one block at a time,
    /// through the decoded cache when the handle has one.
    fn open(&self) -> Open<'a> {
        Open {
            store: self.store,
            namespace: self.namespace,
            dim: self.dim,
            budget: self.budget,
            policy: self.policy,
            decoded: self.decoded,
            after: self.after,
            predicate: Some(self.predicate),
            until: None,
            project: self.project,
            mode: Mode::Page,
            with_sparse: false,
            attr_indexes: self.attr_indexes,
            attrs: self.attrs,
        }
    }
}

/// Run the scan over `manifest`.
///
/// # Errors
///
/// The errors of reading segments and the tail (a missing segment, or a fenced
/// WAL object, is what the caller reloads the manifest for), and
/// [`ItzmaError::ReadBudgetExceeded`].
pub(crate) async fn run<'a>(
    scan: &Scan<'a>,
    manifest: &'a Manifest,
    tail: impl Future<Output = Result<Arc<Layer>>>,
) -> Result<FilterPage> {
    let mut merge = Merge::open(&scan.open(), &manifest.live_segments, tail).await?;
    let mut rows: Vec<Row> = Vec::new();
    while let Some(winner) = merge.next().await? {
        let attrs = merge.parse(winner.source, winner.attrs)?;
        if scan.predicate.matches(attrs.as_ref()) {
            rows.push(Row {
                id: winner.id,
                attrs,
            });
            if rows.len() == scan.limit {
                let next = rows.last().map(|row| row.id.clone());
                return Ok(FilterPage { rows, next });
            }
        }
    }
    Ok(FilterPage { rows, next: None })
}

/// What a counting pass read: every live record, and those the filter let
/// through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Counted {
    pub(crate) live: u64,
    pub(crate) eligible: u64,
}

/// Count every live record that passes the scan's predicate, calling
/// `on_match` with the attributes of each one, on `manifest` and its tail.
/// Exact, or an error: a read over the budget is
/// [`ItzmaError::ReadBudgetExceeded`] and no partial count.
///
/// # Errors
///
/// As [`run`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the facets of a search count with it in the next change"
    )
)]
pub(crate) async fn count<'a>(
    scan: &Scan<'a>,
    manifest: &'a Manifest,
    tail: impl Future<Output = Result<Arc<Layer>>>,
    mut on_match: impl FnMut(Option<&Value>),
) -> Result<Counted> {
    let mut merge = Merge::open(&scan.open(), &manifest.live_segments, tail).await?;
    let mut counted = Counted::default();
    while let Some(winner) = merge.next().await? {
        counted.live += 1;
        let attrs = merge.parse(winner.source, winner.attrs)?;
        if scan.predicate.matches(attrs.as_ref()) {
            counted.eligible += 1;
            on_match(attrs.as_ref());
        }
    }
    // Records a zone map or an attribute index ruled out are live too.
    counted.live += merge.skipped();
    Ok(counted)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;

    use super::*;
    use crate::attrs::{AttrSchema, AttrType};
    use crate::document::{Document, Metric, Schema, WalOp};
    use crate::predicate::{Compare, TextCompare};
    use crate::segment;

    const ROWS: usize = 1_000;

    fn schema() -> Schema {
        Schema::new(2, Metric::L2).with_attrs(
            AttrSchema::new()
                .field("n", AttrType::Number)
                .field("g", AttrType::Text),
        )
    }

    /// `ROWS` records in one version 3 segment, `n` the row number and `g`
    /// one of three groups, and the live ids of a tail that deletes a few.
    async fn world() -> (InMemory, Manifest, Layer) {
        let store = InMemory::new();
        let mut layer = Layer::new();
        for i in 0..ROWS {
            layer.apply(WalOp::Upsert(Document {
                id: format!("d{i:05}"),
                vector: vec![i as f32, 1.0],
                attrs: Some(serde_json::json!({ "n": i, "g": format!("g{}", i % 3) })),
                sparse: None,
                payload: None,
                named: Default::default(),
            }));
        }
        let bytes = segment::encode_with_schema(&layer, &schema(), 3).unwrap();
        store
            .put(&segment::segment_path("ns", "seg"), bytes.into())
            .await
            .unwrap();
        let mut manifest = Manifest::new(schema());
        manifest.live_segments = vec!["seg".to_owned()];
        let mut tail = Layer::new();
        for i in [3, 4, 5] {
            tail.apply(WalOp::Delete(format!("d{i:05}")));
        }
        (store, manifest, tail)
    }

    /// Count `predicate`, with the groups seen by `on_match`, and the bytes
    /// the pass read.
    async fn counted(
        predicate: &Predicate,
        project: Option<&[String]>,
    ) -> (Counted, BTreeMap<String, u64>, u64) {
        let (store, manifest, tail) = world().await;
        let budget = ReadBudget::unlimited();
        let policy = FetchPolicy::local();
        let attr_indexes = BTreeMap::new();
        let attrs = schema().attrs;
        let scan = Scan {
            store: &store,
            namespace: "ns",
            dim: 2,
            predicate,
            limit: usize::MAX,
            after: None,
            budget: &budget,
            policy: &policy,
            decoded: None,
            attr_indexes: &attr_indexes,
            attrs: &attrs,
            project,
        };
        let mut groups = BTreeMap::new();
        let counted = count(&scan, &manifest, async { Ok(Arc::new(tail)) }, |attrs| {
            if let Some(Value::String(g)) = attrs.and_then(|a| a.get("g")) {
                *groups.entry(g.clone()).or_insert(0) += 1;
            }
        })
        .await
        .unwrap();
        (counted, groups, budget.used())
    }

    #[tokio::test]
    async fn a_count_has_the_live_and_the_eligible_records_and_each_match_once() {
        let predicate = Predicate::number("n", Compare::Ge, 500.0);
        let (counted, groups, _) = counted(&predicate, None).await;
        // 1,000 rows less the three the tail deleted (all below 500).
        assert_eq!(counted.live, ROWS as u64 - 3);
        assert_eq!(counted.eligible, 500);
        assert_eq!(groups.values().sum::<u64>(), 500);
    }

    #[tokio::test]
    async fn a_projection_gives_the_same_count_and_groups_and_reads_less() {
        let fields = ["g".to_owned()];
        for predicate in [
            // Zone maps decide some blocks and the columns the rest.
            Predicate::number("n", Compare::Ge, 500.0),
            // Every block passes by its zone map.
            Predicate::number("n", Compare::Ge, 0.0),
            // A text predicate on the facet's own column.
            Predicate::text("g", TextCompare::Eq, "g1"),
        ] {
            let (whole, whole_groups, whole_bytes) = counted(&predicate, None).await;
            let (projected, groups, bytes) = counted(&predicate, Some(&fields)).await;
            assert_eq!(projected, whole, "{predicate:?}");
            assert_eq!(groups, whole_groups, "{predicate:?}");
            assert!(
                bytes < whole_bytes,
                "{predicate:?}: {bytes} vs {whole_bytes}"
            );
        }
    }
}
