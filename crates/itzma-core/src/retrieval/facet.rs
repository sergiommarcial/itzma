//! Facet requests and results: counts that always say what they count.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The most facets one search takes.
pub const MAX_FACETS: usize = 8;

/// The most values one facet returns.
pub const MAX_FACET_LIMIT: usize = 1_000;

/// What a facet's counts are counted over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FacetScope {
    /// Every live record of the snapshot that passes the request's filter.
    /// Exact, and bounded by the read budget.
    Eligible,
    /// The fused window the sources returned, before diversity: what boosts
    /// and caps saw. Cheap, and not a count over the collection.
    Candidates,
    /// The returned hits.
    Page,
}

/// One facet to compute: the values of an attribute and how many records
/// hold each.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FacetSpec {
    /// The attribute, a declared `bool`, `number`, `string`, `set<string>` or
    /// `set<number>` field.
    pub field: String,
    /// What to count over.
    pub scope: FacetScope,
    /// How many values to return, the most frequent first, ties by value.
    pub limit: usize,
    /// For a number field, bucket edges in ascending order: the buckets are
    /// below the first edge, between each pair (lower edge inclusive) and
    /// from the last edge up. `None` counts each value on its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranges: Option<Vec<f64>>,
}

impl FacetSpec {
    /// Count the values of `field` over `scope`, returning at most `limit`.
    #[must_use]
    pub fn new(field: impl Into<String>, scope: FacetScope, limit: usize) -> Self {
        Self {
            field: field.into(),
            scope,
            limit,
            ranges: None,
        }
    }

    /// Set [`ranges`](Self::ranges).
    #[must_use]
    pub fn ranges(mut self, ranges: Option<Vec<f64>>) -> Self {
        self.ranges = ranges;
        self
    }
}

/// One value of a facet and how many records hold it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FacetCount {
    /// The value as stored, or for a ranged facet `{"from": .., "to": ..}`
    /// with `null` for an open end.
    pub value: Value,
    /// How many records hold it.
    pub count: u64,
}

/// A facet's answer, with the scope it was counted over.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FacetResult {
    /// The attribute.
    pub field: String,
    /// What the counts are over. Never omitted, so a count is never read as
    /// a count of something larger.
    pub scope: FacetScope,
    /// The most frequent values, ties by value.
    pub counts: Vec<FacetCount>,
    /// Records in scope whose value is `null`.
    pub null: u64,
    /// Records in scope that do not have the field.
    pub missing: u64,
    /// Records in scope whose value fell outside the returned `counts`, so
    /// the totals add up.
    pub other: u64,
}

/// What the pass over the eligible records found.
#[derive(Debug, Default)]
pub(crate) struct Eligible {
    /// One result per `Eligible` facet, in request order.
    pub(crate) results: Vec<FacetResult>,
    /// Live records the pass read.
    pub(crate) live: u64,
    /// Those the request's filter let through.
    pub(crate) in_scope: u64,
}

impl FacetSpec {
    /// Count `rows`' attributes into one result.
    pub(crate) fn count<'a>(
        &self,
        rows: impl IntoIterator<Item = Option<&'a Value>>,
    ) -> FacetResult {
        let mut counter = Counter::new(self);
        rows.into_iter().for_each(|attrs| counter.add(attrs));
        counter.finish()
    }
}

/// The `Eligible` and `Candidates` results in request order. `Candidates`
/// counts each distinct id of the sources' lists once, the way fusion sees
/// them, before diversity.
pub(crate) fn counted(
    specs: &[FacetSpec],
    eligible: Option<Eligible>,
    lists: &[super::fuse::SourceList],
) -> Vec<FacetResult> {
    let mut eligible = eligible.map(|e| e.results.into_iter());
    let mut seen = BTreeSet::new();
    let window: Vec<Option<&Value>> = lists
        .iter()
        .flat_map(|list| &list.hits)
        .filter(|hit| seen.insert(hit.id.as_str()))
        .map(|hit| hit.attrs.as_ref())
        .collect();
    specs
        .iter()
        .filter_map(|spec| match spec.scope {
            FacetScope::Page => None,
            FacetScope::Eligible => eligible.as_mut().and_then(Iterator::next),
            FacetScope::Candidates => Some(spec.count(window.iter().copied())),
        })
        .collect()
}

/// The answer's facets in request order: `Eligible` and `Candidates` results
/// were counted while the request ran and arrive in `counted`, in the same
/// order; `Page` ones are counted over `page` here, after the cursor cut it.
pub(crate) fn assemble(
    specs: &[FacetSpec],
    counted: Vec<FacetResult>,
    page: &[super::SearchHit],
) -> Vec<FacetResult> {
    let mut counted = counted.into_iter();
    specs
        .iter()
        .filter_map(|spec| match spec.scope {
            FacetScope::Page => Some(spec.count(page.iter().map(|hit| hit.attrs.as_ref()))),
            FacetScope::Eligible | FacetScope::Candidates => counted.next(),
        })
        .collect()
}

/// One countable value, ordered the way ties are broken: booleans, numbers by
/// value, strings by bytes, buckets by position.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Bool(bool),
    /// An `f64` as bits that sort like the number.
    Number(u64),
    Text(String),
    Bucket(usize),
}

/// `f64` bits ordered like the numbers they hold, with `-0.0` as `0.0`.
fn ordered_bits(value: f64) -> u64 {
    let bits = if value == 0.0 { 0.0f64 } else { value }.to_bits();
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | 1 << 63
    }
}

fn unordered(bits: u64) -> f64 {
    f64::from_bits(if bits >> 63 == 1 {
        bits & !(1 << 63)
    } else {
        !bits
    })
}

/// A number as JSON: a whole one the way a record writes it, so `3` stays `3`.
fn number_json(value: f64) -> Value {
    if value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0 {
        json!(value as i64)
    } else {
        json!(value)
    }
}

/// Counts the values of one field over the records handed to
/// [`add`](Self::add), and says which scope it counted.
pub(crate) struct Counter<'a> {
    spec: &'a FacetSpec,
    counts: BTreeMap<Key, u64>,
    null: u64,
    missing: u64,
}

impl<'a> Counter<'a> {
    pub(crate) fn new(spec: &'a FacetSpec) -> Self {
        Self {
            spec,
            counts: BTreeMap::new(),
            null: 0,
            missing: 0,
        }
    }

    /// Count one record's attributes. A set field counts each distinct
    /// element once.
    pub(crate) fn add(&mut self, attrs: Option<&Value>) {
        match attrs.and_then(|attrs| attrs.get(&self.spec.field)) {
            None => self.missing += 1,
            Some(Value::Null) => self.null += 1,
            Some(Value::Array(items)) => {
                let keys: BTreeSet<Key> = items.iter().filter_map(|v| self.key(v)).collect();
                for key in keys {
                    *self.counts.entry(key).or_default() += 1;
                }
            }
            Some(value) => {
                if let Some(key) = self.key(value) {
                    *self.counts.entry(key).or_default() += 1;
                }
            }
        }
    }

    fn key(&self, value: &Value) -> Option<Key> {
        match (value, &self.spec.ranges) {
            (Value::Number(n), Some(edges)) => {
                let n = n.as_f64()?;
                Some(Key::Bucket(edges.partition_point(|edge| *edge <= n)))
            }
            (Value::Number(n), None) => n.as_f64().map(|n| Key::Number(ordered_bits(n))),
            (Value::Bool(b), _) => Some(Key::Bool(*b)),
            (Value::String(s), _) => Some(Key::Text(s.clone())),
            _ => None,
        }
    }

    fn value_of(&self, key: Key) -> Value {
        match key {
            Key::Bool(b) => Value::Bool(b),
            Key::Number(bits) => number_json(unordered(bits)),
            Key::Text(s) => Value::String(s),
            Key::Bucket(at) => {
                let edges = self.spec.ranges.as_deref().unwrap_or_default();
                let edge = |at: Option<&f64>| at.map_or(Value::Null, |e| number_json(*e));
                json!({
                    "from": edge(at.checked_sub(1).and_then(|i| edges.get(i))),
                    "to": edge(edges.get(at)),
                })
            }
        }
    }

    /// The most frequent values, ties by value, and what was cut as `other`.
    pub(crate) fn finish(mut self) -> FacetResult {
        let mut entries: Vec<(Key, u64)> = std::mem::take(&mut self.counts).into_iter().collect();
        // The map is in key order, so a stable sort by count keeps ties by value.
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.1));
        let other = entries
            .split_off(entries.len().min(self.spec.limit))
            .iter()
            .map(|(_, count)| count)
            .sum();
        let counts = entries
            .into_iter()
            .map(|(key, count)| FacetCount {
                value: self.value_of(key),
                count,
            })
            .collect();
        FacetResult {
            field: self.spec.field.clone(),
            scope: self.spec.scope,
            counts,
            null: self.null,
            missing: self.missing,
            other,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn spec(limit: usize) -> FacetSpec {
        FacetSpec::new("tag", FacetScope::Page, limit)
    }

    fn count(spec: &FacetSpec, rows: &[Option<Value>]) -> FacetResult {
        let mut counter = Counter::new(spec);
        rows.iter().for_each(|row| counter.add(row.as_ref()));
        counter.finish()
    }

    fn row(tag: Value) -> Option<Value> {
        Some(json!({ "tag": tag }))
    }

    #[test]
    fn counts_equal_a_naive_reference_on_random_values() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let rows: Vec<Option<Value>> = (0..2_000)
            .map(|_| match next() % 10 {
                0 => Some(json!({})),
                1 => row(Value::Null),
                n => row(json!(format!("v{}", n % 6))),
            })
            .collect();
        let mut naive: HashMap<String, u64> = HashMap::new();
        for row in &rows {
            if let Some(Value::String(s)) = row.as_ref().and_then(|r| r.get("tag")) {
                *naive.entry(s.clone()).or_default() += 1;
            }
        }
        let mut expected: Vec<(String, u64)> = naive.into_iter().collect();
        expected.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let result = count(&spec(100), &rows);
        let got: Vec<(String, u64)> = result
            .counts
            .iter()
            .map(|c| (c.value.as_str().unwrap().to_owned(), c.count))
            .collect();
        assert_eq!(got, expected);
        assert_eq!(
            result.null + result.missing + got.iter().map(|c| c.1).sum::<u64>(),
            2_000
        );
    }

    #[test]
    fn ties_go_to_the_smaller_value() {
        let rows = [
            row(json!("b")),
            row(json!("a")),
            row(json!("c")),
            row(json!("a")),
        ];
        let got = count(&spec(10), &rows).counts;
        let values: Vec<&str> = got.iter().map(|c| c.value.as_str().unwrap()).collect();
        assert_eq!(values, ["a", "b", "c"]);
    }

    #[test]
    fn null_and_missing_are_separate_counts() {
        let rows = [row(Value::Null), Some(json!({})), None, row(json!("a"))];
        let result = count(&spec(10), &rows);
        assert_eq!((result.null, result.missing), (1, 2));
        assert_eq!(result.counts.len(), 1);
    }

    #[test]
    fn a_set_field_counts_each_element_once_per_record() {
        let rows = [
            row(json!(["x", "y", "x"])),
            row(json!(["y"])),
            row(json!([])),
        ];
        let result = count(&spec(10), &rows);
        let got: Vec<(&str, u64)> = result
            .counts
            .iter()
            .map(|c| (c.value.as_str().unwrap(), c.count))
            .collect();
        assert_eq!(got, [("y", 2), ("x", 1)]);
        assert_eq!((result.null, result.missing), (0, 0));
    }

    #[test]
    fn range_buckets_have_open_first_and_last_edges_and_a_value_on_an_edge_goes_up() {
        let facet = spec(10).ranges(Some(vec![10.0, 20.0]));
        let rows = [5.0, 10.0, 15.0, 20.0, 99.0, -1.0].map(|n| row(json!(n)));
        let result = count(&facet, &rows);
        let got: Vec<(Value, u64)> = result
            .counts
            .iter()
            .map(|c| (c.value.clone(), c.count))
            .collect();
        assert_eq!(
            got,
            [
                (json!({ "from": null, "to": 10 }), 2),
                (json!({ "from": 10, "to": 20 }), 2),
                (json!({ "from": 20, "to": null }), 2),
            ]
        );
    }

    #[test]
    fn limit_cuts_after_sorting_and_reports_the_rest_as_other() {
        let rows = [
            row(json!("a")),
            row(json!("a")),
            row(json!("a")),
            row(json!("b")),
            row(json!("b")),
            row(json!("c")),
            row(json!("d")),
        ];
        let result = count(&spec(2), &rows);
        assert_eq!(result.counts.len(), 2);
        assert_eq!(result.other, 2);
    }

    #[test]
    fn numbers_come_back_as_written_and_negative_zero_is_zero() {
        let facet = FacetSpec::new("tag", FacetScope::Page, 10);
        let rows = [
            row(json!(3)),
            row(json!(-0.0)),
            row(json!(0)),
            row(json!(2.5)),
        ];
        let result = count(&facet, &rows);
        let got: Vec<(Value, u64)> = result
            .counts
            .iter()
            .map(|c| (c.value.clone(), c.count))
            .collect();
        assert_eq!(got, [(json!(0), 2), (json!(2.5), 1), (json!(3), 1)]);
    }
}
