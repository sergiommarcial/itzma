//! Compaction: fold the WAL tail into a segment, or merge the segments.
//!
//! One run is: load the manifest, read the WAL tail, decide what to do, build
//! the new segment, write it with put-if-absent, then publish it with one
//! manifest compare-and-swap. Writers never touch the manifest, so they never
//! conflict with a compactor. Two compactors that plan the same work build the
//! same object (a segment is a pure function of its WAL range); at most one
//! publish wins and the other reports [`Compaction::Superseded`].
//!
//! Compaction never deletes anything. A run that dies before publishing
//! leaves an orphan segment that the next run verifies and reuses. Segments
//! that a run supersedes are removed later, by an explicit
//! [`Namespace::gc`](crate::Namespace::gc).

use std::collections::HashSet;

use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore};

use crate::budget::ReadBudget;
use crate::cpu::{self, Cost, Lane};
use crate::document::Schema;
use crate::error::{ItzmaError, Result};
use crate::fetch::FetchPolicy;
use crate::gc;
use crate::layer;
use crate::manifest::{self, Manifest};
use crate::payload;
use crate::put::{self, Body, Uploader};
use crate::segment::SegmentWriter;
use crate::sparse;
use crate::{segment, wal};

mod merge;

/// The default for [`CompactionOptions::max_segments`].
pub const DEFAULT_MAX_SEGMENTS: usize = 8;

/// The default for [`CompactionOptions::max_segment_bytes`]: 128 MiB,
/// comfortably under the 1 GiB default read budget so several
/// segments plus a WAL tail can coexist in one query's budget.
pub const DEFAULT_MAX_SEGMENT_BYTES: u64 = 128 * 1024 * 1024;

/// Settings for [`Namespace::compact`](crate::Namespace::compact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionOptions {
    /// The most live segments a namespace may end up with. When one more
    /// fold would exceed it, every segment is merged into a single base
    /// instead. Zero is treated as one.
    pub max_segments: usize,
    /// The most stored bytes one segment's `data.bin` may hold. A merge
    /// produces as many size-balanced, contiguous segments as this cap
    /// requires, instead of collapsing everything into one. The trigger looks
    /// at `data.bin` only, never an index object beside it; a merge sizes its
    /// groups by what each segment charges its budget, `sparse.bin` included,
    /// so with heavy sparse vectors the outputs come out smaller than the cap.
    /// A merge needs it at or under the handle's read budget, since it reads
    /// each group under a budget of its own; see
    /// [`validate`](Self::validate).
    pub max_segment_bytes: u64,
}

impl CompactionOptions {
    /// Check the options against the read budget of the handle that will run
    /// a merge with them. [`Namespace::compact`](crate::Namespace::compact)
    /// calls this once it knows a merge is due, before any segment is read; a
    /// fold does not need it.
    ///
    /// # Errors
    ///
    /// [`ItzmaError::InvalidConfig`] when `max_segment_bytes` is above
    /// `read_budget`: a merge group that size could never be read.
    ///
    /// A merge sizes its groups by what each segment charges (`data.bin`,
    /// `sparse.bin` and the guesses of a ranged open) and splits any group
    /// over the cap, so once this passes every group fits the budget, unless
    /// one segment alone charges more than it.
    pub fn validate(&self, read_budget: u64) -> Result<()> {
        if self.max_segment_bytes > read_budget {
            return Err(ItzmaError::InvalidConfig(
                "max_segment_bytes is above the read budget, so a merge group could never be read",
            ));
        }
        Ok(())
    }
}

impl Default for CompactionOptions {
    fn default() -> Self {
        Self {
            max_segments: DEFAULT_MAX_SEGMENTS,
            max_segment_bytes: DEFAULT_MAX_SEGMENT_BYTES,
        }
    }
}

/// What a call to [`Namespace::compact`](crate::Namespace::compact) did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Compaction {
    /// The WAL tail was empty and the segment count was within the limit.
    Nothing,
    /// A segment was written and the manifest now lists it.
    Published {
        /// Ids of the new segments, oldest first. Exactly one unless the
        /// live segments and tail together exceeded `max_segment_bytes`, in
        /// which case several balanced, contiguous segments are produced
        /// (the segment size cap and merge policy).
        segments: Vec<String>,
        /// The new `wal_folded_through`.
        folded_through: u64,
        /// How many existing segments were merged into it: 0 for a fold.
        merged_segments: usize,
        /// Live documents in the new segment.
        docs: usize,
        /// Tombstones in the new segment. Always 0 for a base segment.
        tombstones: usize,
    },
    /// Another compactor changed the manifest first, so this run published
    /// nothing. The segment it wrote is either an orphan or the very object
    /// the winner published.
    Superseded,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Plan {
    Nothing,
    /// Turn the WAL tail into a new segment beside the existing ones.
    Fold,
    /// Merge into this many size-balanced, contiguous segments.
    Merge {
        target_count: usize,
    },
}

fn plan(
    segments: usize,
    tail_is_empty: bool,
    max_segments: usize,
    oversized: bool,
    total_bytes: u64,
    max_segment_bytes: u64,
) -> Plan {
    let max = max_segments.max(1);
    if tail_is_empty && segments <= max && !oversized {
        Plan::Nothing
    } else if segments + 1 > max || oversized {
        let cap = max_segment_bytes.max(1);
        let target_count = usize::try_from(total_bytes.div_ceil(cap))
            .unwrap_or(usize::MAX)
            .max(1);
        Plan::Merge { target_count }
    } else {
        Plan::Fold
    }
}

/// Partition `sizes` (one weight per unit, in order) into `target_count`
/// contiguous groups whose boundaries land as close as possible to `i *
/// total / target_count` for each cut `i`. Pure: no I/O, so two compactors
/// planning the same live segments and tail compute identical groups
/// (the "same range, same bytes" determinism). Returns the exclusive
/// end index of each group; the last entry always equals `sizes.len()`.
/// `target_count` is clamped to `1..=sizes.len().max(1)` — asking for more
/// groups than there are units is impossible, and zero units always
/// produces one (empty) group.
fn partition(sizes: &[u64], target_count: usize) -> Vec<usize> {
    let n = sizes.len();
    let target_count = target_count.clamp(1, n.max(1));
    if n == 0 || target_count <= 1 {
        return vec![n];
    }
    let total: u64 = sizes.iter().sum();
    let mut prefix = Vec::with_capacity(n);
    let mut running = 0u64;
    for &s in sizes {
        running += s;
        prefix.push(running);
    }

    let mut cuts = Vec::with_capacity(target_count);
    let mut start = 0usize;
    for i in 1..target_count {
        let remaining_groups_after = target_count - i;
        let max_idx = n - remaining_groups_after;
        let ideal = (u128::from(total) * i as u128 / target_count as u128) as u64;
        let mut best = start + 1;
        let mut best_diff = prefix[start].abs_diff(ideal);
        for idx in (start + 2)..=max_idx {
            let diff = prefix[idx - 1].abs_diff(ideal);
            if diff < best_diff {
                best_diff = diff;
                best = idx;
            }
        }
        cuts.push(best);
        start = best;
    }
    cuts.push(n);
    cuts
}

/// What the folded tail adds to an output segment: its listed size is
/// compressed (ZSTD), so a tail that compresses well would look
/// small and a merge mostly of tail would not spill. Its decoded
/// rows are in hand, so they are counted: each document's id, vector, sparse
/// terms and payload, each tombstone's id, plus a little per row. Attributes are
/// not serialized to be measured, so this is a lower bound of the segment;
/// the listed size is too, and the larger is kept.
fn tail_stored(listed: u64, tail: &layer::Layer, dim: usize) -> u64 {
    let docs: u64 = tail
        .docs()
        .map(|doc| {
            let sparse = doc.sparse.as_ref().map_or(0, Vec::len);
            let payload = doc.payload.as_ref().map_or(0, bytes::Bytes::len);
            (doc.id.len() + dim * 4 + sparse * 8 + payload + 16) as u64
        })
        .sum();
    let tombstones: u64 = tail
        .sorted_tombstones()
        .iter()
        .map(|id| id.len() as u64 + 8)
        .sum();
    listed.max(docs + tombstones)
}

/// The `data.bin` object's size in one segment's directory, from a listing
/// (`gc::group`'s output), or 0 if the listing does not show it (a stale
/// read against a manifest a merge or a GC has since moved past — the actual
/// content fetch later either succeeds against a reloaded manifest or
/// reports the same staleness `Namespace::compact` already handles, so this
/// helper only needs to be a reasonable planning estimate, never a source of
/// truth).
fn data_size(found: &std::collections::BTreeMap<String, gc::Found>, id: &str) -> u64 {
    object_size(found, id, "data.bin")
}

/// [`data_size`] for any object of the segment's directory, `sparse.bin` or
/// `payload.bin` in particular (0 for a segment without one).
fn object_size(found: &std::collections::BTreeMap<String, gc::Found>, id: &str, name: &str) -> u64 {
    found
        .get(id)
        .and_then(|f| {
            f.objects
                .iter()
                .find(|(path, _)| path.filename() == Some(name))
        })
        .map(|(_, size)| *size)
        .unwrap_or(0)
}

/// The bytes of a segment's `vec-<field>.bin` objects together, 0
/// for a segment without any.
fn named_size(found: &std::collections::BTreeMap<String, gc::Found>, id: &str) -> u64 {
    found.get(id).map_or(0, |f| {
        f.objects
            .iter()
            .filter(|(path, _)| {
                path.filename()
                    .is_some_and(|name| name.starts_with("vec-") && name.ends_with(".bin"))
            })
            .map(|(_, size)| *size)
            .fold(0, u64::saturating_add)
    })
}

/// `cuts` (from [`partition`]) with every group of more than one unit whose
/// sizes add up to more than `limit` partitioned again, into as many groups
/// as its sum over `limit` asks, until each fits or holds one unit. A merge
/// charges each group to a budget of its own, so `limit` is that budget,
/// not the cap: `partition` aims at the cap, and a group a little over it
/// (each windowed segment adds its open's guesses) must still merge rather
/// than fall apart into groups of one that rewrite the same ranges.
/// Pure.
fn fit(sizes: &[u64], cuts: Vec<usize>, limit: u64) -> Vec<usize> {
    let cap = limit.max(1);
    let mut out = Vec::with_capacity(cuts.len());
    let mut start = 0;
    for end in cuts {
        let group = &sizes[start..end];
        let sum: u64 = group.iter().sum();
        if group.len() > 1 && sum > cap {
            let count = usize::try_from(sum.div_ceil(cap))
                .unwrap_or(usize::MAX)
                .max(2);
            let inner = fit(group, partition(group, count), cap);
            out.extend(inner.into_iter().map(|cut| start + cut));
        } else {
            out.push(end);
        }
        start = end;
    }
    out
}

/// One compaction run against a manifest the caller has already loaded and
/// validated. See the module docs and
/// [`Namespace::compact`](crate::Namespace::compact).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run(
    store: &dyn ObjectStore,
    namespace: &str,
    schema: Schema,
    manifest: Manifest,
    options: &CompactionOptions,
    read_budget: u64,
    policy: &FetchPolicy,
    upload: &Uploader,
) -> Result<Compaction> {
    let folded = manifest.wal_folded_through;
    let live = manifest.live_segments;

    let segments_prefix = Path::from(format!("{namespace}/segments"));
    let listing: Vec<ObjectMeta> = store.list(Some(&segments_prefix)).try_collect().await?;
    let found = gc::group(&segments_prefix, listing);
    let wal_objects = gc::list_wal_after(store, namespace, folded).await?;
    let tail_size_estimate: u64 = wal_objects.iter().map(|o| o.size).sum();

    // The cap is at least one byte, as `plan` takes it: a cap of zero would
    // call an empty namespace oversized and plan a merge of nothing.
    let cap = options.max_segment_bytes.max(1);
    let oversized = live.iter().any(|id| data_size(&found, id) >= cap) || tail_size_estimate >= cap;

    // The tail and each merge group get a budget of their own: the
    // budget bounds what one step holds, not how big the namespace is.
    let tail_budget = ReadBudget::new(read_budget);
    let (tail, last) = layer::fold_log(
        wal::stream_log(store, namespace, folded, &tail_budget, Lane::Maintenance).await?,
    )
    .await?;
    let newest = last.unwrap_or(folded);

    // Units in WAL order: each live segment, then the tail if it is
    // non-empty. `Namespace::compact` already ran `segment::validate_chain`
    // on this manifest before calling here (`load_manifest`), so every live
    // id is guaranteed to parse.
    struct Unit {
        lo: u64,
        hi: u64,
        /// Its objects' bytes: what it adds to an output segment.
        stored: u64,
        /// What merging it charges its group's budget.
        charge: u64,
    }
    let mut units: Vec<Unit> = live
        .iter()
        .map(|id| {
            let (lo, hi) = segment::parse_segment_id(id)
                .expect("manifest invariant already validated by load_manifest");
            let data = data_size(&found, id);
            let sidecars = object_size(&found, id, "sparse.bin")
                .saturating_add(object_size(&found, id, "payload.bin"))
                .saturating_add(named_size(&found, id));
            Unit {
                lo,
                hi,
                stored: data.saturating_add(sidecars),
                charge: merge::charge_estimate(data, sidecars, merge::MERGE_WINDOW),
            }
        })
        .collect();
    if let Some(last_seq) = last {
        units.push(Unit {
            lo: folded + 1,
            hi: last_seq,
            stored: tail_stored(tail_size_estimate, &tail, schema.dim),
            charge: tail_size_estimate,
        });
    }
    // The outputs' count comes from what they will hold; the charges only
    // decide whether a group fits its budget.
    let total_bytes: u64 = units.iter().map(|u| u.stored).sum();

    let plan = plan(
        live.len(),
        last.is_none(),
        options.max_segments,
        oversized,
        total_bytes,
        options.max_segment_bytes,
    );

    match plan {
        Plan::Nothing => Ok(Compaction::Nothing),
        Plan::Fold => {
            let lo = folded + 1;
            let id = segment::segment_id(lo, newest);
            let mut layer = tail;
            if lo == 1 {
                layer.drop_tombstones();
            }
            let (docs, tombstones) = (layer.doc_count(), layer.tombstone_count());
            let (_layer, data, sidecars) = segment::encode_parts_on(
                Lane::Maintenance,
                layer,
                schema.dim,
                manifest.segment_format,
                schema.attrs.clone(),
                schema.vector_fields.clone(),
            )
            .await?;
            write_segment(store, namespace, &id, data.into(), upload).await?;
            write_sparse(
                store,
                namespace,
                &id,
                sidecars.sparse.map(Body::from),
                upload,
            )
            .await?;
            let has_payload = write_payload(
                store,
                namespace,
                &id,
                sidecars.payload.map(Body::from),
                upload,
            )
            .await?;
            let named_fields = write_named(
                store,
                namespace,
                &id,
                sidecars.named.into_iter().map(|(f, b)| (f, Body::from(b))),
                upload,
            )
            .await?;

            let published = manifest::update_if(store, namespace, |m| {
                if m.wal_folded_through != folded || m.live_segments != live {
                    return false;
                }
                m.live_segments.push(id.clone());
                if has_payload {
                    m.payload_segments.insert(id.clone());
                }
                for field in &named_fields {
                    m.named_segments
                        .entry(field.clone())
                        .or_default()
                        .insert(id.clone());
                }
                m.wal_folded_through = newest;
                true
            })
            .await?;
            Ok(match published {
                Some(_) => Compaction::Published {
                    segments: vec![id],
                    folded_through: newest,
                    merged_segments: 0,
                    docs,
                    tombstones,
                },
                None => Compaction::Superseded,
            })
        }
        Plan::Merge { target_count } => {
            options.validate(read_budget)?;
            let stored: Vec<u64> = units.iter().map(|u| u.stored).collect();
            let charges: Vec<u64> = units.iter().map(|u| u.charge).collect();
            let cuts = fit(&charges, partition(&stored, target_count), read_budget);
            let merged_segments = live.len();

            let mut new_live = Vec::with_capacity(cuts.len());
            let mut new_payload = Vec::new();
            let mut new_named: Vec<(String, String)> = Vec::new();
            let mut docs = 0usize;
            let mut tombstones = 0usize;
            let mut tail_left = Some(tail);
            let mut start = 0usize;
            for &end in &cuts {
                let live_end = end.min(live.len());
                let seg_ids = &live[start.min(live.len())..live_end];
                let group_lo = units[start].lo;
                let group_hi = units[end - 1].hi;

                // Each input is read forward a window at a time and the
                // output written as it is merged. Inputs are opened
                // by index, not over `&String`s, for the `Send` reason in
                // `segment::read_all`.
                let group_budget = ReadBudget::new(read_budget);
                let named_expected: Vec<std::collections::BTreeSet<String>> = seg_ids
                    .iter()
                    .map(|id| {
                        manifest
                            .named_segments
                            .iter()
                            .filter(|(_, segments)| segments.contains(id))
                            .map(|(field, _)| field.clone())
                            .collect()
                    })
                    .collect();
                let mut inputs = futures::future::try_join_all((0..seg_ids.len()).map(|i| {
                    merge::Input::segment(
                        store,
                        namespace,
                        &seg_ids[i],
                        schema.dim,
                        &group_budget,
                        policy,
                        data_size(&found, &seg_ids[i])
                            + object_size(&found, &seg_ids[i], "sparse.bin")
                            + object_size(&found, &seg_ids[i], "payload.bin")
                            + named_size(&found, &seg_ids[i]),
                        merge::MERGE_WINDOW,
                        manifest.payload_segments.contains(&seg_ids[i]),
                        &schema.vector_fields,
                        &named_expected[i],
                    )
                }))
                .await?;
                if end == units.len() {
                    if let Some(t) = tail_left.take() {
                        inputs.push(merge::Input::layer(t));
                    }
                }
                let mut writer =
                    SegmentWriter::new(schema.dim, manifest.segment_format, &schema.attrs)?
                        .with_named_fields(&schema.vector_fields);
                // An output expected over the streaming threshold spills its
                // sections to files as they fill, so the merge holds
                // about a chunk per section instead of the whole segment.
                let expected: u64 = units[start..end].iter().map(|u| u.stored).sum();
                if expected > upload.options.stream_above {
                    writer.spill_to(&upload.options.spill());
                }
                let writer = merge::merge_into(inputs, group_lo == 1, writer).await?;
                docs += writer.docs();
                tombstones += writer.tombstones();
                let id = segment::segment_id(group_lo, group_hi);
                let (data, sidecars) = finish_on(writer).await?;
                write_segment(store, namespace, &id, data, upload).await?;
                write_sparse(store, namespace, &id, sidecars.sparse, upload).await?;
                if write_payload(store, namespace, &id, sidecars.payload, upload).await? {
                    new_payload.push(id.clone());
                }
                for field in write_named(store, namespace, &id, sidecars.named, upload).await? {
                    new_named.push((field, id.clone()));
                }
                new_live.push(id);
                start = end;
            }

            let published = manifest::update_if(store, namespace, |m| {
                if m.wal_folded_through != folded || m.live_segments != live {
                    return false;
                }
                m.live_segments = new_live.clone();
                m.payload_segments.extend(new_payload.iter().cloned());
                for (field, id) in &new_named {
                    m.named_segments
                        .entry(field.clone())
                        .or_default()
                        .insert(id.clone());
                }
                m.wal_folded_through = newest;
                // An index belongs to the segment it was built for, so a
                // merge takes the entries of the segments it retires with
                // it. Every new segment starts without one.
                let live_set: HashSet<&str> = m.live_segments.iter().map(String::as_str).collect();
                m.indexes.retain(|id, _| live_set.contains(id.as_str()));
                for by_segment in m.named_indexes.values_mut() {
                    by_segment.retain(|id, _| live_set.contains(id.as_str()));
                }
                m.named_indexes
                    .retain(|_, by_segment| !by_segment.is_empty());
                m.sparse_indexes
                    .retain(|id, _| live_set.contains(id.as_str()));
                m.attr_indexes
                    .retain(|id, _| live_set.contains(id.as_str()));
                m.payload_segments
                    .retain(|id| live_set.contains(id.as_str()));
                for segments in m.named_segments.values_mut() {
                    segments.retain(|id| live_set.contains(id.as_str()));
                }
                m.named_segments.retain(|_, segments| !segments.is_empty());
                true
            })
            .await?;
            Ok(match published {
                Some(_) => Compaction::Published {
                    segments: new_live,
                    folded_through: newest,
                    merged_segments,
                    docs,
                    tombstones,
                },
                None => Compaction::Superseded,
            })
        }
    }
}

/// [`SegmentWriter::finish`] on the maintenance lane: it builds the Bloom
/// filter and the directory over every row.
async fn finish_on(writer: SegmentWriter) -> Result<(Body, segment::Sidecars<Body>)> {
    let cost = Cost::Bytes(writer.docs() * 64 + writer.tombstones() * 16);
    cpu::run(Lane::Maintenance, cost, move || writer.finish_body()).await
}

/// Write a segment's `data.bin` with put-if-absent, or reuse an identical
/// object already at the key, streamed through a staging key when it is large.
pub(crate) async fn write_segment(
    store: &dyn ObjectStore,
    namespace: &str,
    id: &str,
    data: Body,
    upload: &Uploader,
) -> Result<()> {
    let path = segment::segment_path(namespace, id);
    put::write(
        store,
        &path,
        data,
        upload,
        &put::Refusal {
            missing: segment::missing,
            differs: "an object already at this key differs from the segment this range \
                      produces; if the manifest does not list it, delete it and rerun",
        },
    )
    .await
}

/// Write the segment's sparse sidecar with the same put-if-absent, when it
/// has one.
pub(crate) async fn write_sparse(
    store: &dyn ObjectStore,
    namespace: &str,
    id: &str,
    sparse: Option<Body>,
    upload: &Uploader,
) -> Result<()> {
    let Some(sparse) = sparse else {
        return Ok(());
    };
    let path = sparse::sparse_path(namespace, id);
    put::write(
        store,
        &path,
        sparse,
        upload,
        &put::Refusal {
            missing: sparse::missing,
            differs: "an object already at this key differs from the sparse sidecar this range \
                      produces; if the manifest's segment is not live, delete it and rerun",
        },
    )
    .await
}

/// Write the segment's payload sidecar with the same put-if-absent, when it
/// has one.
pub(crate) async fn write_payload(
    store: &dyn ObjectStore,
    namespace: &str,
    id: &str,
    payload: Option<Body>,
    upload: &Uploader,
) -> Result<bool> {
    let Some(payload) = payload else {
        return Ok(false);
    };
    let path = payload::payload_path(namespace, id);
    put::write(
        store,
        &path,
        payload,
        upload,
        &put::Refusal {
            missing: payload::missing,
            differs: "an object already at this key differs from the payload sidecar this range \
                      produces; if the manifest's segment is not live, delete it and rerun",
        },
    )
    .await?;
    Ok(true)
}

/// Write each of the segment's named vector sidecars with the same
/// put-if-absent, and return the fields that were written.
pub(crate) async fn write_named(
    store: &dyn ObjectStore,
    namespace: &str,
    id: &str,
    sidecars: impl IntoIterator<Item = (String, Body)>,
    upload: &Uploader,
) -> Result<Vec<String>> {
    let mut written = Vec::new();
    for (field, body) in sidecars {
        let path = crate::named::named_path(namespace, id, &field);
        put::write(
            store,
            &path,
            body,
            upload,
            &put::Refusal {
                missing: crate::named::missing,
                differs: "an object already at this key differs from the named vector sidecar \
                          this range produces; if the manifest's segment is not live, delete it \
                          and rerun",
            },
        )
        .await?;
        written.push(field);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tail that compresses well is counted by its rows, not by its
    /// listed size, so a merge mostly of tail still spills.
    #[test]
    fn a_compressible_tail_is_counted_by_its_rows() {
        let mut tail = layer::Layer::new();
        for i in 0..1000 {
            tail.apply(crate::document::WalOp::Upsert(crate::document::Document {
                id: format!("d{i:04}"),
                vector: vec![0.0; 128],
                attrs: None,
                sparse: None,
                payload: None,
                named: Default::default(),
            }));
        }
        tail.apply(crate::document::WalOp::Delete("gone".into()));
        let rows = tail_stored(0, &tail, 128);
        assert!(rows >= 1000 * 128 * 4, "{rows}");
        assert_eq!(tail_stored(u64::MAX, &tail, 128), u64::MAX);
    }

    #[test]
    fn oversized_forces_a_merge_even_under_max_segments() {
        // One segment, well under max_segments (8), but already over the
        // cap: must merge, not sit there.
        assert_eq!(
            plan(1, true, 8, true, 200, 100),
            Plan::Merge { target_count: 2 }
        );
        assert_eq!(plan(1, true, 8, false, 50, 100), Plan::Nothing);
    }

    #[test]
    fn an_oversized_tail_also_forces_a_merge() {
        // tail_is_empty is false here to represent a non-empty tail that is
        // itself already over the cap; `oversized` is computed by the
        // caller from the tail size estimate, `plan` itself just trusts the
        // bool.
        assert_eq!(
            plan(1, false, 8, true, 150, 100),
            Plan::Merge { target_count: 2 }
        );
    }

    #[test]
    fn the_existing_count_trigger_is_unchanged() {
        assert_eq!(
            plan(8, false, 8, false, 100, 100),
            Plan::Merge { target_count: 1 }
        ); // 8 + 1 > 8
        assert_eq!(plan(7, false, 8, false, 100, 100), Plan::Fold);
        assert_eq!(plan(3, true, 8, false, 100, 100), Plan::Nothing);
    }

    #[test]
    fn a_cap_above_the_read_budget_is_refused() {
        let options = CompactionOptions {
            max_segments: 8,
            max_segment_bytes: 1000,
        };
        assert!(options.validate(1000).is_ok());
        assert!(matches!(
            options.validate(999),
            Err(ItzmaError::InvalidConfig(_))
        ));
    }

    #[test]
    fn target_count_is_the_ceiling_of_total_over_cap() {
        assert_eq!(
            plan(9, false, 8, false, 257, 100),
            Plan::Merge { target_count: 3 }
        );
    }
}

#[cfg(test)]
mod partition_tests {
    use super::{fit, partition};

    #[test]
    fn below_the_cap_makes_one_group() {
        assert_eq!(partition(&[10, 10, 10], 1), vec![3]);
    }

    #[test]
    fn four_equal_sizes_split_evenly_in_two() {
        assert_eq!(partition(&[10, 10, 10, 10], 2), vec![2, 4]);
    }

    #[test]
    fn an_already_oversized_unit_gets_its_own_group() {
        // One huge unit, three tiny ones: the balanced cut isolates the
        // huge one rather than diluting it into a mixed group.
        assert_eq!(partition(&[100, 1, 1, 1], 2), vec![1, 4]);
    }

    #[test]
    fn target_count_is_clamped_to_the_unit_count() {
        assert_eq!(partition(&[10, 10], 5), vec![1, 2]);
    }

    #[test]
    fn zero_units_returns_one_empty_group() {
        assert_eq!(partition(&[], 3), vec![0]);
    }

    #[test]
    fn a_group_over_the_cap_is_split_until_each_fits() {
        // Balanced into three, the middle group is 80 under a cap of 60.
        let sizes = [40, 40, 40, 40];
        assert_eq!(partition(&sizes, 3), vec![1, 3, 4]);
        assert_eq!(fit(&sizes, partition(&sizes, 3), 60), vec![1, 2, 3, 4]);
        // A unit over the cap alone stays a group of one.
        assert_eq!(fit(&[10, 90, 10], vec![3], 50), vec![1, 2, 3]);
        // Groups already under the cap are kept as they are.
        assert_eq!(fit(&[10, 10, 10, 10], vec![2, 4], 20), vec![2, 4]);
        for cap in 1..=50 {
            let sizes = [7, 3, 9, 1, 4, 12, 2, 8];
            let cuts = fit(&sizes, partition(&sizes, 2), cap);
            let mut start = 0;
            for &end in &cuts {
                let sum: u64 = sizes[start..end].iter().sum();
                assert!(end - start == 1 || sum <= cap, "cap {cap}: {cuts:?}");
                start = end;
            }
            assert_eq!(start, sizes.len());
        }
    }

    #[test]
    fn every_group_gets_at_least_one_unit() {
        for target in 1..=6 {
            let cuts = partition(&[1, 1, 1, 1, 1, 1], target);
            assert_eq!(cuts.last(), Some(&6));
            let mut prev = 0;
            for &c in &cuts {
                assert!(c > prev, "group must not be empty: {cuts:?}");
                prev = c;
            }
        }
    }
}
