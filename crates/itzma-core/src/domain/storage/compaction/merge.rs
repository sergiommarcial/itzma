//! The k-way merge of a streaming merge.
//!
//! Every input is sorted by id: a version 2 or 3 segment read forward a window at
//! a time, a version 1 segment or the WAL tail as a whole `Layer`. For each
//! id the newest input's entry wins, a document or a tombstone, which is
//! `Layer::overlay`'s rule, and the winners go to a [`SegmentWriter`] in id
//! order. Nothing needs to be held but each input's current window and the
//! output.

use std::collections::VecDeque;
use std::iter::Peekable;

use object_store::ObjectStore;

use crate::budget::ReadBudget;
use crate::cpu::{self, Cost, Lane};
use crate::document::{Document, SparseVector};
use crate::error::{ItzmaError, Result};
use crate::fetch::FetchPolicy;
use crate::layer::{Layer, NewestWins};
use crate::named::{self, NamedRows};
use crate::payload::{self, PayloadRows};
use crate::segment::{self, AttrIn, RangedSegment, SegmentWriter};
use crate::sparse::{self, SparseRows};

/// Bytes one input reads ahead (a guess, measured only on `InMemory` so
/// far). A window is at least one block, so a block
/// bigger than this is read on its own.
pub(crate) const MERGE_WINDOW: u64 = 8 * 1024 * 1024;

/// A segment at or below this size (or the window, if smaller) is read whole:
/// one request charged its exact size, where opening it for ranged reads
/// charges a 64 KiB suffix guess up front. Small enough that holding it
/// decoded costs little.
const WHOLE_BELOW: u64 = 1024 * 1024;

/// What opening a segment for ranged reads charges beyond its objects'
/// bytes: the 64 KiB suffix guess, and room for a directory the guess did
/// not hold and the header and peek, which read bytes the windows read again.
const RANGED_OPEN_CHARGE: u64 = 128 * 1024;

/// Whether a segment whose `data.bin` and sidecars hold `stored` bytes is
/// read in windows of `window` rather than whole.
fn reads_ranged(stored: u64, window: u64) -> bool {
    stored > window.min(WHOLE_BELOW)
}

/// About what merging a segment with `data` bytes of `data.bin` and
/// `sidecars` bytes of `sparse.bin` and `payload.bin` charges its group's
/// budget, read in windows of `window`: every object, and the ranged open's
/// guesses when it is read in windows. The merge planner sizes groups by it
pub(crate) fn charge_estimate(data: u64, sidecars: u64, window: u64) -> u64 {
    let stored = data.saturating_add(sidecars);
    if reads_ranged(stored, window) {
        stored.saturating_add(RANGED_OPEN_CHARGE)
    } else {
        stored
    }
}

/// Entries handed to the writer per trip to the compute pool.
const WRITE_BATCH: usize = 4096;

/// What one input holds for one id.
pub(crate) enum Entry {
    Doc(Document),
    Tombstone(String),
}

impl Entry {
    fn id(&self) -> &str {
        match self {
            Entry::Doc(doc) => &doc.id,
            Entry::Tombstone(id) => id,
        }
    }

    /// Roughly what writing it costs, for the compute pool's threshold.
    fn weight(&self) -> usize {
        match self {
            Entry::Doc(doc) => doc.vector.len() * 4 + doc.id.len() + 64,
            Entry::Tombstone(id) => id.len(),
        }
    }
}

fn corrupt(label: &str, reason: &str) -> ItzmaError {
    ItzmaError::CorruptSegment {
        path: label.to_owned(),
        reason: reason.to_owned(),
    }
}

/// The next of two sorted runs, documents and tombstones, by id. One id in
/// both is damage: a segment never holds one.
fn smaller(label: &str, doc: Option<&str>, tombstone: Option<&str>) -> Result<Option<bool>> {
    match (doc, tombstone) {
        (None, None) => Ok(None),
        (Some(_), None) => Ok(Some(true)),
        (None, Some(_)) => Ok(Some(false)),
        (Some(d), Some(t)) if d == t => {
            Err(corrupt(label, "an id is both a document and a tombstone"))
        }
        (Some(d), Some(t)) => Ok(Some(d < t)),
    }
}

/// An input held whole: a version 1 segment or the WAL tail.
pub(crate) struct WholeInput {
    label: String,
    docs: Peekable<std::vec::IntoIter<Document>>,
    tombstones: Peekable<std::vec::IntoIter<String>>,
}

impl WholeInput {
    fn new(label: String, layer: Layer) -> Self {
        let (docs, tombstones) = layer.into_sorted_parts();
        Self::from_parts_unchecked(&label, docs, tombstones)
    }

    /// Parts taken as given, in the order given. Tests use it to forge an
    /// input out of order.
    pub(crate) fn from_parts_unchecked(
        label: &str,
        docs: Vec<Document>,
        tombstones: Vec<String>,
    ) -> Self {
        Self {
            label: label.to_owned(),
            docs: docs.into_iter().peekable(),
            tombstones: tombstones.into_iter().peekable(),
        }
    }

    fn next(&mut self) -> Result<Option<Entry>> {
        let doc = self.docs.peek().map(|d| d.id.as_str());
        let tombstone = self.tombstones.peek().map(String::as_str);
        Ok(match smaller(&self.label, doc, tombstone)? {
            None => None,
            Some(true) => self.docs.next().map(Entry::Doc),
            Some(false) => self.tombstones.next().map(Entry::Tombstone),
        })
    }
}

/// A version 2 or 3 segment read forward, one window of documents and one of
/// tombstones at a time.
pub(crate) struct RangedInput<'a> {
    label: String,
    segment: RangedSegment<'a>,
    sparse: Option<SparseRows<'a>>,
    payload: Option<PayloadRows<'a>>,
    /// The segment's `vec-<field>.bin` for each declared field it has
    ///.
    named: std::collections::BTreeMap<String, NamedRows<'a>>,
    window: u64,
    next_doc_block: usize,
    next_tombstone_block: usize,
    docs: VecDeque<Document>,
    tombstones: VecDeque<String>,
}

impl RangedInput<'_> {
    /// Blocks from `start` whose bytes fit the window, at least one.
    fn window_end(&self, start: usize, count: usize, bytes_of: impl Fn(usize) -> u64) -> usize {
        let mut end = start;
        let mut bytes = 0u64;
        while end < count {
            let next = bytes_of(end);
            if end > start && bytes.saturating_add(next) > self.window {
                break;
            }
            bytes = bytes.saturating_add(next);
            end += 1;
        }
        end
    }

    fn rows_of_block(&self, block: usize) -> std::ops::Range<u64> {
        let rows = segment::BLOCK_ROWS as u64;
        let start = block as u64 * rows;
        start..(start + rows).min(self.segment.doc_count())
    }

    /// The next window, fetched only once the last one is drained; fetching
    /// it in the background is
    async fn refill_docs(&mut self) -> Result<()> {
        let count = self.segment.doc_block_count();
        let start = self.next_doc_block;
        if !self.docs.is_empty() || start >= count {
            return Ok(());
        }
        let end = self.window_end(start, count, |b| {
            let rows = self.rows_of_block(b);
            let sparse = self.sparse.as_ref().map_or(0, |s| s.bytes_of(rows.clone()));
            let payload = self
                .payload
                .as_ref()
                .map_or(0, |p| p.bytes_of(rows.clone()));
            let named = self
                .named
                .values()
                .map(|n| n.bytes_of(rows.clone()))
                .fold(0, u64::saturating_add);
            // A damaged sidecar directory can claim nearly u64::MAX bytes;
            // reading it is then an error, not an overflow here.
            self.segment
                .doc_window_bytes(b)
                .saturating_add(sparse)
                .saturating_add(payload)
                .saturating_add(named)
        });
        let rows = self.rows_of_block(start).start..self.rows_of_block(end - 1).end;
        let sparse_rows = async {
            match &self.sparse {
                Some(sparse) => sparse.rows(rows.clone()).await.map(Some),
                None => Ok(None),
            }
        };
        let payload_rows = async {
            match &self.payload {
                Some(payload) => payload.rows(rows.clone()).await.map(Some),
                None => Ok(None),
            }
        };
        let named_rows =
            futures::future::try_join_all(self.named.iter().map(|(field, rows_of)| {
                let rows = rows.clone();
                async move { rows_of.rows(rows).await.map(|got| (field.clone(), got)) }
            }));
        let (window, sparse, payloads, named) = futures::try_join!(
            self.segment.doc_window(start..end),
            sparse_rows,
            payload_rows,
            named_rows
        )?;
        let sparse = sparse.unwrap_or_else(|| vec![None; window.ids.len()]);
        let payloads = payloads.unwrap_or_else(|| vec![None; window.ids.len()]);
        let label = self.label.clone();
        let cost = Cost::Bytes(window.vectors.values.len() * 4 + window.attrs.stored_bytes());
        let docs = cpu::run(Lane::Maintenance, cost, move || {
            documents(&label, window, sparse, payloads, named)
        })
        .await?;
        // The queue is empty here, so the decoded window becomes it as is.
        self.docs = VecDeque::from(docs);
        self.next_doc_block = end;
        Ok(())
    }

    async fn refill_tombstones(&mut self) -> Result<()> {
        let count = self.segment.tombstone_block_count();
        let start = self.next_tombstone_block;
        if !self.tombstones.is_empty() || start >= count {
            return Ok(());
        }
        let end = self.window_end(start, count, |b| self.segment.tombstone_window_bytes(b));
        self.tombstones = VecDeque::from(self.segment.tombstone_window(start..end).await?);
        self.next_tombstone_block = end;
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<Entry>> {
        self.refill_docs().await?;
        self.refill_tombstones().await?;
        let doc = self.docs.front().map(|d| d.id.as_str());
        let tombstone = self.tombstones.front().map(String::as_str);
        Ok(match smaller(&self.label, doc, tombstone)? {
            None => None,
            Some(true) => self.docs.pop_front().map(Entry::Doc),
            Some(false) => self.tombstones.pop_front().map(Entry::Tombstone),
        })
    }
}

/// A window's rows as documents, attributes parsed from their JSON.
fn documents(
    label: &str,
    window: segment::DocWindow,
    sparse: Vec<Option<SparseVector>>,
    payloads: Vec<Option<bytes::Bytes>>,
    named: Vec<(String, Vec<Option<Vec<f32>>>)>,
) -> Result<Vec<Document>> {
    let dim = window.vectors.dim;
    // Each row's vectors by field, built from the fields' row-ordered lists.
    // Only a segment with named vectors builds them: the usual window has
    // none and holds no per-row map.
    let mut named_rows: Vec<std::collections::BTreeMap<String, Vec<f32>>> = Vec::new();
    if !named.is_empty() {
        named_rows.resize_with(window.ids.len(), std::collections::BTreeMap::new);
        for (field, rows) in named {
            for (at, vector) in rows.into_iter().enumerate() {
                if let Some(vector) = vector {
                    named_rows[at].insert(field.clone(), vector);
                }
            }
        }
    }
    let mut named_rows = named_rows.into_iter();
    window
        .ids
        .into_iter()
        .zip(sparse)
        .zip(payloads)
        .enumerate()
        .map(|(i, ((id, sparse), payload))| {
            let attrs = window.attrs.get(i).value(label)?;
            Ok(Document {
                id,
                vector: window.vectors.values[i * dim..(i + 1) * dim].to_vec(),
                attrs,
                sparse,
                payload,
                named: named_rows.next().unwrap_or_default(),
            })
        })
        .collect()
}

/// One sorted input of a merge. A merge holds a handful, so the size of the
/// bigger variant costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Input<'a> {
    /// A version 2 or 3 segment, read forward.
    Ranged(RangedInput<'a>),
    /// A version 1 segment or the WAL tail, decoded whole.
    Whole(WholeInput),
}

impl<'a> Input<'a> {
    /// Open segment `id` of `namespace`, whose `data.bin` and sidecars the
    /// caller's listing says hold `size` bytes together: read forward when it
    /// is version 2 and bigger than [`WHOLE_BELOW`] (or `window`, if smaller),
    /// else decoded whole with its sparse vectors and payloads. Everything is
    /// charged to `budget`, and nothing goes through the decoded cache.
    ///
    /// # Errors
    ///
    /// What opening or reading the segment gives: [`segment::missing`] for one
    /// that is gone, [`ItzmaError::CorruptSegment`], a budget refusal.
    #[allow(clippy::too_many_arguments)] // the handle's read settings and the listing's size
    pub(crate) async fn segment(
        store: &'a dyn ObjectStore,
        namespace: &str,
        id: &str,
        dim: usize,
        budget: &'a ReadBudget,
        policy: &'a FetchPolicy,
        size: u64,
        window: u64,
        expect_payload: bool,
        fields: &std::collections::BTreeMap<String, crate::document::VectorField>,
        expect_named: &std::collections::BTreeSet<String>,
    ) -> Result<Input<'a>> {
        let path = segment::segment_path(namespace, id);
        let label = path.to_string();
        if reads_ranged(size, window) {
            let segment =
                RangedSegment::open(store, namespace, id, dim, budget, policy, None).await?;
            let sparse =
                SparseRows::open(store, namespace, id, segment.doc_count(), budget).await?;
            let payload = if expect_payload {
                let rows =
                    PayloadRows::open(store, namespace, id, segment.doc_count(), budget).await?;
                if rows.is_none() {
                    return Err(payload::missing(&payload::payload_path(namespace, id)));
                }
                rows
            } else {
                None
            };
            let mut named = std::collections::BTreeMap::new();
            for (field, vector_field) in fields {
                let path = named::named_path(namespace, id, field);
                let rows = NamedRows::open(
                    store,
                    path.clone(),
                    segment.doc_count(),
                    vector_field.dim,
                    budget,
                )
                .await?;
                match rows {
                    Some(rows) => {
                        named.insert(field.clone(), rows);
                    }
                    None if expect_named.contains(field) => {
                        return Err(named::missing(&path));
                    }
                    None => {}
                }
            }
            return Ok(Input::Ranged(RangedInput {
                label,
                segment,
                sparse,
                payload,
                named,
                window,
                next_doc_block: 0,
                next_tombstone_block: 0,
                docs: VecDeque::new(),
                tombstones: VecDeque::new(),
            }));
        }
        let layer = sparse::fetch_with_sidecars(
            store,
            namespace,
            id,
            dim,
            budget,
            policy,
            Lane::Maintenance,
            sparse::Wanted {
                sparse: true,
                payload: expect_payload,
                require_payload: expect_payload,
                named: (!fields.is_empty()).then_some(sparse::NamedWanted {
                    fields,
                    required: expect_named,
                }),
            },
        )
        .await?;
        Ok(Input::Whole(WholeInput::new(label, layer)))
    }

    /// The WAL tail, or any layer, as an input.
    pub(crate) fn layer(layer: Layer) -> Input<'a> {
        Input::Whole(WholeInput::new("the WAL tail".into(), layer))
    }

    fn label(&self) -> &str {
        match self {
            Input::Ranged(input) => &input.label,
            Input::Whole(input) => &input.label,
        }
    }

    /// The next entry in id order, or `None` once drained.
    pub(crate) async fn next(&mut self) -> Result<Option<Entry>> {
        match self {
            Input::Ranged(input) => input.next().await,
            Input::Whole(input) => input.next(),
        }
    }
}

/// Take input `at`'s next entry into `heads` and `wins`, checking that the
/// input's ids rise strictly.
async fn advance(
    inputs: &mut [Input<'_>],
    heads: &mut [Option<Entry>],
    wins: &mut NewestWins<String>,
    at: usize,
    last: Option<&str>,
) -> Result<()> {
    let Some(entry) = inputs[at].next().await? else {
        return Ok(());
    };
    if last.is_some_and(|last| entry.id() <= last) {
        return Err(corrupt(
            inputs[at].label(),
            "ids are not in strictly ascending order",
        ));
    }
    wins.push(at, entry.id().to_owned());
    heads[at] = Some(entry);
    Ok(())
}

/// Merge `inputs`, oldest first, into `writer`: for each id the newest
/// input's entry, tombstones left out when `drop_tombstones` (a group that
/// starts at WAL seq 1). The writer is fed on the maintenance lane in batches.
///
/// # Errors
///
/// What reading an input gives, [`ItzmaError::CorruptSegment`] for an input
/// out of order, and what the writer gives.
pub(crate) async fn merge_into(
    mut inputs: Vec<Input<'_>>,
    drop_tombstones: bool,
    mut writer: SegmentWriter,
) -> Result<SegmentWriter> {
    let mut heads: Vec<Option<Entry>> = inputs.iter().map(|_| None).collect();
    let mut wins = NewestWins::with_capacity(inputs.len());
    for at in 0..inputs.len() {
        advance(&mut inputs, &mut heads, &mut wins, at, None).await?;
    }
    let mut batch = Vec::with_capacity(WRITE_BATCH);
    let mut batch_weight = 0;
    while let Some((id, at)) = wins.pop() {
        let winner = heads[at].take();
        advance(&mut inputs, &mut heads, &mut wins, at, Some(&id)).await?;
        while let Some(older) = wins.pop_older(&id) {
            heads[older] = None;
            advance(&mut inputs, &mut heads, &mut wins, older, Some(&id)).await?;
        }
        match winner {
            Some(Entry::Tombstone(_)) if drop_tombstones => {}
            Some(entry) => {
                batch_weight += entry.weight();
                batch.push(entry);
            }
            None => {}
        }
        if batch.len() == WRITE_BATCH {
            writer = write(writer, std::mem::take(&mut batch), batch_weight).await?;
            batch_weight = 0;
        }
    }
    if !batch.is_empty() {
        writer = write(writer, batch, batch_weight).await?;
    }
    Ok(writer)
}

/// Feed `batch` to `writer` on the maintenance lane and hand it back.
async fn write(
    mut writer: SegmentWriter,
    batch: Vec<Entry>,
    weight: usize,
) -> Result<SegmentWriter> {
    cpu::run(Lane::Maintenance, Cost::Bytes(weight), move || {
        for entry in batch {
            match entry {
                Entry::Doc(doc) => writer.doc(
                    &doc.id,
                    &doc.vector,
                    AttrIn::Owned(doc.attrs),
                    doc.sparse.as_ref(),
                    doc.payload.as_ref(),
                    &doc.named,
                )?,
                Entry::Tombstone(id) => writer.tombstone(&id)?,
            }
        }
        Ok(writer)
    })
    .await
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use object_store::memory::InMemory;
    use object_store::{ObjectStore, ObjectStoreExt};

    use super::*;
    use crate::attrs::AttrSchema;
    use crate::document::WalOp;
    use crate::segment::{encode_as, encode_parts, segment_id, segment_path};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    const DIM: usize = 3;

    /// The named vector fields the cases use: two, of different sizes.
    fn fields() -> std::collections::BTreeMap<String, crate::document::VectorField> {
        use crate::document::{Metric, VectorField};
        [
            ("a".to_owned(), VectorField::new(2, Metric::L2)),
            ("b".to_owned(), VectorField::new(4, Metric::Cosine)),
        ]
        .into()
    }

    /// One input: upserts and deletes over a shared id space, so ids repeat
    /// across inputs, deletes hit ids a later input inserts again, and some
    /// ids are only ever tombstones.
    fn input(rng: &mut Rng, space: u64) -> Layer {
        let mut l = Layer::new();
        for _ in 0..rng.below(space + 1) {
            let n = rng.below(space);
            let id = format!("id{n:04}");
            if rng.below(4) == 0 {
                l.apply(WalOp::Delete(id));
            } else {
                let v = rng.below(1000) as f32;
                l.apply(WalOp::Upsert(Document {
                    id,
                    vector: vec![v, -v, 0.5],
                    attrs: (rng.below(2) == 0).then(|| serde_json::json!({ "v": v, "s": "x" })),
                    sparse: (rng.below(3) == 0).then(|| vec![(n as u32, v)]),
                    payload: match rng.below(4) {
                        0 => Some(Bytes::new()),
                        1 => Some(Bytes::from(
                            format!("text of {n}, version {v} ").repeat(n as usize % 6 + 1),
                        )),
                        _ => None,
                    },
                    named: [("a", 2usize), ("b", 4)]
                        .into_iter()
                        .filter(|_| rng.below(3) == 0)
                        .map(|(field, dim)| (field.to_owned(), vec![v + dim as f32; dim]))
                        .collect(),
                }));
            }
        }
        l
    }

    /// Cases of 1 to 6 inputs, oldest first, and whether tombstones go.
    fn cases(count: usize) -> Vec<(Vec<Layer>, bool)> {
        let mut rng = Rng(0x00ab_0037);
        (0..count)
            .map(|_| {
                let space = rng.below(600) + 1;
                let inputs = (0..rng.below(6) + 1)
                    .map(|_| input(&mut rng, space))
                    .collect();
                (inputs, rng.below(2) == 0)
            })
            .collect()
    }

    /// A merge's bytes: `data.bin`, `sparse.bin`, `payload.bin` and each
    /// `vec-<field>.bin`.
    type Merged = (
        Vec<u8>,
        Option<Vec<u8>>,
        Option<Vec<u8>>,
        std::collections::BTreeMap<String, Vec<u8>>,
    );

    fn joined(sidecars: crate::segment::Sidecars<object_store::PutPayload>) -> Merged {
        (
            Vec::new(),
            sidecars.sparse.map(|s| Bytes::from(s).to_vec()),
            sidecars.payload.map(|p| Bytes::from(p).to_vec()),
            sidecars
                .named
                .into_iter()
                .map(|(field, bytes)| (field, Bytes::from(bytes).to_vec()))
                .collect(),
        )
    }

    fn expected(inputs: &[Layer], drop: bool) -> Merged {
        let mut all = Layer::new();
        for layer in inputs {
            all.overlay(layer.clone());
        }
        if drop {
            all.drop_tombstones();
        }
        let (data, sidecars) =
            encode_parts(&all, DIM, 2, &AttrSchema::free_form(), &fields()).unwrap();
        let mut merged = joined(sidecars);
        merged.0 = Bytes::from(data).to_vec();
        merged
    }

    async fn merged(inputs: Vec<Input<'_>>, drop: bool) -> Result<Merged> {
        let writer = merge_into(
            inputs,
            drop,
            SegmentWriter::new(DIM, 2, &AttrSchema::free_form())?.with_named_fields(&fields()),
        )
        .await?;
        let (data, sidecars) = writer.finish()?;
        let mut merged = joined(sidecars);
        merged.0 = Bytes::from(data).to_vec();
        Ok(merged)
    }

    #[tokio::test]
    async fn merge_equals_overlay_on_random_inputs() {
        for (case, (inputs, drop)) in cases(500).into_iter().enumerate() {
            let want = expected(&inputs, drop);
            let got = merged(inputs.into_iter().map(Input::layer).collect(), drop)
                .await
                .unwrap();
            assert!(got == want, "case {case}");
        }
    }

    /// Each input as a segment of `version`, with its sidecars.
    async fn store_of(inputs: &[Layer], versions: &[u32]) -> InMemory {
        let store = InMemory::new();
        for (i, layer) in inputs.iter().enumerate() {
            let id = segment_id(i as u64 + 1, i as u64 + 1);
            let version = versions[i % versions.len()];
            let (data, sidecars) =
                encode_parts(layer, DIM, version, &AttrSchema::free_form(), &fields()).unwrap();
            store.put(&segment_path("ns", &id), data).await.unwrap();
            if let Some(sparse) = sidecars.sparse {
                store
                    .put(&crate::sparse::sparse_path("ns", &id), sparse)
                    .await
                    .unwrap();
            }
            if let Some(payload) = sidecars.payload {
                store
                    .put(&crate::payload::payload_path("ns", &id), payload)
                    .await
                    .unwrap();
            }
            for (field, bytes) in sidecars.named {
                store
                    .put(&crate::named::named_path("ns", &id, &field), bytes)
                    .await
                    .unwrap();
            }
        }
        store
    }

    /// [`Input::segment`] with the cases' named fields declared and the
    /// manifest naming none of their sidecars.
    #[allow(clippy::too_many_arguments)]
    async fn open_segment<'a>(
        store: &'a dyn ObjectStore,
        id: &str,
        budget: &'a ReadBudget,
        policy: &'a FetchPolicy,
        size: u64,
        window: u64,
        expect_payload: bool,
        expect_named: &[&str],
    ) -> Result<Input<'a>> {
        let named: std::collections::BTreeSet<String> =
            expect_named.iter().map(|f| (*f).to_owned()).collect();
        Input::segment(
            store,
            "ns",
            id,
            DIM,
            budget,
            policy,
            size,
            window,
            expect_payload,
            &fields(),
            &named,
        )
        .await
    }

    async fn open_all<'a>(
        store: &'a dyn ObjectStore,
        count: usize,
        budget: &'a ReadBudget,
        policy: &'a FetchPolicy,
        window: u64,
    ) -> Vec<Input<'a>> {
        let mut inputs = Vec::new();
        for i in 0..count {
            let id = segment_id(i as u64 + 1, i as u64 + 1);
            let size = store.head(&segment_path("ns", &id)).await.unwrap().size;
            // The manifest lists a segment's `payload.bin` exactly when it has one.
            let has_payload = store
                .head(&crate::payload::payload_path("ns", &id))
                .await
                .is_ok();
            let (fields, expected) = (fields(), std::collections::BTreeSet::new());
            let input = Input::segment(
                store,
                "ns",
                &id,
                DIM,
                budget,
                policy,
                size,
                window,
                has_payload,
                &fields,
                &expected,
            )
            .await
            .unwrap();
            inputs.push(input);
        }
        inputs
    }

    async fn ranged_cases(versions: &[u32], window: u64, count: usize) {
        for (case, (inputs, drop)) in cases(count).into_iter().enumerate() {
            let want = expected(&inputs, drop);
            let store = store_of(&inputs, versions).await;
            let budget = ReadBudget::unlimited();
            let policy = FetchPolicy::local();
            let opened = open_all(&store, inputs.len(), &budget, &policy, window).await;
            let got = merged(opened, drop).await.unwrap();
            assert!(
                got == want,
                "case {case}, versions {versions:?}, window {window}"
            );
        }
    }

    /// A window smaller than any segment here, so every version 2 input is
    /// read forward rather than whole.
    const SMALL_WINDOW: u64 = 64;

    #[tokio::test]
    async fn ranged_inputs_merge_the_same_as_layers() {
        ranged_cases(&[2], SMALL_WINDOW, 120).await;
    }

    #[tokio::test]
    async fn small_segments_read_whole_merge_the_same() {
        ranged_cases(&[2], MERGE_WINDOW, 60).await;
    }

    #[tokio::test]
    async fn a_one_block_window_merges_the_same() {
        ranged_cases(&[2], 1, 60).await;
    }

    #[tokio::test]
    async fn a_window_bounds_what_one_refill_reads() {
        let mut layer = Layer::new();
        for n in 0..2_000 {
            layer.apply(WalOp::Upsert(Document {
                id: format!("d{n:05}"),
                vector: vec![n as f32; DIM],
                attrs: Some(serde_json::json!({ "n": n })),
                sparse: Some(vec![(n, 1.0)]),
                payload: None,
                named: Default::default(),
            }));
        }
        for n in 0..700 {
            layer.apply(WalOp::Delete(format!("t{n:05}")));
        }
        let store = store_of(std::slice::from_ref(&layer), &[2]).await;
        let budget = ReadBudget::unlimited();
        let policy = FetchPolicy::local();
        let window = 16 * 1024;
        let mut input = open_all(&store, 1, &budget, &policy, window)
            .await
            .remove(0);
        let mut largest = 0;
        let mut entries = 0;
        loop {
            let before = budget.used();
            let Some(_) = input.next().await.unwrap() else {
                break;
            };
            entries += 1;
            largest = largest.max(budget.used() - before);
        }
        assert_eq!(entries, 2_700);
        // One window, plus one block that crossed it, plus the planner's
        // gaps (64 KiB each under `local()`, at most two per window).
        let block = 256 * (DIM as u64 * 4 + 64);
        assert!(
            largest <= window + block + 2 * 64 * 1024,
            "a refill read {largest} bytes"
        );
        let stored: u64 = {
            let data = encode_as(&layer, DIM, 2).unwrap().len() as u64;
            let (_, sidecars) =
                encode_parts(&layer, DIM, 2, &AttrSchema::free_form(), &fields()).unwrap();
            data + sidecars.sparse.map_or(0, |s| s.content_length() as u64)
        };
        assert!(
            budget.used() <= stored + 64 * 1024 * 4,
            "read {}",
            budget.used()
        );
    }

    #[tokio::test]
    async fn a_segment_collected_after_it_was_opened_is_missing() {
        let mut layer = Layer::new();
        for n in 0..600 {
            layer.apply(WalOp::Upsert(Document {
                id: format!("d{n:04}"),
                vector: vec![n as f32; DIM],
                attrs: None,
                sparse: None,
                payload: None,
                named: Default::default(),
            }));
        }
        let store = store_of(std::slice::from_ref(&layer), &[2]).await;
        let budget = ReadBudget::unlimited();
        let policy = FetchPolicy::local();
        let mut input = open_all(&store, 1, &budget, &policy, SMALL_WINDOW)
            .await
            .remove(0);
        assert!(matches!(input, Input::Ranged(_)));
        store
            .delete(&segment_path("ns", &segment_id(1, 1)))
            .await
            .unwrap();
        let err = input.next().await.err().expect("the window is gone");
        assert!(segment::is_missing(&err), "{err:?}");
    }

    #[tokio::test]
    async fn a_sparse_directory_with_a_huge_offset_is_an_error_not_a_panic() {
        let mut layer = Layer::new();
        for n in 0..600u32 {
            layer.apply(WalOp::Upsert(Document {
                id: format!("d{n:04}"),
                vector: vec![n as f32; DIM],
                attrs: None,
                sparse: Some(vec![(n, 1.0)]),
                payload: None,
                named: Default::default(),
            }));
        }
        let store = store_of(std::slice::from_ref(&layer), &[2]).await;
        let path = crate::sparse::sparse_path("ns", &segment_id(1, 1));
        let mut bytes = store
            .get(&path)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
            .to_vec();
        // Row 255's directory entry, the last of the first block: a term
        // count of 1 and an offset near the end of the u64 range.
        let entry = 12 + 255 * 10;
        bytes[entry + 2..entry + 10].copy_from_slice(&(u64::MAX - 100).to_le_bytes());
        store.put(&path, bytes.into()).await.unwrap();

        let budget = ReadBudget::unlimited();
        let policy = FetchPolicy::local();
        let mut input = open_all(&store, 1, &budget, &policy, SMALL_WINDOW)
            .await
            .remove(0);
        let err = input.next().await.err().expect("damage is an error");
        assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err:?}");
    }

    /// A payload directory that does not follow its blocks is refused when
    /// the input opens, never trusted into a read.
    #[tokio::test]
    async fn a_payload_directory_with_a_huge_offset_is_an_error_not_a_panic() {
        let mut layer = Layer::new();
        for n in 0..600u32 {
            layer.apply(WalOp::Upsert(Document {
                id: format!("d{n:04}"),
                vector: vec![n as f32; DIM],
                attrs: None,
                sparse: None,
                payload: Some(Bytes::from(format!("text {n}"))),
                named: Default::default(),
            }));
        }
        let store = store_of(std::slice::from_ref(&layer), &[2]).await;
        let path = crate::payload::payload_path("ns", &segment_id(1, 1));
        let mut bytes = store
            .get(&path)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
            .to_vec();
        // The second of three directory entries: 17 bytes each, before the
        // 20-byte trailer. Its offset moves to the end of the u64 range.
        let entry = bytes.len() - 20 - 2 * 17;
        bytes[entry..entry + 8].copy_from_slice(&(u64::MAX - 100).to_le_bytes());
        store.put(&path, bytes.into()).await.unwrap();

        let budget = ReadBudget::unlimited();
        let policy = FetchPolicy::local();
        let id = segment_id(1, 1);
        let size = store.head(&segment_path("ns", &id)).await.unwrap().size;
        let err = open_segment(&store, &id, &budget, &policy, size, SMALL_WINDOW, true, &[])
            .await
            .err()
            .expect("damage is an error");
        assert!(matches!(err, ItzmaError::CorruptSegment { .. }), "{err:?}");
    }

    /// A merge that does not find the `payload.bin` the manifest names stops:
    /// carrying on would write a segment with no payloads in it.
    #[tokio::test]
    async fn a_missing_payload_bin_the_manifest_names_stops_the_merge() {
        let mut layer = Layer::new();
        for n in 0..600u32 {
            layer.apply(WalOp::Upsert(Document {
                id: format!("d{n:04}"),
                vector: vec![n as f32; DIM],
                attrs: None,
                sparse: None,
                payload: Some(Bytes::from(format!("text {n}"))),
                named: Default::default(),
            }));
        }
        let budget = ReadBudget::unlimited();
        let policy = FetchPolicy::local();
        let id = segment_id(1, 1);
        for (window, version) in [(SMALL_WINDOW, 2), (u64::MAX, 2)] {
            let store = store_of(std::slice::from_ref(&layer), &[version]).await;
            store
                .delete(&crate::payload::payload_path("ns", &id))
                .await
                .unwrap();
            let size = store.head(&segment_path("ns", &id)).await.unwrap().size;
            let named = open_segment(&store, &id, &budget, &policy, size, window, true, &[]).await;
            let err = named.err().expect("a named sidecar must exist");
            assert!(crate::payload::is_missing(&err), "{err:?}");
            // Not named by the manifest (a segment from before payloads, or
            // one without any): no payloads, no error.
            let unnamed =
                open_segment(&store, &id, &budget, &policy, size, window, false, &[]).await;
            assert!(unnamed.is_ok());
        }
    }

    /// A merge that does not find a `vec-<field>.bin` the manifest names
    /// stops: carrying on would write a segment without those vectors
    ///.
    #[tokio::test]
    async fn a_missing_named_sidecar_the_manifest_names_stops_the_merge() {
        let mut layer = Layer::new();
        for n in 0..600 {
            layer.apply(WalOp::Upsert(Document {
                id: format!("d{n:04}"),
                vector: vec![n as f32; DIM],
                attrs: None,
                sparse: None,
                payload: None,
                named: [("a".to_owned(), vec![n as f32; 2])].into(),
            }));
        }
        let budget = ReadBudget::unlimited();
        let policy = FetchPolicy::local();
        let id = segment_id(1, 1);
        for (window, version) in [(SMALL_WINDOW, 2), (u64::MAX, 2)] {
            let store = store_of(std::slice::from_ref(&layer), &[version]).await;
            store
                .delete(&crate::named::named_path("ns", &id, "a"))
                .await
                .unwrap();
            let size = store.head(&segment_path("ns", &id)).await.unwrap().size;
            let named =
                open_segment(&store, &id, &budget, &policy, size, window, false, &["a"]).await;
            let err = named.err().expect("a named sidecar must exist");
            assert!(crate::named::is_missing(&err), "{err:?}");
            assert!(!crate::payload::is_missing(&err));
            // Not named by the manifest: no vectors for the field, no error.
            let unnamed =
                open_segment(&store, &id, &budget, &policy, size, window, false, &[]).await;
            assert!(unnamed.is_ok());
        }
    }

    #[tokio::test]
    async fn an_input_out_of_order_is_refused() {
        let docs: Vec<Document> = ["b", "a"]
            .iter()
            .map(|id| Document {
                id: (*id).into(),
                vector: vec![0.0; DIM],
                attrs: None,
                sparse: None,
                payload: None,
                named: Default::default(),
            })
            .collect();
        let input = Input::Whole(WholeInput::from_parts_unchecked("forged", docs, vec![]));
        let err = merged(vec![input], false).await.unwrap_err();
        assert!(
            matches!(&err, ItzmaError::CorruptSegment { path, .. } if path == "forged"),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn an_id_both_document_and_tombstone_in_one_input_is_refused() {
        let docs = vec![Document {
            id: "a".into(),
            vector: vec![0.0; DIM],
            attrs: None,
            sparse: None,
            payload: None,
            named: Default::default(),
        }];
        let input = Input::Whole(WholeInput::from_parts_unchecked(
            "forged",
            docs,
            vec!["a".into()],
        ));
        let err = merged(vec![input], false).await.unwrap_err();
        assert!(
            matches!(&err, ItzmaError::CorruptSegment { reason, .. }
                if reason.contains("both a document and a tombstone")),
            "{err:?}"
        );
    }
}
