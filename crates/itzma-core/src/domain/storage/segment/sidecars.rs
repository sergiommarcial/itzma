//! Reading a whole segment with the sections wanted of it.

use std::sync::Arc;

use bytes::Bytes;
use futures::stream::{self, StreamExt, TryStreamExt};
use object_store::ObjectStore;

use crate::budget::ReadBudget;
use crate::cpu::{self, Cost, Lane};
use crate::document::section::{Section, Sections};
use crate::error::{ItzmaError, Result};
use crate::fetch::{FETCH_CONCURRENCY, FetchPolicy};
use crate::layer::Layer;

/// A section to bring with a segment's data.
#[derive(Clone)]
pub(crate) struct Wanted {
    pub(crate) section: Arc<dyn Section>,
    /// Its absence is damage: the manifest's digests name it.
    pub(crate) required: bool,
}

/// Every section of `sections`, each required when `digested` says the
/// manifest names it and the section is one that must then be there.
pub(crate) fn wanted(
    sections: &Sections,
    digested: impl Fn(&crate::document::section::Slot) -> bool,
) -> Vec<Wanted> {
    sections
        .iter()
        .map(|section| Wanted {
            required: section.required_when_digested() && digested(&section.slot()),
            section: section.clone(),
        })
        .collect()
}

/// Decode segment `id` and graft the wanted sections it has onto its live
/// documents. Row `i` of a section is `layer.sorted_docs()[i]`, the order
/// `data.bin` and the sections were written in.
///
/// # Errors
///
/// What `segment::decode` or a section's decode gives, and the section's
/// missing error for a required one that is gone.
#[allow(clippy::too_many_arguments)] // the handle's read settings and the sections wanted
pub(crate) async fn fetch(
    store: &dyn ObjectStore,
    namespace: &str,
    id: &str,
    dim: usize,
    budget: &ReadBudget,
    policy: &FetchPolicy,
    lane: Lane,
    wanted: &[Wanted],
) -> Result<Layer> {
    let data_path = super::segment_path(namespace, id);
    let bytes = super::fetch_bytes(store, &data_path, budget, policy).await?;
    let found = futures::future::try_join_all(wanted.iter().map(|wanted| {
        let section = wanted.section.clone();
        let required = wanted.required;
        let path = section.path(namespace, id);
        async move {
            match section.fetch(store, &path, budget, policy).await {
                Ok(bytes) => Ok(Some((section, path, bytes))),
                Err(e) if (section.is_missing())(&e) && !required => Ok(None),
                Err(e) => Err(e),
            }
        }
    }))
    .await?;
    let found: Vec<_> = found.into_iter().flatten().collect();
    let size = bytes.len() + found.iter().map(|(.., b)| Bytes::len(b)).sum::<usize>();
    cpu::run(lane, Cost::Bytes(size), move || {
        let mut layer = super::decode(data_path.as_ref(), &bytes, dim)?;
        if !found.is_empty() {
            let ids: Vec<String> = layer.sorted_docs().iter().map(|d| d.id.clone()).collect();
            for (section, path, bytes) in found {
                let mut values = section.decode(path.as_ref(), &bytes, ids.len() as u64)?;
                for (row, id) in ids.iter().enumerate() {
                    if let Some(document) = layer.doc_mut(id) {
                        values.apply(row, document);
                    }
                }
            }
        }
        Ok(layer)
    })
    .await
}

/// [`fetch`] each listed segment and overlay them, oldest to newest.
#[allow(clippy::too_many_arguments)] // the handle's read settings and the sections wanted
pub(crate) async fn read_all(
    store: &dyn ObjectStore,
    namespace: &str,
    ids: &[String],
    dim: usize,
    budget: &ReadBudget,
    policy: &FetchPolicy,
    lane: Lane,
    wanted: &[Wanted],
) -> Result<Layer> {
    // Owned ids: a closure over `&String` is inferred as higher-ranked,
    // which then fails "Send is not general enough".
    stream::iter(ids.iter().cloned())
        .map(|id| async move {
            fetch(store, namespace, &id, dim, budget, policy, lane, wanted).await
        })
        .buffered(FETCH_CONCURRENCY)
        .try_fold(Layer::new(), |mut acc, segment| async move {
            acc.overlay(segment);
            Ok::<_, ItzmaError>(acc)
        })
        .await
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use futures::future::BoxFuture;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::{ObjectStoreExt, PutPayload};

    use super::*;
    use crate::buffer::{Body, Spill};
    use crate::document::attrs::AttrSchema;
    use crate::document::section::{RowExtras, SectionRows, SectionValues, SectionWriter, Slot};
    use crate::document::{Document, WalOp};
    use crate::segment::encode_parts;

    /// A section Itzma has never heard of: one byte per row, the first of the
    /// document's payload.
    struct Fake;
    #[derive(Default)]
    struct FakeWriter(Vec<u8>, bool);
    struct FakeValues(Vec<u8>);

    impl SectionWriter for FakeWriter {
        fn push(&mut self, row: &RowExtras<'_>) -> Result<()> {
            let first = row.payload.and_then(|p| p.first().copied());
            self.1 |= first.is_some();
            self.0.push(first.unwrap_or(0));
            Ok(())
        }
        fn spill_to(&mut self, _: &Spill) {}
        fn finish(self: Box<Self>) -> Result<(Body, bool)> {
            let mut body = Body::default();
            body.push(Bytes::from(self.0));
            Ok((body, self.1))
        }
    }

    impl SectionValues for FakeValues {
        fn apply(&mut self, row: usize, document: &mut Document) {
            document.payload = Some(Bytes::copy_from_slice(&[self.0[row]]));
        }
    }

    impl Section for Fake {
        fn slot(&self) -> Slot {
            Slot::Named("fake".into())
        }
        fn path(&self, namespace: &str, id: &str) -> Path {
            Path::from(format!("{namespace}/segments/{id}/fake.bin"))
        }
        fn writer(&self) -> Box<dyn SectionWriter> {
            Box::new(FakeWriter::default())
        }
        fn required_when_digested(&self) -> bool {
            true
        }
        fn open<'a>(
            &'a self,
            _: &'a dyn ObjectStore,
            _: &str,
            _: &str,
            _: u64,
            _: &'a ReadBudget,
        ) -> BoxFuture<'a, Result<Option<Box<dyn SectionRows + 'a>>>> {
            Box::pin(async { Ok(None) })
        }
        fn fetch<'a>(
            &'a self,
            store: &'a dyn ObjectStore,
            path: &'a Path,
            _: &'a ReadBudget,
            _: &'a FetchPolicy,
        ) -> BoxFuture<'a, Result<Bytes>> {
            Box::pin(async move {
                match store.get(path).await {
                    Ok(got) => Ok(got.bytes().await?),
                    Err(_) => Err(ItzmaError::InvalidQuery("fake gone")),
                }
            })
        }
        fn decode(&self, _: &str, bytes: &[u8], _: u64) -> Result<Box<dyn SectionValues>> {
            Ok(Box::new(FakeValues(bytes.to_vec())))
        }
        fn missing(&self) -> fn(&Path) -> ItzmaError {
            |_| ItzmaError::InvalidQuery("fake gone")
        }
        fn is_missing(&self) -> fn(&ItzmaError) -> bool {
            |e| matches!(e, ItzmaError::InvalidQuery(_))
        }
        fn differs(&self) -> &'static str {
            "fake differs"
        }
    }

    #[tokio::test]
    async fn a_section_nobody_names_is_written_read_and_required() {
        let sections: Sections = vec![Arc::new(Fake)];
        let mut layer = Layer::new();
        for (id, payload) in [("a", "x"), ("b", "y")] {
            layer.apply(WalOp::Upsert(Document {
                id: id.into(),
                vector: vec![1.0],
                attrs: None,
                sparse: None,
                payload: Some(Bytes::from(payload)),
                named: BTreeMap::new(),
            }));
        }
        let (data, sidecars) = encode_parts(
            &layer,
            1,
            2,
            &AttrSchema::free_form(),
            &BTreeMap::new(),
            &sections,
        )
        .unwrap();
        let store = InMemory::new();
        store
            .put(&super::super::segment_path("ns", "1-1"), data)
            .await
            .unwrap();
        let fake = sidecars.0.into_iter().next().expect("the fake wrote").1;
        let path = sections[0].path("ns", "1-1");
        store.put(&path, fake as PutPayload).await.unwrap();

        let budget = ReadBudget::new(1 << 20);
        let policy = FetchPolicy::local();
        let read = |required| {
            let wanted = wanted(&sections, |_| required);
            let (store, budget, policy) = (&store, &budget, &policy);
            async move { fetch(store, "ns", "1-1", 1, budget, policy, Lane::Query, &wanted).await }
        };
        let got = read(true).await.unwrap();
        assert_eq!(got.doc("b").unwrap().payload.as_deref(), Some(&b"y"[..]));
        store.delete(&path).await.unwrap();
        assert!(read(false).await.is_ok());
        assert!(matches!(read(true).await, Err(ItzmaError::InvalidQuery(_))));
    }
}
