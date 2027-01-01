//! Writes from Python.

use super::*;

/// An upsert gathered while the GIL is held, run after it is released:
/// documents from rows or numpy go through the split loop, an Arrow stream
/// through `upsert_stream`.
pub(super) struct Upsert {
    pub(super) ns: Arc<Namespace>,
    pub(super) input: UpsertInput,
    pub(super) key: Option<WriteKey>,
    pub(super) options: StreamOptions,
}

pub(super) enum UpsertInput {
    Documents(Vec<itzma_core::Document>),
    Arrow(Box<dyn arrow_array::RecordBatchReader + Send>),
}

impl Upsert {
    pub(super) async fn run(self) -> PyResult<u64> {
        match self.input {
            UpsertInput::Documents(docs) => write::write(self.ns, Op::Upsert(docs), self.key).await,
            UpsertInput::Arrow(reader) => {
                write::write_stream(self.ns, reader, self.key, self.options).await
            }
        }
    }
}
