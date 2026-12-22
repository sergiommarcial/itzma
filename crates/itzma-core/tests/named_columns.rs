//! Named vector fields through the columnar ingest path: `upsert_columns` and `upsert_stream` write the same bytes, and
//! refuse the same input, as `upsert` of the same documents.

mod common;

use std::sync::Arc;

use futures::TryStreamExt;
use futures::stream::{self, StreamExt};
use itzma_core::{
    CompactionOptions, DocColumns, Document, ItzmaError, Metric, NamedColumn, NamedSource,
    Namespace, Schema, SearchRequest, SourceSpec, StreamOptions, VectorField,
};
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};

const DIM: usize = 3;
const ROWS: usize = 40;

fn schema() -> Schema {
    Schema::new(DIM, Metric::L2)
        .with_vector_field("title", VectorField::new(2, Metric::Cosine))
        .with_vector_field("body", VectorField::new(4, Metric::L2))
}

/// Every third row has no `title`, every fifth none of `body`.
fn documents(from: usize, to: usize) -> Vec<Document> {
    (from..to)
        .map(|n| {
            let mut named = std::collections::BTreeMap::new();
            if n % 3 != 0 {
                named.insert("title".to_owned(), vec![n as f32 + 1.0, 0.5]);
            }
            if n % 5 != 0 {
                named.insert("body".to_owned(), vec![n as f32, 1.0, (n % 7) as f32, 0.25]);
            }
            Document {
                id: format!("d{n:03}"),
                vector: vec![n as f32, 1.0, 0.0],
                attrs: None,
                sparse: None,
                payload: None,
                named,
            }
        })
        .collect()
}

/// The columns of `docs`, built without going through `Document`.
fn columns(docs: &[Document]) -> DocColumns {
    columns_of(docs, &[("title", 2), ("body", 4)])
}

/// [`columns`] with only some of the fields as columns: the rows' other
/// vectors are not in the batch.
fn columns_of(docs: &[Document], fields: &[(&str, usize)]) -> DocColumns {
    let mut ids = Vec::new();
    let mut offsets = vec![0u32];
    let mut vectors = Vec::new();
    for doc in docs {
        ids.extend_from_slice(doc.id.as_bytes());
        offsets.push(ids.len() as u32);
        vectors.extend_from_slice(&doc.vector);
    }
    let mut cols = DocColumns::new(ids, offsets, vectors, DIM).unwrap();
    for &(field, dim) in fields {
        let valid: Vec<bool> = docs.iter().map(|d| d.named.contains_key(field)).collect();
        let values: Vec<f32> = docs
            .iter()
            .filter_map(|d| d.named.get(field))
            .flatten()
            .copied()
            .collect();
        cols = cols
            .with_named(NamedColumn::new(field, dim, valid, values).unwrap())
            .unwrap();
    }
    cols
}

async fn wal_objects(store: &Arc<dyn ObjectStore>) -> Vec<Vec<u8>> {
    let prefix = Path::from("docs/wal");
    let mut metas: Vec<_> = store.list(Some(&prefix)).try_collect().await.unwrap();
    metas.sort_by(|a, b| a.location.cmp(&b.location));
    let mut out = Vec::new();
    for meta in metas {
        out.push(
            store
                .get(&meta.location)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap()
                .to_vec(),
        );
    }
    out
}

fn named_request(field: &str, vector: Vec<f32>) -> SearchRequest {
    let mut request = SearchRequest::dense(vec![0.0; DIM], 10);
    request.sources[0] = SourceSpec::Named(NamedSource::new(field, vector));
    request
}

#[tokio::test]
async fn a_columnar_batch_writes_the_bytes_an_upsert_of_the_same_documents_writes() {
    let docs = documents(0, ROWS);
    let by_rows: Arc<dyn ObjectStore> = common::memory();
    let ns = Namespace::create(by_rows.clone(), "docs", schema())
        .await
        .unwrap();
    ns.upsert(docs.clone()).await.unwrap();
    let by_columns: Arc<dyn ObjectStore> = common::memory();
    let ns = Namespace::create(by_columns.clone(), "docs", schema())
        .await
        .unwrap();
    ns.upsert_columns(&columns(&docs)).await.unwrap();
    assert_eq!(
        wal_objects(&by_columns).await,
        wal_objects(&by_rows).await,
        "the WAL objects differ"
    );
}

#[tokio::test]
async fn a_stream_of_columns_answers_a_named_search_as_upserts_do() {
    let docs = documents(0, ROWS);
    let by_rows = Namespace::create(common::memory(), "docs", schema())
        .await
        .unwrap();
    let streamed = Namespace::create(common::memory(), "docs", schema())
        .await
        .unwrap();
    // Batches that split the fields differently, and a tiny target so the
    // chunker cuts inside them: a batch lacking a field is rows without it.
    // The middle batches carry one field each: the others are rows without it.
    let only = |range: std::ops::Range<usize>, field: &str, dim: usize| {
        let mut part = docs[range].to_vec();
        for doc in &mut part {
            doc.named.retain(|name, _| name == field);
        }
        columns_of(&part, &[(field, dim)])
    };
    let batches = vec![
        Ok(columns(&docs[..7])),
        Ok(only(7..19, "title", 2)),
        Ok(only(19..30, "body", 4)),
        Ok(columns(&docs[30..])),
    ];
    // What the one-field batches leave out is not in the model either.
    let mut docs = docs;
    for doc in &mut docs[7..19] {
        doc.named.retain(|name, _| name == "title");
    }
    for doc in &mut docs[19..30] {
        doc.named.retain(|name, _| name == "body");
    }
    by_rows.upsert(docs.clone()).await.unwrap();
    let report = streamed
        .upsert_stream(
            stream::iter(batches).boxed(),
            &StreamOptions::default().target_bytes(256),
        )
        .await
        .unwrap();
    assert_eq!(report.rows, ROWS as u64);
    assert!(report.objects > 1, "{report:?}");
    for ns in [&by_rows, &streamed] {
        ns.compact(&CompactionOptions::default()).await.unwrap();
    }
    for (field, query) in [
        ("title", vec![3.0, 0.5]),
        ("body", vec![9.0, 1.0, 2.0, 0.25]),
    ] {
        let want = by_rows
            .search(&named_request(field, query.clone()))
            .await
            .unwrap();
        let got = streamed.search(&named_request(field, query)).await.unwrap();
        assert!(!want.hits.is_empty(), "{field}");
        let key = |r: &itzma_core::SearchResponse| -> Vec<(String, Option<u32>)> {
            r.hits
                .iter()
                .map(|h| (h.id.clone(), h.score.map(f32::to_bits)))
                .collect()
        };
        assert_eq!(key(&got), key(&want), "{field}");
    }
}

#[tokio::test]
async fn bad_named_columns_get_the_error_upsert_gives() {
    let store = common::memory();
    let ns = Namespace::create(store.clone(), "docs", schema())
        .await
        .unwrap();
    let cols = |field: &str, dim: usize, values: Vec<f32>| {
        let rows = values.len() / dim;
        let mut ids = Vec::new();
        let mut offsets = vec![0u32];
        for n in 0..rows {
            ids.extend_from_slice(format!("x{n}").as_bytes());
            offsets.push(ids.len() as u32);
        }
        DocColumns::new(ids, offsets, vec![0.0; rows * DIM], DIM)
            .unwrap()
            .with_named(NamedColumn::new(field, dim, vec![true; rows], values).unwrap())
            .unwrap()
    };
    let unknown = ns.upsert_columns(&cols("nope", 2, vec![1.0, 0.0])).await;
    assert!(
        matches!(unknown, Err(ItzmaError::InvalidVector(_))),
        "{unknown:?}"
    );
    let wrong_dim = ns
        .upsert_columns(&cols("title", 3, vec![1.0, 0.0, 0.0]))
        .await;
    assert!(
        matches!(wrong_dim, Err(ItzmaError::DimensionMismatch { .. })),
        "{wrong_dim:?}"
    );
    let nan = ns
        .upsert_columns(&cols("title", 2, vec![f32::NAN, 0.0]))
        .await;
    assert!(matches!(nan, Err(ItzmaError::InvalidVector(_))), "{nan:?}");
    let zero = ns.upsert_columns(&cols("title", 2, vec![0.0, 0.0])).await;
    assert!(
        matches!(zero, Err(ItzmaError::InvalidVector(_))),
        "{zero:?}"
    );
    assert_eq!(wal_objects(&store).await.len(), 0, "a refused batch wrote");
}
