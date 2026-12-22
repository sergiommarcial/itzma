//! A `Batch`: documents converted while the GIL is held, written later.

use std::sync::Mutex;

use bytes::Bytes;
use itzma_core::Document;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList};

use crate::convert::{json, vectors};
use crate::error;

#[pyclass(frozen, name = "Batch", module = "itzma._itzma")]
pub(crate) struct PyBatch {
    docs: Mutex<Option<Vec<Document>>>,
    len: usize,
}

impl PyBatch {
    pub(crate) fn from_docs(docs: Vec<Document>) -> Self {
        let len = docs.len();
        Self {
            docs: Mutex::new(Some(docs)),
            len,
        }
    }

    /// The documents, once. A batch is consumed by the write that takes it.
    pub(crate) fn take(&self) -> PyResult<Vec<Document>> {
        let mut docs = self
            .docs
            .lock()
            .map_err(|_| error::itzma_error("batch lock poisoned".into()))?;
        docs.take()
            .ok_or_else(|| error::itzma_error("this batch was already written".into()))
    }
}

#[pymethods]
impl PyBatch {
    fn __len__(&self) -> usize {
        self.len
    }
}

const ROW_KEYS: [&str; 6] = ["id", "vector", "attrs", "sparse", "payload", "named"];

/// A payload: `bytes` or `bytearray`, copied once; `None` is none.
fn optional_payload(value: Option<Bound<'_, PyAny>>) -> PyResult<Option<Bytes>> {
    let Some(v) = value.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Ok(bytes) = v.cast::<PyBytes>() {
        return Ok(Some(Bytes::copy_from_slice(bytes.as_bytes())));
    }
    if let Ok(array) = v.cast::<PyByteArray>() {
        return Ok(Some(Bytes::from(array.to_vec())));
    }
    Err(error::input(
        "payload must be bytes or bytearray (or None)".into(),
    ))
}

fn optional_attrs(value: Option<Bound<'_, PyAny>>) -> PyResult<Option<serde_json::Value>> {
    match value {
        Some(v) if !v.is_none() => Ok(Some(json::to_json(&v)?)),
        _ => Ok(None),
    }
}

fn optional_sparse(value: Option<Bound<'_, PyAny>>) -> PyResult<Option<Vec<(u32, f32)>>> {
    match value {
        Some(v) if !v.is_none() => Ok(Some(vectors::sparse(&v)?)),
        _ => Ok(None),
    }
}

/// A row's named vectors: a dict of field name to vector.
fn optional_named(
    value: Option<Bound<'_, PyAny>>,
) -> PyResult<std::collections::BTreeMap<String, Vec<f32>>> {
    let Some(v) = value.filter(|v| !v.is_none()) else {
        return Ok(Default::default());
    };
    let dict = v
        .cast::<PyDict>()
        .map_err(|_| error::input("named must be a dict of field name to vector".into()))?;
    let mut out = std::collections::BTreeMap::new();
    for (name, vector) in dict.iter() {
        let name: String = name
            .extract()
            .map_err(|_| error::input("a named vector's field name must be a string".into()))?;
        out.insert(name, vectors::vector(&vector)?);
    }
    Ok(out)
}

/// Documents from a list of dicts with `id`, `vector`, optional `attrs`,
/// `sparse`, `payload` and `named`.
#[pyfunction]
pub(crate) fn batch_from_rows(rows: &Bound<'_, PyList>) -> PyResult<PyBatch> {
    let mut docs = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let row = row
            .cast::<PyDict>()
            .map_err(|_| error::input(format!("row {i}: expected a dict with id and vector")))?;
        for key in row.keys() {
            let key: String = key.extract()?;
            if !ROW_KEYS.contains(&key.as_str()) {
                return Err(error::input(format!(
                    "row {i}: unknown key {key:?}; a row has id, vector, attrs, sparse, payload and named"
                )));
            }
        }
        let id: String = row
            .get_item("id")?
            .ok_or_else(|| error::input(format!("row {i}: no id")))?
            .extract()
            .map_err(|_| error::input(format!("row {i}: id must be a string")))?;
        let vector = vectors::vector(
            &row.get_item("vector")?
                .ok_or_else(|| error::input(format!("row {i}: no vector")))?,
        )?;
        let attrs = optional_attrs(row.get_item("attrs")?)?;
        let sparse = optional_sparse(row.get_item("sparse")?)?;
        let payload = optional_payload(row.get_item("payload")?)?;
        let named = optional_named(row.get_item("named")?)?;
        docs.push(Document {
            id,
            vector,
            attrs,
            sparse,
            payload,
            named,
        });
    }
    Ok(PyBatch::from_docs(docs))
}

/// Documents from columns: ids, a 2-D float32 matrix, and optional lists of
/// attribute dicts, sparse vectors and payloads of the same length.
#[pyfunction]
#[pyo3(signature = (ids, vectors, attrs=None, sparse=None, payloads=None))]
pub(crate) fn batch_from_columns(
    ids: Vec<String>,
    vectors: &Bound<'_, PyAny>,
    attrs: Option<&Bound<'_, PyList>>,
    sparse: Option<&Bound<'_, PyList>>,
    payloads: Option<&Bound<'_, PyList>>,
) -> PyResult<PyBatch> {
    let rows = vectors::matrix(vectors)?;
    let n = ids.len();
    let same = |what: &str, len: usize| {
        if len == n {
            Ok(())
        } else {
            Err(error::input(format!("{n} ids but {len} {what}")))
        }
    };
    same("vectors", rows.len())?;
    if let Some(a) = attrs {
        same("attrs", a.len())?;
    }
    if let Some(s) = sparse {
        same("sparse vectors", s.len())?;
    }
    if let Some(p) = payloads {
        same("payloads", p.len())?;
    }
    let mut docs = Vec::with_capacity(n);
    for (i, (id, vector)) in ids.into_iter().zip(rows).enumerate() {
        let doc_attrs = attrs.map(|a| a.get_item(i)).transpose()?;
        let doc_sparse = sparse.map(|s| s.get_item(i)).transpose()?;
        let doc_payload = payloads.map(|p| p.get_item(i)).transpose()?;
        docs.push(Document {
            id,
            vector,
            attrs: optional_attrs(doc_attrs)?,
            sparse: optional_sparse(doc_sparse)?,
            payload: optional_payload(doc_payload)?,
            named: Default::default(),
        });
    }
    Ok(PyBatch::from_docs(docs))
}
