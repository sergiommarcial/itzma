//! A reranking model written in Python: the core's `Reranker` over
//! a Python function, called on a blocking thread so a runtime worker never
//! waits for the GIL.

use std::str::FromStr;
use std::sync::Arc;

use futures::future::BoxFuture;
use itzma_core::{Feature, ItzmaError, QueryVector, RerankBatch, Reranker};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use pyo3_arrow::PyTable;

use crate::convert::layout::ArrowLayout;
use crate::error;

/// What `Namespace.search` takes beside the request: the Python function
/// (`itzma.rerank._handle`'s first item), the model's feature names, its
/// name and the attributes its spec asked for.
pub(crate) struct PyReranker {
    inner: Arc<Inner>,
}

/// The model's state, shared with the blocking task that calls it.
struct Inner {
    call: Py<PyAny>,
    features: Vec<Feature>,
    name: String,
    attrs: Vec<String>,
    layout: Arc<ArrowLayout>,
}

impl PyReranker {
    /// Read the `(call, features, name)` tuple Python built. A feature name
    /// the core does not know is `InvalidQuery`.
    pub(crate) fn of(
        handle: &Bound<'_, PyAny>,
        attrs: Vec<String>,
        layout: Arc<ArrowLayout>,
    ) -> PyResult<Self> {
        let (call, names, name): (Py<PyAny>, Vec<String>, String) = handle.extract()?;
        let features = names
            .iter()
            .map(|n| Feature::from_str(n))
            .collect::<Result<Vec<_>, _>>()
            .map_err(error::to_py)?;
        Ok(Self {
            inner: Arc::new(Inner {
                call,
                features,
                name,
                attrs,
                layout,
            }),
        })
    }
}

impl Inner {
    /// Call the model with the batch's parts, with the GIL held.
    fn score(&self, py: Python<'_>, batch: &RerankBatch) -> PyResult<Vec<f32>> {
        let matrix = &batch.features;
        let (rows, cols) = (matrix.rows(), matrix.columns().len());
        let mut values = Vec::with_capacity(rows * cols);
        let mut missing = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for column in 0..cols {
                let value = matrix.get(row, column);
                values.push(value.unwrap_or(f32::NAN));
                missing.push(value.is_none());
            }
        }
        let values = PyArray1::from_vec(py, values).reshape([rows, cols])?;
        let missing = PyArray1::from_vec(py, missing).reshape([rows, cols])?;
        let names: Vec<String> = matrix.columns().iter().map(ToString::to_string).collect();
        let sources = PyList::empty(py);
        for source in &batch.query.sources {
            sources.append(source_object(py, source)?)?;
        }
        let attrs = match &batch.attrs {
            Some(attrs) => {
                let table = self
                    .layout
                    .attr_batch(batch.ids.clone(), attrs.clone(), &self.attrs)
                    .map_err(error::itzma_error)?;
                let schema = table.schema();
                let table = PyTable::try_new(vec![table], schema)?;
                table.into_pyobject(py)?.into_any().unbind()
            }
            None => py.None(),
        };
        let payloads = match &batch.payloads {
            Some(payloads) => {
                let list = PyList::empty(py);
                for payload in payloads {
                    match payload {
                        Some(bytes) => list.append(PyBytes::new(py, bytes))?,
                        None => list.append(py.None())?,
                    }
                }
                list.into_any().unbind()
            }
            None => py.None(),
        };
        let q = &batch.query;
        let answer = self.call.call1(
            py,
            (
                sources,
                q.origin,
                q.now,
                q.text.as_deref(),
                batch.ids.clone(),
                names,
                values,
                missing,
                attrs,
                payloads,
            ),
        )?;
        let scores: PyReadonlyArray1<f32> = answer.extract(py)?;
        Ok(scores.as_array().to_vec())
    }
}

/// One request source's vector as the model sees it.
fn source_object<'py>(py: Python<'py>, source: &QueryVector) -> PyResult<Bound<'py, PyAny>> {
    match source {
        QueryVector::Dense(vector) => Ok(PyArray1::from_slice(py, vector).into_any()),
        QueryVector::Named { field, vector } => {
            let vector = PyArray1::from_slice(py, vector);
            Ok((field.as_str(), vector).into_pyobject(py)?.into_any())
        }
        QueryVector::Sparse(terms) => {
            let dict = PyDict::new(py);
            for &(term, weight) in terms {
                dict.set_item(term, weight)?;
            }
            Ok(dict.into_any())
        }
        _ => Ok(py.None().into_bound(py)),
    }
}

impl Reranker for PyReranker {
    fn rerank<'a>(&'a self, batch: &'a RerankBatch) -> BoxFuture<'a, itzma_core::Result<Vec<f32>>> {
        let inner = self.inner.clone();
        let batch = batch.clone();
        Box::pin(async move {
            let name = inner.name.clone();
            let outcome = tokio::task::spawn_blocking(move || {
                Python::attach(|py| inner.score(py, &batch).map_err(|e| e.to_string()))
            })
            .await
            .map_err(|_| ItzmaError::RerankFailed(format!("{name} did not finish")))?;
            outcome.map_err(|e| ItzmaError::RerankFailed(format!("{name} raised {e}")))
        })
    }

    fn features(&self) -> &[Feature] {
        &self.inner.features
    }

    fn name(&self) -> &str {
        &self.inner.name
    }
}
