//! The `Namespace` class. Every operation has a blocking form and an
//! `_async` form that returns an awaitable; both run the same core future.

mod open;
mod search;
mod upkeep;
mod writing;

use open::*;
use search::*;
use upkeep::*;
use writing::*;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use itzma_core::scan::ScanOptions;
use itzma_core::{
    CacheOptions, CacheStore, DEFAULT_RAM_MAX_BYTES, FetchPolicy, Namespace, NvmeOptions, Schema,
};
use object_store::ObjectStore;
use pyo3::prelude::*;

use std::future::Future;
use std::time::Duration;

use itzma_core::{
    CompactionOptions, FilterOptions, GcOptions, GetOptions, IndexAttrsOptions, IndexOptions,
    IndexSparseOptions, MaintenanceOptions, QueryOptions, SearchRequest, SparseQueryOptions,
    StreamOptions, WriteKey,
};

use crate::convert::arrow::PyArrowStream;
use crate::convert::docs::PyBatch;
use crate::convert::layout::ArrowLayout;
use crate::convert::vectors;
use crate::rerank::PyReranker;
use crate::results::{PyHits, PyRows};
use crate::scan::{PyScanReader, ScanDriver};
use crate::store::PyStore;
use crate::write::{self, Op};
use crate::{error, maintainer, options, predicate, reports, runtime, schema};

#[pyclass(frozen, name = "Namespace", module = "itzma._itzma")]
pub(crate) struct PyNamespace {
    pub(crate) inner: Arc<Namespace>,
    pub(crate) layout: Arc<ArrowLayout>,
    pid: u32,
}

impl PyNamespace {
    fn new(inner: Namespace) -> Self {
        let layout = Arc::new(ArrowLayout::new(inner.schema()));
        Self {
            inner: Arc::new(inner),
            layout,
            pid: std::process::id(),
        }
    }

    /// The core handle, refused in a process other than the one that opened it.
    pub(crate) fn handle(&self) -> PyResult<Arc<Namespace>> {
        match runtime::fork_error(self.pid, std::process::id()) {
            Some(message) => Err(error::itzma_error(message)),
            None => Ok(self.inner.clone()),
        }
    }

    /// Give the request's rerank spec its model : a handle has no
    /// JSON form, so the request carries the data and this attaches the
    /// Python function. A spec with no model is refused by the core.
    fn with_reranker(
        &self,
        mut request: SearchRequest,
        reranker: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<SearchRequest> {
        let Some(handle) = reranker else {
            return Ok(request);
        };
        let spec = request.rerank.take().ok_or_else(|| {
            error::input("search: a reranker was given with no rerank spec".into())
        })?;
        let model = PyReranker::of(handle, spec.attrs.clone(), self.layout.clone())?;
        request.rerank = Some(spec.model(Arc::new(model)));
        Ok(request)
    }

    /// The requests of a batch, each in the core's serde form, with the model
    /// handle of each member that reranks (`rerankers` runs beside `requests`).
    /// A member that does not parse, or whose model the core refuses, is that
    /// slot's error, not the batch's.
    fn parse_batch(
        &self,
        py: Python<'_>,
        requests: &[String],
        rerankers: Option<Vec<Option<Bound<'_, PyAny>>>>,
        graphs: Option<Vec<Option<GraphHandles<'_>>>>,
    ) -> PyResult<Vec<Parsed>> {
        let rerankers = rerankers.unwrap_or_else(|| requests.iter().map(|_| None).collect());
        let graphs = graphs.unwrap_or_else(|| requests.iter().map(|_| None).collect());
        if rerankers.len() != requests.len() || graphs.len() != requests.len() {
            return Err(error::input(
                "search_batch: one reranker and one graph slot per request".into(),
            ));
        }
        Ok(requests
            .iter()
            .zip(&rerankers)
            .zip(&graphs)
            .map(|((request, reranker), graph)| {
                let mut request = parse_search(request)
                    .map_err(|e| ("InvalidInput".to_string(), e.value(py).to_string()))?;
                if let Some((edges, entities)) = graph {
                    attach_graph(&mut request, edges, entities.as_ref())
                        .map_err(|e| ("InvalidInput".to_string(), e.value(py).to_string()))?;
                }
                self.with_reranker(request, reranker.as_ref()).map_err(|e| {
                    let kind = e
                        .get_type(py)
                        .name()
                        .map_or_else(|_| "ItzmaError".to_string(), |name| name.to_string());
                    (kind, e.value(py).to_string())
                })
            })
            .collect())
    }

    /// What `scan` needs, gathered while the GIL is held.
    fn scan_of(
        &self,
        options: &str,
        columns: Option<Vec<String>>,
    ) -> PyResult<(Arc<Namespace>, ScanOptions)> {
        let ns = self.handle()?;
        let mut o: ScanOptions = options::merge(options).map_err(error::input)?;
        o.columns = self
            .layout
            .columns(columns.as_deref())
            .map_err(error::invalid_query)?;
        Ok((ns, o))
    }

    /// Run a maintenance-style call to completion; the report comes back as JSON.
    fn report<Fut>(
        &self,
        py: Python<'_>,
        call: impl FnOnce(Arc<Namespace>) -> Fut,
    ) -> PyResult<String>
    where
        Fut: Future<Output = PyResult<String>> + Send,
    {
        let ns = self.handle()?;
        runtime::block_on(py, call(ns))
    }

    /// The awaitable form of `report`.
    fn report_async<'py, Fut>(
        &self,
        py: Python<'py>,
        call: impl FnOnce(Arc<Namespace>) -> Fut,
    ) -> PyResult<Bound<'py, PyAny>>
    where
        Fut: Future<Output = PyResult<String>> + Send + 'static,
    {
        let ns = self.handle()?;
        runtime::spawn(py, call(ns))
    }
}

impl PyNamespace {
    fn upsert_of(
        &self,
        batch: &Bound<'_, PyAny>,
        key: Option<String>,
        retry_from: Option<u64>,
        target_bytes: Option<usize>,
        depth: Option<usize>,
    ) -> PyResult<Upsert> {
        let input = if let Ok(batch) = batch.cast::<PyBatch>() {
            UpsertInput::Documents(batch.get().take()?)
        } else if let Ok(stream) = batch.cast::<PyArrowStream>() {
            UpsertInput::Arrow(stream.get().take()?)
        } else {
            return Err(error::input(
                "upsert takes a Batch or an ArrowStream".into(),
            ));
        };
        let mut options = StreamOptions::default();
        if let Some(bytes) = target_bytes {
            options = options.target_bytes(bytes);
        }
        if let Some(depth) = depth {
            options = options.depth(depth);
        }
        // Checked for every input, so a bad value is never silently ignored
        // on a write that happens not to stream.
        options.validate().map_err(error::to_py)?;
        Ok(Upsert {
            ns: self.handle()?,
            input,
            key: write::write_key(key, retry_from)?,
            options,
        })
    }
}

#[pymethods]
impl PyNamespace {
    #[pyo3(signature = (options, columns, parallel, read_ahead))]
    fn scan(
        &self,
        py: Python<'_>,
        options: &str,
        columns: Option<Vec<String>>,
        parallel: usize,
        read_ahead: usize,
    ) -> PyResult<PyScanReader> {
        let (ns, o) = self.scan_of(options, columns)?;
        runtime::block_on(
            py,
            scan_call(ns, self.layout.clone(), o, parallel, read_ahead),
        )
    }

    #[pyo3(signature = (options, columns, parallel, read_ahead))]
    fn scan_async<'py>(
        &self,
        py: Python<'py>,
        options: &str,
        columns: Option<Vec<String>>,
        parallel: usize,
        read_ahead: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (ns, o) = self.scan_of(options, columns)?;
        runtime::spawn(
            py,
            scan_call(ns, self.layout.clone(), o, parallel, read_ahead),
        )
    }

    #[staticmethod]
    #[pyo3(signature = (store, id, dim, metric, attrs, *, indexed=Vec::new(), read_budget=None,
                        cache_ram_bytes=None, cache_nvme_dir=None, cache_nvme_bytes=None,
                        fetch_min_gap=None, fetch_max_gap=None, fetch_gap_divisor=None,
                        fetch_split_above=None, fetch_part_size=None, fetch_align=None,
                        staleness_secs=None, chunks=None, vector_fields=None))]
    #[allow(clippy::too_many_arguments)]
    fn create(
        py: Python<'_>,
        store: &PyStore,
        id: String,
        dim: usize,
        metric: &str,
        attrs: BTreeMap<String, String>,
        indexed: Vec<String>,
        read_budget: Option<u64>,
        cache_ram_bytes: Option<u64>,
        cache_nvme_dir: Option<PathBuf>,
        cache_nvme_bytes: Option<u64>,
        fetch_min_gap: Option<u64>,
        fetch_max_gap: Option<u64>,
        fetch_gap_divisor: Option<u64>,
        fetch_split_above: Option<u64>,
        fetch_part_size: Option<u64>,
        fetch_align: Option<u64>,
        staleness_secs: Option<f64>,
        chunks: Option<String>,
        vector_fields: Option<String>,
    ) -> PyResult<Self> {
        let schema = schema::from_args(dim, metric, &attrs, &indexed, chunks.as_deref())
            .and_then(|schema| schema::with_vector_fields(schema, vector_fields.as_deref()))
            .map_err(error::input)?;
        let settings = Settings {
            read_budget,
            cache_ram_bytes,
            cache_nvme_dir,
            cache_nvme_bytes,
            fetch_min_gap,
            fetch_max_gap,
            fetch_gap_divisor,
            fetch_split_above,
            fetch_part_size,
            fetch_align,
            staleness_secs,
        };
        let open = opening(store, id, Some(schema), settings)?;
        runtime::block_on(py, open.run())
    }

    #[staticmethod]
    #[pyo3(signature = (store, id, dim, metric, attrs, *, indexed=Vec::new(), read_budget=None,
                        cache_ram_bytes=None, cache_nvme_dir=None, cache_nvme_bytes=None,
                        fetch_min_gap=None, fetch_max_gap=None, fetch_gap_divisor=None,
                        fetch_split_above=None, fetch_part_size=None, fetch_align=None,
                        staleness_secs=None, chunks=None, vector_fields=None))]
    #[allow(clippy::too_many_arguments)]
    fn create_async<'py>(
        py: Python<'py>,
        store: &PyStore,
        id: String,
        dim: usize,
        metric: &str,
        attrs: BTreeMap<String, String>,
        indexed: Vec<String>,
        read_budget: Option<u64>,
        cache_ram_bytes: Option<u64>,
        cache_nvme_dir: Option<PathBuf>,
        cache_nvme_bytes: Option<u64>,
        fetch_min_gap: Option<u64>,
        fetch_max_gap: Option<u64>,
        fetch_gap_divisor: Option<u64>,
        fetch_split_above: Option<u64>,
        fetch_part_size: Option<u64>,
        fetch_align: Option<u64>,
        staleness_secs: Option<f64>,
        chunks: Option<String>,
        vector_fields: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let schema = schema::from_args(dim, metric, &attrs, &indexed, chunks.as_deref())
            .and_then(|schema| schema::with_vector_fields(schema, vector_fields.as_deref()))
            .map_err(error::input)?;
        let settings = Settings {
            read_budget,
            cache_ram_bytes,
            cache_nvme_dir,
            cache_nvme_bytes,
            fetch_min_gap,
            fetch_max_gap,
            fetch_gap_divisor,
            fetch_split_above,
            fetch_part_size,
            fetch_align,
            staleness_secs,
        };
        let open = opening(store, id, Some(schema), settings)?;
        runtime::spawn(py, open.run())
    }

    #[staticmethod]
    #[pyo3(signature = (store, id, *, read_budget=None,
                        cache_ram_bytes=None, cache_nvme_dir=None, cache_nvme_bytes=None,
                        fetch_min_gap=None, fetch_max_gap=None, fetch_gap_divisor=None,
                        fetch_split_above=None, fetch_part_size=None, fetch_align=None,
                        staleness_secs=None))]
    #[allow(clippy::too_many_arguments)]
    fn open(
        py: Python<'_>,
        store: &PyStore,
        id: String,
        read_budget: Option<u64>,
        cache_ram_bytes: Option<u64>,
        cache_nvme_dir: Option<PathBuf>,
        cache_nvme_bytes: Option<u64>,
        fetch_min_gap: Option<u64>,
        fetch_max_gap: Option<u64>,
        fetch_gap_divisor: Option<u64>,
        fetch_split_above: Option<u64>,
        fetch_part_size: Option<u64>,
        fetch_align: Option<u64>,
        staleness_secs: Option<f64>,
    ) -> PyResult<Self> {
        let settings = Settings {
            read_budget,
            cache_ram_bytes,
            cache_nvme_dir,
            cache_nvme_bytes,
            fetch_min_gap,
            fetch_max_gap,
            fetch_gap_divisor,
            fetch_split_above,
            fetch_part_size,
            fetch_align,
            staleness_secs,
        };
        let open = opening(store, id, None, settings)?;
        runtime::block_on(py, open.run())
    }

    #[staticmethod]
    #[pyo3(signature = (store, id, *, read_budget=None,
                        cache_ram_bytes=None, cache_nvme_dir=None, cache_nvme_bytes=None,
                        fetch_min_gap=None, fetch_max_gap=None, fetch_gap_divisor=None,
                        fetch_split_above=None, fetch_part_size=None, fetch_align=None,
                        staleness_secs=None))]
    #[allow(clippy::too_many_arguments)]
    fn open_async<'py>(
        py: Python<'py>,
        store: &PyStore,
        id: String,
        read_budget: Option<u64>,
        cache_ram_bytes: Option<u64>,
        cache_nvme_dir: Option<PathBuf>,
        cache_nvme_bytes: Option<u64>,
        fetch_min_gap: Option<u64>,
        fetch_max_gap: Option<u64>,
        fetch_gap_divisor: Option<u64>,
        fetch_split_above: Option<u64>,
        fetch_part_size: Option<u64>,
        fetch_align: Option<u64>,
        staleness_secs: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let settings = Settings {
            read_budget,
            cache_ram_bytes,
            cache_nvme_dir,
            cache_nvme_bytes,
            fetch_min_gap,
            fetch_max_gap,
            fetch_gap_divisor,
            fetch_split_above,
            fetch_part_size,
            fetch_align,
            staleness_secs,
        };
        let open = opening(store, id, None, settings)?;
        runtime::spawn(py, open.run())
    }

    #[getter]
    fn id(&self) -> String {
        self.inner.id().to_string()
    }

    fn schema_json(&self) -> PyResult<String> {
        Ok(schema::to_json(self.handle()?.schema()))
    }

    #[pyo3(signature = (batch, *, key=None, retry_from=None, target_bytes=None, depth=None))]
    fn upsert(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        key: Option<String>,
        retry_from: Option<u64>,
        target_bytes: Option<usize>,
        depth: Option<usize>,
    ) -> PyResult<u64> {
        let upsert = self.upsert_of(batch, key, retry_from, target_bytes, depth)?;
        runtime::block_on(py, upsert.run())
    }

    #[pyo3(signature = (batch, *, key=None, retry_from=None, target_bytes=None, depth=None))]
    fn upsert_async<'py>(
        &self,
        py: Python<'py>,
        batch: &Bound<'py, PyAny>,
        key: Option<String>,
        retry_from: Option<u64>,
        target_bytes: Option<usize>,
        depth: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let upsert = self.upsert_of(batch, key, retry_from, target_bytes, depth)?;
        runtime::spawn(py, upsert.run())
    }

    #[pyo3(signature = (ids, *, key=None, retry_from=None))]
    fn delete(
        &self,
        py: Python<'_>,
        ids: Vec<String>,
        key: Option<String>,
        retry_from: Option<u64>,
    ) -> PyResult<u64> {
        let (ns, key) = (self.handle()?, write::write_key(key, retry_from)?);
        runtime::block_on(py, write::write(ns, Op::Delete(ids), key))
    }

    #[pyo3(signature = (ids, *, key=None, retry_from=None))]
    fn delete_async<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        key: Option<String>,
        retry_from: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (ns, key) = (self.handle()?, write::write_key(key, retry_from)?);
        runtime::spawn(py, write::write(ns, Op::Delete(ids), key))
    }

    fn query(
        &self,
        py: Python<'_>,
        vector: &Bound<'_, PyAny>,
        top_k: usize,
        options: &str,
    ) -> PyResult<PyHits> {
        let (ns, vector) = (self.handle()?, vectors::vector(vector)?);
        let options: QueryOptions = options::merge(options).map_err(error::input)?;
        runtime::block_on(
            py,
            query_call(ns, vector, top_k, options, self.layout.clone()),
        )
    }

    fn query_async<'py>(
        &self,
        py: Python<'py>,
        vector: &Bound<'_, PyAny>,
        top_k: usize,
        options: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (ns, vector) = (self.handle()?, vectors::vector(vector)?);
        let options: QueryOptions = options::merge(options).map_err(error::input)?;
        runtime::spawn(
            py,
            query_call(ns, vector, top_k, options, self.layout.clone()),
        )
    }

    fn query_sparse(
        &self,
        py: Python<'_>,
        terms: &Bound<'_, PyAny>,
        top_k: usize,
        options: &str,
    ) -> PyResult<PyHits> {
        let (ns, terms) = (self.handle()?, vectors::sparse(terms)?);
        let options: SparseQueryOptions = options::merge(options).map_err(error::input)?;
        runtime::block_on(
            py,
            query_sparse_call(ns, terms, top_k, options, self.layout.clone()),
        )
    }

    fn query_sparse_async<'py>(
        &self,
        py: Python<'py>,
        terms: &Bound<'_, PyAny>,
        top_k: usize,
        options: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (ns, terms) = (self.handle()?, vectors::sparse(terms)?);
        let options: SparseQueryOptions = options::merge(options).map_err(error::input)?;
        runtime::spawn(
            py,
            query_sparse_call(ns, terms, top_k, options, self.layout.clone()),
        )
    }

    fn get(&self, py: Python<'_>, ids: Vec<String>, options: &str) -> PyResult<String> {
        let o: GetOptions = options::merge(options).map_err(error::input)?;
        self.report(py, |ns| get_call(ns, ids, o))
    }

    fn get_async<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        options: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let o: GetOptions = options::merge(options).map_err(error::input)?;
        self.report_async(py, |ns| get_call(ns, ids, o))
    }

    fn lookup(
        &self,
        py: Python<'_>,
        field: String,
        values: Vec<String>,
        options: &str,
    ) -> PyResult<String> {
        let o: GetOptions = options::merge(options).map_err(error::input)?;
        self.report(py, |ns| lookup_call(ns, field, values, o))
    }

    fn lookup_async<'py>(
        &self,
        py: Python<'py>,
        field: String,
        values: Vec<String>,
        options: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let o: GetOptions = options::merge(options).map_err(error::input)?;
        self.report_async(py, |ns| lookup_call(ns, field, values, o))
    }

    #[pyo3(signature = (request, parents=None, reranker=None, graph=None))]
    fn search(
        &self,
        py: Python<'_>,
        request: &str,
        parents: Option<&Bound<'_, PyNamespace>>,
        reranker: Option<&Bound<'_, PyAny>>,
        graph: Option<GraphHandles<'_>>,
    ) -> PyResult<String> {
        let ns = self.handle()?;
        let request = parse_search_with(request, parents, graph)?;
        let request = self.with_reranker(request, reranker)?;
        runtime::block_on(py, search_call(ns, request))
    }

    #[pyo3(signature = (request, parents=None, reranker=None, graph=None))]
    fn search_async<'py>(
        &self,
        py: Python<'py>,
        request: &str,
        parents: Option<&Bound<'py, PyNamespace>>,
        reranker: Option<&Bound<'py, PyAny>>,
        graph: Option<GraphHandles<'py>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ns = self.handle()?;
        let request = parse_search_with(request, parents, graph)?;
        let request = self.with_reranker(request, reranker)?;
        runtime::spawn(py, search_call(ns, request))
    }

    #[pyo3(signature = (requests, rerankers=None, graphs=None))]
    fn search_batch(
        &self,
        py: Python<'_>,
        requests: Vec<String>,
        rerankers: Option<Vec<Option<Bound<'_, PyAny>>>>,
        graphs: Option<Vec<Option<GraphHandles<'_>>>>,
    ) -> PyResult<String> {
        let parsed = self.parse_batch(py, &requests, rerankers, graphs)?;
        self.report(py, |ns| batch_call(ns, parsed))
    }

    #[pyo3(signature = (requests, rerankers=None, graphs=None))]
    fn search_batch_async<'py>(
        &self,
        py: Python<'py>,
        requests: Vec<String>,
        rerankers: Option<Vec<Option<Bound<'py, PyAny>>>>,
        graphs: Option<Vec<Option<GraphHandles<'py>>>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let parsed = self.parse_batch(py, &requests, rerankers, graphs)?;
        self.report_async(py, |ns| batch_call(ns, parsed))
    }

    fn filter(&self, py: Python<'_>, predicate: &str, options: &str) -> PyResult<PyRows> {
        let ns = self.handle()?;
        let predicate = predicate::parse(predicate).map_err(error::input)?;
        let options: FilterOptions = options::merge(options).map_err(error::input)?;
        runtime::block_on(py, filter_call(ns, predicate, options, self.layout.clone()))
    }

    fn filter_async<'py>(
        &self,
        py: Python<'py>,
        predicate: &str,
        options: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ns = self.handle()?;
        let predicate = predicate::parse(predicate).map_err(error::input)?;
        let options: FilterOptions = options::merge(options).map_err(error::input)?;
        runtime::spawn(py, filter_call(ns, predicate, options, self.layout.clone()))
    }

    fn index(&self, py: Python<'_>, options: &str) -> PyResult<String> {
        let o: IndexOptions = options::merge(options).map_err(error::input)?;
        self.report(py, |ns| index_call(ns, o))
    }

    fn index_async<'py>(&self, py: Python<'py>, options: &str) -> PyResult<Bound<'py, PyAny>> {
        let o: IndexOptions = options::merge(options).map_err(error::input)?;
        self.report_async(py, |ns| index_call(ns, o))
    }

    fn index_sparse(&self, py: Python<'_>, options: &str) -> PyResult<String> {
        let o: IndexSparseOptions = options::merge(options).map_err(error::input)?;
        self.report(py, |ns| index_sparse_call(ns, o))
    }

    fn index_sparse_async<'py>(
        &self,
        py: Python<'py>,
        options: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let o: IndexSparseOptions = options::merge(options).map_err(error::input)?;
        self.report_async(py, |ns| index_sparse_call(ns, o))
    }

    fn index_attrs(&self, py: Python<'_>, options: &str) -> PyResult<String> {
        let o: IndexAttrsOptions = options::merge(options).map_err(error::input)?;
        self.report(py, |ns| index_attrs_call(ns, o))
    }

    fn index_attrs_async<'py>(
        &self,
        py: Python<'py>,
        options: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let o: IndexAttrsOptions = options::merge(options).map_err(error::input)?;
        self.report_async(py, |ns| index_attrs_call(ns, o))
    }

    fn compact(&self, py: Python<'_>, options: &str) -> PyResult<String> {
        let o = options::compaction(options).map_err(error::input)?;
        self.report(py, |ns| compact_call(ns, o))
    }

    fn compact_async<'py>(&self, py: Python<'py>, options: &str) -> PyResult<Bound<'py, PyAny>> {
        let o = options::compaction(options).map_err(error::input)?;
        self.report_async(py, |ns| compact_call(ns, o))
    }

    fn gc(&self, py: Python<'_>, options: &str) -> PyResult<String> {
        let o = options::gc(options).map_err(error::input)?;
        self.report(py, |ns| gc_call(ns, o))
    }

    fn gc_async<'py>(&self, py: Python<'py>, options: &str) -> PyResult<Bound<'py, PyAny>> {
        let o = options::gc(options).map_err(error::input)?;
        self.report_async(py, |ns| gc_call(ns, o))
    }

    fn maintain(&self, py: Python<'_>, options: &str) -> PyResult<String> {
        let o = options::maintenance(options).map_err(error::input)?;
        self.report(py, |ns| maintain_call(ns, o))
    }

    fn maintain_async<'py>(&self, py: Python<'py>, options: &str) -> PyResult<Bound<'py, PyAny>> {
        let o = options::maintenance(options).map_err(error::input)?;
        self.report_async(py, |ns| maintain_call(ns, o))
    }

    #[pyo3(signature = (every_secs, maintain, index=None, index_sparse=None, lease_renew_secs=None, lease_ttl_secs=None))]
    fn start_maintenance(
        &self,
        every_secs: f64,
        maintain: &str,
        index: Option<&str>,
        index_sparse: Option<&str>,
        lease_renew_secs: Option<f64>,
        lease_ttl_secs: Option<f64>,
    ) -> PyResult<maintainer::PyMaintainer> {
        self.handle()?;
        let every = Duration::try_from_secs_f64(every_secs)
            .ok()
            .filter(|d| !d.is_zero())
            .ok_or_else(|| error::input("every must be more than zero seconds".into()))?;
        let maintain = options::maintenance(maintain).map_err(error::input)?;
        let index = match (index, index_sparse) {
            (Some(i), Some(s)) => Some((
                options::merge::<IndexOptions>(i).map_err(error::input)?,
                options::merge::<IndexSparseOptions>(s).map_err(error::input)?,
            )),
            (None, None) => None,
            _ => return Err(error::input("index and index_sparse go together".into())),
        };
        let lease = options::lease(lease_renew_secs, lease_ttl_secs)
            .map_err(error::input)?
            .map(|o| self.inner.maintenance_lease(o))
            .transpose()
            .map_err(error::to_py)?;
        let plan = maintainer::Plan {
            every,
            maintain,
            index,
        };
        maintainer::start(Arc::downgrade(&self.inner), plan, lease).map_err(error::itzma_error)
    }
}

/// One request of a batch, parsed, or the exception class and message of the
/// member that did not parse.
type Parsed = Result<SearchRequest, (String, String)>;
