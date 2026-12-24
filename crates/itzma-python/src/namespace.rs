//! The `Namespace` class. Every operation has a blocking form and an
//! `_async` form that returns an awaitable; both run the same core future.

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

/// The cache tiers, or `None` when the caller asked for no cache.
pub(crate) fn cache_options(
    ram_bytes: Option<u64>,
    nvme_dir: Option<PathBuf>,
    nvme_bytes: Option<u64>,
) -> Result<Option<CacheOptions>, String> {
    let nvme = match (nvme_dir, nvme_bytes) {
        (Some(dir), Some(max_bytes)) => Some(NvmeOptions::new(dir, max_bytes)),
        (None, None) => None,
        _ => return Err("the NVMe cache needs both nvme_dir and nvme_bytes".into()),
    };
    if ram_bytes.is_none() && nvme.is_none() {
        return Ok(None);
    }
    let mut options = CacheOptions::default();
    options.ram_max_bytes = ram_bytes.unwrap_or(DEFAULT_RAM_MAX_BYTES);
    options.nvme = nvme;
    Ok(Some(options))
}

/// The fetch policy, or `None` when the caller set none of its
/// six fields — in which case `Namespace`'s own default (`object_store()`)
/// stands, so a caller that never heard of this setting is unaffected.
#[allow(clippy::too_many_arguments)]
fn fetch_policy_options(
    min_gap: Option<u64>,
    max_gap: Option<u64>,
    gap_divisor: Option<u64>,
    split_above: Option<u64>,
    part_size: Option<u64>,
    align: Option<u64>,
) -> Option<FetchPolicy> {
    let any = min_gap.is_some()
        || max_gap.is_some()
        || gap_divisor.is_some()
        || split_above.is_some()
        || part_size.is_some()
        || align.is_some();
    if !any {
        return None;
    }
    // FetchPolicy is #[non_exhaustive]: no struct literal (even with every
    // field named, even `..base`) works outside itzma-core, so a tweak of
    // one field over the default goes through its setters instead.
    let mut policy = FetchPolicy::object_store();
    if let Some(v) = min_gap {
        policy = policy.min_gap(v);
    }
    if let Some(v) = max_gap {
        policy = policy.max_gap(v);
    }
    if let Some(v) = gap_divisor {
        policy = policy.gap_divisor(v);
    }
    if let Some(v) = split_above {
        policy = policy.split_above(v);
    }
    if let Some(v) = part_size {
        policy = policy.part_size(v);
    }
    if let Some(v) = align {
        policy = policy.align(v);
    }
    Some(policy)
}

/// Everything `create` and `open` need, gathered while the GIL is held.
struct Opening {
    store: Arc<dyn ObjectStore>,
    /// The store query reads go through: the query gate when the `Store` has
    /// one, else `store`.
    query_store: Arc<dyn ObjectStore>,
    /// What the NVMe cache directory records as the store it serves.
    cache_owner: String,
    id: String,
    schema: Option<Schema>,
    read_budget: Option<u64>,
    cache: Option<CacheOptions>,
    fetch: Option<FetchPolicy>,
    staleness: Option<Duration>,
}

impl Opening {
    async fn run(self) -> PyResult<PyNamespace> {
        let ns = match self.schema {
            Some(schema) => Namespace::create(self.store.clone(), &self.id, schema).await,
            None => Namespace::open(self.store.clone(), &self.id).await,
        }
        .map_err(error::to_py)?;
        let ns = match self.read_budget {
            Some(bytes) => ns.with_read_budget(bytes),
            None => ns,
        };
        let ns = match self.fetch {
            Some(policy) => ns.with_fetch_policy(policy),
            None => ns,
        };
        let ns = match self.staleness {
            Some(max_age) => ns.with_staleness(max_age),
            None => ns,
        };
        let ns = match self.cache {
            Some(mut options) => {
                if let Some(nvme) = options.nvme.take() {
                    options.nvme = Some(nvme.owner(self.cache_owner));
                }
                let cached = CacheStore::new(self.query_store, options)
                    .map_err(|e| error::to_py(itzma_core::ItzmaError::Storage(e)))?;
                ns.with_cache(Arc::new(cached))
            }
            None => ns.with_cache(self.query_store),
        };
        Ok(PyNamespace::new(ns))
    }
}

/// The per-handle settings `create` and `open` share.
struct Settings {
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
}

/// A staleness bound in seconds as a `Duration`: finite and zero or more.
fn staleness(secs: Option<f64>) -> Result<Option<Duration>, String> {
    secs.map(|s| {
        Duration::try_from_secs_f64(s).map_err(|_| {
            format!("staleness must be a finite number of seconds, zero or more, not {s}")
        })
    })
    .transpose()
}

fn opening(
    store: &PyStore,
    id: String,
    schema: Option<Schema>,
    settings: Settings,
) -> PyResult<Opening> {
    let cache = cache_options(
        settings.cache_ram_bytes,
        settings.cache_nvme_dir,
        settings.cache_nvme_bytes,
    )
    .map_err(error::input)?;
    let staleness = staleness(settings.staleness_secs).map_err(error::input)?;
    let fetch = fetch_policy_options(
        settings.fetch_min_gap,
        settings.fetch_max_gap,
        settings.fetch_gap_divisor,
        settings.fetch_split_above,
        settings.fetch_part_size,
        settings.fetch_align,
    );
    Ok(Opening {
        store: store.handle()?,
        query_store: store.query_handle()?,
        cache_owner: store.cache_owner.clone(),
        id,
        schema,
        read_budget: settings.read_budget,
        cache,
        fetch,
        staleness,
    })
}

/// An upsert gathered while the GIL is held, run after it is released:
/// documents from rows or numpy go through the split loop, an Arrow stream
/// through `upsert_stream`.
struct Upsert {
    ns: Arc<Namespace>,
    input: UpsertInput,
    key: Option<WriteKey>,
    options: StreamOptions,
}

enum UpsertInput {
    Documents(Vec<itzma_core::Document>),
    Arrow(Box<dyn arrow_array::RecordBatchReader + Send>),
}

impl Upsert {
    async fn run(self) -> PyResult<u64> {
        match self.input {
            UpsertInput::Documents(docs) => write::write(self.ns, Op::Upsert(docs), self.key).await,
            UpsertInput::Arrow(reader) => {
                write::write_stream(self.ns, reader, self.key, self.options).await
            }
        }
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

async fn index_call(ns: Arc<Namespace>, o: IndexOptions) -> PyResult<String> {
    let r = ns.index(&o).await.map_err(error::to_py)?;
    Ok(serde_json::to_string(&r).unwrap_or_default())
}

async fn index_sparse_call(ns: Arc<Namespace>, o: IndexSparseOptions) -> PyResult<String> {
    let r = ns.index_sparse(&o).await.map_err(error::to_py)?;
    Ok(serde_json::to_string(&r).unwrap_or_default())
}

async fn index_attrs_call(ns: Arc<Namespace>, o: IndexAttrsOptions) -> PyResult<String> {
    let r = ns.index_attrs(&o).await.map_err(error::to_py)?;
    Ok(serde_json::to_string(&r).unwrap_or_default())
}

async fn compact_call(ns: Arc<Namespace>, o: CompactionOptions) -> PyResult<String> {
    let r = ns.compact(&o).await.map_err(error::to_py)?;
    Ok(reports::compaction(&r).to_string())
}

async fn gc_call(ns: Arc<Namespace>, o: GcOptions) -> PyResult<String> {
    let r = ns.gc(&o).await.map_err(error::to_py)?;
    Ok(reports::gc(&r).to_string())
}

async fn maintain_call(ns: Arc<Namespace>, o: MaintenanceOptions) -> PyResult<String> {
    let r = ns.maintain(&o).await.map_err(error::to_py)?;
    Ok(reports::maintenance(&r).to_string())
}

async fn get_call(ns: Arc<Namespace>, ids: Vec<String>, o: GetOptions) -> PyResult<String> {
    let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
    let r = ns.get(&ids, &o).await.map_err(error::to_py)?;
    serde_json::to_string(&r).map_err(|e| error::input(e.to_string()))
}

async fn lookup_call(
    ns: Arc<Namespace>,
    field: String,
    values: Vec<String>,
    o: GetOptions,
) -> PyResult<String> {
    let values: Vec<&str> = values.iter().map(String::as_str).collect();
    let r = ns.lookup(&field, &values, &o).await.map_err(error::to_py)?;
    serde_json::to_string(&r).map_err(|e| error::input(e.to_string()))
}

/// A search request as the core's serde form, built by `itzma/search.py`.
fn parse_search(request: &str) -> PyResult<SearchRequest> {
    serde_json::from_str(request).map_err(|e| error::input(format!("search: {e}")))
}

/// [`parse_search`], with the namespace a context reads its parent records
/// from: a handle is not part of the request's JSON, so the request names
/// `"namespace"` and this attaches the handle.
fn parse_search_with(
    request: &str,
    parents: Option<&Bound<'_, PyNamespace>>,
    graph: Option<GraphHandles<'_>>,
) -> PyResult<SearchRequest> {
    let mut request = parse_search(request)?;
    if let Some((edges, entities)) = graph {
        attach_graph(&mut request, &edges, entities.as_ref())?;
    }
    if let Some(parents) = parents {
        let handle = parents.get().handle()?;
        request.assembly = Some(
            request
                .assembly
                .take()
                .ok_or_else(|| error::input("search: parents were given with no assembly".into()))?
                .parents_in(handle),
        );
    }
    Ok(request)
}

/// The namespaces a graph source reads beside its JSON: the edges and, for
/// nearest-entity seeds, the entities.
type GraphHandles<'py> = (Bound<'py, PyNamespace>, Option<Bound<'py, PyNamespace>>);

/// Give the request's one graph source its namespaces: a handle has no JSON
/// form, so the request names the walk and these are attached here.
fn attach_graph(
    request: &mut SearchRequest,
    edges: &Bound<'_, PyNamespace>,
    entities: Option<&Bound<'_, PyNamespace>>,
) -> PyResult<()> {
    let edges = edges.get().handle()?;
    let entities = entities.map(|e| e.get().handle()).transpose()?;
    let mut found = false;
    for source in &mut request.sources {
        if let itzma_core::SourceSpec::Graph(graph) = source {
            let mut walk = graph.clone().edges_in(edges.clone());
            if let Some(entities) = &entities {
                walk = walk.entities_in(entities.clone());
            }
            *graph = walk;
            found = true;
        }
    }
    if found {
        Ok(())
    } else {
        Err(error::input(
            "search: graph namespaces were given with no graph source".into(),
        ))
    }
}

/// One request of a batch, parsed, or the exception class and message of the
/// member that did not parse.
type Parsed = Result<SearchRequest, (String, String)>;

/// A batch's answers as JSON, one entry per request: `{"ok": response}`, or
/// `{"error": {"kind", "message"}}` naming the `itzma.exceptions` class, so
/// one failed member does not hide the others.
async fn batch_call(ns: Arc<Namespace>, parsed: Vec<Parsed>) -> PyResult<String> {
    let failed = |kind: &str, message: String| serde_json::json!({ "error": { "kind": kind, "message": message } });
    let mut answers: Vec<serde_json::Value> = parsed
        .iter()
        .map(|p| match p {
            Err((kind, message)) => failed(kind, message.clone()),
            Ok(_) => serde_json::Value::Null,
        })
        .collect();
    let (at, valid): (Vec<usize>, Vec<SearchRequest>) = parsed
        .into_iter()
        .enumerate()
        .filter_map(|(at, p)| p.ok().map(|request| (at, request)))
        .unzip();
    if !valid.is_empty() {
        let results = ns.search_batch(&valid).await.map_err(error::to_py)?;
        for (at, answer) in at.into_iter().zip(results) {
            answers[at] = match answer {
                Ok(response) => serde_json::json!({ "ok": response }),
                Err(e) => {
                    let (kind, _) = error::classify(&e);
                    failed(kind.name(), e.to_string())
                }
            };
        }
    }
    serde_json::to_string(&answers).map_err(|e| error::input(e.to_string()))
}

async fn search_call(ns: Arc<Namespace>, request: SearchRequest) -> PyResult<String> {
    let response = ns.search(&request).await.map_err(error::to_py)?;
    serde_json::to_string(&response).map_err(|e| error::input(e.to_string()))
}

async fn query_call(
    ns: Arc<Namespace>,
    vector: Vec<f32>,
    top_k: usize,
    options: QueryOptions,
    layout: Arc<ArrowLayout>,
) -> PyResult<PyHits> {
    let hits = ns
        .query_with(&vector, top_k, &options)
        .await
        .map_err(error::to_py)?;
    Ok(PyHits { hits, layout })
}

async fn query_sparse_call(
    ns: Arc<Namespace>,
    terms: Vec<(u32, f32)>,
    top_k: usize,
    options: SparseQueryOptions,
    layout: Arc<ArrowLayout>,
) -> PyResult<PyHits> {
    let hits = ns
        .query_sparse(&terms, top_k, &options)
        .await
        .map_err(error::to_py)?;
    Ok(PyHits { hits, layout })
}

async fn scan_call(
    ns: Arc<Namespace>,
    layout: Arc<ArrowLayout>,
    options: ScanOptions,
    parallel: usize,
    read_ahead: usize,
) -> PyResult<PyScanReader> {
    let schema = layout.schema(&options.columns, false);
    let driver = ScanDriver::open(ns, layout, options, parallel, read_ahead)
        .await
        .map_err(crate::scan::Failure::into_py)?;
    Ok(PyScanReader::new(driver, schema))
}

async fn filter_call(
    ns: Arc<Namespace>,
    predicate: itzma_core::Predicate,
    options: FilterOptions,
    layout: Arc<ArrowLayout>,
) -> PyResult<PyRows> {
    let page = ns
        .filter(&predicate, &options)
        .await
        .map_err(error::to_py)?;
    Ok(PyRows {
        rows: page.rows,
        next: page.next,
        layout,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staleness_cases() {
        assert_eq!(staleness(None), Ok(None));
        assert_eq!(staleness(Some(0.0)), Ok(Some(Duration::ZERO)));
        assert_eq!(staleness(Some(1.5)), Ok(Some(Duration::from_millis(1500))));
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e30] {
            let err = staleness(Some(bad)).expect_err("refused");
            assert!(err.contains("staleness"), "{err}");
        }
    }

    #[test]
    fn cache_options_cases() {
        assert!(cache_options(None, None, None).expect("none").is_none());
        let ram = cache_options(Some(10), None, None)
            .expect("ram")
            .expect("some");
        assert_eq!(ram.ram_max_bytes, 10);
        assert!(ram.nvme.is_none());
        let nvme = cache_options(None, Some("/x".into()), Some(5))
            .expect("nvme")
            .expect("some");
        assert_eq!(nvme.ram_max_bytes, DEFAULT_RAM_MAX_BYTES);
        assert_eq!(nvme.nvme.expect("nvme").max_bytes, 5);
        assert!(cache_options(None, Some("/x".into()), None).is_err());
        assert!(cache_options(None, None, Some(5)).is_err());
    }
}
