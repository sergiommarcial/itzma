//! Indexing, compaction and maintenance from Python.

use super::*;

pub(super) async fn index_call(ns: Arc<Namespace>, o: IndexOptions) -> PyResult<String> {
    let r = ns.index(&o).await.map_err(error::to_py)?;
    Ok(serde_json::to_string(&r).unwrap_or_default())
}

pub(super) async fn index_sparse_call(
    ns: Arc<Namespace>,
    o: IndexSparseOptions,
) -> PyResult<String> {
    let r = ns.index_sparse(&o).await.map_err(error::to_py)?;
    Ok(serde_json::to_string(&r).unwrap_or_default())
}

pub(super) async fn index_attrs_call(ns: Arc<Namespace>, o: IndexAttrsOptions) -> PyResult<String> {
    let r = ns.index_attrs(&o).await.map_err(error::to_py)?;
    Ok(serde_json::to_string(&r).unwrap_or_default())
}

pub(super) async fn compact_call(ns: Arc<Namespace>, o: CompactionOptions) -> PyResult<String> {
    let r = ns.compact(&o).await.map_err(error::to_py)?;
    Ok(reports::compaction(&r).to_string())
}

pub(super) async fn gc_call(ns: Arc<Namespace>, o: GcOptions) -> PyResult<String> {
    let r = ns.gc(&o).await.map_err(error::to_py)?;
    Ok(reports::gc(&r).to_string())
}

pub(super) async fn maintain_call(ns: Arc<Namespace>, o: MaintenanceOptions) -> PyResult<String> {
    let r = ns.maintain(&o).await.map_err(error::to_py)?;
    Ok(reports::maintenance(&r).to_string())
}
