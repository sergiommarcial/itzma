//! Reads from Python: search, query, filter, scan, get and lookup.

use super::*;

pub(super) async fn get_call(
    ns: Arc<Namespace>,
    ids: Vec<String>,
    o: GetOptions,
) -> PyResult<String> {
    let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
    let r = ns.get(&ids, &o).await.map_err(error::to_py)?;
    serde_json::to_string(&r).map_err(|e| error::input(e.to_string()))
}

pub(super) async fn lookup_call(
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
pub(super) fn parse_search(request: &str) -> PyResult<SearchRequest> {
    serde_json::from_str(request).map_err(|e| error::input(format!("search: {e}")))
}

/// [`parse_search`], with the namespace a context reads its parent records
/// from: a handle is not part of the request's JSON, so the request names
/// `"namespace"` and this attaches the handle.
pub(super) fn parse_search_with(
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
pub(super) type GraphHandles<'py> = (Bound<'py, PyNamespace>, Option<Bound<'py, PyNamespace>>);

/// Give the request's one graph source its namespaces: a handle has no JSON
/// form, so the request names the walk and these are attached here.
pub(super) fn attach_graph(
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

/// A batch's answers as JSON, one entry per request: `{"ok": response}`, or
/// `{"error": {"kind", "message"}}` naming the `itzma.exceptions` class, so
/// one failed member does not hide the others.
pub(super) async fn batch_call(ns: Arc<Namespace>, parsed: Vec<Parsed>) -> PyResult<String> {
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

pub(super) async fn search_call(ns: Arc<Namespace>, request: SearchRequest) -> PyResult<String> {
    let response = ns.search(&request).await.map_err(error::to_py)?;
    serde_json::to_string(&response).map_err(|e| error::input(e.to_string()))
}

pub(super) async fn query_call(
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

pub(super) async fn query_sparse_call(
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

pub(super) async fn scan_call(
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

pub(super) async fn filter_call(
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
