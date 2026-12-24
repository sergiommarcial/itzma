"""Namespace handles: ``Namespace`` for blocking code, ``AsyncNamespace`` for asyncio.

Both wrap the same Rust object. Open each namespace once per process (per
worker, if the server forks) and share the handle across requests.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import timedelta
from types import TracebackType
from typing import Any, Literal

from itzma import _input, _itzma
from itzma.exceptions import InvalidInput, InvalidQuery, ItzmaError
from itzma.maintenance import Maintainer, Maintenance
from itzma.predicate import Expr
from itzma.reports import (
    Compaction,
    GcReport,
    IndexAttrsReport,
    IndexReport,
    IndexSparseReport,
    MaintenanceReport,
    parse_maintenance,
)
from itzma.rerank import Rerank
from itzma.rerank import _handle as _rerank_handle
from itzma.results import FilterPage, GetResult, Hits
from itzma.scan import MAX_BATCH_ROWS, AsyncScanReader, ScanReader
from itzma.schema import Metric, Schema
from itzma.search import (
    Base,
    Boost,
    ContextAssembly,
    DepthPolicy,
    Diversity,
    Facet,
    Fusion,
    GeoDistance,
    Pin,
    Ranking,
    SearchQuery,
    SearchResponse,
    SearchTrace,
    Source,
    _request_json,
    batch_json,
    batch_results,
    graph_handles,
)
from itzma.store import Cache, FetchPolicy, Store


def _open_kwargs(
    cache: Cache | None,
    read_budget: int | None,
    fetch: FetchPolicy | None,
    staleness: float | timedelta | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"read_budget": read_budget}
    if staleness is not None:
        kwargs["staleness_secs"] = (
            staleness.total_seconds() if isinstance(staleness, timedelta) else float(staleness)
        )
    if cache is not None:
        kwargs["cache_ram_bytes"] = cache.ram_bytes
        kwargs["cache_nvme_dir"] = None if cache.nvme_dir is None else str(cache.nvme_dir)
        kwargs["cache_nvme_bytes"] = cache.nvme_bytes
    if fetch is not None:
        kwargs["fetch_min_gap"] = fetch.min_gap
        kwargs["fetch_max_gap"] = fetch.max_gap
        kwargs["fetch_gap_divisor"] = fetch.gap_divisor
        kwargs["fetch_split_above"] = fetch.split_above
        kwargs["fetch_part_size"] = fetch.part_size
        kwargs["fetch_align"] = fetch.align
    return kwargs


def _ids(ids: Iterable[str]) -> list[str]:
    if isinstance(ids, str):
        raise InvalidInput("delete takes a list of ids, not one string")
    return list(ids)


def _top_k(top_k: int) -> int:
    if top_k < 0:
        raise InvalidQuery(f"top_k must be 0 or more, got {top_k}")
    return top_k


def _query_options(filter: Expr | None, rerank: int | None, nprobe: int | None, exact: bool) -> str:
    return json.dumps(
        {
            "rerank": rerank,
            "nprobe": nprobe,
            "exact": exact,
            "filter": None if filter is None else filter.to_dict(),
        }
    )


def _sparse_options(filter: Expr | None) -> str:
    return json.dumps({"filter": None if filter is None else filter.to_dict()})


def _filter_options(limit: int, after: str | None) -> str:
    return json.dumps({"limit": limit, "after": after})


def _get_options(
    attrs: bool | Sequence[str],
    vectors: bool,
    sparse: bool,
    payload: bool,
) -> str:
    if isinstance(attrs, str):
        raise InvalidQuery("attrs takes True, False or a list of field names, not one string")
    wire: Any = "All" if attrs is True else "None" if attrs is False else {"Fields": list(attrs)}
    return json.dumps(
        {
            "attrs": wire,
            "vectors": vectors,
            "sparse": sparse,
            "payload": payload,
        }
    )


def _parent_handle(assembly: ContextAssembly | None) -> Any:
    return None if assembly is None else assembly._parent_handle()


def _keys(what: str, values: Iterable[str]) -> list[str]:
    if isinstance(values, str):
        raise InvalidInput(f"{what} takes a list, not one string")
    return list(values)


def _index_options(
    kind: str, min_rows: int, nlist: int | None, rebuild: bool, field: str | None = None
) -> str:
    return json.dumps(
        {"kind": kind, "min_rows": min_rows, "nlist": nlist, "rebuild": rebuild, "field": field}
    )


def _compact_options(max_segments: int, max_segment_bytes: int) -> str:
    return json.dumps({"max_segments": max_segments, "max_segment_bytes": max_segment_bytes})


def _gc_options(min_age: timedelta, dry_run: bool, fence_wal: bool) -> str:
    return json.dumps(
        {"min_age_secs": min_age.total_seconds(), "dry_run": dry_run, "fence_wal": fence_wal}
    )


def _maintain_options(
    tail_objects: int,
    tail_bytes: int,
    tail_age: timedelta | None,
    max_segments: int,
    max_segment_bytes: int,
    gc: bool,
    gc_min_age: timedelta,
    gc_dry_run: bool,
    fence_wal: bool,
) -> str:
    return json.dumps(
        {
            "tail_objects": tail_objects,
            "tail_bytes": tail_bytes,
            "tail_age_secs": None if tail_age is None else tail_age.total_seconds(),
            "max_segments": max_segments,
            "max_segment_bytes": max_segment_bytes,
            "gc": (
                {
                    "min_age_secs": gc_min_age.total_seconds(),
                    "dry_run": gc_dry_run,
                    "fence_wal": fence_wal,
                }
                if gc
                else None
            ),
        }
    )


def _scan_options(
    where: Expr | None,
    batch_rows: int,
    after: str | None,
    until: str | None,
    limit: int | None,
) -> str:
    return json.dumps(
        {
            "filter": None if where is None else where.to_dict(),
            "batch_rows": batch_rows,
            "after": after,
            "until": until,
            "limit": limit,
        }
    )


def _scan_columns(columns: Sequence[str] | None) -> list[str] | None:
    if isinstance(columns, str):
        raise InvalidInput("columns takes a list of column names, not one string")
    return None if columns is None else list(columns)


def _check_scan_sizes(batch_rows: int, parallel: int, read_ahead: int, limit: int | None) -> None:
    # The bridge takes usize, so a negative number would be an OverflowError.
    if not 1 <= batch_rows <= MAX_BATCH_ROWS:
        raise InvalidQuery(f"scan batch_rows must be between 1 and {MAX_BATCH_ROWS}")
    if not 1 <= parallel <= 1024:
        raise InvalidQuery("scan parallel must be between 1 and 1024")
    if read_ahead < 1:
        raise InvalidQuery("scan read_ahead must be at least 1")
    if limit is not None and limit < 0:
        raise InvalidQuery("scan limit must be 0 or more")


# Frozen, so one shared default is safe.
_AUTO = Maintenance()


class _Handle:
    """What the sync and async classes share: the Rust object and its lifecycle."""

    def __init__(self, ns: _itzma.Namespace) -> None:
        self._ns = ns
        self._closed = False
        self._maintainers: list[Maintainer] = []
        self._auto: Maintainer | None = None

    def _start_auto(self, maintenance: Maintenance | None) -> None:
        if maintenance is None:
            return
        m = maintenance
        try:
            inner = self._handle().start_maintenance(
                m.every.total_seconds(),
                _maintain_options(
                    m.tail_objects,
                    m.tail_bytes,
                    m.tail_age,
                    m.max_segments,
                    m.max_segment_bytes,
                    m.gc,
                    m.gc_min_age,
                    m.gc_dry_run,
                    m.fence_wal,
                ),
                "{}" if m.index else None,
                "{}" if m.index else None,
                lease_renew_secs=m.renew.total_seconds(),
                lease_ttl_secs=m.ttl.total_seconds(),
            )
        except BaseException:
            self.close()
            raise
        self._auto = Maintainer(inner)

    def _stop_auto(self) -> None:
        if self._auto is not None:
            self._auto.stop()
            self._auto = None

    @property
    def maintainer(self) -> Maintainer | None:
        """The loop ``open`` or ``create`` started, or ``None`` when off or replaced."""
        return self._auto

    def _handle(self) -> _itzma.Namespace:
        if self._closed:
            raise ItzmaError(f"namespace {self._ns.id!r} is closed")
        return self._ns

    @property
    def id(self) -> str:
        return self._ns.id

    @property
    def schema(self) -> Schema:
        return Schema._from_json(self._handle().schema_json())

    def close(self) -> None:
        """Stop any background maintenance and refuse further calls."""
        self._stop_auto()
        for m in self._maintainers:
            m.stop()
        self._maintainers.clear()
        self._closed = True

    def start_maintenance(
        self,
        every: timedelta = timedelta(seconds=60),
        *,
        index: bool = True,
        tail_objects: int = 64,
        tail_bytes: int = 64 << 20,
        tail_age: timedelta | None = None,
        max_segments: int = 8,
        max_segment_bytes: int = 128 << 20,
        gc: bool = True,
        gc_min_age: timedelta = timedelta(hours=24),
        gc_dry_run: bool = False,
        fence_wal: bool = False,
    ) -> Maintainer:
        """Start a background loop running ``maintain`` every ``every``.

        With ``index=True`` each run also builds indexes for new segments.
        The first run starts right away, and the loop takes no lease. It
        replaces the loop ``open`` or ``create`` started, which stops and
        gives up its lease.
        """
        options = _maintain_options(
            tail_objects,
            tail_bytes,
            tail_age,
            max_segments,
            max_segment_bytes,
            gc,
            gc_min_age,
            gc_dry_run,
            fence_wal,
        )
        handle = self._handle()
        self._stop_auto()
        inner = handle.start_maintenance(
            every.total_seconds(),
            options,
            "{}" if index else None,
            "{}" if index else None,
        )
        maintainer = Maintainer(inner)
        self._maintainers.append(maintainer)
        return maintainer

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._ns.id!r})"


class Namespace(_Handle):
    """A namespace for blocking code. Every call releases the GIL while it waits."""

    @classmethod
    def create(
        cls,
        store: Store,
        id: str,
        schema: Schema,
        *,
        cache: Cache | None = None,
        read_budget: int | None = None,
        fetch: FetchPolicy | None = None,
        staleness: float | timedelta | None = None,
        maintenance: Maintenance | None = _AUTO,
    ) -> Namespace:
        """Create a namespace. Raises ``NamespaceExists`` if one is there.

        ``staleness`` lets queries use a view of the namespace up to this old
        (seconds or a ``timedelta``); the handle's own writes are always
        visible. ``None``, the default, loads the manifest on every query.

        ``maintenance`` starts a background loop that keeps the namespace
        compacted, indexed and collected, with one process at a time doing
        the work (see ``Maintenance``). Pass ``None`` to start none.
        """
        ns = cls(
            _itzma.Namespace.create(
                store._store,
                id,
                schema.dim,
                Metric(schema.metric).value,
                schema._attr_names(),
                indexed=sorted(schema.indexed),
                chunks=schema._chunks_json(),
                vector_fields=schema._vector_fields_json(),
                **_open_kwargs(cache, read_budget, fetch, staleness),
            )
        )
        ns._start_auto(maintenance)
        return ns

    @classmethod
    def open(
        cls,
        store: Store,
        id: str,
        *,
        cache: Cache | None = None,
        read_budget: int | None = None,
        fetch: FetchPolicy | None = None,
        staleness: float | timedelta | None = None,
        maintenance: Maintenance | None = _AUTO,
    ) -> Namespace:
        """Open an existing namespace. Raises ``NamespaceNotFound`` if there is none.

        ``staleness`` lets queries use a view of the namespace up to this old
        (seconds or a ``timedelta``); the handle's own writes are always
        visible. ``None``, the default, loads the manifest on every query.

        ``maintenance`` starts a background loop that keeps the namespace
        compacted, indexed and collected, with one process at a time doing
        the work (see ``Maintenance``). Pass ``None`` to start none.
        """
        ns = cls(
            _itzma.Namespace.open(
                store._store, id, **_open_kwargs(cache, read_budget, fetch, staleness)
            )
        )
        ns._start_auto(maintenance)
        return ns

    def upsert(
        self,
        data: Iterable[_input.Row] | Any | None = None,
        /,
        *,
        ids: Iterable[str] | None = None,
        vectors: Any | None = None,
        attrs: Iterable[Mapping[str, Any] | None] | None = None,
        sparse: Iterable[_input.SparseLike | None] | None = None,
        payloads: Iterable[bytes | bytearray | None] | None = None,
        key: str | None = None,
        retry_from: int | None = None,
        target_bytes: int = 33554432,
        depth: int = 2,
    ) -> int:
        """Write documents; returns the WAL sequence number of the last batch.

        Pass rows (dicts with ``id``, ``vector``, optional ``attrs`` and
        ``sparse``), an Arrow table or stream (pyarrow, Polars, DuckDB), or
        columns with ``ids=`` and ``vectors=`` (a 2-D array). A record can carry
        a ``payload`` (bytes, up to 1 MiB): a ``"payload"`` key in a row, a
        binary ``payload`` column in an Arrow table, or ``payloads=`` beside
        ``ids=``. It is stored apart from the attributes and read only by
        ``get(..., payload=True)``. Named vector fields (``"named": {field:
        vector}`` in a row) come in an Arrow table as a ``named`` struct column
        with one list of floats per field, null for a record without it. A big unkeyed
        write is split into batches; if one fails, the error's ``last_seq``
        says how far it got. ``key`` makes the write idempotent;
        ``retry_from`` looks for an earlier attempt from that sequence number.

        An Arrow table or stream is read one record batch at a time and
        written in chunks of about ``target_bytes``, with at most ``depth``
        encoded chunks waiting, so a load of any size runs in bounded memory.
        A failure then also says ``first_seq`` and ``rows_written``: resume
        an unkeyed load by writing its rows from ``rows_written``. With
        ``key``, chunk ``n`` is written under ``"<key>#<n>"`` (so the key is
        at most 107 bytes), and a retry with ``retry_from=e.first_seq`` (not
        ``last_seq``) writes only the chunks that are missing. ``target_bytes`` and
        ``depth`` apply to Arrow input only.
        """
        batch = _input.to_batch(data, ids, vectors, attrs, sparse, payloads)
        return self._handle().upsert(
            batch, key=key, retry_from=retry_from, target_bytes=target_bytes, depth=depth
        )

    def delete(
        self, ids: Iterable[str], *, key: str | None = None, retry_from: int | None = None
    ) -> int:
        """Delete documents by id; returns the WAL sequence number."""
        return self._handle().delete(_ids(ids), key=key, retry_from=retry_from)

    def query(
        self,
        vector: _input.VectorLike | Any,
        top_k: int = 10,
        *,
        filter: Expr | None = None,
        rerank: int | None = 4,
        nprobe: int | None = None,
        exact: bool = False,
    ) -> Hits:
        """The ``top_k`` nearest documents to ``vector``, closest first.

        ``filter`` keeps only documents matching a condition built with
        ``itzma.attr``. ``rerank`` is how many candidates an index proposes
        per hit wanted (``None`` proposes every row, so the answer equals a
        flat scan). ``nprobe`` is how many index partitions to read (``None``
        lets the index choose). ``exact=True`` ignores indexes.
        """
        options = _query_options(filter, rerank, nprobe, exact)
        return Hits(self._handle().query(_input.as_vector(vector), _top_k(top_k), options))

    def search(
        self,
        sources: Source | Sequence[Source],
        top_k: int = 10,
        *,
        filter: Expr | None = None,
        exhaustive: bool = False,
        trace: SearchTrace = "off",
        geo_distance: GeoDistance | None = None,
        fusion: Fusion | None = None,
        boosts: Sequence[Boost] = (),
        pins: Sequence[Pin] = (),
        base: Base | None = None,
        min_base: float | None = None,
        min_final: float | None = None,
        explain: bool = False,
        now: int | None = None,
        depth_policy: DepthPolicy | None = None,
        diversity: Diversity | None = None,
        assembly: ContextAssembly | None = None,
        cursor: str | None = None,
        facets: Sequence[Facet] = (),
        rerank: Rerank | None = None,
    ) -> SearchResponse:
        """Search one or several sources with optional rank fusion.

        ``cursor`` is the ``next`` of the previous response, passed with the
        same request: it returns the following page. A full page has a
        ``next``, the last one has none. A changed request, a forged cursor or
        one past 10,000 positions is ``InvalidQuery``; a cursor from before a
        write, delete, compaction or index build is ``CursorExpired``.

        ``facets`` (``Facet``, at most eight) count the values of an
        attribute, and every result says its ``scope``: ``"eligible"`` counts
        every live record that passes ``filter`` (exact, bounded by the read
        budget, whatever ``top_k`` is), ``"candidates"`` the window the
        sources returned and ``"page"`` the returned hits.

        ``rerank`` (a ``Rerank``) hands the best ``window`` boosted
        candidates to your model once, after the boosts and floors and before
        pins and diversity. The model's ``features`` name the columns the
        engine computes (``base_relevance``, ``boost:<label>``,
        ``geo_distance``, ``attr:<field>``, ``source_raw:<n>``,
        ``source_rank:<n>``, ``fused_score``); a value a record lacks is NaN
        and flagged in the batch's ``missing``, never 0. A model that raises
        or answers anything but one finite score per candidate is
        ``RerankFailed``, or the boosted order with
        ``Rerank(on_error="fallback")``. The response's ``rerank`` reports
        what it did. A ``SearchQuery`` takes ``rerank`` too, one model per member.
        """
        ranking = Ranking(boosts, pins, base, min_base, min_final, explain, now)
        request = _request_json(
            sources,
            _top_k(top_k),
            filter,
            fusion,
            exhaustive,
            trace,
            geo_distance,
            ranking,
            depth_policy,
            diversity,
            assembly,
            cursor,
            facets,
            rerank,
        )
        return SearchResponse._from_json(
            self._handle().search(
                request,
                parents=_parent_handle(assembly),
                reranker=_rerank_handle(rerank, None),
                graph=graph_handles(sources),
            )
        )

    def query_sparse(
        self, terms: _input.SparseLike, top_k: int = 10, *, filter: Expr | None = None
    ) -> Hits:
        """The ``top_k`` documents with the highest dot product against ``terms``.

        ``terms`` is a list of ``(term id, weight)``. ``Hit.distance`` is the
        negated score, so closest first still means best first.
        """
        return Hits(
            self._handle().query_sparse(list(terms), _top_k(top_k), _sparse_options(filter))
        )

    def search_batch(self, queries: Sequence[SearchQuery]) -> list[SearchResponse | ItzmaError]:
        """Several searches on one snapshot, sharing their reads.

        Each ``SearchQuery`` is answered as ``search`` would answer it on the
        state the batch starts from, and every response carries the same
        ``snapshot``. The result has one entry per query, in order: a
        ``SearchResponse``, or the exception that query failed with (returned,
        not raised; the others still run). An empty batch or one of more than
        256 queries raises ``InvalidQuery``. Each query is charged for what it reads, so
        sharing saves requests, not budget.
        """
        built, handles, graphs, errors = batch_json(queries)
        text = self._handle().search_batch(built, handles, graphs) if built else ""
        return batch_results(text, len(queries), errors)

    def filter(self, where: Expr, *, limit: int = 100, after: str | None = None) -> FilterPage:
        """Documents matching ``where``, in id order, ``limit`` at a time."""
        return FilterPage(self._handle().filter(where.to_json(), _filter_options(limit, after)))

    def index(
        self,
        *,
        kind: Literal["sq8", "hnsw"] = "hnsw",
        min_rows: int = 4096,
        nlist: int | None = None,
        rebuild: bool = False,
        field: str | None = None,
    ) -> IndexReport:
        """Build and publish an index for each live segment that has none.

        ``field`` names a named vector field to index instead of the
        default vector; a segment with no vector for it is skipped."""
        options = _index_options(kind, min_rows, nlist, rebuild, field)
        return IndexReport(**json.loads(self._handle().index(options)))

    def get(
        self,
        ids: Iterable[str],
        *,
        attrs: bool | Sequence[str] = True,
        vectors: bool = False,
        sparse: bool = False,
        payload: bool = False,
    ) -> GetResult:
        """The live records with these ids (at most 1,000), newest version
        winning, in the order asked; ids with none are in ``missing``.
        ``attrs`` is ``True`` (all), ``False`` (none) or field names."""
        options = _get_options(attrs, vectors, sparse, payload)
        return GetResult._from_json(self._handle().get(_keys("get", ids), options))

    def lookup(
        self,
        field: str,
        values: Iterable[str],
        *,
        attrs: bool | Sequence[str] = True,
        vectors: bool = False,
        sparse: bool = False,
        payload: bool = False,
    ) -> GetResult:
        """The live records whose indexed string (or string set) ``field``
        equals one of ``values`` (at most 1,000), by value asked then id;
        values matching nothing are in ``missing``. Exact, read through
        attribute indexes where ``index_attrs`` built them."""
        options = _get_options(attrs, vectors, sparse, payload)
        return GetResult._from_json(self._handle().lookup(field, _keys("lookup", values), options))

    def index_attrs(self, *, rebuild: bool = False) -> IndexAttrsReport:
        """Build and publish an attribute index for each segment, over the
        schema's indexed fields. A filter reads it to skip rows that cannot
        match; the answer is the same with or without it."""
        raw = self._handle().index_attrs(json.dumps({"rebuild": rebuild}))
        return IndexAttrsReport(**json.loads(raw))

    def index_sparse(self, *, rebuild: bool = False) -> IndexSparseReport:
        """Build and publish a sparse index for each segment with sparse vectors."""
        raw = self._handle().index_sparse(json.dumps({"rebuild": rebuild}))
        return IndexSparseReport(**json.loads(raw))

    def compact(self, *, max_segments: int = 8, max_segment_bytes: int = 128 << 20) -> Compaction:
        """Fold the WAL tail into a segment, merging when there are too many.

        A merge reads each group under the handle's read budget, so it raises
        ``InvalidInput`` when ``max_segment_bytes`` is above that budget. A
        fold does not.
        """
        raw = self._handle().compact(_compact_options(max_segments, max_segment_bytes))
        return Compaction._from(json.loads(raw))

    def gc(
        self,
        *,
        min_age: timedelta = timedelta(hours=24),
        dry_run: bool = False,
        fence_wal: bool = False,
    ) -> GcReport:
        """Delete dead segments at least ``min_age`` old; optionally fence old WAL objects."""
        raw = self._handle().gc(_gc_options(min_age, dry_run, fence_wal))
        return GcReport(**json.loads(raw))

    def maintain(
        self,
        *,
        tail_objects: int = 64,
        tail_bytes: int = 64 << 20,
        tail_age: timedelta | None = None,
        max_segments: int = 8,
        max_segment_bytes: int = 128 << 20,
        gc: bool = True,
        gc_min_age: timedelta = timedelta(hours=24),
        gc_dry_run: bool = False,
        fence_wal: bool = False,
    ) -> MaintenanceReport:
        """Compact if a trigger is crossed, then collect. The one call to schedule."""
        options = _maintain_options(
            tail_objects,
            tail_bytes,
            tail_age,
            max_segments,
            max_segment_bytes,
            gc,
            gc_min_age,
            gc_dry_run,
            fence_wal,
        )
        return parse_maintenance(self._handle().maintain(options))

    def scan(
        self,
        *,
        where: Expr | None = None,
        columns: Sequence[str] | None = None,
        batch_rows: int = 8192,
        after: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        parallel: int = 4,
        read_ahead: int = 2,
    ) -> ScanReader:
        """Every document, or those matching ``where``, as Arrow batches in id order.

        ``columns`` names what to return besides ``id``: ``"vector"``,
        ``"sparse"`` and attribute columns (a field named like a built-in
        column is ``attr_<name>``); ``None`` returns everything. ``after`` and
        ``until`` bound the ids (``until`` included). ``parallel`` id ranges
        are read at once, ``read_ahead`` batches ahead each. Each range also
        holds the batch it is converting or waiting to queue, and the caller
        holds the one it was handed, so at most
        ``parallel * (read_ahead + 1) + 1`` batches are held: 13 at the
        defaults, about 54 MiB at dimension 128. On top, each range holds
        about 1.4 MiB per segment its id range reaches, and the runtime
        about 15 MiB: a 400,000-row namespace in eight segments peaks at
        about 84 MiB. A scan is not a
        snapshot: writes that land while it runs may or may not be seen, but
        no document appears twice.
        """
        _check_scan_sizes(batch_rows, parallel, read_ahead, limit)
        data = self._handle().scan(
            _scan_options(where, batch_rows, after, until, limit),
            _scan_columns(columns),
            parallel,
            read_ahead,
        )
        return ScanReader(data)

    def __enter__(self) -> Namespace:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class AsyncNamespace(_Handle):
    """A namespace for asyncio code. Every call is awaitable and never blocks the loop."""

    @classmethod
    async def create(
        cls,
        store: Store,
        id: str,
        schema: Schema,
        *,
        cache: Cache | None = None,
        read_budget: int | None = None,
        fetch: FetchPolicy | None = None,
        staleness: float | timedelta | None = None,
        maintenance: Maintenance | None = _AUTO,
    ) -> AsyncNamespace:
        """Create a namespace. Raises ``NamespaceExists`` if one is there.

        ``staleness`` lets queries use a view of the namespace up to this old
        (seconds or a ``timedelta``); the handle's own writes are always
        visible. ``None``, the default, loads the manifest on every query.

        ``maintenance`` starts a background loop that keeps the namespace
        compacted, indexed and collected, with one process at a time doing
        the work (see ``Maintenance``). Pass ``None`` to start none.
        """
        ns = await _itzma.Namespace.create_async(
            store._store,
            id,
            schema.dim,
            Metric(schema.metric).value,
            schema._attr_names(),
            indexed=sorted(schema.indexed),
            chunks=schema._chunks_json(),
            vector_fields=schema._vector_fields_json(),
            **_open_kwargs(cache, read_budget, fetch, staleness),
        )
        handle = cls(ns)
        handle._start_auto(maintenance)
        return handle

    @classmethod
    async def open(
        cls,
        store: Store,
        id: str,
        *,
        cache: Cache | None = None,
        read_budget: int | None = None,
        fetch: FetchPolicy | None = None,
        staleness: float | timedelta | None = None,
        maintenance: Maintenance | None = _AUTO,
    ) -> AsyncNamespace:
        """Open an existing namespace. Raises ``NamespaceNotFound`` if there is none.

        ``staleness`` lets queries use a view of the namespace up to this old
        (seconds or a ``timedelta``); the handle's own writes are always
        visible. ``None``, the default, loads the manifest on every query.

        ``maintenance`` starts a background loop that keeps the namespace
        compacted, indexed and collected, with one process at a time doing
        the work (see ``Maintenance``). Pass ``None`` to start none.
        """
        ns = await _itzma.Namespace.open_async(
            store._store, id, **_open_kwargs(cache, read_budget, fetch, staleness)
        )
        handle = cls(ns)
        handle._start_auto(maintenance)
        return handle

    async def upsert(
        self,
        data: Iterable[_input.Row] | Any | None = None,
        /,
        *,
        ids: Iterable[str] | None = None,
        vectors: Any | None = None,
        attrs: Iterable[Mapping[str, Any] | None] | None = None,
        sparse: Iterable[_input.SparseLike | None] | None = None,
        payloads: Iterable[bytes | bytearray | None] | None = None,
        key: str | None = None,
        retry_from: int | None = None,
        target_bytes: int = 33554432,
        depth: int = 2,
    ) -> int:
        """Write documents; see ``Namespace.upsert``."""
        batch = _input.to_batch(data, ids, vectors, attrs, sparse, payloads)
        return await self._handle().upsert_async(
            batch, key=key, retry_from=retry_from, target_bytes=target_bytes, depth=depth
        )

    async def delete(
        self, ids: Iterable[str], *, key: str | None = None, retry_from: int | None = None
    ) -> int:
        """Delete documents by id; returns the WAL sequence number."""
        return await self._handle().delete_async(_ids(ids), key=key, retry_from=retry_from)

    async def query(
        self,
        vector: _input.VectorLike | Any,
        top_k: int = 10,
        *,
        filter: Expr | None = None,
        rerank: int | None = 4,
        nprobe: int | None = None,
        exact: bool = False,
    ) -> Hits:
        """The ``top_k`` nearest documents to ``vector``; see ``Namespace.query``."""
        options = _query_options(filter, rerank, nprobe, exact)
        return Hits(
            await self._handle().query_async(_input.as_vector(vector), _top_k(top_k), options)
        )

    async def search(
        self,
        sources: Source | Sequence[Source],
        top_k: int = 10,
        *,
        filter: Expr | None = None,
        exhaustive: bool = False,
        trace: SearchTrace = "off",
        geo_distance: GeoDistance | None = None,
        fusion: Fusion | None = None,
        boosts: Sequence[Boost] = (),
        pins: Sequence[Pin] = (),
        base: Base | None = None,
        min_base: float | None = None,
        min_final: float | None = None,
        explain: bool = False,
        now: int | None = None,
        depth_policy: DepthPolicy | None = None,
        diversity: Diversity | None = None,
        assembly: ContextAssembly | None = None,
        cursor: str | None = None,
        facets: Sequence[Facet] = (),
        rerank: Rerank | None = None,
    ) -> SearchResponse:
        """Search one or several sources with optional rank fusion."""
        ranking = Ranking(boosts, pins, base, min_base, min_final, explain, now)
        request = _request_json(
            sources,
            _top_k(top_k),
            filter,
            fusion,
            exhaustive,
            trace,
            geo_distance,
            ranking,
            depth_policy,
            diversity,
            assembly,
            cursor,
            facets,
            rerank,
        )
        return SearchResponse._from_json(
            await self._handle().search_async(
                request,
                parents=_parent_handle(assembly),
                reranker=_rerank_handle(rerank, asyncio.get_running_loop()),
                graph=graph_handles(sources),
            )
        )

    async def query_sparse(
        self, terms: _input.SparseLike, top_k: int = 10, *, filter: Expr | None = None
    ) -> Hits:
        """Sparse top ``top_k``; see ``Namespace.query_sparse``."""
        data = await self._handle().query_sparse_async(
            list(terms), _top_k(top_k), _sparse_options(filter)
        )
        return Hits(data)

    async def search_batch(
        self, queries: Sequence[SearchQuery]
    ) -> list[SearchResponse | ItzmaError]:
        """Several searches on one snapshot; see ``Namespace.search_batch``."""
        built, handles, graphs, errors = batch_json(queries, asyncio.get_running_loop())
        text = await self._handle().search_batch_async(built, handles, graphs) if built else ""
        return batch_results(text, len(queries), errors)

    async def filter(
        self, where: Expr, *, limit: int = 100, after: str | None = None
    ) -> FilterPage:
        """Documents matching ``where``, in id order, ``limit`` at a time."""
        data = await self._handle().filter_async(where.to_json(), _filter_options(limit, after))
        return FilterPage(data)

    async def index(
        self,
        *,
        kind: Literal["sq8", "hnsw"] = "hnsw",
        min_rows: int = 4096,
        nlist: int | None = None,
        rebuild: bool = False,
        field: str | None = None,
    ) -> IndexReport:
        """Build and publish an index for each live segment that has none.

        ``field`` names a named vector field to index instead of the
        default vector; a segment with no vector for it is skipped."""
        options = _index_options(kind, min_rows, nlist, rebuild, field)
        return IndexReport(**json.loads(await self._handle().index_async(options)))

    async def get(
        self,
        ids: Iterable[str],
        *,
        attrs: bool | Sequence[str] = True,
        vectors: bool = False,
        sparse: bool = False,
        payload: bool = False,
    ) -> GetResult:
        """Records by id; see ``Namespace.get``."""
        options = _get_options(attrs, vectors, sparse, payload)
        return GetResult._from_json(await self._handle().get_async(_keys("get", ids), options))

    async def lookup(
        self,
        field: str,
        values: Iterable[str],
        *,
        attrs: bool | Sequence[str] = True,
        vectors: bool = False,
        sparse: bool = False,
        payload: bool = False,
    ) -> GetResult:
        """Records by an indexed key field; see ``Namespace.lookup``."""
        options = _get_options(attrs, vectors, sparse, payload)
        raw = await self._handle().lookup_async(field, _keys("lookup", values), options)
        return GetResult._from_json(raw)

    async def index_attrs(self, *, rebuild: bool = False) -> IndexAttrsReport:
        """Build and publish an attribute index for each segment, over the
        schema's indexed fields. A filter reads it to skip rows that cannot
        match; the answer is the same with or without it."""
        raw = await self._handle().index_attrs_async(json.dumps({"rebuild": rebuild}))
        return IndexAttrsReport(**json.loads(raw))

    async def index_sparse(self, *, rebuild: bool = False) -> IndexSparseReport:
        """Build and publish a sparse index for each segment with sparse vectors."""
        raw = await self._handle().index_sparse_async(json.dumps({"rebuild": rebuild}))
        return IndexSparseReport(**json.loads(raw))

    async def compact(
        self, *, max_segments: int = 8, max_segment_bytes: int = 128 << 20
    ) -> Compaction:
        """Fold the WAL tail into a segment, merging when there are too many.

        A merge reads each group under the handle's read budget, so it raises
        ``InvalidInput`` when ``max_segment_bytes`` is above that budget. A
        fold does not.
        """
        raw = await self._handle().compact_async(_compact_options(max_segments, max_segment_bytes))
        return Compaction._from(json.loads(raw))

    async def gc(
        self,
        *,
        min_age: timedelta = timedelta(hours=24),
        dry_run: bool = False,
        fence_wal: bool = False,
    ) -> GcReport:
        """Delete dead segments at least ``min_age`` old; optionally fence old WAL objects."""
        raw = await self._handle().gc_async(_gc_options(min_age, dry_run, fence_wal))
        return GcReport(**json.loads(raw))

    async def maintain(
        self,
        *,
        tail_objects: int = 64,
        tail_bytes: int = 64 << 20,
        tail_age: timedelta | None = None,
        max_segments: int = 8,
        max_segment_bytes: int = 128 << 20,
        gc: bool = True,
        gc_min_age: timedelta = timedelta(hours=24),
        gc_dry_run: bool = False,
        fence_wal: bool = False,
    ) -> MaintenanceReport:
        """Compact if a trigger is crossed, then collect. The one call to schedule."""
        options = _maintain_options(
            tail_objects,
            tail_bytes,
            tail_age,
            max_segments,
            max_segment_bytes,
            gc,
            gc_min_age,
            gc_dry_run,
            fence_wal,
        )
        return parse_maintenance(await self._handle().maintain_async(options))

    async def scan(
        self,
        *,
        where: Expr | None = None,
        columns: Sequence[str] | None = None,
        batch_rows: int = 8192,
        after: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        parallel: int = 4,
        read_ahead: int = 2,
    ) -> AsyncScanReader:
        """Every document, or those matching ``where``, as Arrow batches; see ``Namespace.scan``."""
        _check_scan_sizes(batch_rows, parallel, read_ahead, limit)
        data = await self._handle().scan_async(
            _scan_options(where, batch_rows, after, until, limit),
            _scan_columns(columns),
            parallel,
            read_ahead,
        )
        return AsyncScanReader(data)

    async def __aenter__(self) -> AsyncNamespace:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
