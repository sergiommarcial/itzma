"""Itzma: vector retrieval on object storage, embedded in your Python service."""

from itzma._itzma import __version__, configure
from itzma.exceptions import (
    BatchTooLarge,
    Contention,
    Corrupt,
    FormatTooNew,
    FormatTooOld,
    InvalidAttrs,
    InvalidInput,
    InvalidQuery,
    InvalidVector,
    ItzmaError,
    KeyConflict,
    NamespaceExists,
    NamespaceNotFound,
    ReadBudgetExceeded,
    StoreError,
)
from itzma.maintenance import Maintainer, Maintenance
from itzma.namespace import AsyncNamespace, Namespace
from itzma.predicate import Attr, Expr, attr
from itzma.reports import (
    Compaction,
    GcReport,
    IndexAttrsReport,
    IndexReport,
    IndexSparseReport,
    MaintenanceReport,
)
from itzma.results import FilterPage, Hit, Hits, Row
from itzma.scan import AsyncScanReader, ScanReader
from itzma.schema import AttrType, Metric, Schema
from itzma.search import Dense, SearchHit, SearchResponse, SearchTrace, Snapshot, Sparse
from itzma.store import Cache, FetchPolicy, Gate, Store

__all__ = [
    "AsyncNamespace",
    "AsyncScanReader",
    "Attr",
    "AttrType",
    "Cache",
    "Compaction",
    "Expr",
    "FetchPolicy",
    "FilterPage",
    "Gate",
    "GcReport",
    "Hit",
    "Hits",
    "IndexAttrsReport",
    "IndexReport",
    "IndexSparseReport",
    "Maintainer",
    "Maintenance",
    "MaintenanceReport",
    "Metric",
    "Namespace",
    "Row",
    "ScanReader",
    "Schema",
    "Store",
    "BatchTooLarge",
    "ItzmaError",
    "Contention",
    "Corrupt",
    "FormatTooNew",
    "FormatTooOld",
    "InvalidAttrs",
    "InvalidInput",
    "InvalidQuery",
    "InvalidVector",
    "KeyConflict",
    "NamespaceExists",
    "NamespaceNotFound",
    "ReadBudgetExceeded",
    "StoreError",
    "Dense",
    "SearchHit",
    "SearchResponse",
    "SearchTrace",
    "Snapshot",
    "Sparse",
    "__version__",
    "attr",
    "configure",
]
