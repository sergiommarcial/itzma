"""Searching with several sources and fusing their lists.

A source is a ``Dense`` vector, a ``Sparse`` query or a ``Lookup`` of key
values. ``Namespace.search`` runs them on one snapshot with one filter and
fuses their lists with reciprocal rank fusion (``Rrf``); every hit says which
sources returned it and where.
"""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from itzma.exceptions import InvalidInput, InvalidQuery, InvalidVector
from itzma.geo import GeoPoint


def _vector(vector: Any) -> list[float]:
    array = np.asarray(vector, dtype=np.float32)
    if array.ndim != 1:
        raise InvalidVector(f"a query vector must be 1-D, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise InvalidVector("a query vector must hold finite numbers")
    return [float(x) for x in array]


def _index(value: Any, what: str) -> int:
    """An integer option as a plain ``int`` (numpy integers included)."""
    try:
        return operator.index(value)
    except TypeError:
        raise InvalidInput(f"{what} must be an integer, got {value!r}") from None


def _int(value: Any, what: str) -> int | None:
    """``_index``, or ``None`` when the option was not given."""
    return None if value is None else _index(value, what)


def _weight(value: Any) -> float:
    try:
        weight = float(value)
    except (TypeError, ValueError):
        raise InvalidInput(f"a fusion weight must be a number, got {value!r}") from None
    if not math.isfinite(weight) or weight <= 0:
        raise InvalidQuery(f"a fusion weight must be finite and above 0, got {value!r}")
    return weight


def _f32(value: float | None) -> float | None:
    """A value the core computed as ``f32`` as the Python float ``Hit`` has,
    not the shortest decimal JSON printed for it."""
    return None if value is None else float(np.float32(value))


def _terms(terms: Mapping[int, float] | Sequence[tuple[int, float]]) -> list[list[int | float]]:
    pairs = terms.items() if isinstance(terms, Mapping) else terms
    wire: list[list[int | float]] = []
    for term, weight in pairs:
        if not math.isfinite(weight):
            raise InvalidVector("a sparse query's weights must be finite")
        wire.append([_index(term, "a term id"), float(weight)])
    return wire


@dataclass(frozen=True)
class Dense:
    """The ``vector``'s nearest records, through each segment's index where it has one.

    ``rerank`` is the candidates an index proposes per hit wanted (``None``
    proposes every row, so the answer equals a flat scan), ``nprobe`` the
    index partitions to read (``None`` lets the index choose) and ``exact``
    ignores indexes. ``depth`` is how many of its best eligible records the
    source gives fusion (``None``: ``max(2 * top_k, 20)``).
    """

    vector: Any
    rerank: int | None = 4
    nprobe: int | None = None
    exact: bool = False
    depth: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {
            "dense": {
                "vector": _vector(self.vector),
                "rerank": _int(self.rerank, "rerank"),
                "nprobe": _int(self.nprobe, "nprobe"),
                "exact": bool(self.exact),
                "depth": _int(self.depth, "depth"),
            }
        }


@dataclass(frozen=True)
class Sparse:
    """The records with the highest dot product against ``terms``, a mapping
    or list of ``(term id, weight)``. ``depth`` as for ``Dense``."""

    terms: Mapping[int, float] | Sequence[tuple[int, float]]
    depth: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {"sparse": {"vector": _terms(self.terms), "depth": _int(self.depth, "depth")}}


@dataclass(frozen=True)
class Lookup:
    """The records holding one of ``values`` in the indexed string (or set of
    strings) field ``field``, in the order the values are given. A lookup hit
    has no score or raw value of its own. ``depth`` as for ``Dense``."""

    field: str
    values: Sequence[str]
    depth: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        if isinstance(self.values, str):
            raise InvalidInput("a lookup takes a list of values, not one string")
        return {
            "lookup": {
                "field": self.field,
                "values": list(self.values),
                "depth": _int(self.depth, "depth"),
            }
        }


Source = Dense | Sparse | Lookup


@dataclass(frozen=True)
class Rrf:
    """Reciprocal rank fusion: a record's score is the sum over the sources
    that returned it of ``weight / (k + rank)``, rank counted from 1.

    ``weights`` has one entry per source (each finite and above 0); ``None``
    weighs every source 1.0.
    """

    k: int = 60
    weights: Sequence[float] | None = None

    def _to_wire(self) -> dict[str, Any]:
        weights = None if self.weights is None else [_weight(w) for w in self.weights]
        return {"rrf": {"k": _index(self.k, "k"), "weights": weights}}


Fusion = Rrf | Literal["single"]


@dataclass(frozen=True)
class GeoDistance:
    """Measure each hit's distance in metres on the ``geo_point`` field
    ``field`` from ``origin``. Experimental."""

    field: str
    origin: GeoPoint

    def _to_wire(self) -> dict[str, Any]:
        return {"field": self.field, "origin": {"lat": self.origin.lat, "lon": self.origin.lon}}


@dataclass(frozen=True)
class SourceMatch:
    """What one source said of a record: ``source`` is its position in the
    request, ``raw`` its own value (a distance for ``Dense``, a dot product
    for ``Sparse``, ``None`` for ``Lookup``) and ``rank`` the record's place
    in the source's list, from 1."""

    source: int
    raw: float | None
    rank: int


@dataclass(frozen=True)
class SearchHit:
    """One record a search returned. ``score`` is higher-is-better: ``-distance``
    for one dense source, the dot product for one sparse source, the fused
    score when fused, ``None`` for one lookup source."""

    id: str
    score: float | None
    sources: list[SourceMatch]
    attrs: dict[str, Any] | None
    geo_distance_m: float | None


@dataclass(frozen=True)
class Snapshot:
    """The manifest generation and last WAL sequence read by the search."""

    generation: int
    seq: int


SearchTrace = Literal["off", "counts", "ids"] | int


@dataclass(frozen=True)
class SearchResponse:
    """The hits, their snapshot, and the trace when requested."""

    hits: list[SearchHit]
    snapshot: Snapshot
    trace: dict[str, Any] | None

    @staticmethod
    def _from_json(text: str) -> SearchResponse:
        raw = json.loads(text)
        return SearchResponse(
            hits=[
                SearchHit(
                    id=hit["id"],
                    score=_f32(hit["score"]),
                    sources=[
                        SourceMatch(m["source"], _f32(m["raw"]), m["rank"]) for m in hit["sources"]
                    ],
                    attrs=hit["attrs"],
                    geo_distance_m=hit.get("geo_distance_m"),
                )
                for hit in raw["hits"]
            ],
            snapshot=Snapshot(raw["snapshot"]["generation"], raw["snapshot"]["seq"]),
            trace=raw.get("trace"),
        )


def _sources(sources: Source | Sequence[Source]) -> list[Source]:
    if isinstance(sources, (Dense, Sparse, Lookup)):
        return [sources]
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
        raise InvalidInput("search takes a Dense, Sparse or Lookup source, or a list of them")
    listed = list(sources)
    if not listed:
        raise InvalidInput("search needs at least one source")
    for source in listed:
        if not isinstance(source, (Dense, Sparse, Lookup)):
            raise InvalidInput(
                f"a source is a Dense, Sparse or Lookup, got {type(source).__name__}"
            )
    return listed


def _fusion(fusion: Fusion | None) -> Any:
    if fusion is None or fusion == "single":
        return fusion
    if isinstance(fusion, Rrf):
        return fusion._to_wire()
    raise InvalidInput('fusion is an Rrf, "single" or None')


def _trace(trace: SearchTrace) -> Any:
    if trace in ("off", "counts"):
        return trace
    if trace == "ids":
        return {"ids": {"max_per_stage": 1000}}
    if isinstance(trace, int) and not isinstance(trace, bool):
        return {"ids": {"max_per_stage": trace}}
    raise InvalidInput('trace is "off", "counts" or a number of ids to keep per stage')


def _request_json(
    sources: Source | Sequence[Source],
    top_k: int,
    filter: Any,
    fusion: Fusion | None,
    exhaustive: bool,
    trace: SearchTrace,
    geo_distance: GeoDistance | None,
) -> str:
    """The core's ``SearchRequest`` as JSON."""
    return json.dumps(
        {
            "top_k": _index(top_k, "top_k"),
            "sources": [source._to_wire() for source in _sources(sources)],
            "fusion": _fusion(fusion),
            "filter": None if filter is None else filter.to_dict(),
            "exhaustive": exhaustive,
            "trace": _trace(trace),
            "geo_distance": None if geo_distance is None else geo_distance._to_wire(),
        },
        allow_nan=False,
    )
