"""Searching with several sources, fusing their lists and ranking the result.

A source is a ``Dense`` vector, a ``Sparse`` query or a ``Lookup`` of key
values. ``Namespace.search`` runs them on one snapshot with one filter and
fuses their lists with reciprocal rank fusion (``Rrf``); every hit says which
sources returned it and where. ``boosts`` (``Match``, ``Freshness``,
``Proximity``) add explained terms to a base relevance, ``pins`` put named
records first when they are eligible, and each source can drop weak matches
by its own score.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from itzma.exceptions import InvalidInput, InvalidQuery, InvalidVector, ItzmaError
from itzma.geo import GeoPoint
from itzma.rerank import Rerank
from itzma.rerank import _handle as _rerank_handle
from itzma.rerank import _wire as _rerank_wire

if TYPE_CHECKING:
    from itzma.results import Record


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


def _finite(value: Any, what: str) -> float:
    """A finite number as a ``float``; anything else is a refused query."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InvalidInput(f"{what} must be a number, got {value!r}") from None
    if not math.isfinite(number):
        raise InvalidQuery(f"{what} must be finite, got {value!r}")
    return number


def _optional_finite(value: Any, what: str) -> float | None:
    return None if value is None else _finite(value, what)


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


def _named(label: str | None, max_bytes: int | None) -> dict[str, Any]:
    """A source's ``label`` and ``max_bytes``, left out of the request when unset."""
    wire: dict[str, Any] = {}
    if label is not None:
        if not isinstance(label, str):
            raise InvalidInput(f"a label is a string, got {type(label).__name__}")
        wire["label"] = label
    if max_bytes is not None:
        wire["max_bytes"] = _index(max_bytes, "max_bytes")
    return wire


@dataclass(frozen=True)
class Dense:
    """The ``vector``'s nearest records, through each segment's index where it has one.

    ``rerank`` is the candidates an index proposes per hit wanted (``None``
    proposes every row, so the answer equals a flat scan), ``nprobe`` the
    index partitions to read (``None`` lets the index choose) and ``exact``
    ignores indexes. ``depth`` is how many of its best eligible records the
    source gives fusion (``None``: the request's ``DepthPolicy``, by default
    ``max(2 * top_k, 20)``). ``max_distance``
    drops a match whose distance is above it, before fusion, in the metric's
    own units (equal passes). ``label`` names the source: each ``SourceMatch``
    and trace entry it produced carries it, and labels in one request must
    differ. ``max_bytes`` caps what the source reads within the request's
    budget: past it the source stops widening, the answer is still returned,
    and the source is listed in ``SearchResponse.truncated_sources``.
    """

    vector: Any
    rerank: int | None = 4
    nprobe: int | None = None
    exact: bool = False
    depth: int | None = None
    max_distance: float | None = None
    label: str | None = None
    max_bytes: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {
            "dense": {
                "vector": _vector(self.vector),
                "rerank": _int(self.rerank, "rerank"),
                "nprobe": _int(self.nprobe, "nprobe"),
                "exact": bool(self.exact),
                "depth": _int(self.depth, "depth"),
                "max_distance": _optional_finite(self.max_distance, "max_distance"),
                **_named(self.label, self.max_bytes),
            }
        }


@dataclass(frozen=True)
class Sparse:
    """The records with the highest dot product against ``terms``, a mapping
    or list of ``(term id, weight)``. ``depth`` as for ``Dense``;
    ``min_score`` drops a match whose dot product is below it, before fusion
    (equal passes). ``label`` and ``max_bytes`` as for ``Dense``."""

    terms: Mapping[int, float] | Sequence[tuple[int, float]]
    depth: int | None = None
    min_score: float | None = None
    label: str | None = None
    max_bytes: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {
            "sparse": {
                "vector": _terms(self.terms),
                "depth": _int(self.depth, "depth"),
                "min_score": _optional_finite(self.min_score, "min_score"),
                **_named(self.label, self.max_bytes),
            }
        }


@dataclass(frozen=True)
class Lookup:
    """The records holding one of ``values`` in the indexed string (or set of
    strings) field ``field``, in the order the values are given. A lookup hit
    has no score or raw value of its own. ``depth`` and ``label`` as for
    ``Dense`` (a lookup takes no ``max_bytes``)."""

    field: str
    values: Sequence[str]
    depth: int | None = None
    label: str | None = None

    def _to_wire(self) -> dict[str, Any]:
        if isinstance(self.values, str):
            raise InvalidInput("a lookup takes a list of values, not one string")
        return {
            "lookup": {
                "field": self.field,
                "values": list(self.values),
                "depth": _int(self.depth, "depth"),
                **_named(self.label, None),
            }
        }


@dataclass(frozen=True)
class Named:
    """The nearest vectors of the named vector field ``field``, ranked
    with that field's own dimension and metric. A record without a vector for the
    field is never a candidate. ``rerank``, ``nprobe``, ``exact``, ``depth``,
    ``max_distance``, ``label`` and ``max_bytes`` are as for ``Dense``."""

    field: str
    vector: Any
    rerank: int | None = 4
    nprobe: int | None = None
    exact: bool = False
    depth: int | None = None
    max_distance: float | None = None
    label: str | None = None
    max_bytes: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {
            "named": {
                "field": self.field,
                "vector": _vector(self.vector),
                "rerank": _int(self.rerank, "rerank"),
                "nprobe": _int(self.nprobe, "nprobe"),
                "exact": bool(self.exact),
                "depth": _int(self.depth, "depth"),
                "max_distance": _optional_finite(self.max_distance, "max_distance"),
                **_named(self.label, self.max_bytes),
            }
        }


@dataclass(frozen=True)
class Facet:
    """Count the values of the attribute ``field``, returning the
    ``limit`` most frequent, ties by value. ``scope`` is what is counted:
    ``"eligible"`` every live record passing the filter, ``"candidates"`` the
    window the sources returned, ``"page"`` the returned hits. ``ranges`` are
    ascending bucket edges for a number field."""

    field: str
    scope: Literal["eligible", "candidates", "page"] = "eligible"
    limit: int = 10
    ranges: Sequence[float] | None = None

    def _to_wire(self) -> dict[str, Any]:
        if self.scope not in ("eligible", "candidates", "page"):
            raise InvalidInput('a facet scope is "eligible", "candidates" or "page"')
        wire: dict[str, Any] = {
            "field": self.field,
            "scope": self.scope,
            "limit": _index(self.limit, "limit"),
        }
        if self.ranges is not None:
            wire["ranges"] = [_optional_finite(edge, "ranges") for edge in self.ranges]
        return wire


@dataclass(frozen=True)
class FacetCount:
    """One value of a facet and how many records hold it; a ranged facet's
    value is ``{"from": .., "to": ..}`` with ``None`` for an open end."""

    value: Any
    count: int


@dataclass(frozen=True)
class FacetResult:
    """A facet's counts and what they were counted over. ``null`` and
    ``missing`` count records with a null or no value, ``other`` those whose
    value fell past ``limit``."""

    field: str
    scope: Literal["eligible", "candidates", "page"]
    counts: list[FacetCount]
    null: int
    missing: int
    other: int

    @staticmethod
    def _from(raw: Mapping[str, Any]) -> FacetResult:
        return FacetResult(
            raw["field"],
            raw["scope"],
            [FacetCount(c["value"], c["count"]) for c in raw["counts"]],
            raw["null"],
            raw["missing"],
            raw["other"],
        )


@dataclass(frozen=True)
class Similar:
    """The records like the stored record ``id``: its own vector,
    read at the request's snapshot, searched as ``Dense`` is, or as ``Named``
    when ``field`` names a vector field. The seed itself is never returned. A
    seed that is missing, fails the filter or has no vector for the field gives
    an empty source. ``rerank``, ``nprobe``, ``exact``, ``depth``,
    ``max_distance``, ``label`` and ``max_bytes`` are as for ``Dense``."""

    id: str
    field: str | None = None
    rerank: int | None = 4
    nprobe: int | None = None
    exact: bool = False
    depth: int | None = None
    max_distance: float | None = None
    label: str | None = None
    max_bytes: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "id": self.id,
            "rerank": _int(self.rerank, "rerank"),
            "nprobe": _int(self.nprobe, "nprobe"),
            "exact": bool(self.exact),
            "depth": _int(self.depth, "depth"),
            "max_distance": _optional_finite(self.max_distance, "max_distance"),
            **_named(self.label, self.max_bytes),
        }
        if self.field is not None:
            wire["field"] = self.field
        return {"similar": wire}


@dataclass(frozen=True)
class GeoNearest:
    """The records nearest ``origin`` in the ``geo_point`` field ``field``
    (experimental like every geo feature): exact, whatever the
    segments, by haversine metres then id. The request's filter applies; a
    record with no point is never a candidate. A hit's ``SourceMatch.raw`` is
    the distance in metres. ``depth`` and ``label`` are as for ``Dense``."""

    field: str
    origin: GeoPoint
    depth: int | None = None
    label: str | None = None

    def _to_wire(self) -> dict[str, Any]:
        if not isinstance(self.origin, GeoPoint):
            raise InvalidInput(f"origin is a GeoPoint, got {type(self.origin).__name__}")
        return {
            "geo_nearest": {
                "field": self.field,
                "origin": {"lat": self.origin.lat, "lon": self.origin.lon},
                "depth": _int(self.depth, "depth"),
                **_named(self.label, None),
            }
        }


class _Handled(Protocol):
    """A ``Namespace`` or ``AsyncNamespace``."""

    def _handle(self) -> Any: ...


@dataclass(frozen=True)
class EdgeSpec:
    """Where a ``Graph`` source reads its edges ``namespace`` holds
    one record per edge, with ``src`` and ``dst`` indexed string attributes, a
    string ``rel`` and a number ``weight`` (named by the other fields). The
    namespace is read at its own state, named in
    ``SearchResponse.graph_snapshot``. ``filter`` (an expression over the edge
    records' attributes) limits which edges the walk may cross: it is applied
    to each edge a hop reads and before the ``fan_out`` cut, so the cut counts
    only edges that pass. A client that keeps time in edge attributes asks a
    historical question this way."""

    namespace: _Handled
    src: str = "src"
    dst: str = "dst"
    rel: str = "rel"
    weight: str = "weight"
    filter: Any = None

    def _to_wire(self) -> dict[str, Any]:
        if not hasattr(self.namespace, "_handle"):
            raise InvalidInput("edges are read from a Namespace or AsyncNamespace")
        wire: dict[str, Any] = {
            "src": self.src,
            "dst": self.dst,
            "rel": self.rel,
            "weight": self.weight,
        }
        if self.filter is not None:
            wire["filter"] = self.filter.to_dict()
        return wire


@dataclass(frozen=True)
class NearestSeeds:
    """Start a ``Graph`` walk at the ``k`` entities of ``entities`` nearest the
    source's ``vector`` (1 to 64; the default is 3)."""

    entities: _Handled
    k: int = 3


@dataclass(frozen=True)
class SeedsFromSource:
    """Start a ``Graph`` walk at the entities named by the ``link`` attribute of
    the best ``k`` hits (1 to 64; the default is 3) of another source of the
    same request, given by its position in ``sources``. That source runs first,
    and cannot be a ``Graph``."""

    source: int
    k: int = 3


@dataclass(frozen=True)
class Graph:
    """The records that mention what a bounded walk over edge records reaches,
    ranked against ``vector``. The walk starts at ``seeds`` (entity
    ids, ``NearestSeeds`` or ``SeedsFromSource``), follows up to ``hops`` (1 or 2) hops of
    ``edges`` in ``direction`` (``"out"``, ``"in"`` or ``"both"``), optionally
    only the relation types in ``rel``, keeps the ``fan_out`` heaviest new
    entities per hop (weight, then id; the cut is reported in
    ``SearchResponse.truncated_sources``), and returns the records whose
    ``link`` set attribute (an indexed ``set<string>``) names a visited entity.
    The request's filter applies to those records, and its ``diversity`` is the
    one place a group cap goes. A request has at most one ``Graph`` source. A
    cursor pages it on the edges its first page read, and expires if they are
    written to after that.
    ``rerank``, ``nprobe``, ``depth``, ``max_distance``, ``label`` and
    ``max_bytes`` are as for ``Dense``."""

    seeds: Sequence[str] | NearestSeeds | SeedsFromSource
    edges: EdgeSpec
    vector: Any
    link: str = "entities"
    hops: int = 1
    direction: Literal["out", "in", "both"] = "both"
    rel: Sequence[str] | None = None
    fan_out: int = 50
    rerank: int | None = 4
    nprobe: int | None = None
    depth: int | None = None
    max_distance: float | None = None
    label: str | None = None
    max_bytes: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        if not isinstance(self.edges, EdgeSpec):
            raise InvalidInput(f"edges is an EdgeSpec, got {type(self.edges).__name__}")
        if isinstance(self.seeds, NearestSeeds):
            seeds: dict[str, Any] = {"nearest": {"k": _index(self.seeds.k, "k")}}
        elif isinstance(self.seeds, SeedsFromSource):
            seeds = {
                "from_source": {
                    "source": _index(self.seeds.source, "source"),
                    "k": _index(self.seeds.k, "k"),
                }
            }
        elif isinstance(self.seeds, (str, bytes)) or not isinstance(self.seeds, Sequence):
            raise InvalidInput("seeds is a list of entity ids, NearestSeeds or SeedsFromSource")
        else:
            seeds = {"ids": [str(seed) for seed in self.seeds]}
        if self.direction not in ("out", "in", "both"):
            raise InvalidInput('direction is "out", "in" or "both"')
        wire: dict[str, Any] = {
            "seeds": seeds,
            "edges": self.edges._to_wire(),
            "vector": _vector(self.vector),
            "link": self.link,
            "hops": _index(self.hops, "hops"),
            "direction": self.direction,
            "fan_out": _index(self.fan_out, "fan_out"),
            "rerank": _int(self.rerank, "rerank"),
            "nprobe": _int(self.nprobe, "nprobe"),
            "depth": _int(self.depth, "depth"),
            "max_distance": _optional_finite(self.max_distance, "max_distance"),
            **_named(self.label, self.max_bytes),
        }
        if self.rel is not None:
            if isinstance(self.rel, str):
                raise InvalidInput("rel takes a list of relation types, not one string")
            wire["rel"] = [str(rel) for rel in self.rel]
        return {"graph": wire}

    def _handles(self) -> tuple[Any, Any | None]:
        """The bridge handles of the edges and, for nearest seeds, the entities."""
        entities = self.seeds.entities if isinstance(self.seeds, NearestSeeds) else None
        if entities is not None and not hasattr(entities, "_handle"):
            raise InvalidInput("nearest seeds read a Namespace or AsyncNamespace")
        return (
            self.edges.namespace._handle(),
            None if entities is None else entities._handle(),
        )


Source = Dense | Sparse | Lookup | Named | Similar | GeoNearest | Graph
_SOURCES = (Dense, Sparse, Lookup, Named, Similar, GeoNearest, Graph)


def graph_handles(sources: Source | Sequence[Source]) -> tuple[Any, Any | None] | None:
    """The namespaces the request's graph source reads, for the bridge call."""
    graphs = [source for source in _sources(sources) if isinstance(source, Graph)]
    if len(graphs) > 1:
        raise InvalidInput("a request has at most one Graph source")
    return graphs[0]._handles() if graphs else None


@dataclass(frozen=True)
class DepthPolicy:
    """How deep a source goes when it names no ``depth``: ``max(factor * top_k, min)``.

    The default is ``max(2 * top_k, 20)``. On BEIR scifact the fused answer's
    nDCG@10 was best at depth 10 and 20 and no better deeper, while the cost
    grew; the factor leaves room for boosts and pins. One dataset says little
    about another, so measure with ``examples/hybrid_recall.rs``. Applies to a
    fused or boosted request; a plain one-source search returns ``top_k``.
    """

    factor: int = 2
    min: int = 20

    def _to_wire(self) -> dict[str, int]:
        return {"factor": _index(self.factor, "factor"), "min": _index(self.min, "min")}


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


@dataclass(frozen=True)
class BestRank:
    """A record's rank is its best rank in any source and its score is
    ``1 / rank``. Ties go to the record more sources returned, then to the
    smaller id. Suits several phrasings of one question better than ``Rrf``,
    which rewards a record for being found twice."""

    def _to_wire(self) -> str:
        return "best_rank"


Fusion = Rrf | BestRank | Literal["single"]


@dataclass(frozen=True)
class Match:
    """A boost adding ``weight`` to a record ``predicate`` (an ``attr()``
    expression) is true for; a negative weight buries it. ``label`` names the
    term in an explanation (``"match"`` when ``None``)."""

    predicate: Any
    weight: float
    label: str | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {
            "match": {
                "predicate": self.predicate.to_dict(),
                "weight": _finite(self.weight, "a boost weight"),
                "label": self.label,
            }
        }


@dataclass(frozen=True)
class Freshness:
    """A boost adding ``weight * 0.5 ** (age / half_life_secs)`` for the
    ``number`` field ``field`` holding epoch seconds. ``origin`` is the time
    age is measured from (``None``: the search's ``now``, which the response
    reports). A record with no value adds nothing."""

    field: str
    half_life_secs: float
    weight: float
    origin: int | None = None
    label: str | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {
            "freshness": {
                "field": self.field,
                "origin": _int(self.origin, "origin"),
                "half_life_secs": _finite(self.half_life_secs, "half_life_secs"),
                "weight": _finite(self.weight, "a boost weight"),
                "label": self.label,
            }
        }


Decay = Literal["exponential", "gaussian", "linear"]


@dataclass(frozen=True)
class Proximity:
    """A boost adding ``weight * decay(distance / scale_m)`` for the
    ``geo_point`` field ``field``, the distance in metres from ``origin``
    (experimental, like every geo feature). ``decay`` is ``"exponential"``,
    ``"gaussian"`` or ``"linear"``. A record with no location adds nothing."""

    field: str
    origin: GeoPoint
    scale_m: float
    weight: float
    decay: Decay = "exponential"
    label: str | None = None

    def _to_wire(self) -> dict[str, Any]:
        if self.decay not in ("exponential", "gaussian", "linear"):
            raise InvalidInput('decay is "exponential", "gaussian" or "linear"')
        return {
            "proximity": {
                "field": self.field,
                "origin": {"lat": self.origin.lat, "lon": self.origin.lon},
                "scale_m": _finite(self.scale_m, "scale_m"),
                "decay": self.decay,
                "weight": _finite(self.weight, "a boost weight"),
                "label": self.label,
            }
        }


Boost = Match | Freshness | Proximity


@dataclass(frozen=True)
class PinIds:
    """Put the records with these ids first, in this order, when they are
    eligible (the filter still applies to them)."""

    ids: Sequence[str]

    def _to_wire(self) -> dict[str, Any]:
        if isinstance(self.ids, str):
            raise InvalidInput("a pin takes a list of ids, not one string")
        return {"ids": list(self.ids)}


@dataclass(frozen=True)
class PinLookup:
    """Put the records holding one of ``values`` in the indexed key field
    ``field`` first, in value order then id, when they are eligible."""

    field: str
    values: Sequence[str]

    def _to_wire(self) -> dict[str, Any]:
        if isinstance(self.values, str):
            raise InvalidInput("a pin takes a list of values, not one string")
        return {"lookup": {"field": self.field, "values": list(self.values)}}


Pin = PinIds | PinLookup

Base = Literal["similarity", "min_max", "rrf"]


@dataclass(frozen=True)
class Contribution:
    """One boost's term for one hit: its ``label``, what it was computed from
    (``input`` is ``{"matched": bool}``, ``{"distance_m": x}``,
    ``{"age_secs": x}`` or ``"missing"``) and what it ``value`` added."""

    label: str
    input: Any
    value: float


@dataclass(frozen=True)
class Explanation:
    """Where a hit's score came from: the ``base`` relevance (``base_kind``
    names its normalization, ``None`` when the request asked for none), each
    boost's ``contributions`` in order, the ``final_score``, and whether a
    pin put the hit where it is. Values are ``None`` for a hit no source
    scored."""

    base_kind: str | None
    base: float | None
    contributions: list[Contribution]
    final_score: float | None
    pinned: bool
    reranked: float | None = None

    @staticmethod
    def _from_json(raw: Mapping[str, Any]) -> Explanation:
        return Explanation(
            base_kind=raw["base"]["kind"],
            base=_f32(raw["base"]["value"]),
            contributions=[
                Contribution(c["label"], c["input"], _f32(c["value"]) or 0.0)
                for c in raw["contributions"]
            ],
            final_score=_f32(raw["final_score"]),
            pinned=raw["pinned"],
            reranked=_f32(raw.get("reranked")),
        )


@dataclass(frozen=True)
class GeoDistance:
    """Measure each hit's distance in metres on the ``geo_point`` field
    ``field`` from ``origin``. Experimental."""

    field: str
    origin: GeoPoint

    def _to_wire(self) -> dict[str, Any]:
        return {"field": self.field, "origin": {"lat": self.origin.lat, "lon": self.origin.lon}}


@dataclass(frozen=True)
class GroupBy:
    """At most ``cap`` hits per value of the ``field`` attribute (a string, number or
    bool; a set type is refused). A record with no value is a group of its own unless
    ``missing="shared"``, which puts them all in one."""

    field: str
    cap: int
    missing: Literal["own", "shared"] = "own"

    def _to_wire(self) -> dict[str, Any]:
        if self.missing not in ("own", "shared"):
            raise InvalidInput('missing is "own" or "shared"')
        return {"field": self.field, "cap": _index(self.cap, "cap"), "missing": self.missing}


@dataclass(frozen=True)
class Fingerprint:
    """What makes two candidates the same content: ``Fingerprint.field(name)``, equal
    values of a string attribute the application fills with a content hash, or
    ``Fingerprint.near_duplicate(max_distance)``, exact vectors within that distance
    (inclusive) under the namespace's metric. The better ranked of two stays."""

    _wire: dict[str, Any]

    @staticmethod
    def field(name: str) -> Fingerprint:
        return Fingerprint({"field": name})

    @staticmethod
    def near_duplicate(max_distance: float) -> Fingerprint:
        return Fingerprint(
            {"near_duplicate": {"max_distance": _finite(max_distance, "max_distance")}}
        )

    def _to_wire(self) -> dict[str, Any]:
        return self._wire


@dataclass(frozen=True)
class Mmr:
    """Maximal marginal relevance: each next hit maximizes ``lambda_ * relevance - (1 -
    lambda_) * similarity to the hits already picked``. ``lambda_`` is in [0, 1];
    ``None`` is the core's default (0.7). Similarity is cosine of the exact vectors
    whatever the metric, and a group cap or fingerprint still constrains the choice."""

    lambda_: float | None = None

    def _to_wire(self) -> dict[str, Any]:
        if self.lambda_ is None:
            return {}
        return {"lambda": _finite(self.lambda_, "lambda_")}


@dataclass(frozen=True)
class Expansion:
    """How far a short page extends its sources: up to ``max_rounds`` rounds, each
    doubling every source's depth, and no source asked for more than
    ``max_candidates``. ``max_rounds=0`` turns expansion off."""

    max_rounds: int = 3
    max_candidates: int = 1000

    def _to_wire(self) -> dict[str, int]:
        return {
            "max_rounds": _index(self.max_rounds, "max_rounds"),
            "max_candidates": _index(self.max_candidates, "max_candidates"),
        }


@dataclass(frozen=True)
class Diversity:
    """Keep a page from being right record by record and poor as a whole: a
    cap per group, content fingerprints and MMR, applied after pins. When that leaves
    the page short, the sources are extended in bounded rounds; the answer is the same
    request at the final depth. ``SearchResponse.rounds`` says how many rounds ran, each
    doubling every source's depth up to ``max_candidates``."""

    group_by: GroupBy | None = None
    fingerprint: Fingerprint | None = None
    mmr: Mmr | None = None
    expansion: Expansion = Expansion()

    def _to_wire(self) -> dict[str, Any]:
        for name, value, kind in (
            ("group_by", self.group_by, GroupBy),
            ("fingerprint", self.fingerprint, Fingerprint),
            ("mmr", self.mmr, Mmr),
            ("expansion", self.expansion, Expansion),
        ):
            if not isinstance(value, kind) and (value is not None or name == "expansion"):
                raise InvalidInput(f"{name} is a {kind.__name__}, got {type(value).__name__}")
        wire: dict[str, Any] = {"expansion": self.expansion._to_wire()}
        if self.group_by is not None:
            wire["group_by"] = self.group_by._to_wire()
        if self.fingerprint is not None:
            wire["fingerprint"] = self.fingerprint._to_wire()
        if self.mmr is not None:
            wire["mmr"] = self.mmr._to_wire()
        return wire


@dataclass(frozen=True)
class Budget:
    """How much a context may hold: at most ``max_bytes`` of payload and
    at most ``max_units`` of the ``number`` attribute named by ``units_field`` (token
    counts the application stored at write time; Itzma has no tokenizer). Chunks are
    placed in a fixed order, matches first, and one that does not fit is skipped whole,
    never cut."""

    max_bytes: int | None = None
    max_units: int | None = None
    units_field: str | None = None

    def _to_wire(self) -> dict[str, Any]:
        if (self.max_units is None) != (self.units_field is None):
            raise InvalidInput("max_units and units_field go together")
        wire: dict[str, Any] = {}
        if self.max_bytes is not None:
            wire["max_bytes"] = _index(self.max_bytes, "max_bytes")
        if self.max_units is not None:
            wire["max_units"] = {
                "field": self.units_field,
                "max": _index(self.max_units, "max_units"),
            }
        return wire


@dataclass(frozen=True)
class ContextHydrate:
    """What each chunk and parent record of a context carries: ``attrs`` (``True``
    for all, ``False`` for none, or field names), the ``payload`` (on by default) and
    the ``vectors`` (off)."""

    attrs: bool | Sequence[str] = True
    payload: bool = True
    vectors: bool = False

    def _to_wire(self) -> dict[str, Any]:
        if isinstance(self.attrs, str):
            raise InvalidInput("attrs takes True, False or a list of field names, not one string")
        attrs: Any = (
            "All"
            if self.attrs is True
            else "None"
            if self.attrs is False
            else {"Fields": list(self.attrs)}
        )
        return {"attrs": attrs, "payload": self.payload, "vectors": self.vectors}


class ParentNamespace(Protocol):
    """A ``Namespace`` or ``AsyncNamespace``, for ``ContextAssembly.parents``."""

    def _handle(self) -> Any: ...


@dataclass(frozen=True)
class ContextAssembly:
    """Return, beside the hits, a context built from them: each matched
    chunk's ``window`` neighbours on each side (at most 32), merged into ordered
    windows per parent document, with the parent's own record when ``parents`` is
    ``"same_namespace"`` (its id is the chunk ids' prefix) or a ``Namespace`` or
    ``AsyncNamespace`` of parent records (read at that namespace's own state when the
    request reaches it, and named in the response's ``parent_snapshot``). Everything it
    adds passes the request's filter, and a chunk that does not, does not exist or does
    not fit the ``budget`` ends its window and leaves no marker. It never changes which
    hits are on the page, their order or their scores. In a namespace with no
    ``ChunkIds`` every hit is its own parent."""

    window: int
    parents: Literal["none", "same_namespace"] | ParentNamespace = "none"
    budget: Budget | None = None
    hydrate: ContextHydrate = ContextHydrate()

    def _to_wire(self) -> dict[str, Any]:
        if self._parent_handle() is None and self.parents not in ("none", "same_namespace"):
            raise InvalidInput('parents is "none", "same_namespace" or a namespace')
        if self.budget is not None and not isinstance(self.budget, Budget):
            raise InvalidInput(f"budget is a Budget, got {type(self.budget).__name__}")
        if not isinstance(self.hydrate, ContextHydrate):
            raise InvalidInput(f"hydrate is a ContextHydrate, got {type(self.hydrate).__name__}")
        wire: dict[str, Any] = {
            "window": _index(self.window, "window"),
            "parents": "namespace" if self._parent_handle() is not None else self.parents,
            "hydrate": self.hydrate._to_wire(),
        }
        if self.budget is not None:
            wire["budget"] = self.budget._to_wire()
        return wire

    def _parent_handle(self) -> Any | None:
        """The bridge handle of the namespace parents come from, if one was given."""
        if isinstance(self.parents, str):
            return None
        return self.parents._handle() if hasattr(self.parents, "_handle") else None


@dataclass(frozen=True)
class Evidence:
    """Where a matched chunk stood on the page: its ``rank`` from 1 and its ``score``."""

    rank: int
    score: float


@dataclass(frozen=True)
class ContextChunk:
    """One chunk of a context: a hit (it has ``evidence``) or a neighbour added around
    one. ``position`` is its place in its parent (0 for a hit that is no chunk)."""

    id: str
    position: int
    evidence: Evidence | None
    attrs: dict[str, Any] | None
    vector: list[float] | None
    payload: bytes | None


@dataclass(frozen=True)
class Window:
    """A run of adjacent chunks of one parent, ``first`` to ``last`` by position."""

    first: int
    last: int
    chunks: list[ContextChunk]


@dataclass(frozen=True)
class ParentContext:
    """What came back for one parent document: its record (``parent``, when parents
    are read and it passes the filter), its best hit's rank and its windows."""

    parent_id: str
    parent: Record | None
    best_rank: int
    windows: list[Window]

    @staticmethod
    def _from(raw: Mapping[str, Any]) -> ParentContext:
        # results imports this module for `Snapshot`, so the import waits.
        from itzma.results import Record

        return ParentContext(
            parent_id=raw["parent_id"],
            parent=None if raw.get("parent") is None else Record._from(raw["parent"]),
            best_rank=raw["best_rank"],
            windows=[
                Window(
                    first=window["first"],
                    last=window["last"],
                    chunks=[
                        ContextChunk(
                            id=chunk["id"],
                            position=chunk["position"],
                            evidence=(
                                None
                                if chunk.get("evidence") is None
                                else Evidence(
                                    chunk["evidence"]["rank"],
                                    _f32(chunk["evidence"]["score"]) or 0.0,
                                )
                            ),
                            attrs=chunk.get("attrs"),
                            vector=chunk.get("vector"),
                            payload=(
                                None
                                if chunk.get("payload") is None
                                else base64.b64decode(chunk["payload"], validate=True)
                            ),
                        )
                        for chunk in window["chunks"]
                    ],
                )
                for window in raw["windows"]
            ],
        )


@dataclass(frozen=True)
class GroupCount:
    """How many candidates a returned group had in the window the sources gave: a
    window count, not a count over the collection."""

    group: Any
    candidates: int


@dataclass(frozen=True)
class SourceMatch:
    """What one source said of a record: ``source`` is its position in the
    request, ``raw`` its own value (a distance for ``Dense``, a dot product
    for ``Sparse``, ``None`` for ``Lookup``) and ``rank`` the record's place
    in the source's list, from 1. ``label`` is the name the request gave the
    source, if any."""

    source: int
    raw: float | None
    rank: int
    label: str | None = None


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
    explanation: Explanation | None = None
    group: Any = None


@dataclass(frozen=True)
class Snapshot:
    """The manifest generation and last WAL sequence read by the search."""

    generation: int
    seq: int


SearchTrace = Literal["off", "counts", "ids"] | int


@dataclass(frozen=True)
class RerankReport:
    """What the rerank stage did: the model's ``name``, the
    ``window`` the request asked for, how many candidates it ``scored`` (0
    after a fallback) and whether it ``fell_back`` to the boosted order."""

    name: str
    window: int
    scored: int
    fell_back: bool


@dataclass(frozen=True)
class SearchResponse:
    """The hits, their snapshot and, when asked for, the ``trace`` as the core
    reports it. A ``Graph`` source also gives ``graph_snapshot``, the state of
    the edges namespace its walk read."""

    hits: list[SearchHit]
    snapshot: Snapshot
    trace: dict[str, Any] | None
    now: int | None = None
    group_counts: list[GroupCount] = field(default_factory=list)
    truncated: Literal["rounds", "candidates"] | None = None
    rounds: int = 0
    context: list[ParentContext] = field(default_factory=list)
    parent_snapshot: Snapshot | None = None
    truncated_sources: list[int] = field(default_factory=list)
    next: str | None = None
    facets: list[FacetResult] = field(default_factory=list)
    rerank: RerankReport | None = None
    graph_snapshot: Snapshot | None = None

    @staticmethod
    def _from_json(text: str) -> SearchResponse:
        return SearchResponse._from_raw(json.loads(text))

    @staticmethod
    def _from_raw(raw: Mapping[str, Any]) -> SearchResponse:
        return SearchResponse(
            hits=[
                SearchHit(
                    id=hit["id"],
                    score=_f32(hit["score"]),
                    sources=[
                        SourceMatch(m["source"], _f32(m["raw"]), m["rank"], m.get("label"))
                        for m in hit["sources"]
                    ],
                    attrs=hit["attrs"],
                    geo_distance_m=hit.get("geo_distance_m"),
                    explanation=(
                        None
                        if hit.get("explanation") is None
                        else Explanation._from_json(hit["explanation"])
                    ),
                    group=hit.get("group"),
                )
                for hit in raw["hits"]
            ],
            snapshot=Snapshot(raw["snapshot"]["generation"], raw["snapshot"]["seq"]),
            trace=raw.get("trace"),
            now=raw.get("now"),
            group_counts=[
                GroupCount(count["group"], count["candidates"])
                for count in raw.get("group_counts", [])
            ],
            truncated=raw.get("truncated"),
            rounds=raw.get("rounds", 0),
            context=[ParentContext._from(parent) for parent in raw.get("context", [])],
            parent_snapshot=(
                None
                if raw.get("parent_snapshot") is None
                else Snapshot(raw["parent_snapshot"]["generation"], raw["parent_snapshot"]["seq"])
            ),
            truncated_sources=list(raw.get("truncated_sources", [])),
            next=raw.get("next"),
            facets=[FacetResult._from(facet) for facet in raw.get("facets", [])],
            rerank=None if raw.get("rerank") is None else RerankReport(**raw["rerank"]),
            graph_snapshot=(
                None
                if raw.get("graph_snapshot") is None
                else Snapshot(raw["graph_snapshot"]["generation"], raw["graph_snapshot"]["seq"])
            ),
        )


def _sources(sources: Source | Sequence[Source]) -> list[Source]:
    if isinstance(sources, _SOURCES):
        return [sources]
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
        raise InvalidInput(
            "search takes a Dense, Sparse, Lookup, Named, Similar, GeoNearest or Graph source, "
            "or a list of them"
        )
    listed = list(sources)
    if not listed:
        raise InvalidInput("search needs at least one source")
    for source in listed:
        if not isinstance(source, _SOURCES):
            raise InvalidInput(
                "a source is a Dense, Sparse, Lookup, Named, Similar, GeoNearest or Graph, "
                f"got {type(source).__name__}"
            )
    return listed


def _fusion(fusion: Fusion | None) -> Any:
    if fusion is None or fusion == "single":
        return fusion
    if isinstance(fusion, (Rrf, BestRank)):
        return fusion._to_wire()
    raise InvalidInput('fusion is an Rrf, a BestRank, "single" or None')


def _depth_policy(policy: DepthPolicy | None) -> Any:
    if policy is None:
        return None
    if not isinstance(policy, DepthPolicy):
        raise InvalidInput(f"depth_policy is a DepthPolicy, got {type(policy).__name__}")
    return policy._to_wire()


def _diversity(diversity: Diversity | None) -> dict[str, Any]:
    if diversity is None:
        return {}
    if not isinstance(diversity, Diversity):
        raise InvalidInput(f"diversity is a Diversity, got {type(diversity).__name__}")
    return {"diversity": diversity._to_wire()}


def _assembly(assembly: ContextAssembly | None) -> dict[str, Any]:
    if assembly is None:
        return {}
    if not isinstance(assembly, ContextAssembly):
        raise InvalidInput(f"assembly is a ContextAssembly, got {type(assembly).__name__}")
    return {"assembly": assembly._to_wire()}


def _facets(facets: Sequence[Facet]) -> dict[str, Any]:
    if isinstance(facets, (str, bytes)) or not isinstance(facets, Sequence):
        raise InvalidInput("facets is a list of Facet")
    for facet in facets:
        if not isinstance(facet, Facet):
            raise InvalidInput(f"a facet is a Facet, got {type(facet).__name__}")
    return {"facets": [facet._to_wire() for facet in facets]} if facets else {}


def _cursor(cursor: str | None) -> dict[str, str]:
    if cursor is None:
        return {}
    if not isinstance(cursor, str):
        raise InvalidInput(f"cursor is the next of a response, a str, got {type(cursor).__name__}")
    return {"cursor": cursor}


def _trace(trace: SearchTrace) -> Any:
    if trace in ("off", "counts"):
        return trace
    if trace == "ids":
        return {"ids": {"max_per_stage": 1000}}
    if isinstance(trace, int) and not isinstance(trace, bool):
        return {"ids": {"max_per_stage": trace}}
    raise InvalidInput('trace is "off", "counts" or a number of ids to keep per stage')


@dataclass(frozen=True)
class Ranking:
    """The ranking part of a search request: what ``search``'s
    ``boosts``, ``pins``, ``base``, ``min_base``, ``min_final``, ``explain``
    and ``now`` keywords hold."""

    boosts: Sequence[Boost] = ()
    pins: Sequence[Pin] = ()
    base: Base | None = None
    min_base: float | None = None
    min_final: float | None = None
    explain: bool = False
    now: int | None = None

    def _to_wire(self) -> dict[str, Any]:
        for boost in self.boosts:
            if not isinstance(boost, (Match, Freshness, Proximity)):
                raise InvalidInput(
                    f"a boost is a Match, Freshness or Proximity, got {type(boost).__name__}"
                )
        for pin in self.pins:
            if not isinstance(pin, (PinIds, PinLookup)):
                raise InvalidInput(f"a pin is a PinIds or PinLookup, got {type(pin).__name__}")
        if self.base not in (None, "similarity", "min_max", "rrf"):
            raise InvalidInput('base is "similarity", "min_max" or "rrf"')
        return {
            "boosts": [boost._to_wire() for boost in self.boosts],
            "pins": [pin._to_wire() for pin in self.pins],
            "base": self.base,
            "min_base": _optional_finite(self.min_base, "min_base"),
            "min_final": _optional_finite(self.min_final, "min_final"),
            "explain": bool(self.explain),
            "now": _int(self.now, "now"),
        }


def _request_json(
    sources: Source | Sequence[Source],
    top_k: int,
    filter: Any,
    fusion: Fusion | None,
    exhaustive: bool,
    trace: SearchTrace,
    geo_distance: GeoDistance | None,
    ranking: Ranking | None = None,
    depth_policy: DepthPolicy | None = None,
    diversity: Diversity | None = None,
    assembly: ContextAssembly | None = None,
    cursor: str | None = None,
    facets: Sequence[Facet] = (),
    rerank: Rerank | None = None,
) -> str:
    """The core's ``SearchRequest`` as JSON."""
    ranking = ranking or Ranking()
    return json.dumps(
        {
            "top_k": _index(top_k, "top_k"),
            "sources": [source._to_wire() for source in _sources(sources)],
            "fusion": _fusion(fusion),
            "filter": None if filter is None else filter.to_dict(),
            "exhaustive": exhaustive,
            "trace": _trace(trace),
            "geo_distance": None if geo_distance is None else geo_distance._to_wire(),
            **ranking._to_wire(),
            "depth_policy": _depth_policy(depth_policy),
            **_diversity(diversity),
            **_assembly(assembly),
            **_cursor(cursor),
            **_facets(facets),
            **_rerank_wire(rerank),
        },
        allow_nan=False,
    )


@dataclass(frozen=True)
class SearchQuery:
    """One request of ``search_batch``: the same fields ``search`` takes as
    arguments, in the same order and with the same defaults."""

    sources: Source | Sequence[Source]
    top_k: int = 10
    filter: Any = None
    fusion: Fusion | None = None
    exhaustive: bool = False
    trace: Literal["off", "counts"] | int = "off"
    geo_distance: GeoDistance | None = None
    boosts: Sequence[Boost] = ()
    pins: Sequence[Pin] = ()
    base: Base | None = None
    min_base: float | None = None
    min_final: float | None = None
    explain: bool = False
    now: int | None = None
    depth_policy: DepthPolicy | None = None
    diversity: Diversity | None = None
    assembly: ContextAssembly | None = None
    cursor: str | None = None
    facets: Sequence[Facet] = ()
    rerank: Rerank | None = None

    def _to_json(self) -> str:
        if self.top_k < 0:
            raise InvalidQuery(f"top_k must be 0 or more, got {self.top_k}")
        if self.assembly is not None and self.assembly._parent_handle() is not None:
            raise InvalidInput("a batch member cannot read its parents from another namespace")
        return _request_json(
            self.sources,
            self.top_k,
            self.filter,
            self.fusion,
            self.exhaustive,
            self.trace,
            self.geo_distance,
            Ranking(
                self.boosts,
                self.pins,
                self.base,
                self.min_base,
                self.min_final,
                self.explain,
                self.now,
            ),
            self.depth_policy,
            self.diversity,
            self.assembly,
            self.cursor,
            self.facets,
            self.rerank,
        )


MAX_BATCH = 256


def batch_json(
    queries: Sequence[SearchQuery], loop: asyncio.AbstractEventLoop | None = None
) -> tuple[list[str], list[Any] | None, list[Any] | None, dict[int, ItzmaError]]:
    """The request JSON of each query that can be built, the model handle of each
    (``None`` for one that does not rerank, the whole list ``None`` when no
    member does; ``loop`` runs an ``async def rerank``), the graph namespaces of
    each (the same, for members with a ``Graph`` source) and the error of each
    query that cannot be built, by position. A query that fails its own checks is
    that slot's answer; the others still run. An empty or oversized batch, or a
    member that is not a ``SearchQuery``, raises."""
    if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence):
        raise InvalidInput("search_batch takes a list of SearchQuery")
    if not queries:
        raise InvalidQuery("a batch needs a request")
    if len(queries) > MAX_BATCH:
        raise InvalidQuery(f"a batch holds at most {MAX_BATCH} requests")
    for query in queries:
        if not isinstance(query, SearchQuery):
            raise InvalidInput(f"a batch member is a SearchQuery, got {type(query).__name__}")
    built: list[str] = []
    handles: list[Any] = []
    graphs: list[Any] = []
    errors: dict[int, ItzmaError] = {}
    for at, query in enumerate(queries):
        try:
            text, handle = query._to_json(), _rerank_handle(query.rerank, loop)
            graph = graph_handles(query.sources)
        except ItzmaError as error:
            errors[at] = error
        else:
            built.append(text)
            handles.append(handle)
            graphs.append(graph)
    return (
        built,
        (handles if any(h is not None for h in handles) else None),
        (graphs if any(g is not None for g in graphs) else None),
        errors,
    )


def batch_results(
    text: str, total: int, errors: Mapping[int, ItzmaError]
) -> list[SearchResponse | ItzmaError]:
    """The answers of a batch, one per query in order: a ``SearchResponse``, or the
    error that member failed with (returned, not raised, so the others are kept).
    ``errors`` are the members that never left Python; the rest come from ``text``."""
    from itzma import exceptions

    answered = iter(json.loads(text) if text else [])
    answers: list[SearchResponse | ItzmaError] = []
    for at in range(total):
        if at in errors:
            answers.append(errors[at])
            continue
        item = next(answered)
        if "ok" in item:
            answers.append(SearchResponse._from_raw(item["ok"]))
        else:
            failed = item["error"]
            kind = getattr(exceptions, failed["kind"], ItzmaError)
            answers.append(kind(failed["message"]))
    return answers
