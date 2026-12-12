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

import json
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
    own units (equal passes).
    """

    vector: Any
    rerank: int | None = 4
    nprobe: int | None = None
    exact: bool = False
    depth: int | None = None
    max_distance: float | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {
            "dense": {
                "vector": _vector(self.vector),
                "rerank": _int(self.rerank, "rerank"),
                "nprobe": _int(self.nprobe, "nprobe"),
                "exact": bool(self.exact),
                "depth": _int(self.depth, "depth"),
                "max_distance": _optional_finite(self.max_distance, "max_distance"),
            }
        }


@dataclass(frozen=True)
class Sparse:
    """The records with the highest dot product against ``terms``, a mapping
    or list of ``(term id, weight)``. ``depth`` as for ``Dense``;
    ``min_score`` drops a match whose dot product is below it, before fusion
    (equal passes)."""

    terms: Mapping[int, float] | Sequence[tuple[int, float]]
    depth: int | None = None
    min_score: float | None = None

    def _to_wire(self) -> dict[str, Any]:
        return {
            "sparse": {
                "vector": _terms(self.terms),
                "depth": _int(self.depth, "depth"),
                "min_score": _optional_finite(self.min_score, "min_score"),
            }
        }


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


Fusion = Rrf | Literal["single"]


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
    explanation: Explanation | None = None
    group: Any = None


@dataclass(frozen=True)
class Snapshot:
    """The manifest generation and last WAL sequence read by the search."""

    generation: int
    seq: int


SearchTrace = Literal["off", "counts", "ids"] | int


@dataclass(frozen=True)
class SearchResponse:
    """The hits, their snapshot and, when asked for, the ``trace`` as the core
    reports it."""

    hits: list[SearchHit]
    snapshot: Snapshot
    trace: dict[str, Any] | None
    now: int | None = None
    group_counts: list[GroupCount] = field(default_factory=list)
    truncated: Literal["rounds", "candidates"] | None = None
    rounds: int = 0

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
        },
        allow_nan=False,
    )
