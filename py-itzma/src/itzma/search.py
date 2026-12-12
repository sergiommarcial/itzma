"""Single-source search requests, hits, and snapshots."""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from itzma._input import VectorLike
from itzma.exceptions import InvalidInput, InvalidVector
from itzma.geo import GeoPoint
from itzma.predicate import Expr

SearchTrace = Literal["off", "counts", "ids"]


@dataclass(frozen=True)
class Dense:
    """A dense vector query with optional controls for the segment indexes."""

    vector: VectorLike
    rerank: int | None = 4
    nprobe: int | None = None
    exact: bool = False

    def _to_wire(self) -> dict[str, Any]:
        vector = np.asarray(self.vector, dtype=np.float32)
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise InvalidVector("a dense search needs a one-dimensional vector of finite numbers")
        return {
            "dense": {
                "vector": vector.tolist(),
                "rerank": None if self.rerank is None else operator.index(self.rerank),
                "nprobe": None if self.nprobe is None else operator.index(self.nprobe),
                "exact": self.exact,
            }
        }


@dataclass(frozen=True)
class Sparse:
    """A sparse dot-product query, given as term IDs and weights."""

    terms: Mapping[int, float] | Sequence[tuple[int, float]]

    def _to_wire(self) -> dict[str, Any]:
        terms = self.terms.items() if isinstance(self.terms, Mapping) else self.terms
        vector = [(operator.index(term), float(weight)) for term, weight in terms]
        if any(not math.isfinite(weight) for _, weight in vector):
            raise InvalidVector("a sparse query's weights must be finite")
        return {"sparse": {"vector": vector}}


@dataclass(frozen=True)
class Lookup:
    """Exact matches for an indexed string or string-set field."""

    field: str
    values: Sequence[str]

    def _to_wire(self) -> dict[str, Any]:
        if isinstance(self.values, str):
            raise InvalidInput("lookup takes a list of values")
        return {"lookup": {"field": self.field, "values": list(self.values)}}


@dataclass(frozen=True)
class GeoDistance:
    """Measure each hit from an origin, using a geographic point field."""

    field: str
    origin: GeoPoint

    def _to_wire(self) -> dict[str, Any]:
        return {"field": self.field, "origin": self.origin.__itzma_attr__()}


@dataclass(frozen=True)
class Snapshot:
    """The manifest generation and last WAL sequence read by the search."""

    generation: int
    seq: int


@dataclass(frozen=True)
class SearchHit:
    """A matched record, with its distance and attributes."""

    id: str
    distance: float | None
    attrs: dict[str, Any] | None
    geo_distance_m: float | None = None


@dataclass(frozen=True)
class SearchResponse:
    """The ranked hits, their snapshot, and the trace when requested."""

    hits: list[SearchHit]
    snapshot: Snapshot
    trace: dict[str, Any] | None

    @classmethod
    def _from_json(cls, text: str) -> SearchResponse:
        raw = json.loads(text)
        return cls(
            hits=[
                SearchHit(
                    hit["id"],
                    None if hit["distance"] is None else float(np.float32(hit["distance"])),
                    hit["attrs"],
                    hit.get("geo_distance_m"),
                )
                for hit in raw["hits"]
            ],
            snapshot=Snapshot(**raw["snapshot"]),
            trace=raw.get("trace"),
        )


def _request_json(
    source: Dense | Sparse | Lookup,
    top_k: int,
    filter: Expr | None,
    exhaustive: bool,
    trace: SearchTrace,
    geo_distance: GeoDistance | None,
) -> str:
    if not isinstance(source, (Dense, Sparse, Lookup)):
        raise InvalidInput("search takes a Dense, Sparse or Lookup source")
    if trace not in ("off", "counts", "ids"):
        raise InvalidInput(f"invalid search trace level {trace!r}")
    try:
        wire_source = source._to_wire()
    except (TypeError, ValueError, OverflowError) as error:
        raise InvalidInput(str(error)) from error
    return json.dumps(
        {
            "sources": [wire_source],
            "top_k": top_k,
            "filter": None if filter is None else filter.to_dict(),
            "exhaustive": exhaustive,
            "geo_distance": None if geo_distance is None else geo_distance._to_wire(),
            "trace": {"ids": {"max_per_stage": 1000}} if trace == "ids" else trace,
        },
        allow_nan=False,
    )
