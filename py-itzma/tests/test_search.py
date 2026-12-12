"""Hybrid search from Python: sources, fusion, the hit's sources."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

import itzma
from itzma import (
    Dense,
    GeoDistance,
    GeoPoint,
    Lookup,
    Rrf,
    Sparse,
    attr,
)

SCHEMA = itzma.Schema(
    dim=4,
    metric=itzma.Metric.L2,
    attrs={
        "tag": itzma.AttrType.STRING,
        "sku": itzma.AttrType.STRING,
        "place": itzma.AttrType.GEO_POINT,
    },
    indexed=frozenset({"sku"}),
)
QUERY = [0.5, -0.25, 1.0, 0.0]
TERMS = [(1, 1.0), (3, 0.5)]


def rows(n: int = 60) -> list[dict[str, Any]]:
    rng = np.random.default_rng(3)
    return [
        {
            "id": f"d{i:03d}",
            "vector": rng.standard_normal(4).astype(np.float32).tolist(),
            "attrs": {
                "tag": "even" if i % 2 == 0 else "odd",
                "sku": f"sku-{i}",
                "place": None if i % 10 == 9 else GeoPoint(40.0 + i / 100, -3.0),
            },
            "sparse": [(i % 7, 1.0 + i % 3), (10 + i % 5, 0.5)],
        }
        for i in range(n)
    ]


def namespace(store: itzma.Store, ns_id: str) -> itzma.Namespace:
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    ns.upsert(rows())
    return ns


def f32(x: float) -> float:
    return float(np.float32(x))


def test_one_dense_source_is_a_query(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    response = ns.search(Dense(QUERY), 5)
    hits = ns.query(QUERY, 5)
    assert [h.id for h in response.hits] == hits.ids
    for at, (hit, expected) in enumerate(zip(response.hits, hits, strict=True)):
        assert hit.score == -expected.distance
        assert hit.sources == [itzma.SourceMatch(source=0, raw=expected.distance, rank=at + 1)]
    assert response.snapshot.seq == 1
    assert response.trace is None


def test_hybrid_equals_the_exhaustive_reference(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    sources = [Dense(QUERY, rerank=None), Sparse(TERMS)]
    got = ns.search(sources, 10)
    reference = ns.search(sources, 10, exhaustive=True)
    assert [h.id for h in got.hits] == [h.id for h in reference.hits]
    assert [h.score for h in got.hits] == [h.score for h in reference.hits]
    assert [h.sources for h in got.hits] == [h.sources for h in reference.hits]
    assert any(len(h.sources) == 2 for h in got.hits), "a record in both lists"
    for hit in got.hits:
        for match in hit.sources:
            assert match.source in (0, 1) and match.rank >= 1


def test_the_fused_score_is_reciprocal_rank_fusion(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, itzma.Schema(dim=1, metric=itzma.Metric.L2))
    ns.upsert(
        [
            {"id": "a", "vector": [0.0], "sparse": [(1, 1.0)]},
            {"id": "b", "vector": [1.0], "sparse": [(1, 3.0)]},
            {"id": "c", "vector": [2.0], "sparse": [(1, 2.0)]},
        ]
    )
    response = ns.search([Dense([0.0]), Sparse([(1, 1.0)])], 3)
    # Dense ranks a, b, c; sparse ranks b (3.0), c (2.0), a (1.0).
    expected = {
        "b": 1 / 62 + 1 / 61,
        "a": 1 / 61 + 1 / 63,
        "c": 1 / 63 + 1 / 62,
    }
    assert [h.id for h in response.hits] == ["b", "a", "c"]
    for hit in response.hits:
        assert hit.score == f32(expected[hit.id])
    weighted = ns.search([Dense([0.0]), Sparse([(1, 1.0)])], 3, fusion=Rrf(k=60, weights=[1, 4]))
    assert [h.id for h in weighted.hits][0] == "b"
    assert weighted.hits[0].score == f32(1 / 62 + 4 / 61)


def test_a_lookup_source(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    response = ns.search(Lookup("sku", ["sku-5", "sku-3", "nope"]), 5)
    assert [h.id for h in response.hits] == ["d005", "d003"]
    assert [h.score for h in response.hits] == [None, None]
    assert [h.sources[0].raw for h in response.hits] == [None, None]
    assert [h.sources[0].rank for h in response.hits] == [1, 2]
    mixed = ns.search([Dense(QUERY), Lookup("sku", ["sku-3"])], 5)
    assert all(h.score is not None for h in mixed.hits)


def test_a_filter_applies_to_every_source(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    even = attr("tag") == "even"
    hits = ns.search([Dense(QUERY, rerank=None), Sparse(TERMS)], 20, filter=even).hits
    assert hits and all(h.attrs is not None and h.attrs["tag"] == "even" for h in hits)


def test_the_distance_from_a_point(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    here = GeoDistance("place", GeoPoint(40.0, -3.0))
    response = ns.search(Lookup("sku", ["sku-9", "sku-0"]), 5, geo_distance=here)
    unlocated, located = response.hits
    assert unlocated.id == "d009" and unlocated.geo_distance_m is None
    assert located.id == "d000" and located.geo_distance_m == 0.0


def test_a_trace_is_returned_as_a_dict(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    sources = [Dense(QUERY), Sparse(TERMS)]
    counts = ns.search(sources, 5, trace="counts").trace
    assert counts is not None
    assert {s["request_source"] for s in counts["sources"]} == {0, 1}
    assert [s["stage"] for s in counts["stages"]] == ["fuse", "page", "hydrate"]
    ids = ns.search(sources, 5, trace=3).trace
    assert ids is not None and ids["stages"][1]["ids"] is not None
    assert ns.search(sources, 5).trace is None


def test_refusals_raise_the_mapped_classes(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    two = [Dense(QUERY), Sparse(TERMS)]
    with pytest.raises(itzma.InvalidQuery):
        ns.search(two, 5, fusion="single")
    with pytest.raises(itzma.InvalidQuery):
        ns.search(two, 5, fusion=Rrf(weights=[1.0]))
    with pytest.raises(itzma.InvalidQuery):
        ns.search(two, 5, fusion=Rrf(k=0))
    with pytest.raises(itzma.InvalidQuery):
        ns.search([Dense(QUERY)] * 9, 5)
    with pytest.raises(itzma.InvalidInput):
        ns.search(Sparse([]), 5)
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY, depth=0), 5, fusion=Rrf())
    with pytest.raises(itzma.InvalidAttrs):
        ns.search(two, 5, filter=attr("nope") == 1)
    with pytest.raises(itzma.InvalidInput):
        ns.search([], 5)
    with pytest.raises(itzma.InvalidInput):
        ns.search("a vector", 5)  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidVector):
        ns.search(Dense([1.0, 2.0]), 5)


def test_sources_are_plain_data() -> None:
    assert dataclasses.replace(Dense(QUERY), depth=7).depth == 7
    assert Rrf().k == 60 and Rrf().weights is None
    assert Sparse({1: 2.0, 3: 0.5})._to_wire() == Sparse([(1, 2.0), (3, 0.5)])._to_wire()


async def test_async_search(store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(store, ns_id, SCHEMA)
    await ns.upsert(rows())
    sync_ids = [h.id for h in (await ns.search(Dense(QUERY), 5)).hits]
    assert sync_ids == (await ns.query(QUERY, 5)).ids
    hybrid = await ns.search([Dense(QUERY, rerank=None), Sparse(TERMS)], 5)
    reference = await ns.search([Dense(QUERY, rerank=None), Sparse(TERMS)], 5, exhaustive=True)
    assert [h.id for h in hybrid.hits] == [h.id for h in reference.hits]
    assert hybrid.hits[0].sources


def test_numpy_numbers_are_accepted(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    sources = [
        Dense(QUERY, rerank=np.int64(4), nprobe=None, depth=np.int64(20)),
        Sparse([(np.int64(1), np.float32(1.0))], depth=np.int64(20)),
    ]
    fusion = Rrf(k=np.int64(60), weights=np.array([1.0, 2.0]))
    response = ns.search(sources, np.int64(5), fusion=fusion)
    assert 0 < len(response.hits) <= 5


def test_bad_weights_and_numbers_raise_itzma_errors(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    two = [Dense(QUERY), Sparse(TERMS)]
    for weights in ([float("nan"), 1.0], [float("inf"), 1.0], [0.0, 1.0], [-1.0, 1.0]):
        with pytest.raises(itzma.InvalidQuery):
            ns.search(two, 5, fusion=Rrf(weights=weights))
    with pytest.raises(itzma.InvalidInput):
        ns.search(two, 5, fusion=Rrf(weights=["x", 1.0]))  # type: ignore[list-item]
    with pytest.raises(itzma.InvalidInput):
        ns.search(two, 5, fusion=Rrf(k=1.5))  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY, depth="7"), 5, fusion=Rrf())  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidInput):
        ns.search(two, 5.5)  # type: ignore[arg-type]
