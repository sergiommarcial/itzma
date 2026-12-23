"""Cursors, facets and the Similar source from Python."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from conftest import schema

import itzma
from itzma import Dense, Similar

QUERY = [0.5, -0.25, 1.0, 0.0]


def rows(start: int, n: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(start + 1)
    return [
        {"id": f"d{i:03d}", "vector": rng.standard_normal(4).astype(np.float32).tolist()}
        for i in range(start, start + n)
    ]


def walk(ns: itzma.Namespace, size: int, **kwargs: Any) -> list[str]:
    seen: list[str] = []
    cursor = None
    for _ in range(100):
        page = ns.search(Dense(QUERY, depth=60), size, cursor=cursor, **kwargs)
        seen += [h.id for h in page.hits]
        cursor = page.next
        if cursor is None:
            return seen
    raise AssertionError("the walk did not end")


def test_cursor_walk_matches_one_search(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, schema(), maintenance=None)
    ns.upsert(rows(0, 40))
    whole = [h.id for h in ns.search(Dense(QUERY, depth=60), 40).hits]
    assert walk(ns, 7) == whole
    first = ns.search(Dense(QUERY, depth=60), 7)
    second = ns.search(Dense(QUERY, depth=60), 7, cursor=first.next)
    assert second.snapshot == first.snapshot
    assert [h.id for h in first.hits + second.hits] == whole[:14]


def test_a_forged_cursor_is_invalid_query(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, schema(), maintenance=None)
    ns.upsert(rows(0, 10))
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY), 3, cursor="not-a-cursor")
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY), 3, cursor=7)  # type: ignore[arg-type]


def test_a_changed_request_refuses_the_cursor(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, schema(), maintenance=None)
    ns.upsert(rows(0, 20))
    page = ns.search(Dense(QUERY, depth=30), 5)
    assert page.next is not None
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY, depth=30), 6, cursor=page.next)


def test_a_write_expires_the_cursor(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, schema(), maintenance=None)
    ns.upsert(rows(0, 10))
    page = ns.search(Dense(QUERY, depth=30), 3)
    assert page.next is not None
    ns.upsert(rows(10, 3))
    with pytest.raises(itzma.CursorExpired) as raised:
        ns.search(Dense(QUERY, depth=30), 3, cursor=page.next)
    assert raised.value.generation is not None


def test_compaction_expires_the_cursor(cas_store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(cas_store, ns_id, schema(), maintenance=None)
    ns.upsert(rows(0, 10))
    ns.upsert(rows(10, 3))
    page = ns.search(Dense(QUERY, depth=30), 3)
    assert page.next is not None
    ns.compact(max_segments=1)
    with pytest.raises(itzma.CursorExpired):
        ns.search(Dense(QUERY, depth=30), 3, cursor=page.next)


def test_similar_excludes_the_seed(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, schema(), maintenance=None)
    data = rows(0, 20)
    ns.upsert(data)
    seed = data[3]
    hits = ns.search(Similar("d003"), 5).hits
    assert len(hits) == 5
    assert "d003" not in [h.id for h in hits]
    by_vector = [h.id for h in ns.search(Dense(seed["vector"]), 6).hits if h.id != "d003"]
    assert [h.id for h in hits] == by_vector[:5]
    assert ns.search(Similar("nobody"), 5).hits == []


def test_facets_state_their_scope(cas_store: itzma.Store, ns_id: str) -> None:
    attrs = {"tag": itzma.AttrType.STRING}
    ns = itzma.Namespace.create(
        cas_store,
        ns_id,
        itzma.Schema(dim=4, metric=itzma.Metric.L2, attrs=attrs),
        maintenance=None,
    )
    data = rows(0, 30)
    for i, row in enumerate(data):
        row["attrs"] = {"tag": "even" if i % 2 == 0 else "odd"}
    ns.upsert(data)
    response = ns.search(
        Dense(QUERY),
        5,
        facets=[
            itzma.Facet("tag", "eligible"),
            itzma.Facet("tag", "page", limit=1),
        ],
    )
    eligible, page = response.facets
    assert eligible.scope == "eligible"
    assert {c.value: c.count for c in eligible.counts} == {"even": 15, "odd": 15}
    assert page.scope == "page"
    assert sum(c.count for c in page.counts) + page.other == 5
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY), 5, facets=[itzma.Facet("tag", "everything")])  # type: ignore[arg-type]
