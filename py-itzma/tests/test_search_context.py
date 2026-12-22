"""Context assembly from Python: chunk ids, windows around a search's
hits, parents, budgets and nothing the filter excludes."""

from __future__ import annotations

from typing import Any

import pytest

import itzma
from itzma import Budget, ChunkIds, ContextAssembly, ContextHydrate, Dense

SCHEMA = itzma.Schema(
    dim=4,
    metric=itzma.Metric.L2,
    attrs={"tenant": itzma.AttrType.STRING, "tokens": itzma.AttrType.NUMBER},
    chunks=ChunkIds("#", 4),
)


def text_of(id: str) -> bytes:
    return f"text of {id}".encode()


def chunk(parent: str, position: int, distance: float, tenant: str) -> dict[str, Any]:
    id = f"{parent}#{position:04d}"
    return {
        "id": id,
        "vector": [distance, 0.0, 0.0, 0.0],
        "attrs": {"tenant": tenant, "tokens": 10},
        "payload": text_of(id),
    }


def parent_record(id: str, tenant: str = "a") -> dict[str, Any]:
    return {
        "id": id,
        "vector": [100.0, 0.0, 0.0, 0.0],
        "attrs": {"tenant": tenant, "tokens": 3},
        "payload": f"title of {id}".encode(),
    }


def world(store: itzma.Store, ns_id: str) -> itzma.Namespace:
    """Parent ``doc-17`` has chunks 0 to 9; the query is near chunks 4 and 6, and
    chunk 5 belongs to tenant ``b``."""
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    docs = []
    for position in range(10):
        distance = {4: 0.1, 6: 0.2}.get(position, 5.0 + position)
        docs.append(chunk("doc-17", position, distance, "b" if position == 5 else "a"))
    docs += [parent_record("doc-17"), parent_record("doc-9")]
    ns.upsert(docs)
    return ns


def search(ns: itzma.Namespace, assembly: ContextAssembly, **kwargs: Any) -> itzma.SearchResponse:
    return ns.search(Dense([0.0] * 4), 2, assembly=assembly, **kwargs)


def shape(response: itzma.SearchResponse) -> list[tuple[str, int, int, list[str]]]:
    return [
        (p.parent_id, w.first, w.last, [c.id for c in w.chunks])
        for p in response.context
        for w in p.windows
    ]


def ids(parent: str, positions: list[int]) -> list[str]:
    return [f"{parent}#{p:04d}" for p in positions]


def test_the_schema_keeps_its_chunk_convention(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    assert ns.schema.chunks == ChunkIds("#", 4)
    assert itzma.Namespace.open(store, ns_id).schema == SCHEMA
    plain = itzma.Namespace.create(store, ns_id + "p", itzma.Schema(dim=2, metric=itzma.Metric.L2))
    assert plain.schema.chunks is None


def test_a_bad_chunk_convention_is_refused_at_create(store: itzma.Store, ns_id: str) -> None:
    for bad in (ChunkIds("#", 0), ChunkIds("#", 10), ChunkIds("7", 4), ChunkIds("/", 4)):
        with pytest.raises(itzma.InvalidInput):
            itzma.Namespace.create(
                store, ns_id, itzma.Schema(dim=2, metric=itzma.Metric.L2, chunks=bad)
            )


def test_chunk_ids_split_and_build_ids() -> None:
    ids_ = ChunkIds("#", 4)
    assert ids_.split("doc-17#0004") == ("doc-17", 4)
    assert ids_.split("a#b#0004") == ("a#b", 4)
    for not_a_chunk in ("doc-17", "#0004", "doc-17#4", "doc-17#00045", "doc-17#000x", ""):
        assert ids_.split(not_a_chunk) is None
    assert ids_.id("doc-17", 5) == "doc-17#0005"
    assert ids_.id("doc-17", 10_000) is None
    assert ids_.split(ids_.id("p", 42) or "") == ("p", 42)


def test_the_adr_fixture_gives_one_window_from_3_to_7(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = search(ns, ContextAssembly(window=1))
    assert [h.id for h in response.hits] == ["doc-17#0004", "doc-17#0006"]
    assert shape(response) == [("doc-17", 3, 7, ids("doc-17", [3, 4, 5, 6, 7]))]
    chunks = response.context[0].windows[0].chunks
    assert [c.evidence.rank if c.evidence else None for c in chunks] == [None, 1, None, 2, None]
    assert [c.payload for c in chunks] == [text_of(c.id) for c in chunks]
    assert response.context[0].parent is None


def test_a_restricted_chunk_splits_the_window_and_is_nowhere_in_the_response(
    store: itzma.Store, ns_id: str
) -> None:
    ns = world(store, ns_id)
    response = search(ns, ContextAssembly(window=1), filter=itzma.attr("tenant") == "a")
    assert shape(response) == [
        ("doc-17", 3, 4, ids("doc-17", [3, 4])),
        ("doc-17", 6, 7, ids("doc-17", [6, 7])),
    ]
    assert "doc-17#0005" not in repr(response)
    assert "text of doc-17#0005" not in repr(response)


def test_a_budget_and_hydration_shape_what_comes_back(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    one = len(text_of("doc-17#0004"))
    response = search(ns, ContextAssembly(window=1, budget=Budget(max_bytes=2 * one)))
    assert [(w.first, w.last) for p in response.context for w in p.windows] == [(4, 4), (6, 6)]
    units = search(ns, ContextAssembly(window=1, budget=Budget(max_units=30, units_field="tokens")))
    assert sum(len(w.chunks) for p in units.context for w in p.windows) == 3
    bare = search(ns, ContextAssembly(window=0, hydrate=ContextHydrate(attrs=False, payload=False)))
    chunk_ = bare.context[0].windows[0].chunks[0]
    assert chunk_.payload is None and chunk_.attrs is None


def test_parents_from_the_same_namespace(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = search(ns, ContextAssembly(window=1, parents="same_namespace"))
    parent = response.context[0].parent
    assert parent is not None and parent.id == "doc-17"
    assert parent.payload == b"title of doc-17"
    # A restricted parent is not read though its eligible chunks come back.
    ns.upsert([parent_record("doc-17", "b")])
    response = search(
        ns, ContextAssembly(window=1, parents="same_namespace"), filter=itzma.attr("tenant") == "a"
    )
    assert response.context and response.context[0].parent is None
    assert "title of doc-17" not in repr(response)


def test_the_hits_do_not_change(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    plain = ns.search(Dense([0.0] * 4), 5)
    with_context = search(ns, ContextAssembly(window=2, parents="same_namespace"))
    assert [h.id for h in plain.hits[:2]] == [h.id for h in with_context.hits]
    assert plain.context == []


def test_a_bad_request_raises_before_reading(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    with pytest.raises(itzma.InvalidQuery):
        search(ns, ContextAssembly(window=33))
    with pytest.raises(itzma.InvalidAttrs):
        search(ns, ContextAssembly(window=1, budget=Budget(max_units=10, units_field="tenant")))
    with pytest.raises(itzma.InvalidInput):
        search(ns, ContextAssembly(window=1, parents="elsewhere"))  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidInput):
        search(ns, ContextAssembly(window=1, budget=Budget(max_units=10)))
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense([0.0] * 4), 2, assembly="window")  # type: ignore[arg-type]


def test_parents_from_another_namespace(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    parents = itzma.Namespace.create(
        store,
        ns_id + "-parents",
        itzma.Schema(
            dim=4,
            metric=itzma.Metric.L2,
            attrs={"tenant": itzma.AttrType.STRING, "tokens": itzma.AttrType.NUMBER},
        ),
    )
    parents.upsert([parent_record("doc-17", "a"), parent_record("doc-9", "a")])
    parents.upsert([parent_record("doc-1", "a")])
    response = search(ns, ContextAssembly(window=1, parents=parents))
    parent = response.context[0].parent
    assert parent is not None and parent.id == "doc-17"
    assert parent.payload == b"title of doc-17"
    # The parents namespace's own state, not the chunks'.
    assert response.parent_snapshot == parents.search(Dense([0.0] * 4), 1).snapshot
    assert response.parent_snapshot != response.snapshot
    # A filter the parents' schema does not understand is refused before a read.
    with pytest.raises(itzma.InvalidInput):
        search(
            ns,
            ContextAssembly(window=1, parents=parents),
            filter=itzma.attr("nope") == "a",
        )
    # The request names the namespace only when one is given.
    assert ContextAssembly(window=1, parents=parents)._to_wire()["parents"] == "namespace"
    assert ContextAssembly(window=1)._to_wire()["parents"] == "none"


async def test_parents_from_another_namespace_async(store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(store, ns_id, SCHEMA)
    await ns.upsert([chunk("doc-1", p, 0.1 * p, "a") for p in range(4)])
    parents = await itzma.AsyncNamespace.create(
        store,
        ns_id + "-parents",
        itzma.Schema(
            dim=4,
            metric=itzma.Metric.L2,
            attrs={"tenant": itzma.AttrType.STRING, "tokens": itzma.AttrType.NUMBER},
        ),
    )
    await parents.upsert([parent_record("doc-1")])
    response = await ns.search(
        Dense([0.0] * 4), 1, assembly=ContextAssembly(window=1, parents=parents)
    )
    assert response.context[0].parent is not None
    assert response.context[0].parent.payload == b"title of doc-1"
    assert response.parent_snapshot is not None
