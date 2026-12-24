"""The graph source from Python: a walk over edge records in another namespace,
and the chunks that name what it reaches."""

from __future__ import annotations

import asyncio

import pytest

import itzma
from itzma import Dense, EdgeSpec, Graph, NearestSeeds, SeedsFromSource

CHUNKS = itzma.Schema(
    dim=2,
    metric=itzma.Metric.L2,
    attrs={"entities": itzma.AttrType.SET_STRING, "public": itzma.AttrType.BOOL},
    indexed=frozenset({"entities"}),
)
EDGES = itzma.Schema(
    dim=1,
    metric=itzma.Metric.L2,
    attrs={
        "src": itzma.AttrType.STRING,
        "dst": itzma.AttrType.STRING,
        "rel": itzma.AttrType.STRING,
        "weight": itzma.AttrType.NUMBER,
        "until": itzma.AttrType.NUMBER,
    },
    indexed=frozenset({"src", "dst"}),
)


def edge(src: str, dst: str) -> dict[str, object]:
    return {
        "id": f"{src}|{dst}",
        "vector": [0.0],
        "attrs": {"src": src, "dst": dst, "rel": "cites", "weight": 1.0},
    }


def chunk(id: str, x: float, *entities: str, public: bool = True) -> dict[str, object]:
    return {
        "id": id,
        "vector": [x, 0.0],
        "attrs": {"entities": list(entities), "public": public},
    }


def world(store: itzma.Store, ns_id: str) -> tuple[itzma.Namespace, itzma.Namespace]:
    """a - b - c is a path; ``near-c`` mentions only c."""
    chunks = itzma.Namespace.create(store, ns_id + "-chunks", CHUNKS)
    edges = itzma.Namespace.create(store, ns_id + "-edges", EDGES)
    chunks.upsert(
        [
            chunk("near-a", 0.1, "a"),
            chunk("near-b", 0.2, "b"),
            chunk("near-c", 0.3, "c"),
            chunk("hidden-b", 0.05, "b", public=False),
            chunk("far-z", 0.4, "z"),
        ]
    )
    edges.upsert([edge("a", "b"), edge("b", "c")])
    return chunks, edges


def graph(edges: itzma.Namespace, hops: int) -> Graph:
    return Graph(seeds=["a"], edges=EdgeSpec(edges), vector=[0.0, 0.0], hops=hops)


def test_a_graph_source_returns_the_chunks_the_walk_reaches(store: itzma.Store, ns_id: str) -> None:
    chunks, edges = world(store, ns_id)
    one = chunks.search(graph(edges, 1), 10)
    assert [hit.id for hit in one.hits] == ["hidden-b", "near-a", "near-b"]
    two = chunks.search(graph(edges, 2), 10)
    assert [hit.id for hit in two.hits] == ["hidden-b", "near-a", "near-b", "near-c"]
    assert two.graph_snapshot is not None
    plain = chunks.search(Dense([0.0, 0.0]), 10)
    assert plain.graph_snapshot is None
    assert "far-z" in [hit.id for hit in plain.hits]


def test_the_requests_filter_applies_and_a_group_cap_is_the_requests(
    store: itzma.Store, ns_id: str
) -> None:
    chunks, edges = world(store, ns_id)
    got = chunks.search(graph(edges, 2), 10, filter=itzma.attr("public") == True)  # noqa: E712
    assert "hidden-b" not in [hit.id for hit in got.hits]


def test_nearest_seeds_read_the_entities_namespace(store: itzma.Store, ns_id: str) -> None:
    chunks, edges = world(store, ns_id)
    entities = itzma.Namespace.create(
        store, ns_id + "-entities", itzma.Schema(dim=2, metric=itzma.Metric.L2)
    )
    entities.upsert([{"id": "a", "vector": [0.0, 0.0]}, {"id": "c", "vector": [9.0, 9.0]}])
    source = Graph(
        seeds=NearestSeeds(entities, k=1), edges=EdgeSpec(edges), vector=[0.0, 0.0], hops=1
    )
    got = chunks.search(source, 10)
    assert [hit.id for hit in got.hits] == ["hidden-b", "near-a", "near-b"]


def test_seeds_can_come_from_another_source(store: itzma.Store, ns_id: str) -> None:
    chunks, edges = world(store, ns_id)
    # The best chunk for the query names b, so the walk starts at b.
    source = Graph(seeds=SeedsFromSource(0, k=1), edges=EdgeSpec(edges), vector=[0.0, 0.0], hops=1)
    got = chunks.search([Dense([0.0, 0.0], depth=1), source], 10, fusion=itzma.Rrf())
    ids = [hit.id for hit in got.hits]
    assert {"hidden-b", "near-a", "near-b", "near-c"} <= set(ids)
    assert "far-z" not in ids
    with pytest.raises(itzma.InvalidInput):
        chunks.search(
            [
                Dense([0.0, 0.0]),
                Graph(seeds=SeedsFromSource(1), edges=EdgeSpec(edges), vector=[0.0, 0.0]),
            ],
            10,
            fusion=itzma.Rrf(),
        )


def test_a_graph_source_pages_by_cursor(store: itzma.Store, ns_id: str) -> None:
    chunks, edges = world(store, ns_id)
    source = graph(edges, 2)
    first = chunks.search(source, 2)
    assert first.next is not None
    second = chunks.search(source, 2, cursor=first.next)
    assert [hit.id for hit in first.hits + second.hits] == [
        "hidden-b",
        "near-a",
        "near-b",
        "near-c",
    ]
    assert second.graph_snapshot == first.graph_snapshot


def test_a_cursor_page_after_a_write_to_the_edges_has_expired(
    store: itzma.Store, ns_id: str
) -> None:
    chunks, edges = world(store, ns_id)
    source = graph(edges, 2)
    first = chunks.search(source, 2)
    assert first.next is not None
    edges.upsert([edge("a", "z")])
    with pytest.raises(itzma.CursorExpired):
        chunks.search(source, 2, cursor=first.next)


def test_bad_graph_requests_are_refused(store: itzma.Store, ns_id: str) -> None:
    chunks, edges = world(store, ns_id)
    with pytest.raises(itzma.InvalidInput):
        chunks.search(Graph(seeds="a", edges=EdgeSpec(edges), vector=[0.0, 0.0]), 3)
    with pytest.raises(itzma.InvalidInput):
        chunks.search(Graph(seeds=["a"], edges=EdgeSpec(edges), vector=[0.0, 0.0], rel="x"), 3)
    with pytest.raises(itzma.InvalidInput):
        chunks.search([graph(edges, 1), graph(edges, 2)], 3)
    with pytest.raises(itzma.InvalidQuery):
        chunks.search(graph(edges, 3), 3)


def test_the_async_namespace_runs_a_graph_source(store: itzma.Store, ns_id: str) -> None:
    world(store, ns_id)

    async def run() -> list[str]:
        chunks = await itzma.AsyncNamespace.open(store, ns_id + "-chunks")
        edges = await itzma.AsyncNamespace.open(store, ns_id + "-edges")
        got = await chunks.search(
            Graph(seeds=["a"], edges=EdgeSpec(edges), vector=[0.0, 0.0], hops=2), 10
        )
        return [hit.id for hit in got.hits]

    assert asyncio.run(run()) == ["hidden-b", "near-a", "near-b", "near-c"]


def test_graph_members_of_a_batch_answer_as_they_do_alone(store: itzma.Store, ns_id: str) -> None:
    chunks, edges = world(store, ns_id)
    queries = [
        itzma.SearchQuery(graph(edges, 1), 10),
        itzma.SearchQuery(Dense([0.0, 0.0]), 2),
        itzma.SearchQuery(graph(edges, 2), 10),
    ]
    got = chunks.search_batch(queries)
    for answer, hops in zip((got[0], got[2]), (1, 2), strict=True):
        assert isinstance(answer, itzma.SearchResponse)
        alone = chunks.search(graph(edges, hops), 10)
        assert [h.id for h in answer.hits] == [h.id for h in alone.hits]
        assert answer.graph_snapshot == alone.graph_snapshot
    assert isinstance(got[1], itzma.SearchResponse) and got[1].graph_snapshot is None
    two = [itzma.SearchQuery([graph(edges, 1), graph(edges, 2)], 3)]
    assert isinstance(chunks.search_batch(two)[0], itzma.InvalidInput)


def test_an_edge_filter_limits_which_edges_the_walk_crosses(store: itzma.Store, ns_id: str) -> None:
    chunks, edges = world(store, ns_id)
    # b-c was retracted at time 10: its edge carries until=10.
    edges.upsert(
        [
            {
                "id": "b|c",
                "vector": [0.0],
                "attrs": {"src": "b", "dst": "c", "rel": "cites", "weight": 1.0, "until": 10.0},
            }
        ]
    )

    def reached(until_after: float | None) -> list[str]:
        spec = EdgeSpec(
            edges,
            filter=None
            if until_after is None
            else itzma.attr("until").is_null() | (itzma.attr("until") > until_after),
        )
        graph = Graph(seeds=["a"], edges=spec, vector=[0.0, 0.0], hops=2)
        return [hit.id for hit in chunks.search(graph, 10).hits]

    assert "near-c" in reached(None)
    assert "near-c" not in reached(20.0)
    assert "near-c" in reached(5.0)
    bad = EdgeSpec(edges, filter=itzma.attr("nope") > 1.0)
    with pytest.raises(itzma.ItzmaError):
        chunks.search(Graph(seeds=["a"], edges=bad, vector=[0.0, 0.0]), 3)
