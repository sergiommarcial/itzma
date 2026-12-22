"""Assemble context around the generated chunks: windows, a filter and parent records."""

import json
from pathlib import Path

import synthetic

import itzma
from itzma import ChunkIds, ContextAssembly, Dense


def load(tmp_path: Path) -> tuple[itzma.Namespace, list[dict], list[dict]]:
    synthetic.build(["chunked-documents"], "small", tmp_path)
    directory = tmp_path / "chunked-documents"
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    queries = [json.loads(line) for line in (directory / "queries.jsonl").read_text().splitlines()]
    schema = itzma.Schema(
        dim=4,
        metric=itzma.Metric.L2,
        attrs={"tenant": itzma.AttrType.STRING, "tokens": itzma.AttrType.NUMBER},
        chunks=ChunkIds("#", 4),
    )
    ns = itzma.Namespace.create(itzma.Store("memory://"), "chunks", schema)
    ns.upsert([{**row, "payload": row["payload"].encode()} for row in rows])
    ns.compact()
    return ns, rows, queries


def test_a_window_surrounds_each_chunk_a_query_was_copied_from(tmp_path: Path) -> None:
    ns, rows, queries = load(tmp_path)
    payloads = {row["id"]: row["payload"].encode() for row in rows}
    for query in queries:
        response = ns.search(
            Dense(query["vector"]),
            1,
            assembly=ContextAssembly(window=2, parents="same_namespace"),
        )
        wanted = f"{query['parent']}#{query['position']:04d}"
        assert [hit.id for hit in response.hits] == [wanted]
        (parent,) = response.context
        assert parent.parent is not None and parent.parent.id == query["parent"]
        (window,) = parent.windows
        assert (window.first, window.last) == (query["position"] - 2, query["position"] + 2)
        assert [chunk.payload for chunk in window.chunks] == [payloads[c.id] for c in window.chunks]


def test_a_filter_splits_the_window_and_leaves_no_trace(tmp_path: Path) -> None:
    ns, _rows, queries = load(tmp_path)
    query = queries[0]
    # Tenant "a" owns the even positions, so a window around an even chunk loses its odd ones.
    position = query["position"] + (query["position"] % 2)
    vector = query["vector"]
    vector[0] += (position - query["position"]) * 0.01
    response = ns.search(
        Dense(vector),
        1,
        assembly=ContextAssembly(window=1),
        filter=itzma.attr("tenant") == "a",
    )
    (parent,) = response.context
    ids = [chunk.id for window in parent.windows for chunk in window.chunks]
    assert all(int(id.split("#")[1]) % 2 == 0 for id in ids)
    assert all(len(window.chunks) == 1 for window in parent.windows)
