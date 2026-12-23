"""Named vector fields from Python: the schema, rows with named
vectors, a named source and an index over one field."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import itzma
from itzma import BestRank, Dense, Named, VectorField

SCHEMA = itzma.Schema(
    dim=2,
    metric=itzma.Metric.L2,
    attrs={"tag": itzma.AttrType.STRING},
    vector_fields={
        "title": VectorField(3, itzma.Metric.COSINE),
        "body": VectorField(4, itzma.Metric.L2),
    },
)


def rows(n: int = 60) -> list[dict[str, Any]]:
    rng = np.random.default_rng(11)
    out = []
    for i in range(n):
        named: dict[str, Any] = {}
        if i % 5:
            named["title"] = rng.standard_normal(3).astype(np.float32)
        if i % 3:
            named["body"] = rng.standard_normal(4).astype(np.float32).tolist()
        out.append(
            {
                "id": f"d{i:03d}",
                "vector": rng.standard_normal(2).astype(np.float32),
                "attrs": {"tag": f"t{i % 4}"},
                "named": named,
            }
        )
    return out


def namespace(store: itzma.Store, ns_id: str) -> tuple[itzma.Namespace, list[dict[str, Any]]]:
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    data = rows()
    ns.upsert(data)
    return ns, data


def brute(data: list[dict[str, Any]], field: str, query: Any, k: int) -> list[str]:
    q = np.asarray(query, dtype=np.float64)
    scored = []
    for row in data:
        if field not in row["named"]:
            continue
        v = np.asarray(row["named"][field], dtype=np.float64)
        if field == "title":
            d = 1.0 - float(q @ v) / float(np.linalg.norm(q) * np.linalg.norm(v))
        else:
            d = float(((q - v) ** 2).sum())
        scored.append((d, row["id"]))
    return [i for _, i in sorted(scored)[:k]]


def test_schema_vector_fields_round_trip(store: itzma.Store, ns_id: str) -> None:
    ns, _ = namespace(store, ns_id)
    got = ns.schema.vector_fields
    assert got == SCHEMA.vector_fields
    plain = itzma.Schema(dim=2, metric=itzma.Metric.L2, attrs={})
    assert plain.vector_fields is None


def test_named_vectors_round_trip_through_a_named_source(store: itzma.Store, ns_id: str) -> None:
    ns, data = namespace(store, ns_id)
    rng = np.random.default_rng(3)
    for field, dim in [("title", 3), ("body", 4)]:
        query = rng.standard_normal(dim).astype(np.float32)
        response = ns.search(Named(field, query, rerank=None), 7)
        assert [h.id for h in response.hits] == brute(data, field, query, 7)


def test_named_sources_fuse_with_labels(store: itzma.Store, ns_id: str) -> None:
    ns, _ = namespace(store, ns_id)
    rng = np.random.default_rng(4)
    response = ns.search(
        [
            Named("title", rng.standard_normal(3), label="title"),
            Named("body", rng.standard_normal(4), label="body"),
            Dense(rng.standard_normal(2), label="default"),
        ],
        10,
        fusion=BestRank(),
    )
    seen = {m.label for hit in response.hits for m in hit.sources}
    assert seen <= {"title", "body", "default"} and seen


def test_an_index_over_a_field_and_the_same_answer(cas_store: itzma.Store, ns_id: str) -> None:
    ns, data = namespace(cas_store, ns_id)
    ns.compact()
    report = ns.index(field="title", min_rows=0, nlist=1)
    assert report.indexed == 1
    query = np.asarray([0.3, -0.2, 0.9], dtype=np.float32)
    response = ns.search(Named("title", query, rerank=None), 5)
    assert [h.id for h in response.hits] == brute(data, "title", query, 5)
    with pytest.raises(itzma.InvalidQuery):
        ns.index(field="nope")


def test_refusals_raise_the_mapped_classes(store: itzma.Store, ns_id: str) -> None:
    ns, _ = namespace(store, ns_id)
    with pytest.raises(itzma.InvalidVector):
        ns.search(Named("nope", [1.0, 0.0, 0.0]), 3)
    with pytest.raises(itzma.InvalidVector):
        ns.search(Named("title", [1.0, 0.0]), 3)
    with pytest.raises(itzma.InvalidInput):
        ns.upsert([{"id": "x", "vector": [0.0, 1.0], "named": {"title": "not a vector"}}])
    with pytest.raises(itzma.InvalidInput):
        ns.upsert([{"id": "x", "vector": [0.0, 1.0], "named": [1, 2]}])
    with pytest.raises(itzma.InvalidVector):
        ns.upsert([{"id": "x", "vector": [0.0, 1.0], "named": {"title": [1.0]}}])
    with pytest.raises(itzma.InvalidVector):
        ns.upsert([{"id": "x", "vector": [0.0, 1.0], "named": {"ghost": [1.0, 0.0, 0.0]}}])


async def test_async_named_search(store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(store, ns_id, SCHEMA)
    data = rows()
    await ns.upsert(data)
    query = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
    response = await ns.search(Named("title", query, rerank=None), 4)
    assert [h.id for h in response.hits] == brute(data, "title", query, 4)


def test_an_arrow_table_with_a_named_struct_column_equals_rows(
    store: itzma.Store, ns_id: str
) -> None:
    pa = pytest.importorskip("pyarrow")
    data = rows()
    by_rows = itzma.Namespace.create(store, ns_id + "r", SCHEMA)
    by_rows.upsert(data)

    def column(field: str, dim: int) -> Any:
        values = [r["named"].get(field) for r in data]
        return pa.array(
            [None if v is None else [float(x) for x in v] for v in values],
            type=pa.list_(pa.float32(), dim),
        )

    named = pa.StructArray.from_arrays(
        [column("title", 3), column("body", 4)], names=["title", "body"]
    )
    table = pa.table(
        {
            "id": [r["id"] for r in data],
            "vector": pa.array(
                [list(map(float, r["vector"])) for r in data], pa.list_(pa.float32())
            ),
            "tag": [r["attrs"]["tag"] for r in data],
            "named": named,
        }
    )
    by_arrow = itzma.Namespace.create(store, ns_id + "a", SCHEMA)
    by_arrow.upsert(table)
    rng = np.random.default_rng(5)
    for field, dim in [("title", 3), ("body", 4)]:
        query = rng.standard_normal(dim).astype(np.float32)
        want = by_rows.search(Named(field, query, rerank=None), 9)
        got = by_arrow.search(Named(field, query, rerank=None), 9)
        assert [h.id for h in got.hits] == [h.id for h in want.hits]
        assert [h.id for h in got.hits] == brute(data, field, query, 9)


def test_a_named_struct_column_with_a_bad_vector_is_refused(store: itzma.Store, ns_id: str) -> None:
    pa = pytest.importorskip("pyarrow")
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    table = pa.table(
        {
            "id": ["a"],
            "vector": pa.array([[0.0, 1.0]], pa.list_(pa.float32())),
            "tag": ["t"],
            "named": pa.StructArray.from_arrays(
                [pa.array([[1.0, 0.0]], pa.list_(pa.float32()))], names=["title"]
            ),
        }
    )
    with pytest.raises(itzma.InvalidVector):
        ns.upsert(table)
    with pytest.raises(itzma.InvalidVector):
        ns.upsert(
            table.set_column(
                3,
                "named",
                pa.StructArray.from_arrays(
                    [pa.array([[1.0, 0.0, 0.0]], pa.list_(pa.float32()))], names=["ghost"]
                ),
            )
        )
