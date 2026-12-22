"""Record payloads from Python: written with a record, stored in
their own sidecar and read only by ``get(..., payload=True)``."""

from __future__ import annotations

import pyarrow as pa
import pytest

import itzma

SCHEMA = itzma.Schema(
    dim=2, metric=itzma.Metric.L2, attrs={"tag": itzma.AttrType.STRING}, indexed=frozenset()
)


def row(id: str, payload: bytes | None) -> dict[str, object]:
    return {"id": id, "vector": [1.0, 0.5], "attrs": {"tag": id}, "payload": payload}


def test_a_payload_round_trips_through_rows_and_comes_only_when_asked(
    cas_store: itzma.Store, ns_id: str
) -> None:
    ns = itzma.Namespace.create(cas_store, ns_id, SCHEMA)
    ns.upsert([row("a", b"first chunk"), row("b", None), row("c", b"")])
    ns.compact()
    plain = ns.get(["a", "b", "c"])
    assert [r.payload for r in plain.records] == [None, None, None]
    got = ns.get(["a", "b", "c"], payload=True)
    assert [r.payload for r in got.records] == [b"first chunk", None, b""]
    # The payload is not an attribute.
    assert got.records[0].attrs == {"tag": "a"}


def test_columns_and_arrow_take_payloads(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    ns.upsert(
        ids=["x", "y"],
        vectors=[[1.0, 0.0], [0.0, 1.0]],
        attrs=[{"tag": "x"}, {"tag": "y"}],
        payloads=[b"text of x", bytearray(b"text of y")],
    )
    table = pa.table(
        {
            "id": ["p", "q"],
            "vector": pa.array([[1.0, 1.0], [2.0, 2.0]], type=pa.list_(pa.float32(), 2)),
            "tag": ["p", "q"],
            "payload": pa.array([b"text of p", None], type=pa.binary()),
        }
    )
    ns.upsert(table)
    got = ns.get(["x", "y", "p", "q"], payload=True)
    assert [r.payload for r in got.records] == [b"text of x", b"text of y", b"text of p", None]


def test_a_payload_survives_a_fold_and_the_tail_hides_it_again(
    cas_store: itzma.Store, ns_id: str
) -> None:
    ns = itzma.Namespace.create(cas_store, ns_id, SCHEMA)
    ns.upsert([row("a", b"old")])
    ns.compact()
    ns.upsert([row("a", None)])
    assert ns.get(["a"], payload=True).records[0].payload is None
    ns.upsert([row("a", b"new")])
    assert ns.get(["a"], payload=True).records[0].payload == b"new"


def test_a_bad_payload_is_refused_before_anything_is_written(
    store: itzma.Store, ns_id: str
) -> None:
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    with pytest.raises(itzma.InvalidInput):
        ns.upsert([row("a", "text, not bytes")])  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidVector):
        ns.upsert([row("a", b"x" * (1024 * 1024 + 1))])
    assert ns.get(["a"]).missing == ["a"]
    with pytest.raises(itzma.InvalidInput):
        ns.upsert(ids=["a"], vectors=[[1.0, 0.0]], payloads=[b"x", b"y"])
    with pytest.raises(itzma.InvalidInput):
        ns.upsert([row("a", b"x")], payloads=[b"x"])
