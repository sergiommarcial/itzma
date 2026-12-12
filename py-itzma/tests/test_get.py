"""``get`` and ``lookup`` from Python: records by id or by key."""

from __future__ import annotations

import numpy as np
import pytest

import itzma

KEYED = itzma.Schema(
    dim=2,
    metric=itzma.Metric.L2,
    attrs={
        "sku": itzma.AttrType.STRING,
        "aliases": itzma.AttrType.SET_STRING,
        "note": itzma.AttrType.STRING,
    },
    indexed=frozenset({"sku", "aliases"}),
)


def item(id: str, sku: str, aliases: list[str], x: float = 1.0) -> dict[str, object]:
    return {
        "id": id,
        "vector": [x, 0.5],
        "attrs": {"sku": sku, "aliases": aliases, "note": id},
        "sparse": [(3, x)],
    }


def catalogue(ns: itzma.Namespace) -> None:
    ns.upsert([item(f"f{i:03d}", f"sku-{i}", []) for i in range(50)])
    ns.upsert(
        [
            item("widget", "SKU-1", ["gizmo", "doohickey"], 2.0),
            item("widget-b", "SKU-2", ["gizmo"], 3.0),
            item("widget-a", "SKU-2", [], 4.0),
        ]
    )


def test_the_schema_keeps_indexed_fields(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, KEYED)
    assert ns.schema == KEYED
    assert itzma.Namespace.open(store, ns_id).schema.indexed == frozenset({"sku", "aliases"})
    with pytest.raises(itzma.InvalidInput):
        itzma.Namespace.create(
            store,
            ns_id + "x",
            itzma.Schema(dim=2, metric=itzma.Metric.L2, attrs={}, indexed=frozenset({"nope"})),
        )


def test_get_returns_records_in_the_order_asked(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, KEYED)
    catalogue(ns)
    ns.delete(["f001"])
    got = ns.get(["widget-a", "nope", "widget", "f001", "widget-a"])
    assert [r.id for r in got.records] == ["widget-a", "widget", "widget-a"]
    assert got.missing == ["nope", "f001"]
    assert got.records[0].attrs == {"sku": "SKU-2", "aliases": [], "note": "widget-a"}
    assert got.records[0].vector is None and got.records[0].sparse is None
    assert got.snapshot.seq == 3


def test_get_options(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, KEYED)
    catalogue(ns)
    full = ns.get(["widget"], attrs=["sku"], vectors=True, sparse=True)
    record = full.records[0]
    assert record.attrs == {"sku": "SKU-1"}
    assert record.vector is not None
    np.testing.assert_array_equal(record.vector, np.array([2.0, 0.5], dtype=np.float32))
    assert record.vector.dtype == np.float32
    assert record.sparse == [(3, 2.0)]
    assert ns.get(["widget"], attrs=False).records[0].attrs is None


def test_lookup_finds_records_by_key(cas_store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(cas_store, ns_id, KEYED)
    catalogue(ns)
    ns.compact()
    report = ns.index_attrs()
    assert report.indexed == 1
    got = ns.lookup("sku", ["SKU-2", "SKU-1", "none"])
    assert [r.id for r in got.records] == ["widget-a", "widget-b", "widget"]
    assert got.missing == ["none"]
    gizmo = ns.lookup("aliases", ["gizmo"], attrs=["note"])
    assert [r.attrs for r in gizmo.records] == [{"note": "widget"}, {"note": "widget-b"}]
    assert ns.index_attrs().already_indexed == 1


def test_refusals_raise_mapped_classes(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, KEYED)
    with pytest.raises(itzma.InvalidQuery):
        ns.get([f"id-{i}" for i in range(1001)])
    with pytest.raises(itzma.InvalidInput):
        ns.get([""])
    with pytest.raises(itzma.InvalidInput):
        ns.get("widget")
    with pytest.raises(itzma.InvalidAttrs):
        ns.lookup("nope", ["x"])
    with pytest.raises(itzma.InvalidQuery):
        ns.lookup("note", ["x"])


async def test_async_get_and_lookup(store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(store, ns_id, KEYED)
    await ns.upsert([item("widget", "SKU-1", ["gizmo"])])
    got = await ns.get(["widget", "nope"], vectors=True)
    assert [r.id for r in got.records] == ["widget"] and got.missing == ["nope"]
    assert got.records[0].vector is not None
    found = await ns.lookup("aliases", ["gizmo"])
    assert [r.id for r in found.records] == ["widget"]


async def test_async_index_attrs(cas_store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(cas_store, ns_id, KEYED)
    await ns.upsert([item("widget", "SKU-1", [])])
    await ns.compact()
    assert (await ns.index_attrs()).indexed == 1
