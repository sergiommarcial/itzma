"""Attribute indexes from Python: declared at ``create``, built by ``index_attrs``."""

from __future__ import annotations

import pytest

import itzma
from itzma import attr

INDEXED = itzma.Schema(
    dim=2,
    metric=itzma.Metric.L2,
    attrs={"sku": itzma.AttrType.STRING, "note": itzma.AttrType.STRING},
    indexed=frozenset({"sku"}),
)


def rows(count: int) -> list[dict[str, object]]:
    return [
        {"id": f"d{i:04d}", "vector": [1.0, 0.5], "attrs": {"sku": f"sku-{i}", "note": "n"}}
        for i in range(count)
    ]


def test_the_schema_keeps_indexed_fields(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, INDEXED)
    assert ns.schema == INDEXED
    assert itzma.Namespace.open(store, ns_id).schema.indexed == frozenset({"sku"})


def test_an_indexed_field_must_be_declared(store: itzma.Store, ns_id: str) -> None:
    with pytest.raises(itzma.InvalidInput):
        itzma.Namespace.create(
            store,
            ns_id,
            itzma.Schema(dim=2, metric=itzma.Metric.L2, attrs={}, indexed=frozenset({"nope"})),
        )


def test_a_schema_with_no_indexed_field_is_unchanged(store: itzma.Store, ns_id: str) -> None:
    plain = itzma.Schema(dim=2, metric=itzma.Metric.L2, attrs={"sku": itzma.AttrType.STRING})
    ns = itzma.Namespace.create(store, ns_id, plain)
    assert ns.schema.indexed == frozenset()
    assert ns.index_attrs().skipped_no_indexed_fields == 0


def test_index_attrs_builds_once_and_filter_answers_the_same(
    cas_store: itzma.Store, ns_id: str
) -> None:
    ns = itzma.Namespace.create(cas_store, ns_id, INDEXED)
    ns.upsert(rows(50))
    ns.compact()
    before = ns.filter(attr("sku").eq("sku-7"))
    report = ns.index_attrs()
    assert report.indexed == 1
    assert ns.index_attrs().already_indexed == 1
    assert ns.index_attrs(rebuild=True).indexed == 1
    after = ns.filter(attr("sku").eq("sku-7"))
    assert [r.id for r in after.rows] == [r.id for r in before.rows] == ["d0007"]


async def test_async_index_attrs(cas_store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(cas_store, ns_id, INDEXED)
    await ns.upsert(rows(5))
    await ns.compact()
    assert (await ns.index_attrs()).indexed == 1


def test_gc_reports_attribute_index_fields(cas_store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(cas_store, ns_id, INDEXED)
    report = ns.gc(dry_run=True)
    assert report.attr_indexes_deleted == 0
    assert report.attr_indexes_too_young == 0
