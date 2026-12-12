"""Diversity from Python: a cap per group, fingerprints, MMR and
bounded expansion, on a supplier fixture."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

import itzma
from itzma import Dense, Diversity, Expansion, Fingerprint, GroupBy, Mmr

SCHEMA = itzma.Schema(
    dim=2,
    metric=itzma.Metric.L2,
    attrs={"supplier": itzma.AttrType.STRING, "hash": itzma.AttrType.STRING},
)


def doc(id: str, x: float, supplier: str, hash: str = "") -> dict[str, Any]:
    return {"id": id, "vector": [x, 0.0], "attrs": {"supplier": supplier, "hash": hash or id}}


def world(store: itzma.Store, ns_id: str) -> itzma.Namespace:
    """Supplier A has 30 branches near the query, B to K one each further out."""
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    docs = [doc(f"a{i:02}", 0.01 * i, "A") for i in range(30)]
    docs += [doc(letter.lower(), 1.0 + 0.1 * j, letter) for j, letter in enumerate("BCDEFGHIJK")]
    ns.upsert(docs)
    return ns


def test_a_cap_of_one_returns_a_branch_per_supplier(store: itzma.Store) -> None:
    ns = world(store, "cap")
    response = ns.search(
        Dense([0.0, 0.0], depth=60), 10, diversity=Diversity(group_by=GroupBy("supplier", 1))
    )
    assert [hit.id for hit in response.hits] == ["a00", *"bcdefghij"]
    assert [hit.group for hit in response.hits][:3] == ["A", "B", "C"]
    assert response.rounds == 0
    assert response.truncated is None
    counts = {g.group: g.candidates for g in response.group_counts}
    assert counts["A"] == 30 and counts["B"] == 1


def test_a_short_page_expands_and_says_how_often(store: itzma.Store) -> None:
    ns = world(store, "expand")
    response = ns.search(
        Dense([0.0, 0.0]), 10, diversity=Diversity(group_by=GroupBy("supplier", 1))
    )
    assert len(response.hits) == 10
    assert response.rounds == 1


def test_expansion_bounds_are_reported(store: itzma.Store) -> None:
    ns = world(store, "bound")
    diversity = Diversity(group_by=GroupBy("supplier", 1), expansion=Expansion(max_rounds=0))
    response = ns.search(Dense([0.0, 0.0]), 10, diversity=diversity)
    assert [hit.id for hit in response.hits] == ["a00"]
    assert response.truncated == "rounds"


def test_a_fingerprint_field_returns_a_duplicate_once(store: itzma.Store) -> None:
    ns = itzma.Namespace.create(store, "print", SCHEMA)
    ns.upsert([doc("x", 1.0, "A", "same"), doc("y", 2.0, "B", "same"), doc("z", 3.0, "C")])
    response = ns.search(
        Dense([0.0, 0.0]), 10, diversity=Diversity(fingerprint=Fingerprint.field("hash"))
    )
    assert [hit.id for hit in response.hits] == ["x", "z"]
    near = Diversity(fingerprint=Fingerprint.near_duplicate(0.0))
    assert [h.id for h in ns.search(Dense([0.0, 0.0]), 10, diversity=near).hits] == ["x", "y", "z"]


def test_mmr_reorders_by_the_exact_vectors(store: itzma.Store) -> None:
    ns = itzma.Namespace.create(store, "mmr", SCHEMA)
    ns.upsert(
        [
            {"id": "m1", "vector": [1.0, 0.0]},
            {"id": "m2", "vector": [1.0, 0.02]},
            {"id": "m3", "vector": [0.0, 3.0]},
        ]
    )
    plain = ns.search(Dense([0.0, 0.0]), 3)
    assert [hit.id for hit in plain.hits] == ["m1", "m2", "m3"]
    response = ns.search(Dense([0.0, 0.0]), 3, diversity=Diversity(mmr=Mmr(lambda_=0.1)))
    assert [hit.id for hit in response.hits] == ["m1", "m3", "m2"]


@pytest.mark.parametrize(
    "diversity",
    [
        Diversity(group_by=GroupBy("nope", 1)),
        Diversity(group_by=GroupBy("supplier", 0)),
        Diversity(mmr=Mmr(lambda_=1.5)),
        Diversity(fingerprint=Fingerprint.near_duplicate(-1.0)),
    ],
)
def test_a_bad_diversity_is_invalid(store: itzma.Store, diversity: Diversity) -> None:
    ns = world(store, "bad")
    with pytest.raises(itzma.ItzmaError):
        ns.search(Dense([0.0, 0.0]), 10, diversity=diversity)


def test_a_wrong_type_is_invalid_input(store: itzma.Store) -> None:
    ns = world(store, "typo")
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense([0.0, 0.0]), 10, diversity="cap")  # type: ignore[arg-type]


def test_the_defaults_match_the_core() -> None:
    expansion = Expansion()
    assert (expansion.max_rounds, expansion.max_candidates) == (3, 1000)
    assert Mmr().lambda_ is None
    assert [f.name for f in dataclasses.fields(GroupBy)] == ["field", "cap", "missing"]
    assert GroupBy("supplier", 1).missing == "own"


@pytest.mark.asyncio
async def test_the_async_search_takes_diversity(store: itzma.Store) -> None:
    world(store, "async")
    ns = await itzma.AsyncNamespace.open(store, "async")
    response = await ns.search(
        Dense([0.0, 0.0], depth=60), 3, diversity=Diversity(group_by=GroupBy("supplier", 1))
    )
    assert [hit.id for hit in response.hits] == ["a00", "b", "c"]


def test_a_none_expansion_is_invalid_input(store: itzma.Store) -> None:
    ns = world(store, "noexp")
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense([0.0, 0.0]), 10, diversity=Diversity(expansion=None))  # type: ignore[arg-type]
