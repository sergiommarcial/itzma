"""Ranking from Python: thresholds, boosts, floors, pins and the
explanation of every score, on the ADR's fixture."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import itzma
from itzma import (
    Dense,
    Freshness,
    GeoPoint,
    Match,
    PinIds,
    PinLookup,
    Proximity,
    Sparse,
    attr,
)

SCHEMA = itzma.Schema(
    dim=4,
    metric=itzma.Metric.COSINE,
    attrs={
        "stock": itzma.AttrType.BOOL,
        "listed": itzma.AttrType.NUMBER,
        "place": itzma.AttrType.GEO_POINT,
        "tag": itzma.AttrType.STRING,
        "sku": itzma.AttrType.STRING,
    },
    indexed=frozenset({"sku"}),
)
QUERY = [1.0, 0.0, 0.0, 0.0]
KM = 1000.0 / 111_194.926_644_558_73
ORIGIN = GeoPoint(0.0, 0.0)


def doc(id: str, vector: list[float], km: float | None, sparse: Any = None) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        "stock": id != "far",
        "listed": 1_000_000 - 86_400 * len(id),
        "tag": "x",
        "sku": f"sku-{id}",
    }
    if km is not None:
        attrs["place"] = GeoPoint(km * KM, 0.0)
    return {"id": id, "vector": vector, "attrs": attrs, "sparse": sparse}


def world(store: itzma.Store, ns_id: str) -> itzma.Namespace:
    """``w`` is similar 0.60 at 1 km, ``s`` 0.90 at 30 km, ``nowhere`` 0.80
    with no location, ``far`` has distance 2, and twenty fillers sit at 0.5."""
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    docs = [
        doc("w", [0.2, 0.9797959, 0.0, 0.0], 1.0, [(1, 2.0)]),
        doc("s", [0.8, 0.6, 0.0, 0.0], 30.0),
        doc("nowhere", [0.6, 0.8, 0.0, 0.0], None),
        doc("far", [-1.0, 0.0, 0.0, 0.0], 1.0),
    ]
    docs += [
        doc(f"f{i:02d}", [0.0, 1.0, 0.01 * i, 0.0], 555.0, [(1, 1.0)] if i == 0 else None)
        for i in range(20)
    ]
    ns.upsert(docs)
    return ns


def near(weight: float) -> Proximity:
    return Proximity("place", ORIGIN, scale_m=10_000.0, weight=weight)


def ids(response: itzma.SearchResponse) -> list[str]:
    return [h.id for h in response.hits]


def test_a_modest_proximity_boost_keeps_the_strong_match_first(
    store: itzma.Store, ns_id: str
) -> None:
    ns = world(store, ns_id)
    response = ns.search(Dense(QUERY), 4, boosts=[near(0.1)], explain=True)
    assert ids(response)[:2] == ["s", "nowhere"]
    by_id = {h.id: h for h in response.hits}
    assert by_id["s"].score == pytest.approx(0.9 + 0.1 * np.exp(-3.0), abs=1e-4)
    assert by_id["w"].score == pytest.approx(0.6 + 0.1 * np.exp(-0.1), abs=1e-4)
    explained = by_id["s"].explanation
    assert explained is not None
    assert explained.base_kind == "similarity"
    assert explained.base == pytest.approx(0.9, abs=1e-5)
    (line,) = explained.contributions
    assert line.label == "place"
    assert line.input["distance_m"] == pytest.approx(30_000.0, abs=1.0)
    assert explained.final_score == by_id["s"].score
    assert not explained.pinned


def test_scores_are_the_cores_f32s(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = ns.search(Dense(QUERY), 4, boosts=[near(0.1)], explain=True)
    for hit in response.hits:
        assert hit.score is not None and hit.score == float(np.float32(hit.score))
        assert hit.explanation is not None
        assert hit.explanation.final_score == hit.score


def test_a_large_weight_lets_the_near_weak_match_win(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    assert ids(ns.search(Dense(QUERY), 3, boosts=[near(2.0)]))[0] == "w"


def test_a_record_with_no_location_adds_nothing(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = ns.search(Dense(QUERY), 4, boosts=[near(0.5)], explain=True)
    hit = next(h for h in response.hits if h.id == "nowhere")
    assert hit.explanation is not None
    assert hit.explanation.contributions[0].input == "missing"
    assert hit.explanation.contributions[0].value == 0.0


def test_a_radius_is_eligibility_and_a_boost_never_undoes_it(
    store: itzma.Store, ns_id: str
) -> None:
    ns = world(store, ns_id)
    inside = attr("place").within(ORIGIN, 25_000.0)
    response = ns.search(Dense(QUERY), 5, filter=inside, boosts=[near(0.1)])
    assert "s" not in ids(response) and "w" in ids(response)


def test_thresholds_are_in_each_sources_own_units(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    plain = ns.search([Dense(QUERY), Sparse([(1, 1.0)])], 30)
    assert "far" in ids(plain)
    cut = ns.search([Dense(QUERY, max_distance=0.9), Sparse([(1, 1.0)])], 30)
    assert "far" not in ids(cut), "far is a dense match at distance 2 and nothing else"
    strict = ns.search([Dense(QUERY, max_distance=0.5), Sparse([(1, 1.0)])], 30)
    w = next(h for h in strict.hits if h.id == "w")
    assert [m.source for m in w.sources] == [1], "the dense match is gone, the sparse stays"
    floor = ns.search([Dense(QUERY), Sparse([(1, 1.0)], min_score=1.5)], 30)
    f00 = next(h for h in floor.hits if h.id == "f00")
    assert all(m.source != 1 for m in f00.sources)
    nothing = ns.search(Dense(QUERY, max_distance=-1.0), 5)
    assert nothing.hits == [] and nothing.snapshot.seq >= 1


def test_floors_drop_by_base_and_by_the_whole_score(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    by_base = ns.search(Dense(QUERY), 5, boosts=[near(2.0)], min_base=0.65)
    assert "w" not in ids(by_base) and "s" in ids(by_base)
    by_final = ns.search(Dense(QUERY), 10, boosts=[near(0.1)], min_final=0.8)
    assert ids(by_final) == ["s", "nowhere"]


def test_a_pin_goes_first_once_and_only_when_eligible(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = ns.search(Dense(QUERY), 4, pins=[PinIds(["f19", "w", "nope", "f19"])], explain=True)
    assert ids(response)[:2] == ["f19", "w"]
    assert ids(response).count("w") == 1
    f19 = response.hits[0]
    assert f19.score is None and f19.sources == [] and f19.attrs is not None
    assert f19.explanation is not None and f19.explanation.pinned
    stocked = ns.search(Dense(QUERY), 5, filter=attr("stock") == True, pins=[PinIds(["far"])])  # noqa: E712
    assert "far" not in ids(stocked), "far is out of stock"


def test_a_lookup_pin_goes_in_value_order(cas_store: itzma.Store, ns_id: str) -> None:
    ns = world(cas_store, ns_id)
    ns.compact()
    ns.index_attrs()
    found = ns.search(Dense(QUERY), 5, pins=[PinLookup("sku", ["sku-s", "sku-w"])])
    assert ids(found)[:2] == ["s", "w"]


def test_a_pin_skips_the_floors(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    floored = ns.search(
        Dense(QUERY),
        5,
        boosts=[near(0.1)],
        min_base=0.65,
        min_final=0.8,
        pins=[PinIds(["w"])],
        explain=True,
    )
    assert ids(floored)[0] == "w"
    assert floored.hits[0].explanation is not None and floored.hits[0].explanation.pinned


def test_the_recorded_now_repeats_a_default_origin(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    boost = Freshness("listed", half_life_secs=86_400.0, weight=0.5)
    first = ns.search(Dense(QUERY), 5, boosts=[boost])
    assert isinstance(first.now, int)
    again = ns.search(Dense(QUERY), 5, boosts=[boost], now=first.now)
    assert again.hits == first.hits and again.now == first.now
    explicit = ns.search(
        Dense(QUERY), 5, boosts=[Freshness("listed", 86_400.0, 0.5, origin=1_000_000)]
    )
    assert explicit.now is None


def test_a_match_boost_with_a_label(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    boost = Match(attr("stock") == False, 5.0, label="out of stock")  # noqa: E712
    assert "far" not in ids(ns.search(Dense(QUERY), 3, boosts=[boost]))
    deep = itzma.DepthPolicy(factor=2, min=30)
    response = ns.search(Dense(QUERY), 3, boosts=[boost], explain=True, depth_policy=deep)
    assert ids(response)[0] == "far"
    line = response.hits[0].explanation.contributions[0]  # type: ignore[union-attr]
    assert (line.label, line.input) == ("out of stock", {"matched": True})


def test_an_unranked_response_has_no_explanation(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = ns.search(Dense(QUERY), 3)
    assert response.now is None
    assert all(h.explanation is None for h in response.hits)


def test_refusals_raise_the_mapped_classes(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    for weight in (float("nan"), float("inf")):
        with pytest.raises(itzma.InvalidQuery):
            ns.search(Dense(QUERY), 3, boosts=[near(weight)])
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY), 3, boosts=[near(0.1)] * 17)
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY), 3, boosts=[Proximity("place", ORIGIN, 0.0, 0.1)])
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY), 3, min_base=float("nan"))
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY, max_distance=float("nan")), 3)
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY), 3, base="rrf")
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY), 3, base="nope")  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY), 3, boosts=["x"])  # type: ignore[list-item]
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY), 3, pins=[PinIds("w")])  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY), 3, boosts=[Proximity("place", ORIGIN, 1.0, 1.0, decay="x")])  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidAttrs):
        ns.search(Dense(QUERY), 3, boosts=[Freshness("tag", 10.0, 1.0)])


def test_numpy_numbers_are_accepted(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    boost = Freshness(
        "listed",
        half_life_secs=np.float64(86_400.0),
        weight=np.float32(0.5),
        origin=np.int64(1_000_000),
    )
    source = Dense(QUERY, max_distance=np.float32(1.5))
    response = ns.search(source, 3, boosts=[boost], now=np.int64(5))
    assert response.hits


async def test_async_ranked_search(store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(store, ns_id, SCHEMA)
    await ns.upsert(
        [
            doc("w", [0.2, 0.9797959, 0.0, 0.0], 1.0),
            doc("s", [0.8, 0.6, 0.0, 0.0], 30.0),
            doc("pinned", [0.0, 1.0, 0.0, 0.0], 555.0),
        ]
    )
    response = await ns.search(
        Dense(QUERY), 3, boosts=[near(0.1)], pins=[PinIds(["pinned"])], explain=True
    )
    assert ids(response) == ["pinned", "s", "w"]
    assert response.hits[0].explanation is not None and response.hits[0].explanation.pinned
