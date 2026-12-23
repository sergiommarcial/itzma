"""Geo points from Python: the type, the filters, Arrow input."""

from __future__ import annotations

import math
import random
from typing import Any

import pyarrow as pa
import pytest

import itzma
from itzma import Dense, GeoNearest, GeoPoint, attr

RADIUS_M = 6_371_008.8
GEO = itzma.Schema(
    dim=2,
    metric=itzma.Metric.L2,
    attrs={"place": itzma.AttrType.GEO_POINT, "tag": itzma.AttrType.STRING},
)


def haversine(a: GeoPoint, b: GeoPoint) -> float:
    d_phi = math.radians(b.lat - a.lat)
    d_lon = b.lon - a.lon
    if d_lon > 180:
        d_lon -= 360
    elif d_lon < -180:
        d_lon += 360
    h = (
        math.sin(d_phi / 2) ** 2
        + math.cos(math.radians(a.lat))
        * math.cos(math.radians(b.lat))
        * math.sin(math.radians(d_lon) / 2) ** 2
    )
    return 2 * RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def points(n: int, seed: int = 7) -> list[GeoPoint | None]:
    rng = random.Random(seed)
    out: list[GeoPoint | None] = []
    for i in range(n):
        if i % 10 == 9:
            out.append(None)
        else:
            out.append(GeoPoint(rng.uniform(40, 42), rng.uniform(-4, -2)))
    return out


def rows(places: list[GeoPoint | None]) -> list[dict[str, Any]]:
    return [
        {
            "id": f"p{i:04d}",
            "vector": [float(i), 0.0],
            "attrs": {
                "place": None if p is None else {"lat": p.lat, "lon": p.lon},
                "tag": "x",
            },
        }
        for i, p in enumerate(places)
    ]


def arrow_table(places: list[GeoPoint | None]) -> pa.Table:
    return pa.table(
        {
            "id": [f"p{i:04d}" for i in range(len(places))],
            "vector": [[float(i), 0.0] for i in range(len(places))],
            "place": pa.array(
                [None if p is None else {"lat": p.lat, "lon": p.lon} for p in places],
                type=pa.struct([("lat", pa.float64()), ("lon", pa.float64())]),
            ),
            "tag": ["x"] * len(places),
        }
    )


def test_a_geo_point_is_checked() -> None:
    assert GeoPoint(90, -180) == GeoPoint(90.0, -180.0)
    for lat, lon in [(91, 0), (0, 181), (math.nan, 0), (0, math.inf), ("x", 0), (0, None)]:
        with pytest.raises(itzma.InvalidInput):
            GeoPoint(lat, lon)  # type: ignore[arg-type]


def test_a_geo_point_is_a_valid_attribute_value(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, GEO)
    place = GeoPoint(41, -3.5)
    ns.upsert([{"id": "a", "vector": [1.0, 0.0], "attrs": {"place": place, "tag": "x"}}])
    ns.upsert(ids=["b"], vectors=[[0.0, 1.0]], attrs=[{"place": place}])
    got = ns.get(["a", "b"])
    assert [r.attrs["place"] for r in got.records if r.attrs] == [{"lat": 41.0, "lon": -3.5}] * 2


def test_rows_and_arrow_write_the_same_points(store: itzma.Store, ns_id: str) -> None:
    places = points(40)
    by_rows = itzma.Namespace.create(store, ns_id + "r", GEO)
    by_rows.upsert(rows(places))
    by_arrow = itzma.Namespace.create(store, ns_id + "a", GEO)
    by_arrow.upsert(arrow_table(places))
    ids = [f"p{i:04d}" for i in range(len(places))]
    a, b = by_rows.get(ids), by_arrow.get(ids)
    assert [r.attrs for r in a.records] == [r.attrs for r in b.records]
    assert a.records[0].attrs is not None
    assert a.records[0].attrs["place"] == {"lat": places[0].lat, "lon": places[0].lon}  # type: ignore[union-attr]
    assert a.records[9].attrs is not None and a.records[9].attrs["place"] is None
    assert GEO == by_rows.schema


def test_within_matches_a_reference(store: itzma.Store, ns_id: str) -> None:
    places = points(300)
    ns = itzma.Namespace.create(store, ns_id, GEO)
    ns.upsert(rows(places))
    center = GeoPoint(41.0, -3.0)
    for radius in [0.0, 5_000.0, 40_000.0, 400_000.0]:
        # Points within a millimetre of the edge are left out of the check.
        near_edge = [
            p for p in places if p is not None and abs(haversine(center, p) - radius) < 1e-3
        ]
        assert not near_edge
        expected = [
            f"p{i:04d}"
            for i, p in enumerate(places)
            if p is not None and haversine(center, p) <= radius
        ]
        page = ns.filter(attr("place").within(center, radius), limit=1000)
        assert [r.id for r in page] == expected, radius


def test_within_box_matches_a_reference(store: itzma.Store, ns_id: str) -> None:
    places = points(300)
    ns = itzma.Namespace.create(store, ns_id, GEO)
    ns.upsert(rows(places))
    expected = [
        f"p{i:04d}"
        for i, p in enumerate(places)
        if p is not None and 40.5 <= p.lat <= 41.5 and -3.5 <= p.lon <= -2.5
    ]
    page = ns.filter(attr("place").within_box(40.5, -3.5, 41.5, -2.5), limit=1000)
    assert [r.id for r in page] == expected
    place = page.to_arrow().column("place").type
    assert [(f.name, f.type) for f in place] == [("lat", pa.float64()), ("lon", pa.float64())]


def test_bad_points_and_filters_are_refused(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, GEO)
    bad = rows([GeoPoint(1, 1)])
    bad[0]["attrs"]["place"] = {"lat": 95.0, "lon": 0.0}
    with pytest.raises(itzma.InvalidAttrs):
        ns.upsert(bad)
    for where in [
        attr("place").within(GeoPoint(0, 0), -1),
        attr("place").within(GeoPoint(0, 0), 3e7),
        attr("place").within_box(10, 0, -10, 1),
    ]:
        with pytest.raises(itzma.InvalidQuery):
            ns.filter(where)
    with pytest.raises(itzma.InvalidAttrs):
        ns.filter(attr("tag").within(GeoPoint(0, 0), 10))


async def test_async_geo_filter(store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(store, ns_id, GEO)
    await ns.upsert(arrow_table(points(30)))
    page = await ns.filter(attr("place").within(GeoPoint(41, -3), 1e6), limit=100)
    assert len(page) == 27


def nearest_reference(
    places: list[GeoPoint | None], origin: GeoPoint, n: int
) -> list[tuple[str, float]]:
    scored = [(f"p{i:04d}", haversine(origin, p)) for i, p in enumerate(places) if p is not None]
    scored.sort(key=lambda s: (s[1], s[0]))
    return scored[:n]


def test_geo_only_search(cas_store: itzma.Store, ns_id: str) -> None:
    places = points(300)
    ns = itzma.Namespace.create(cas_store, ns_id, GEO)
    ns.upsert(rows(places))
    ns.compact()
    origin = GeoPoint(41.0, -3.0)
    got = ns.search(GeoNearest("place", origin), 8)
    want = nearest_reference(places, origin, 8)
    assert [h.id for h in got.hits] == [w[0] for w in want]
    for hit, (_, metres) in zip(got.hits, want, strict=True):
        raw = hit.sources[0].raw
        assert raw is not None and abs(raw - metres) <= metres * 1e-6
    # The filter applies, and an exhaustive request agrees with the ranked one.
    only_tagged = ns.search(GeoNearest("place", origin), 8, filter=attr("tag") == "none")
    assert only_tagged.hits == []
    assert [h.id for h in ns.search(GeoNearest("place", origin), 8, exhaustive=True).hits] == [
        h.id for h in got.hits
    ]


def test_geo_nearest(store: itzma.Store, ns_id: str) -> None:
    places = points(300)
    ns = itzma.Namespace.create(store, ns_id, GEO)
    ns.upsert(rows(places))
    origin = GeoPoint(40.5, -3.5)
    fused = ns.search([Dense([0.0, 0.0]), GeoNearest("place", origin, label="near")], 10)
    assert fused.hits
    assert any(m.label == "near" for hit in fused.hits for m in hit.sources), (
        "the geo list takes part in the fusion"
    )
    page = ns.search(GeoNearest("place", origin, depth=40), 10)
    assert page.next is not None
    rest = ns.search(GeoNearest("place", origin, depth=40), 10, cursor=page.next)
    assert not {h.id for h in page.hits} & {h.id for h in rest.hits}
    with pytest.raises(itzma.InvalidInput):
        ns.search(GeoNearest("place", (41.0, -3.0)), 3)  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidAttrs):
        ns.search(GeoNearest("tag", origin), 3)
