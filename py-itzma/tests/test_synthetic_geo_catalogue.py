"""Read the generated catalogue through the public lookup and search APIs."""

import json
from pathlib import Path

import synthetic

import itzma


def test_lookup_search_with_a_box_crossing_the_antimeridian(tmp_path: Path) -> None:
    synthetic.build(["geo-catalogue"], "small", tmp_path)
    rows_file = tmp_path / "geo-catalogue" / "rows.jsonl"
    rows = [json.loads(line) for line in rows_file.read_text().splitlines()]
    schema = itzma.Schema(
        dim=1,
        metric=itzma.Metric.L2,
        attrs={"key": itzma.AttrType.STRING, "loc": itzma.AttrType.GEO_POINT},
        indexed=frozenset({"key"}),
    )
    ns = itzma.Namespace.create(itzma.Store("memory://"), "catalogue", schema)
    ns.upsert(rows)
    ns.compact()
    ns.index_attrs()

    assert [record.id for record in ns.lookup("key", ["coast"]).records] == [
        "east",
        "missing",
        "west",
    ]
    result = ns.search(
        itzma.Lookup("key", ["coast"]),
        filter=itzma.attr("loc").within_box(-5, 170, 5, -170),
        geo_distance=itzma.GeoDistance("loc", itzma.GeoPoint(0, 179)),
    )

    assert [hit.id for hit in result.hits] == ["east", "west"]
    assert result.hits[0].geo_distance_m == 0
    assert result.hits[1].geo_distance_m is not None
    assert result.hits[1].geo_distance_m > 0
