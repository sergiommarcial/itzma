"""Count the generated attributes with facets and compare with what the generator worked out."""

import json
from pathlib import Path

import synthetic

import itzma
from itzma import Dense, Facet

TYPES = {"string": itzma.AttrType.STRING, "number": itzma.AttrType.NUMBER}


def load(tmp_path: Path) -> tuple[itzma.Namespace, dict]:
    synthetic.build(["facet-attributes"], "small", tmp_path)
    directory = tmp_path / "facet-attributes"
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    schema_json = json.loads((directory / "schema.json").read_text())
    schema = itzma.Schema(
        dim=4,
        metric=itzma.Metric.L2,
        attrs={name: TYPES[kind] for name, kind in schema_json.items()},
    )
    ns = itzma.Namespace.create(itzma.Store("memory://"), "facets", schema)
    ns.upsert(rows)
    ns.compact()
    return ns, json.loads((directory / "facets.json").read_text())


def counted(result: itzma.FacetResult) -> dict:
    return {
        "counts": [[count.value, count.count] for count in result.counts],
        "null": result.null,
        "missing": result.missing,
    }


def test_eligible_facets_count_values_nulls_and_missing_keys(tmp_path: Path) -> None:
    ns, expected = load(tmp_path)
    facets = [Facet("brand", limit=50), Facet("color", limit=50)]
    response = ns.search(Dense([0.0] * 4), 0, facets=facets)

    assert response.hits == []
    assert [counted(result) for result in response.facets] == [
        expected["eligible"]["brand"],
        expected["eligible"]["color"],
    ]
    assert all(result.scope == "eligible" and result.other == 0 for result in response.facets)
    # The generator makes some of each, so a facet that ignored them would be wrong.
    assert expected["eligible"]["brand"]["null"] > 0
    assert expected["eligible"]["brand"]["missing"] > 0


def test_a_facet_under_a_filter_counts_only_the_records_that_pass(tmp_path: Path) -> None:
    ns, expected = load(tmp_path)
    below = expected["below"]
    response = ns.search(
        Dense([0.0] * 4),
        0,
        facets=[Facet("brand", limit=50)],
        filter=itzma.attr("price").lt(below["price_lt"]),
    )

    assert counted(response.facets[0]) == below["brand"]


def test_a_limit_moves_the_rest_into_other(tmp_path: Path) -> None:
    ns, expected = load(tmp_path)
    full = expected["eligible"]["brand"]["counts"]
    response = ns.search(Dense([0.0] * 4), 0, facets=[Facet("brand", limit=3)])

    result = response.facets[0]
    assert [[c.value, c.count] for c in result.counts] == full[:3]
    assert result.other == sum(count for _, count in full[3:])
