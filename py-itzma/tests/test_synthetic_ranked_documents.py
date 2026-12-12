"""Use the ranked dataset to compare a freshness boost with a pinned page."""

import json
from pathlib import Path

import synthetic

import itzma


def test_freshness_and_pins_on_generated_documents(tmp_path: Path) -> None:
    synthetic.build(["ranked-documents"], "small", tmp_path)
    rows_file = tmp_path / "ranked-documents" / "rows.jsonl"
    rows = [json.loads(line) for line in rows_file.read_text().splitlines()]
    schema = itzma.Schema(
        dim=1,
        metric=itzma.Metric.L2,
        attrs={"time": itzma.AttrType.NUMBER, "loc": itzma.AttrType.GEO_POINT},
    )
    ns = itzma.Namespace.create(itzma.Store("memory://"), "ranked", schema)
    ns.upsert(rows)
    request = itzma.Dense([0.0], max_distance=1.0, depth=2)
    assert ns.search(request, top_k=2).hits[0].id == "near"

    response = ns.search(
        request,
        top_k=3,
        boosts=[itzma.Freshness("time", half_life_secs=60, weight=2.0)],
        pins=[itzma.PinIds(["pinned"])],
        now=1000,
        explain=True,
    )

    assert [hit.id for hit in response.hits] == ["pinned", "fresh", "near"]
    assert response.now == 1000
    assert response.hits[1].explanation is not None
