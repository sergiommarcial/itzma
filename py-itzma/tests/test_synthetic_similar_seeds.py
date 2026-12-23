"""Ask for the records like each generated seed and compare with the exact neighbours."""

import json
from pathlib import Path

import synthetic

import itzma
from itzma import Similar


def load(tmp_path: Path) -> tuple[itzma.Namespace, list[dict]]:
    synthetic.build(["similar-seeds"], "small", tmp_path)
    directory = tmp_path / "similar-seeds"
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    seeds = json.loads((directory / "seeds.json").read_text())
    schema = itzma.Schema(dim=4, metric=itzma.Metric.L2, attrs={"group": itzma.AttrType.NUMBER})
    ns = itzma.Namespace.create(itzma.Store("memory://"), "similar", schema)
    ns.upsert(rows)
    ns.compact()
    return ns, seeds


def test_similar_returns_each_seeds_exact_neighbours_without_the_seed(tmp_path: Path) -> None:
    ns, seeds = load(tmp_path)
    for seed in seeds:
        hits = ns.search(Similar(seed["id"]), len(seed["nearest"])).hits
        assert [hit.id for hit in hits] == seed["nearest"], seed["id"]
        assert seed["id"] not in [hit.id for hit in hits]


def test_a_seed_that_is_not_stored_finds_nothing(tmp_path: Path) -> None:
    ns, _ = load(tmp_path)
    assert ns.search(Similar("nobody"), 5).hits == []
