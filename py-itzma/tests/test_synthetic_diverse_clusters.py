"""Exercise diversity and expansion on the generated near-duplicate clusters."""

import json
from pathlib import Path

import synthetic

import itzma


def test_diversity_expands_to_unrepresented_groups(tmp_path: Path) -> None:
    synthetic.build(["diverse-clusters"], "small", tmp_path)
    rows_file = tmp_path / "diverse-clusters" / "rows.jsonl"
    rows = [json.loads(line) for line in rows_file.read_text().splitlines()]
    schema = itzma.Schema(
        dim=2,
        metric=itzma.Metric.L2,
        attrs={"group": itzma.AttrType.STRING},
    )
    ns = itzma.Namespace.create(itzma.Store("memory://"), "clusters", schema)
    ns.upsert(rows)
    response = ns.search(
        itzma.Dense([1.0, 0.0], depth=3),
        top_k=3,
        diversity=itzma.Diversity(
            group_by=itzma.GroupBy("group", cap=1),
            fingerprint=itzma.Fingerprint.near_duplicate(0.01),
            mmr=itzma.Mmr(),
        ),
    )

    assert len(response.hits) == 3
    assert {hit.id for hit in response.hits} >= {"second", "third"}
    assert response.rounds > 0
    assert response.truncated is None
