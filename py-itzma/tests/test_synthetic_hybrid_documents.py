"""Compare hybrid search with the exhaustive reference on generated documents."""

import json
from pathlib import Path

import synthetic

import itzma


def test_hybrid_fusion_on_generated_documents(tmp_path: Path) -> None:
    synthetic.build(["hybrid-documents"], "small", tmp_path)
    rows = [
        json.loads(line)
        for line in (tmp_path / "hybrid-documents" / "rows.jsonl").read_text().splitlines()
    ]
    ns = itzma.Namespace.create(
        itzma.Store("memory://"), "hybrid", itzma.Schema(dim=1, metric=itzma.Metric.L2)
    )
    for row in rows:
        row["sparse"] = [tuple(pair) for pair in row["sparse"]]
    ns.upsert(rows)
    sources = [itzma.Dense([0.0], depth=2), itzma.Sparse({7: 1.0}, depth=2)]
    result = ns.search(sources, top_k=3)
    oracle = ns.search(sources, top_k=3, exhaustive=True)

    # A full page's cursor holds a digest of its request, so only hits and snapshot compare.
    assert result.hits == oracle.hits
    assert result.snapshot == oracle.snapshot
    assert [hit.id for hit in result.hits] == ["both", "dense", "sparse"]
    assert [(match.source, match.rank) for match in result.hits[0].sources] == [(0, 2), (1, 2)]
