"""Exercise the search API on the generated snapshot fixture."""

from pathlib import Path

import flat_search
import pytest
import synthetic

import itzma


def test_exhaustive_search_reports_ties_and_its_snapshot(tmp_path: Path) -> None:
    synthetic.build(["search-snapshots"], "small", tmp_path)
    rows, _ = flat_search.load(tmp_path / "search-snapshots")
    ns = itzma.Namespace.create(
        itzma.Store("memory://"),
        "search",
        itzma.Schema(dim=synthetic.FLAT_DIM, metric=itzma.Metric.L2),
    )
    seq = ns.upsert(rows)
    source = itzma.Dense([1.0, 2.0, 3.0, 4.0])
    response = ns.search(source, top_k=2, exhaustive=True, trace="ids")

    assert [hit.id for hit in response.hits] == ["tie-a", "tie-b"]
    assert response.snapshot == itzma.Snapshot(generation=1, seq=seq)
    assert response.trace is not None
    assert response.trace["snapshot"] == {"generation": 1, "seq": seq}
    assert ns.search(source, top_k=2).hits == response.hits


@pytest.mark.asyncio
async def test_async_sparse_search() -> None:
    ns = await itzma.AsyncNamespace.create(
        itzma.Store("memory://"), "sparse-search", itzma.Schema(dim=1, metric=itzma.Metric.L2)
    )
    seq = await ns.upsert(
        [
            {"id": "a", "vector": [1.0], "sparse": [(7, 2.0)]},
            {"id": "b", "vector": [1.0], "sparse": [(7, 1.0)]},
        ]
    )

    response = await ns.search(itzma.Sparse({7: 1.0}))

    assert response.hits == [itzma.SearchHit("a", -2.0, None), itzma.SearchHit("b", -1.0, None)]
    assert response.snapshot.seq == seq
    assert response.trace is None
