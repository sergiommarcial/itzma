"""The 0.1.0 ANN recall demo, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ann_recall
import pytest
import synthetic

Data = tuple[list[dict[str, Any]], list[dict[str, Any]]]


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Data:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["ann-clusters"], "small", out)
    return ann_recall.load(out / "ann-clusters")


@pytest.fixture(scope="module")
def result(data: Data) -> dict[str, Any]:
    return ann_recall.run(*data)


def test_the_dataset_carries_the_true_neighbours(data: Data) -> None:
    rows, queries = data
    ids = {row["id"] for row in rows}
    assert len(rows) == synthetic.ANN_ROWS["small"]
    assert all(len(q["neighbours"]) == synthetic.ANN_NEIGHBOURS for q in queries)
    assert all(set(q["neighbours"]) <= ids for q in queries)


@pytest.mark.parametrize("kind", ann_recall.KINDS)
def test_the_exact_query_finds_the_true_neighbours(result: dict[str, Any], kind: str) -> None:
    assert result[kind]["segments_indexed"] == 1
    assert result[kind]["exact_recall"] >= 0.99


@pytest.mark.parametrize("kind", ann_recall.KINDS)
def test_proposing_every_row_equals_the_exact_answer(result: dict[str, Any], kind: str) -> None:
    assert result[kind]["rerank_all_equals_exact"]


def test_the_indexes_recall_most_neighbours_at_their_defaults(result: dict[str, Any]) -> None:
    # A margin, not a number: HNSW at its defaults on this small set is the weaker of the two.
    assert result["sq8"]["indexed_recall"] >= 0.9
    assert result["hnsw"]["indexed_recall"] >= 0.5


def test_main_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ann_recall.main([str(tmp_path / "nope")]) == 1
    assert "make synthetic" in capsys.readouterr().err
