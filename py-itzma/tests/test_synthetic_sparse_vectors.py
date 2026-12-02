"""The 0.1.0 sparse-vectors demo, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import sparse_vectors
import synthetic

Data = tuple[list[dict[str, Any]], list[dict[str, Any]]]


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Data:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["sparse-vectors"], "small", out)
    return sparse_vectors.load(out / "sparse-vectors")


def test_terms_overlap_heavily(data: Data) -> None:
    rows, _ = data
    counts: dict[int, int] = {}
    for row in rows:
        for term, _weight in row["sparse"]:
            counts[int(term)] = counts.get(int(term), 0) + 1
    assert max(counts.values()) > len(rows) // 4


def test_the_exact_query_matches_a_plain_scoring_loop(data: Data) -> None:
    result = sparse_vectors.run(*data)
    assert result["flat_matches_reference"] == result["queries"]


def test_the_index_changes_no_answer_and_no_score(data: Data) -> None:
    result = sparse_vectors.run(*data)
    assert result["index_built"] > 0
    assert result["indexed_same_ids"]
    assert result["indexed_same_scores"]


def test_main_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert sparse_vectors.main([str(tmp_path / "nope")]) == 1
    assert "make synthetic" in capsys.readouterr().err
