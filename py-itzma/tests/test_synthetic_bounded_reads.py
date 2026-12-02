"""The 0.1.0 bounded-reads demo, run on the `small` synthetic dataset built into a temp dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bounded_reads
import pytest
import synthetic


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["bounded-reads"], "small", out)
    return bounded_reads.load(out / "bounded-reads" / "rows.jsonl")


def test_the_dataset_is_the_documented_size(rows: list[dict[str, Any]]) -> None:
    assert len(rows) == synthetic.BOUNDED_ROWS["small"]
    assert all(len(row["vector"]) == synthetic.BOUNDED_DIM for row in rows)


def test_a_low_budget_refuses_and_a_high_one_answers(rows: list[dict[str, Any]]) -> None:
    result = bounded_reads.run(rows)
    assert result["low_budget_refused"]
    assert result["high_budget_answered"]
    assert result["nearest_is_the_probe"]


def test_a_handle_reads_its_own_write(rows: list[dict[str, Any]]) -> None:
    assert bounded_reads.run(rows)["reads_its_own_write"]


def test_main_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert bounded_reads.main([str(tmp_path / "nope.jsonl")]) == 1
    assert "make synthetic" in capsys.readouterr().err
