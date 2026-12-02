"""The 0.1.0 columnar-ingest demo, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import columnar_ingest
import pytest
import synthetic


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["columnar-ingest"], "small", out)
    return columnar_ingest.load(out / "columnar-ingest" / "rows.jsonl")


def test_the_dataset_is_the_documented_size(rows: list[dict[str, Any]]) -> None:
    assert len(rows) == synthetic.COLUMNAR_ROWS["small"]
    assert all(len(row["vector"]) == synthetic.COLUMNAR_DIM for row in rows)


def test_every_input_form_answers_the_same(rows: list[dict[str, Any]]) -> None:
    result = columnar_ingest.run(rows)
    assert result["all_forms_agree"]
    assert len(result["forms"]) == 4


def test_a_stream_is_cut_into_many_wal_objects_and_a_retry_adds_none(
    rows: list[dict[str, Any]],
) -> None:
    result = columnar_ingest.run(rows)
    assert result["stream_wal_objects"] > 1
    assert result["retried_stream_writes_nothing"]


def test_main_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert columnar_ingest.main([str(tmp_path / "nope.jsonl")]) == 1
    assert "make synthetic" in capsys.readouterr().err
