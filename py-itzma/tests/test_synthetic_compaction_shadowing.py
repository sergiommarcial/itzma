"""The 0.1.0 compaction demo, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import compaction_shadowing
import pytest
import synthetic


@pytest.fixture(scope="module")
def ops(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["compaction-shadowing"], "small", out)
    return compaction_shadowing.load(out / "compaction-shadowing" / "ops.jsonl")


def test_the_dataset_overlaps_ids_and_deletes(ops: list[dict[str, Any]]) -> None:
    written = [row["id"] for op in ops if op["op"] == "upsert" for row in op["rows"]]
    assert len(set(written)) < len(written)
    assert any(op["op"] == "delete" for op in ops)


def test_compaction_keeps_exactly_the_newest_data(ops: list[dict[str, Any]]) -> None:
    result = compaction_shadowing.run(ops)
    assert result["same_ids_as_newest"]
    assert result["stored_documents"] == result["live_documents"]
    assert result["nearest_matches"]


def test_folds_and_merges_happen_and_a_rerun_does_nothing(ops: list[dict[str, Any]]) -> None:
    result = compaction_shadowing.run(ops)
    assert result["folds"] > 0
    assert result["merges"] > 0
    assert result["second_compaction"] == "nothing"


def test_main_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert compaction_shadowing.main([str(tmp_path / "nope.jsonl")]) == 1
    assert "make synthetic" in capsys.readouterr().err
