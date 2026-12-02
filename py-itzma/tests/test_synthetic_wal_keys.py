"""The 0.1.0 WAL and key demo, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import synthetic
import wal_keys


@pytest.fixture(scope="module")
def writes(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["wal-keys"], "small", out)
    return wal_keys.load(out / "wal-keys" / "rows.jsonl")


def test_the_dataset_repeats_ids_and_hits_the_length_limits(writes: list[dict[str, Any]]) -> None:
    ids = [row["id"] for write in writes for row in write["rows"]]
    assert len(set(ids)) < len(ids)
    assert {len(i.encode()) for i in ids} >= {1, synthetic.MAX_ID_BYTES}
    assert any(write["retry"] for write in writes)
    assert len({write["key"] for write in writes}) == len(writes)


def test_a_retried_key_returns_the_original_write_and_adds_nothing(
    writes: list[dict[str, Any]],
) -> None:
    result = wal_keys.run(writes)
    assert result["resent"] > 0
    assert result["retries_return_original_seq"]
    assert result["wal_objects_after_retries"] == len(writes)


def test_repeated_ids_collapse_and_the_limits_hold(writes: list[dict[str, Any]]) -> None:
    result = wal_keys.run(writes)
    assert result["stored"] == result["distinct_ids"]
    assert result["longest_id_bytes"] == synthetic.MAX_ID_BYTES
    assert result["id_over_limit_refused"]


def test_main_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert wal_keys.main([str(tmp_path / "nope.jsonl")]) == 1
    assert "make synthetic" in capsys.readouterr().err
