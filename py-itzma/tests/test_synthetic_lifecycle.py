"""The 0.1.0 lifecycle example, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import synthetic

ROOT = Path(__file__).resolve().parents[2]
CARGO = shutil.which("cargo")


@pytest.fixture(scope="module")
def ops_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["lifecycle"], "small", out)
    return out / "lifecycle" / "ops.jsonl"


def test_the_dataset_has_writes_and_deletes(ops_file: Path) -> None:
    ops = [json.loads(line) for line in ops_file.read_text().splitlines()]
    assert {op["op"] for op in ops} == {"upsert", "delete"}


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_collects_loses_the_manifest_and_recovers(ops_file: Path) -> None:
    assert CARGO is not None
    run = subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "lifecycle", "--"]
        + [str(ops_file)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "same_after_recover: true" in run.stdout
    assert "problems_after_recover: 0" in run.stdout


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_reports_a_missing_dataset(tmp_path: Path) -> None:
    assert CARGO is not None
    run = subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "lifecycle", "--"]
        + [str(tmp_path / "nope.jsonl")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 2
    assert "make synthetic" in run.stderr
