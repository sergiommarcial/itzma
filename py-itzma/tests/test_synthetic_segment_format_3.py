"""The 0.1.0 segment-format-3 example, run on the `small` dataset built into a temp dir."""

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
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["segment-format-3"], "small", out)
    return out / "segment-format-3"


def example(*args: str) -> subprocess.CompletedProcess[str]:
    assert CARGO is not None
    return subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "segment_format", "--"]
        + list(args),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_dataset_has_nulls_and_every_attribute_type(directory: Path) -> None:
    schema = json.loads((directory / "schema.json").read_text())
    assert set(schema.values()) == {"bool", "number", "string", "set<string>", "set<number>"}
    rows = [json.loads(line) for line in (directory / "docs-sorted.jsonl").read_text().splitlines()]
    assert any("price" not in row["attrs"] for row in rows)
    assert any("tag" not in row["attrs"] for row in rows)


def test_both_orders_hold_the_same_rows(directory: Path) -> None:
    def ids(name: str) -> list[str]:
        lines = (directory / name).read_text().splitlines()
        return [json.loads(line)["id"] for line in lines]

    assert ids("docs-sorted.jsonl") != ids("docs-shuffled.jsonl")
    assert sorted(ids("docs-sorted.jsonl")) == sorted(ids("docs-shuffled.jsonl"))


def test_every_predicate_has_a_count_worked_out_without_the_filter(directory: Path) -> None:
    predicates = json.loads((directory / "predicates.json").read_text())
    assert len(predicates) >= 8
    assert all(0 < p["expected"] < synthetic.FORMAT3_ROWS["small"] for p in predicates)


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_both_formats_and_orders_return_the_expected_rows(directory: Path) -> None:
    run = example(str(directory))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "counts_match: true" in run.stdout
    assert "answers_agree: true" in run.stdout


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_reports_a_missing_dataset(tmp_path: Path) -> None:
    run = example(str(tmp_path / "nope"))
    assert run.returncode == 2
    assert "make synthetic" in run.stderr
