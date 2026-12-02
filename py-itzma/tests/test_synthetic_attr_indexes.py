"""The 0.4.0 attr-indexes example, run on the `small` dataset built into a temp dir."""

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
    synthetic.build(["attr-indexes"], "small", out)
    return out / "attr-indexes"


def example(*args: str) -> subprocess.CompletedProcess[str]:
    assert CARGO is not None
    return subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "attr_index", "--"]
        + list(args),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def rows(directory: Path) -> list[dict]:
    return [json.loads(line) for line in (directory / "docs.jsonl").read_text().splitlines()]


def test_the_indexed_attributes_have_the_cardinalities_they_claim(directory: Path) -> None:
    attrs = [row["attrs"] for row in rows(directory)]
    count = synthetic.ATTR_INDEX_ROWS["small"]
    assert len({a["unique"] for a in attrs}) == count
    assert len({a["by1000"] for a in attrs}) == synthetic.ATTR_INDEX_VALUES
    assert len({a["by10"] for a in attrs}) == 10


def test_no_attribute_follows_the_id_order(directory: Path) -> None:
    # Zone maps skip blocks of a sorted column; the index must be what helps here.
    uniques = [row["attrs"]["unique"] for row in rows(directory)]
    assert uniques != sorted(uniques)


def test_every_predicate_has_a_count_worked_out_without_the_filter(directory: Path) -> None:
    predicates = json.loads((directory / "predicates.json").read_text())
    assert [p["name"] for p in predicates] == ["unique-eq", "by1000-eq", "by10-eq", "price-range"]
    assert predicates[0]["expected"] == 1
    assert all(0 < p["expected"] < synthetic.ATTR_INDEX_ROWS["small"] for p in predicates)


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_index_reads_fewer_bytes_and_the_answers_agree(directory: Path) -> None:
    out = directory / "demo-results.json"
    run = example(str(directory), "--out", str(out))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "counts_match: true" in run.stdout
    assert "answers_agree: true" in run.stdout

    data = json.loads(out.read_text())
    assert data["functionality"] == "attr-indexes"
    assert data["dataset"] == "attr-indexes"
    assert data["size"] == "small"
    assert data["rows"] == synthetic.ATTR_INDEX_ROWS["small"]
    assert data["version"].count(".") == 2
    results = {r["name"]: r for r in data["results"]}
    assert set(results) == {"unique-eq", "by1000-eq", "by10-eq", "price-range"}
    for r in results.values():
        assert set(r["without_index"]) == {"requests", "bytes"}
        assert set(r["with_index"]) == {"requests", "bytes"}
    # The claim, as a margin: a filter matching one row in 2,000 reads clearly
    # fewer bytes through the index. A filter matching a tenth of them need not.
    unique = results["unique-eq"]
    assert unique["with_index"]["bytes"] * 2 < unique["without_index"]["bytes"], unique


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_reports_a_missing_dataset(tmp_path: Path) -> None:
    run = example(str(tmp_path / "nope"))
    assert run.returncode == 2
    assert "make synthetic" in run.stderr
