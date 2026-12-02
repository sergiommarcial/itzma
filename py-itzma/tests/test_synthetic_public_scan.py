"""The 0.4.0 public-scan example, run on the `small` dataset built into a temp dir."""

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
    synthetic.build(["public-scan"], "small", out)
    return out / "public-scan"


def example(*args: str) -> subprocess.CompletedProcess[str]:
    assert CARGO is not None
    return subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "scan", "--"]
        + list(args),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def rows(directory: Path) -> list[dict]:
    return [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]


def test_every_query_has_a_count_worked_out_without_running_it(directory: Path) -> None:
    count = synthetic.SCAN_ROWS["small"]
    queries = json.loads((directory / "queries.json").read_text())
    assert [q["name"] for q in queries] == ["all-rows", "one-group"]
    assert queries[0]["expected"] == count
    assert queries[1]["expected"] == sum(
        1 for row in rows(directory) if row["attrs"]["group"] == "g-1"
    )
    assert 0 < queries[1]["expected"] < count


def test_the_positions_run_from_zero_in_id_order(directory: Path) -> None:
    positions = [row["attrs"]["n"] for row in rows(directory)]
    assert positions == list(range(synthetic.SCAN_ROWS["small"]))
    ids = [row["id"] for row in rows(directory)]
    assert ids == sorted(ids)


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_one_scan_makes_fewer_requests_than_paging_and_the_answers_agree(
    directory: Path,
) -> None:
    out = directory / "demo-results.json"
    run = example(str(directory), "--out", str(out))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "counts_match: true" in run.stdout
    assert "answers_agree: true" in run.stdout
    assert "ranges_cover: true" in run.stdout

    data = json.loads(out.read_text())
    assert data["functionality"] == "public-scan"
    assert data["dataset"] == "public-scan"
    assert data["size"] == "small"
    assert data["rows"] == synthetic.SCAN_ROWS["small"]
    assert data["version"].count(".") == 2
    assert data["ranges"] >= 2
    results = {r["name"]: r for r in data["results"]}
    assert set(results) == {"all-rows", "one-group"}
    for r in results.values():
        assert set(r["paged"]) == {"requests", "bytes"}
        assert set(r["scanned"]) == {"requests", "bytes"}
    # The claim, as a margin: reading every row by paging takes many pages, and
    # one scan makes far fewer requests than that.
    everything = results["all-rows"]
    assert everything["pages"] >= 10
    assert everything["scanned"]["requests"] * 4 < everything["paged"]["requests"], everything


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_reports_a_missing_dataset(tmp_path: Path) -> None:
    run = example(str(tmp_path / "nope"))
    assert run.returncode == 2
    assert "make synthetic" in run.stderr
