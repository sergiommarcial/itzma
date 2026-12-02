"""The 0.4.0 cache-owner example, run on the `small` dataset built into a temp dir."""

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
    synthetic.build(["cache-owner"], "small", out)
    return out / "cache-owner"


def example(*args: str) -> subprocess.CompletedProcess[str]:
    assert CARGO is not None
    return subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "cache_owner", "--"]
        + list(args),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_two_stores_have_one_layout_and_different_ids(directory: Path) -> None:
    a, b = rows(directory / "rows.jsonl"), rows(directory / "rows-b.jsonl")
    assert len(a) == len(b) == synthetic.OWNER_ROWS["small"]
    assert [r["vector"] for r in a] == [r["vector"] for r in b]
    assert all(x["id"].startswith("a-") for x in a)
    assert all(y["id"].startswith("b-") for y in b)
    assert {len(r["id"]) for r in a + b} == {len(a[0]["id"])}


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_an_owner_refuses_the_second_store_and_none_serves_it_the_firsts_bytes(
    directory: Path,
) -> None:
    out = directory / "demo-results.json"
    run = example(str(directory), "--out", str(out))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "refused: true" in run.stdout
    assert "same_owner_welcome: true" in run.stdout

    data = json.loads(out.read_text())
    assert data["functionality"] == "cache-owner"
    assert data["dataset"] == "cache-owner"
    assert data["size"] == "small"
    assert data["rows"] == synthetic.OWNER_ROWS["small"]
    assert data["version"].count(".") == 2
    results = {r["name"]: r for r in data["results"]}
    assert set(results) == {"no-owner", "owner"}
    # The claim: with no owner store B is answered with store A's ids, and
    # with owners none, because B was refused.
    assert results["no-owner"]["foreign_ids"] > 0
    assert results["owner"]["foreign_ids"] == 0
    assert results["owner"]["refused"] is True


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_reports_a_missing_dataset(tmp_path: Path) -> None:
    run = example(str(tmp_path / "nope"))
    assert run.returncode == 2
    assert "make synthetic" in run.stderr
