"""The 0.4.0 streamed-uploads example, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import synthetic

import itzma

ROOT = Path(__file__).resolve().parents[2]
CARGO = shutil.which("cargo")


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["streamed-uploads"], "small", out)
    return out / "streamed-uploads"


def example(*args: str) -> subprocess.CompletedProcess[str]:
    assert CARGO is not None
    return subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "streamed_upload", "--"]
        + list(args),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_rows_do_not_compress_and_follow_their_position(directory: Path) -> None:
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == synthetic.STREAMED_ROWS["small"]
    assert [row["attrs"]["n"] for row in rows] == list(range(len(rows)))
    assert len({row["attrs"]["filler"] for row in rows}) == len(rows)
    assert all(len(row["attrs"]["filler"]) == 1000 for row in rows)


def test_a_full_dataset_passes_the_default_streaming_threshold() -> None:
    # About 1,050 bytes a row against the default 64 MiB a segment may be.
    assert synthetic.STREAMED_ROWS["full"] * 1_000 > 64 * 1024 * 1024


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_streaming_leaves_the_same_bytes_and_no_staging_object(directory: Path) -> None:
    out = directory / "demo-results.json"
    run = example(str(directory), "--out", str(out))
    assert run.returncode == 0, run.stdout + run.stderr
    for check in ("same_bytes", "streamed_used", "no_staging_left", "answers_agree"):
        assert f"{check}: true" in run.stdout, run.stdout

    data = json.loads(out.read_text())
    assert data["functionality"] == "streamed-uploads"
    assert data["size"] == "small"
    assert data["rows"] == synthetic.STREAMED_ROWS["small"]
    results = {r["setup"]: r for r in data["results"]}
    assert set(results) == {"one put", "streamed"}
    assert results["one put"]["multipart_uploads"] == 0
    assert results["streamed"]["multipart_uploads"] > 0
    assert results["streamed"]["copies"] == results["streamed"]["multipart_uploads"]
    assert results["streamed"]["segment_bytes"] == results["one put"]["segment_bytes"]
    assert results["streamed"]["staging_left"] == 0


def test_gc_reports_staging_objects(cas_store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(
        cas_store, ns_id, itzma.Schema(dim=2, metric=itzma.Metric.L2), maintenance=None
    )
    report = ns.gc(dry_run=True)
    assert report.staging_deleted == 0
    assert report.staging_too_young == 0


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_reports_a_missing_dataset(tmp_path: Path) -> None:
    run = example(str(tmp_path / "nope"))
    assert run.returncode == 2
    assert "make synthetic" in run.stderr
