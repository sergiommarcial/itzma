"""The 0.2.0 store-blobs example, run on the `small` dataset built into a temp dir."""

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
    synthetic.build(["store-blobs"], "small", out)
    return out / "store-blobs"


def example(*args: str) -> subprocess.CompletedProcess[str]:
    assert CARGO is not None
    return subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "store_blobs", "--"]
        + list(args),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_blob_sizes_sit_on_the_part_edges(directory: Path) -> None:
    meta = json.loads((directory / "blobs.json").read_text())
    unit = meta["unit"]
    sizes = {blob["size"] for blob in meta["blobs"]}
    assert {0, 1, unit - 1, unit, unit + 1, 2 * unit - 1, 2 * unit, 2 * unit + 1} == sizes
    for blob in meta["blobs"]:
        assert (directory / "blobs" / f"{blob['name']}.bin").stat().st_size == blob["size"]


def test_every_range_lies_inside_its_blob(directory: Path) -> None:
    sizes = {
        b["name"]: b["size"] for b in json.loads((directory / "blobs.json").read_text())["blobs"]
    }
    for entry in json.loads((directory / "ranges.json").read_text()):
        size = sizes[entry["name"]]
        assert all(0 <= start < end <= size for start, end in entry["windows"])
        assert all(1 <= n <= size for n in entry["suffixes"])


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_memory_and_local_files_read_every_edge_back_exactly(directory: Path) -> None:
    run = example(str(directory))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "memory" in run.stdout and "local files" in run.stdout
    assert run.stdout.count("mismatches 0") == 2


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_reports_a_missing_dataset(tmp_path: Path) -> None:
    run = example(str(tmp_path / "nope"))
    assert run.returncode == 2
    assert "make synthetic" in run.stderr
