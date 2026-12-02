"""The 0.1.0 cache example, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

import json
import re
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
    synthetic.build(["zipf-queries"], "small", out)
    return out / "zipf-queries"


def example(*args: str) -> subprocess.CompletedProcess[str]:
    assert CARGO is not None
    return subprocess.run(
        [CARGO, "run", "--locked", "-q", "-p", "itzma-core", "--example", "caches", "--"]
        + list(args),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_log_repeats_a_few_queries_most_of_the_time(directory: Path) -> None:
    log = json.loads((directory / "log.json").read_text())
    assert len(log) == synthetic.ZIPF_LOG["small"]
    top = max(set(log), key=log.count)
    assert log.count(top) > len(log) // 10
    assert len(set(log)) > 5


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_a_cache_saves_requests_and_every_setup_answers_alike(directory: Path) -> None:
    run = example(str(directory))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "answers_agree: true" in run.stdout
    requests = {
        name.strip(): int(count)
        for name, count in re.findall(r"^(.+?)\s+requests\s+(\d+)", run.stdout, re.MULTILINE)
    }
    assert requests["ram cache"] < requests["uncached"]
    assert requests["ram + decoded cache"] <= requests["ram cache"]


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_thread_count_never_changes_an_answer(directory: Path) -> None:
    def digests(threads: int) -> list[str]:
        run = example(str(directory), "--threads", str(threads))
        assert run.returncode == 0, run.stdout + run.stderr
        return re.findall(r"answers ([0-9a-f]{16})", run.stdout)

    one, four = digests(1), digests(4)
    assert one and one == four


@pytest.mark.skipif(CARGO is None, reason="cargo is not on PATH")
def test_the_example_reports_a_missing_dataset(tmp_path: Path) -> None:
    run = example(str(tmp_path / "nope"))
    assert run.returncode == 2
    assert "make synthetic" in run.stderr
