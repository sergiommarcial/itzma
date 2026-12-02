"""Tests for demo_results.py, run by `make release-test`."""

import json
import subprocess
from pathlib import Path

import pytest

import demo_results
import synthetic

ROOT = Path(__file__).resolve().parent.parent


def test_the_charted_demos_are_the_examples_that_write_results() -> None:
    names = [d.name for d in demo_results.charted(ROOT, "0.4.0")]
    assert names == [
        "align-behind-cache",
        "block-verdicts",
        "attr-indexes",
        "streamed-uploads",
        "public-scan",
        "cache-owner",
    ]


def test_every_example_that_writes_results_is_charted() -> None:
    writers = {
        path.stem
        for path in (ROOT / "crates/itzma-core/examples").glob("*.rs")
        if "demo-results.json" in path.read_text()
    }
    charted = {demo_results.example_of(d) for d in demo_results.charted(ROOT, "9.9.9")}
    assert charted == writers


def test_a_functionality_after_the_version_is_left_out() -> None:
    names = [d.name for d in demo_results.charted(ROOT, "0.3.1")]
    assert "attr-indexes" not in names


def fake_run(version: str, functionality=None):
    def run(command: list[str], cwd: Path) -> subprocess.CompletedProcess:
        out = Path(command[command.index("--out") + 1])
        name = command[command.index("--example") + 1]
        data = {"functionality": functionality or name, "version": version}
        out.write_text(json.dumps(data))
        return subprocess.CompletedProcess(command, 0, "", "")

    return run


def only(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    keep = [d for d in synthetic.REGISTRY if d.name in names]
    monkeypatch.setattr(demo_results, "charted", lambda *_: keep)


def test_each_demo_is_built_and_run_into_its_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    only(monkeypatch, "block-verdicts")
    seen = []

    def run(command, cwd):
        seen.append(command)
        return fake_run("0.4.0", "block-verdicts")(command, cwd)

    files = demo_results.run_all(ROOT, "0.4.0", tmp_path, "small", run)
    assert files == [tmp_path / "demo-results-block-verdicts.json"]
    assert files[0].is_file()
    assert seen[0][:5] == ["cargo", "run", "--release", "--locked", "-p"]
    assert "block_verdicts" in seen[0]


def test_a_result_from_another_version_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    only(monkeypatch, "block-verdicts")
    with pytest.raises(demo_results.DemoResultsError, match="0.3.1, not 0.4.0"):
        demo_results.run_all(ROOT, "0.4.0", tmp_path, "small", fake_run("0.3.1", "block-verdicts"))


def test_a_result_for_another_functionality_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    only(monkeypatch, "block-verdicts")
    with pytest.raises(demo_results.DemoResultsError, match="not block-verdicts"):
        demo_results.run_all(ROOT, "0.4.0", tmp_path, "small", fake_run("0.4.0", "other"))


def test_a_failing_demo_stops_the_run_with_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    only(monkeypatch, "block-verdicts")

    def run(command, cwd):
        return subprocess.CompletedProcess(command, 1, "", "a check failed")

    with pytest.raises(demo_results.DemoResultsError, match="a check failed"):
        demo_results.run_all(ROOT, "0.4.0", tmp_path, "small", run)


def test_cli_prints_the_files_or_reports_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(demo_results, "run_all", lambda *_: [tmp_path / "a.json"])
    assert demo_results.main(["0.4.0", "--out", str(tmp_path)]) == 0
    assert "a.json" in capsys.readouterr().out

    def broken(*_):
        raise demo_results.DemoResultsError("nope")

    monkeypatch.setattr(demo_results, "run_all", broken)
    assert demo_results.main(["0.4.0", "--out", str(tmp_path)]) == 1
    assert "nope" in capsys.readouterr().err
