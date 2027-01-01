"""Tests for release_json.py, run by `make release-test`."""

import json
from pathlib import Path

import pytest

import release_json
import synthetic

CHANGELOG = """# Changelog

## [Unreleased]

## [0.2.0] - 2026-11-04

### Added

- Adapters.

## [0.1.0] - 2026-11-01

### Added

- Everything.
"""

SOURCES = {
    "crates/itzma-core/src/domain/durability/manifest.rs": "pub const FORMAT_VERSION: u32 = 1;\n",
    "crates/itzma-core/src/domain/durability/schema_object.rs": "pub const FORMAT_VERSION: u32 = 2;\n",
    "crates/itzma-core/src/domain/durability/wal.rs": (
        "pub const FORMAT_VERSION: u32 = SPARSE_FORMAT_VERSION;\n"
        "pub const SPARSE_FORMAT_VERSION: u32 = 5;\n"
    ),
    "crates/itzma-core/src/domain/storage/segment.rs": (
        "pub const FORMAT_VERSION: u32 = 3;\npub const DEFAULT_FORMAT: u32 = 2;\n"
    ),
}


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG)
    for path, text in SOURCES.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    return tmp_path


def test_formats_are_read_from_the_sources_and_aliases_resolve(repo: Path) -> None:
    assert release_json.formats(repo) == {
        "manifest": 1,
        "schema": 2,
        "wal": 5,
        "segment": 3,
        "segment_default": 2,
    }


def test_a_missing_constant_is_refused(repo: Path) -> None:
    (repo / "crates/itzma-core/src/domain/durability/manifest.rs").write_text("")
    with pytest.raises(release_json.ReleaseJsonError, match="manifest"):
        release_json.formats(repo)


def test_release_json_carries_the_versions_notes_and_date(repo: Path) -> None:
    out = release_json.build(repo, "0.2.0", registry=())
    assert out["version"] == "0.2.0"
    assert out["date"] == "2026-11-04"
    assert out["changelog"] == "### Added\n\n- Adapters."
    assert out["formats"]["wal"] == 5


def test_a_version_with_no_changelog_section_is_refused(repo: Path) -> None:
    with pytest.raises(release_json.ReleaseJsonError, match="0.9.9"):
        release_json.build(repo, "0.9.9", registry=())


def test_only_functionalities_up_to_the_version_are_listed(repo: Path) -> None:
    registry = (
        synthetic.Dataset(
            name="old", since="0.1.0", summary="s", build=lambda *_: None, shown_by="demos/old.py", readme="Old"
        ),
        synthetic.Dataset(
            name="fix", since="0.2.0", summary="f", test_only="covered by tests/fix.rs"
        ),
        synthetic.Dataset(
            name="new", since="0.3.0", summary="n", build=lambda *_: None, shown_by="demos/new.py", readme="New"
        ),
    )
    listed = release_json.build(repo, "0.2.0", registry=registry)["functionalities"]
    assert [entry["name"] for entry in listed] == ["old", "fix"]
    assert listed[0]["demo"] == "demos/old.py"
    assert listed[0]["readme"] == "Old"
    assert listed[1]["readme"] == ""
    assert listed[0]["reason"] == ""
    assert listed[1]["demo"] == "none"
    assert listed[1]["reason"] == "covered by tests/fix.rs"


def test_the_real_registry_lists_every_entry_it_has_for_its_own_version() -> None:
    root = Path(__file__).resolve().parent.parent
    latest = release_json.latest_released(root)
    out = release_json.build(root, latest)
    names = [entry["name"] for entry in out["functionalities"]]
    assert names == [d.name for d in synthetic.REGISTRY if d.since <= latest]
    json.dumps(out)


def test_output_is_stable_bytes(repo: Path) -> None:
    first = release_json.render(release_json.build(repo, "0.2.0", registry=()))
    second = release_json.render(release_json.build(repo, "0.2.0", registry=()))
    assert first == second
    assert first.endswith("\n")


def test_cli_prints_or_writes_the_file(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "out" / "release.json"
    assert release_json.main(["0.2.0", "--root", str(repo), "--out", str(target)]) == 0
    assert json.loads(target.read_text())["version"] == "0.2.0"
    assert release_json.main(["0.9.9", "--root", str(repo)]) == 1
    assert "0.9.9" in capsys.readouterr().err
