"""Tests for readme_check.py, run by `make release-test`."""

from pathlib import Path

import pytest

import readme_check
import release_json
import synthetic

README = """# ITZMA

Intro.

## Quick start

```toml
itzma-core = "0.3"
```

## Filtering

Filters.

## Storage layout and formats

New namespaces start at WAL level 5 and segment level 2; `upgrade_segment_format(3)` turns on columns.
"""

DATA = {
    "version": "0.3.1",
    "formats": {"manifest": 1, "schema": 2, "wal": 5, "segment": 3, "segment_default": 2},
    "functionalities": [
        {"name": "filters", "since": "0.1.0", "demo": "d.py", "readme": "Filtering", "reason": ""},
        {"name": "fix", "since": "0.3.1", "demo": "none", "readme": "", "reason": "t.rs"},
    ],
}


def test_a_readme_that_agrees_has_no_findings() -> None:
    assert readme_check.check(README, DATA, "0.3.1") == []


def test_a_stale_dependency_version_is_found() -> None:
    found = readme_check.check(README.replace('"0.3"', '"0.1"'), DATA, "0.3.1")
    assert any("0.1" in line and "0.3" in line for line in found)


def test_a_missing_dependency_snippet_is_found() -> None:
    found = readme_check.check(README.replace('itzma-core = "0.3"', ""), DATA, "0.3.1")
    assert any("itzma-core" in line for line in found)


def test_wrong_starting_levels_are_found() -> None:
    wrong = README.replace("WAL level 5", "WAL level 4").replace("segment level 2", "segment level 3")
    found = readme_check.check(wrong, DATA, "0.3.1")
    assert any("WAL level 4" in line for line in found)
    assert any("segment level 3" in line for line in found)


def test_a_missing_starting_levels_sentence_is_found() -> None:
    found = readme_check.check(README.replace("New namespaces start at", "Namespaces start at"), DATA, "0.3.1")
    assert any("start at" in line for line in found)


def test_the_highest_segment_upgrade_must_be_the_build_s() -> None:
    found = readme_check.check(README.replace("upgrade_segment_format(3)", "upgrade_segment_format(2)"), DATA, "0.3.1")
    assert any("upgrade_segment_format" in line for line in found)


def test_a_functionality_without_its_section_is_found() -> None:
    found = readme_check.check(README.replace("## Filtering", "## Searching"), DATA, "0.3.1")
    assert any("filters" in line and "Filtering" in line for line in found)


def test_test_only_entries_need_no_section() -> None:
    assert not any("fix" in line for line in readme_check.check(README, DATA, "0.3.1"))


def test_the_real_registry_names_a_section_for_every_built_dataset() -> None:
    for dataset in synthetic.REGISTRY:
        assert bool(dataset.readme) == (dataset.build is not None), dataset.name


def test_the_real_readme_agrees_with_the_build() -> None:
    root = Path(__file__).resolve().parent.parent
    version = readme_check.workspace_version(root)
    data = release_json.build(root, release_json.latest_released(root))
    assert readme_check.check((root / "README.md").read_text(), data, version) == []


@pytest.mark.parametrize("version,minor", [("0.3.1", "0.3"), ("1.2.0", "1.2")])
def test_the_dependency_line_uses_major_and_minor(version: str, minor: str) -> None:
    assert readme_check.dependency_line(version) == f'itzma-core = "{minor}"'
