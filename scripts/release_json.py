"""The facts of one release, as `release.json`.

Downstream pages (the site, the README check) read their version and feature
claims from this file instead of copying them by hand. It is built from three
things that already exist: the CHANGELOG section, the format constants in the
sources, and the synthetic registry.

    release_json.py X.Y.Z [--out FILE] [--root DIR]   print or write release.json
"""

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import release
import synthetic

# Where each format level lives, and the constant that holds it.
FORMATS = {
    "manifest": ("crates/itzma-core/src/domain/durability/manifest.rs", "FORMAT_VERSION"),
    "schema": ("crates/itzma-core/src/domain/durability/schema_object.rs", "FORMAT_VERSION"),
    "wal": ("crates/itzma-core/src/domain/durability/wal.rs", "FORMAT_VERSION"),
    "segment": ("crates/itzma-core/src/domain/durability/manifest.rs", "SEGMENT_FORMAT_VERSION"),
    "segment_default": ("crates/itzma-core/src/domain/durability/manifest.rs", "DEFAULT_SEGMENT_FORMAT"),
}


class ReleaseJsonError(Exception):
    """A release.json that cannot be built."""


def _constant(text: str, name: str) -> str | None:
    match = re.search(rf"^pub const {name}: u32 = (\w+);", text, re.MULTILINE)
    return match.group(1) if match else None


def _level(text: str, name: str) -> int | None:
    value = _constant(text, name)
    # One alias deep is all the sources use (`FORMAT_VERSION = SPARSE_FORMAT_VERSION`).
    if value is not None and not value.isdigit():
        value = _constant(text, value)
    return int(value) if value is not None and value.isdigit() else None


def formats(root: Path) -> dict[str, int]:
    """The manifest, schema, WAL and segment levels the build at `root` knows."""
    levels = {}
    for kind, (path, name) in FORMATS.items():
        level = _level((root / path).read_text(), name)
        if level is None:
            raise ReleaseJsonError(f"no {kind} format level: {name} not found in {path}")
        levels[kind] = level
    return levels


def latest_released(root: Path) -> str:
    """The newest version with a CHANGELOG section."""
    match = re.search(r"^## \[(\d+\.\d+\.\d+)\]", (root / "CHANGELOG.md").read_text(), re.MULTILINE)
    if not match:
        raise ReleaseJsonError("CHANGELOG.md has no released version")
    return match.group(1)


def _date(changelog: str, version: str) -> str:
    match = re.search(rf"^## \[{re.escape(version)}\] - (\S+)", changelog, re.MULTILINE)
    if not match:
        raise ReleaseJsonError(f"CHANGELOG.md has no section for {version}")
    return match.group(1)


def _version_key(version: str) -> tuple[int, int, int]:
    return release.parse(version)


def functionalities(version: str, registry: Sequence[synthetic.Dataset]) -> list[dict]:
    """Every registry entry introduced at or before `version`, in registry order."""
    return [
        {
            "name": dataset.name,
            "since": dataset.since,
            "summary": dataset.summary,
            "demo": dataset.shown_by or "none",
            "readme": dataset.readme,
            "reason": dataset.test_only,
        }
        for dataset in registry
        if _version_key(dataset.since) <= _version_key(version)
    ]


def build(
    root: Path, version: str, registry: Sequence[synthetic.Dataset] = synthetic.REGISTRY
) -> dict:
    """What `version` is: its date, notes, format levels and functionalities."""
    changelog = (root / "CHANGELOG.md").read_text()
    try:
        notes = release.notes(changelog, version)
    except release.ReleaseError as error:
        raise ReleaseJsonError(str(error)) from error
    return {
        "version": version,
        "date": _date(changelog, version),
        "changelog": notes,
        "formats": formats(root),
        "functionalities": functionalities(version, registry),
    }


def render(data: dict) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("version")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args(argv)
    try:
        text = render(build(args.root, args.version.removeprefix("v")))
    except ReleaseJsonError as error:
        print(f"release_json: {error}", file=sys.stderr)
        return 1
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
