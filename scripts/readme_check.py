"""Check the README's claims against the build and `release.json`.

The README states a few facts that move with the code: the version in the
dependency snippet, the format levels a new namespace starts at, the highest
segment format, and which sections describe which functionality. This turns
each into a check, so a release cannot go out with a README that disagrees.

    readme_check.py     check README.md in this repo; exit 1 and list what differs
"""

import re
import sys
from pathlib import Path

import release
import release_json

STARTS = re.compile(r"New namespaces start at WAL level (\d+) and segment level (\d+)")
UPGRADE = re.compile(r"upgrade_segment_format\((\d+)\)")
HEADING = re.compile(r"^#{2,3} (.+?)\s*$", re.MULTILINE)


def dependency_line(version: str) -> str:
    major, minor, _ = release.parse(version)
    return f'itzma-core = "{major}.{minor}"'


def workspace_version(root: Path) -> str:
    return release.current_version(root)


def check(readme: str, data: dict, version: str) -> list[str]:
    """What the README says that the build or the release data contradicts, one line each."""
    found = []

    want = dependency_line(version)
    snippet = re.search(r'^itzma-core = "[^"]*"', readme, re.MULTILINE)
    if snippet is None:
        found.append(f"the README has no `itzma-core = \"...\"` dependency snippet (want {want})")
    elif snippet.group(0) != want:
        found.append(f"the dependency snippet is `{snippet.group(0)}`, but the crate is {version} (want `{want}`)")

    formats = data["formats"]
    starts = STARTS.search(readme)
    if starts is None:
        found.append("the README has no sentence 'New namespaces start at WAL level N and segment level M'")
    else:
        wal, segment = int(starts.group(1)), int(starts.group(2))
        if wal != formats["wal"]:
            found.append(f"the README says new namespaces start at WAL level {wal}, the build writes level {formats['wal']}")
        if segment != formats["segment_default"]:
            found.append(
                f"the README says new namespaces start at segment level {segment}, "
                f"the build starts at {formats['segment_default']}"
            )

    upgrades = [int(level) for level in UPGRADE.findall(readme)]
    if not upgrades or max(upgrades) != formats["segment"]:
        found.append(
            f"the highest `upgrade_segment_format(N)` in the README is {max(upgrades, default=None)}, "
            f"the build's segment format is {formats['segment']}"
        )

    headings = set(HEADING.findall(readme))
    for entry in data["functionalities"]:
        section = entry.get("readme", "")
        if section and section not in headings:
            found.append(f"functionality {entry['name']!r} names README section {section!r}, which does not exist")
    return found


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parent.parent
    try:
        data = release_json.build(root, release_json.latest_released(root))
    except release_json.ReleaseJsonError as error:
        print(f"readme_check: {error}", file=sys.stderr)
        return 1
    found = check((root / "README.md").read_text(), data, workspace_version(root))
    for line in found:
        print(f"readme_check: {line}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
