"""Run the demos that chart their results and write each `demo-results.json` as a release asset.

    demo_results.py X.Y.Z --out DIR [--size small|full]

A demo that writes `demo-results.json` is a Rust example in the synthetic registry whose
source says so. For each one up to the version this builds its dataset, runs the example in
release mode and writes `DIR/demo-results-<functionality>.json`. The Publish workflow uploads
those files beside `release.json`; the site's sync reads them. A file from another version, or
one for another functionality, stops the run: a chart must carry the tag's version.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import synthetic

ROOT = Path(__file__).resolve().parent.parent
ASSET = "demo-results-{}.json"
Runner = Callable[[list[str], Path], subprocess.CompletedProcess]


class DemoResultsError(Exception):
    """A demo that did not produce what the release needs."""


def _parts(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def charted(
    root: Path, version: str, registry: Sequence[synthetic.Dataset] = synthetic.REGISTRY
) -> list[synthetic.Dataset]:
    """The datasets whose demo is a Rust example that writes `demo-results.json`."""
    return [
        d
        for d in registry
        if d.build
        and _parts(d.since) <= _parts(version)
        and d.shown_by.endswith(".rs")
        and "demo-results.json" in (root / d.shown_by).read_text()
    ]


def example_of(dataset: synthetic.Dataset) -> str:
    return Path(dataset.shown_by).stem


def run_command(command: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)


def check(path: Path, dataset: synthetic.Dataset, version: str) -> None:
    data = json.loads(path.read_text())
    if data.get("functionality") != dataset.name:
        raise DemoResultsError(f"{path.name} is for {data.get('functionality')}, not {dataset.name}")
    if data.get("version") != version:
        raise DemoResultsError(f"{path.name} carries version {data.get('version')}, not {version}")


def run_all(
    root: Path, version: str, out: Path, size: str = "full", run: Runner = run_command
) -> list[Path]:
    """Build and run each charted demo; return the files written under `out`."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with tempfile.TemporaryDirectory() as data:
        for dataset in charted(root, version):
            synthetic.build([dataset.name], size, Path(data))
            target = out / ASSET.format(dataset.name)
            command = [
                "cargo", "run", "--release", "--locked", "-p", "itzma-core",
                "--example", example_of(dataset), "--",
                str(Path(data) / dataset.name), "--out", str(target),
            ]  # fmt: skip
            done = run(command, root)
            if done.returncode != 0:
                raise DemoResultsError(
                    f"{dataset.name}: {' '.join(command)} failed:\n{done.stdout}{done.stderr}"
                )
            check(target, dataset, version)
            written.append(target)
    return written


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("version")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", choices=synthetic.SIZES, default="full")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        for path in run_all(args.root, args.version, args.out, args.size):
            print(path)
    except (DemoResultsError, synthetic.SyntheticError, OSError, json.JSONDecodeError) as error:
        print(f"demo_results: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
