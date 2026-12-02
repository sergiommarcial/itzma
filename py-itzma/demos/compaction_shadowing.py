"""Demo for compaction, merges and newest-wins shadowing (0.1.0).

Reads the `compaction-shadowing` synthetic dataset: writes whose id ranges
overlap, with deletes in between. Build it first, then run this file:

    make synthetic ONLY=compaction-shadowing SIZE=full
    py-itzma/.venv/bin/python py-itzma/demos/compaction_shadowing.py [path/to/ops.jsonl]

The tests import `load` and `run` and use the `small` size.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import itzma

DIM = 4
DEFAULT_OPS = (
    Path(__file__).resolve().parents[2] / "synthetic" / "compaction-shadowing" / "ops.jsonl"
)
PROBE = [0.0] * DIM


def load(path: Path = DEFAULT_OPS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def squared(vector: list[float]) -> float:
    return sum(x * x for x in vector)


def run(ops: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply every write, compacting as it goes, and compare with the newest data in a dict."""
    ns = itzma.Namespace.create(
        itzma.Store("memory://"), "compaction-demo", itzma.Schema(dim=DIM, metric=itzma.Metric.L2)
    )
    newest: dict[str, list[float]] = {}
    folds = merges = 0
    for index, op in enumerate(ops):
        if op["op"] == "upsert":
            ns.upsert(op["rows"])
            newest.update({row["id"]: row["vector"] for row in op["rows"]})
        else:
            ns.delete(op["ids"])
            for doc_id in op["ids"]:
                newest.pop(doc_id, None)
        if index % 3 == 2:  # a fold every third write, merging once more than 3 segments exist
            report = ns.compact(max_segments=3)
            folds += report.kind == "published"
            merges += report.merged_segments > 0
    ns.compact(max_segments=3)
    everything = len(newest) + 10
    hits = ns.query(PROBE, everything, exact=True)
    expected = sorted(newest, key=lambda doc_id: (squared(newest[doc_id]), doc_id))
    again = ns.compact(max_segments=3)
    return {
        "writes": len(ops),
        "folds": folds,
        "merges": merges,
        "live_documents": len(newest),
        "stored_documents": len(hits),
        "same_ids_as_newest": set(hits.ids) == set(newest),
        "nearest_matches": hits.ids[0] == expected[0],
        "second_compaction": again.kind,
    }


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else DEFAULT_OPS
    if not path.exists():
        print(
            f"{path} not found; run: make synthetic ONLY=compaction-shadowing SIZE=full",
            file=sys.stderr,
        )
        return 1
    print(run(load(path)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
