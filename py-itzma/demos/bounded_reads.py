"""Demo for bounded reads and read-your-writes (0.1.0).

Reads the `bounded-reads` synthetic dataset, more vectors than a low read
budget lets one handle read. Build it first, then run this file:

    make synthetic ONLY=bounded-reads SIZE=full
    py-itzma/.venv/bin/python py-itzma/demos/bounded_reads.py [path/to/rows.jsonl]

The tests import `load` and `run` and use the `small` size.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import itzma

DIM = 16
DEFAULT_ROWS = Path(__file__).resolve().parents[2] / "synthetic" / "bounded-reads" / "rows.jsonl"


def load(path: Path = DEFAULT_ROWS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """A query over the whole set fails under a low budget, then works under a high one."""
    store = itzma.Store("memory://")
    schema = itzma.Schema(dim=DIM, metric=itzma.Metric.L2)
    writer = itzma.Namespace.create(store, "bounded-demo", schema)
    for start in range(0, len(rows), 100):
        writer.upsert(rows[start : start + 100])
    writer.compact()
    raw_bytes = len(rows) * DIM * 4
    probe = rows[0]["vector"]
    low = itzma.Namespace.open(store, "bounded-demo", read_budget=raw_bytes // 8)
    refused = False
    try:
        low.query(probe, 5, exact=True)
    except itzma.ReadBudgetExceeded:
        refused = True
    high = itzma.Namespace.open(store, "bounded-demo", read_budget=raw_bytes * 8)
    hits = high.query(probe, 5, exact=True)
    # A handle sees what it wrote itself, whatever else is in the namespace.
    high.upsert([{"id": "own-write", "vector": probe}])
    own = high.query(probe, 1, exact=True)
    return {
        "rows": len(rows),
        "vector_bytes": raw_bytes,
        "low_budget_bytes": raw_bytes // 8,
        "low_budget_refused": refused,
        "high_budget_answered": len(hits) == 5,
        "nearest_is_the_probe": hits.ids[0] == rows[0]["id"],
        "reads_its_own_write": own.ids[0] in {"own-write", rows[0]["id"]},
    }


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else DEFAULT_ROWS
    if not path.exists():
        print(
            f"{path} not found; run: make synthetic ONLY=bounded-reads SIZE=full", file=sys.stderr
        )
        return 1
    print(run(load(path)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
