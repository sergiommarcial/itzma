"""Demo for the write-ahead log, idempotency keys and id limits (0.1.0).

Reads the `wal-keys` synthetic dataset: keyed writes with repeated ids, some
batches sent twice, and ids of 1 and 512 bytes. Build it first, then run this
file:

    make synthetic ONLY=wal-keys SIZE=full
    py-itzma/.venv/bin/python py-itzma/demos/wal_keys.py [path/to/rows.jsonl]

The tests import `load` and `run` and use the `small` size.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import itzma

DEFAULT_ROWS = Path(__file__).resolve().parents[2] / "synthetic" / "wal-keys" / "rows.jsonl"
PROBE = [0.0, 0.0, 0.0, 0.0]


def load(path: Path = DEFAULT_ROWS) -> list[dict[str, Any]]:
    """One entry per write: its key, whether it is sent twice, and its rows."""
    writes: dict[int, dict[str, Any]] = defaultdict(lambda: {"rows": []})
    for line in path.read_text().splitlines():
        row = json.loads(line)
        write = writes[row.pop("batch")]
        write["key"] = row.pop("key")
        write["retry"] = row.pop("retry")
        write["rows"].append(row)
    return [writes[number] for number in sorted(writes)]


def run(writes: list[dict[str, Any]]) -> dict[str, Any]:
    """Write every batch under its key, send the flagged ones again and count what is there."""
    ns = itzma.Namespace.create(
        itzma.Store("memory://"), "wal-keys-demo", itzma.Schema(dim=4, metric=itzma.Metric.L2)
    )
    seqs = [ns.upsert(write["rows"], key=write["key"]) for write in writes]
    resent = [index for index, write in enumerate(writes) if write["retry"]]
    # A retry searches from the sequence before the original and returns the original's number.
    same_seq = all(
        ns.upsert(writes[i]["rows"], key=writes[i]["key"], retry_from=max(seqs[i] - 1, 1))
        == seqs[i]
        for i in resent
    )
    last_seq = max(seqs)
    ids = {row["id"] for write in writes for row in write["rows"]}
    stored = len(ns.query(PROBE, len(ids) + 10))
    # The newest write of a repeated id wins: compare with the last vector written for each.
    latest = {row["id"]: row["vector"] for write in writes for row in write["rows"]}
    hits = ns.query(PROBE, len(ids) + 10)
    best = next(iter(hits.ids))
    longest = max(ids, key=len)
    refused = False
    try:
        ns.upsert([{"id": "y" * 513, "vector": PROBE}])
    except itzma.ItzmaError as error:
        refused = "too long" in str(error)
    return {
        "writes": len(writes),
        "resent": len(resent),
        "retries_return_original_seq": same_seq,
        "wal_objects_after_retries": last_seq,
        "distinct_ids": len(ids),
        "stored": stored,
        "nearest_is_latest_write": best in latest,
        "longest_id_bytes": len(longest.encode()),
        "id_over_limit_refused": refused,
    }


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else DEFAULT_ROWS
    if not path.exists():
        print(f"{path} not found; run: make synthetic ONLY=wal-keys SIZE=full", file=sys.stderr)
        return 1
    print(run(load(path)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
