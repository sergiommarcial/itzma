"""Demo for columnar ingest and the Python bridge's input forms (0.1.0).

Reads the `columnar-ingest` synthetic dataset and loads it four ways: as dicts,
as numpy columns, as an Arrow table and as a streamed Arrow reader cut into many
WAL objects. Every form must answer a query the same way. Build the data first,
then run this file:

    make synthetic ONLY=columnar-ingest SIZE=full
    py-itzma/.venv/bin/python py-itzma/demos/columnar_ingest.py [path/to/rows.jsonl]

The tests import `load` and `run` and use the `small` size. Needs pyarrow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

import itzma

DIM = 8
DEFAULT_ROWS = Path(__file__).resolve().parents[2] / "synthetic" / "columnar-ingest" / "rows.jsonl"
SCHEMA = itzma.Schema(
    dim=DIM,
    metric=itzma.Metric.L2,
    attrs={"tag": itzma.AttrType.STRING, "year": itzma.AttrType.NUMBER},
)
PROBE = [0.1] * DIM


def load(path: Path = DEFAULT_ROWS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def table(rows: list[dict[str, Any]]) -> pa.Table:
    vectors = np.array([row["vector"] for row in rows], dtype=np.float32)
    return pa.table(
        {
            "id": [row["id"] for row in rows],
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), DIM),
            "tag": [row["attrs"]["tag"] for row in rows],
            "year": [row["attrs"]["year"] for row in rows],
        }
    )


def answer(ns: itzma.Namespace) -> list[tuple[str, float]]:
    return [(hit.id, hit.distance) for hit in ns.query(PROBE, 20, exact=True)]


def run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Load the rows four ways and compare what a query returns."""
    store = itzma.Store("memory://")
    answers: dict[str, list[tuple[str, float]]] = {}

    by_dicts = itzma.Namespace.create(store, "by-dicts", SCHEMA)
    by_dicts.upsert(rows)
    answers["dicts"] = answer(by_dicts)

    by_columns = itzma.Namespace.create(store, "by-columns", SCHEMA)
    by_columns.upsert(
        ids=[row["id"] for row in rows],
        vectors=np.array([row["vector"] for row in rows], dtype=np.float32),
        attrs=[row["attrs"] for row in rows],
    )
    answers["numpy columns"] = answer(by_columns)

    arrow = table(rows)
    by_table = itzma.Namespace.create(store, "by-table", SCHEMA)
    by_table.upsert(arrow)
    answers["arrow table"] = answer(by_table)

    # A stream cut into many record batches, written in chunks of a few KiB: one WAL object each.
    batches = arrow.to_batches(max_chunksize=max(len(rows) // 16, 1))
    reader = pa.RecordBatchReader.from_batches(arrow.schema, batches)
    by_stream = itzma.Namespace.create(store, "by-stream", SCHEMA)
    last_seq = by_stream.upsert(reader, target_bytes=4096, key="load")
    answers["arrow stream"] = answer(by_stream)
    again = pa.RecordBatchReader.from_batches(arrow.schema, arrow.to_batches())
    retried_seq = by_stream.upsert(again, target_bytes=4096, key="load", retry_from=1)

    first = answers["dicts"]
    return {
        "rows": len(rows),
        "forms": sorted(answers),
        "all_forms_agree": all(found == first for found in answers.values()),
        "stream_wal_objects": last_seq,
        "retried_stream_writes_nothing": retried_seq == last_seq,
    }


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else DEFAULT_ROWS
    if not path.exists():
        print(
            f"{path} not found; run: make synthetic ONLY=columnar-ingest SIZE=full", file=sys.stderr
        )
        return 1
    print(run(load(path)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
