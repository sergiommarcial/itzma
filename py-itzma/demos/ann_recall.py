"""Demo for the SQ8 and HNSW indexes: recall against the true neighbours (0.1.0).

Reads the `ann-clusters` synthetic dataset, Gaussian clusters in 128 dimensions
with each query's true nearest neighbours. Builds one namespace per index kind,
queries it, and prints recall@10 next to the exact (unindexed) answer. Build the
data first, then run this file:

    make synthetic ONLY=ann-clusters SIZE=full
    py-itzma/.venv/bin/python py-itzma/demos/ann_recall.py [path/to/ann-clusters]

The tests import `load` and `run` and use the `small` size.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import itzma

DIM = 128
TOP_K = 10
KINDS = ("sq8", "hnsw")
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "synthetic" / "ann-clusters"


def load(directory: Path = DEFAULT_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def read(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (directory / name).read_text().splitlines()]

    return read("rows.jsonl"), read("queries.jsonl")


def recall(queries: list[dict[str, Any]], answers: list[list[str]]) -> float:
    found = sum(
        len(set(query["neighbours"][:TOP_K]) & set(ids))
        for query, ids in zip(queries, answers, strict=True)
    )
    return found / (TOP_K * len(queries))


def run(rows: list[dict[str, Any]], queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Recall@10 of the exact query and of each index kind on one set of rows."""
    result: dict[str, Any] = {"rows": len(rows), "queries": len(queries)}
    for kind in KINDS:
        ns = itzma.Namespace.create(
            itzma.Store("memory://"),
            f"ann-{kind}",
            itzma.Schema(dim=DIM, metric=itzma.Metric.L2),
        )
        for start in range(0, len(rows), 500):
            ns.upsert(rows[start : start + 500])
        ns.compact()
        exact = [ns.query(q["vector"], TOP_K, exact=True).ids for q in queries]
        report = ns.index(kind=kind, min_rows=1)  # type: ignore[arg-type]
        indexed = [ns.query(q["vector"], TOP_K).ids for q in queries]
        everything = [ns.query(q["vector"], TOP_K, rerank=None).ids for q in queries]
        result[kind] = {
            "segments_indexed": report.indexed,
            "exact_recall": recall(queries, exact),
            "indexed_recall": recall(queries, indexed),
            "rerank_all_recall": recall(queries, everything),
            "rerank_all_equals_exact": everything == exact,
        }
    return result


def main(argv: list[str]) -> int:
    directory = Path(argv[0]) if argv else DEFAULT_DIR
    if not (directory / "rows.jsonl").exists():
        print(
            f"{directory} not found; run: make synthetic ONLY=ann-clusters SIZE=full",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(run(*load(directory)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
