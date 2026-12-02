"""Demo for flat (exact) search, the three metrics and the kernels (0.1.0).

Reads the `flat-search` synthetic dataset: one set of vectors with ties, a zero
vector and huge and near-zero values, queried under L2, cosine and dot. Build it
first, then run this file:

    make synthetic ONLY=flat-search SIZE=full
    py-itzma/.venv/bin/python py-itzma/demos/flat_search.py [path/to/flat-search]

The tests import `load` and `run` and use the `small` size.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import itzma

DIM = 4
TOP_K = 5
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "synthetic" / "flat-search"
METRICS = {
    "l2": itzma.Metric.L2,
    "cosine": itzma.Metric.COSINE,
    "dot": itzma.Metric.DOT,
}


def load(directory: Path = DEFAULT_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def read(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (directory / name).read_text().splitlines()]

    return read("rows.jsonl"), read("queries.jsonl")


def reference(metric: str, a: list[float], b: list[float]) -> float:
    """Lower is closer, in f64: L2 squared, 1 - cosine, negated dot."""
    if metric == "l2":
        return sum((x - y) ** 2 for x, y in zip(a, b, strict=True))
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if metric == "dot":
        return -dot
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 1.0 - dot / norms if norms > 0 else 1.0


def is_zero(vector: list[float]) -> bool:
    return all(x == 0.0 for x in vector)


def run(rows: list[dict[str, Any]], queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Each metric's exact top-5 against a plain f64 ranking: same nearest ids, finite distances.

    Cosine has no direction for a zero vector, so it refuses one as a document
    and as a query; the other metrics take both.
    """
    result: dict[str, Any] = {}
    for name, metric in METRICS.items():
        ns = itzma.Namespace.create(
            itzma.Store("memory://"), f"flat-{name}", itzma.Schema(dim=DIM, metric=metric)
        )
        refused_zero_document = refused_zero_query = False
        usable, asked = rows, queries
        if name == "cosine":
            try:
                ns.upsert([row for row in rows if is_zero(row["vector"])])
            except itzma.InvalidVector:
                refused_zero_document = True
            usable = [row for row in rows if not is_zero(row["vector"])]
            try:
                ns.query([0.0] * DIM, TOP_K, exact=True)
            except itzma.InvalidVector:
                refused_zero_query = True
            asked = [query for query in queries if not is_zero(query["vector"])]
        ns.upsert(usable)
        agree = finite = 0
        for query in asked:
            hits = ns.query(query["vector"], TOP_K, exact=True)
            ranked = sorted(
                (reference(name, row["vector"], query["vector"]), row["id"]) for row in usable
            )
            distances = [float(d) for d in hits.distances]
            finite += all(math.isfinite(d) for d in distances)
            # Ties may order either way, so compare what is strictly nearer than the cutoff.
            cutoff = ranked[TOP_K - 1][0]
            nearer = {i for d, i in ranked if d < cutoff}
            agree += nearer <= set(hits.ids) and len(hits.ids) == TOP_K
        result[name] = {
            "queries": len(asked),
            "agree_with_reference": agree,
            "finite": finite,
            "zero_document_refused": refused_zero_document,
            "zero_query_refused": refused_zero_query,
        }
    return result


def main(argv: list[str]) -> int:
    directory = Path(argv[0]) if argv else DEFAULT_DIR
    if not (directory / "rows.jsonl").exists():
        print(
            f"{directory} not found; run: make synthetic ONLY=flat-search SIZE=full",
            file=sys.stderr,
        )
        return 1
    print(run(*load(directory)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
