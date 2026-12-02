"""Demo for sparse vectors, the exact sparse query and the inverted index (0.1.0).

Reads the `sparse-vectors` synthetic dataset: rows with a sparse vector whose
terms follow a Zipf law, and sparse queries. Build it first, then run this file:

    make synthetic ONLY=sparse-vectors SIZE=full
    py-itzma/.venv/bin/python py-itzma/demos/sparse_vectors.py [path/to/sparse-vectors]

The tests import `load` and `run` and use the `small` size.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import itzma

DIM = 4
TOP_K = 10
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "synthetic" / "sparse-vectors"


def load(directory: Path = DEFAULT_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def read(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (directory / name).read_text().splitlines()]

    return read("rows.jsonl"), read("queries.jsonl")


def score(row: dict[str, Any], terms: list[list[float]]) -> float:
    weights = {int(term): weight for term, weight in row["sparse"]}
    # Ascending term id, as the index sums them, so the two agree to the last bit.
    return sum(weights.get(int(term), 0.0) * weight for term, weight in sorted(terms))


def run(rows: list[dict[str, Any]], queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact sparse queries against a plain scoring loop, then again through the index."""
    ns = itzma.Namespace.create(
        itzma.Store("memory://"), "sparse-demo", itzma.Schema(dim=DIM, metric=itzma.Metric.L2)
    )
    for start in range(0, len(rows), 100):
        ns.upsert(
            [
                {**row, "sparse": [(int(t), float(w)) for t, w in row["sparse"]]}
                for row in rows[start : start + 100]
            ]
        )
    ns.compact()
    flat = [ns.query_sparse([(int(t), w) for t, w in q["terms"]], TOP_K) for q in queries]
    report = ns.index_sparse()
    indexed = [ns.query_sparse([(int(t), w) for t, w in q["terms"]], TOP_K) for q in queries]

    matches_reference = 0
    for query, hits in zip(queries, flat, strict=True):
        scored = sorted((-score(row, query["terms"]), row["id"]) for row in rows)
        cutoff = scored[min(TOP_K, len(scored)) - 1][0]
        nearer = {doc_id for value, doc_id in scored if value < cutoff}
        matches_reference += nearer <= set(hits.ids)
    return {
        "rows": len(rows),
        "queries": len(queries),
        "flat_matches_reference": matches_reference,
        "index_built": report.indexed,
        "indexed_same_ids": all(a.ids == b.ids for a, b in zip(flat, indexed, strict=True)),
        "indexed_same_scores": all(
            list(a.distances) == list(b.distances) for a, b in zip(flat, indexed, strict=True)
        ),
    }


def main(argv: list[str]) -> int:
    directory = Path(argv[0]) if argv else DEFAULT_DIR
    if not (directory / "rows.jsonl").exists():
        print(
            f"{directory} not found; run: make synthetic ONLY=sparse-vectors SIZE=full",
            file=sys.stderr,
        )
        return 1
    print(run(*load(directory)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
