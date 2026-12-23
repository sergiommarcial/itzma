"""The rerank-grades dataset: grades follow ratings, and its columns match its rows."""

import json
from pathlib import Path

import synthetic


def load(tmp_path: Path) -> tuple[list[dict], list[dict]]:
    synthetic.build(["rerank-grades"], "small", tmp_path)
    directory = tmp_path / "rerank-grades"
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    return rows, json.loads((directory / "queries.json").read_text())


def test_each_query_lists_its_nearest_records_with_a_grade_from_the_rating(tmp_path: Path) -> None:
    rows, queries = load(tmp_path)
    ratings = {row["id"]: row["attrs"]["rating"] for row in rows}
    assert len(queries) == synthetic.RERANK_QUERIES["small"]
    for query in queries:
        candidates = query["candidates"]
        assert len(candidates) == synthetic.RERANK_CANDIDATES
        distances = [(c["distance"], c["id"]) for c in candidates]
        assert distances == sorted(distances)
        for candidate in candidates:
            assert candidate["rating"] == ratings[candidate["id"]]
            assert candidate["grade"] == max(0, candidate["rating"] - 2)


def test_the_same_seed_builds_the_same_files(tmp_path: Path) -> None:
    first = load(tmp_path / "first")
    second = load(tmp_path / "second")
    assert first == second
