"""Run the generated queries as one batch and check each answer against brute force."""

import json
from pathlib import Path

import synthetic

import itzma
from itzma import Dense, SearchQuery


def load(tmp_path: Path) -> tuple[itzma.Namespace, list[dict]]:
    synthetic.build(["batch-queries"], "small", tmp_path)
    directory = tmp_path / "batch-queries"
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    queries = [json.loads(line) for line in (directory / "queries.jsonl").read_text().splitlines()]
    schema = itzma.Schema(dim=4, metric=itzma.Metric.L2, attrs={"tag": itzma.AttrType.STRING})
    ns = itzma.Namespace.create(itzma.Store("memory://"), "batch", schema)
    ns.upsert(rows)
    ns.compact()
    return ns, queries


def test_every_member_of_a_batch_matches_brute_force(tmp_path: Path) -> None:
    ns, queries = load(tmp_path)
    batch = [SearchQuery(Dense(q["vector"]), q["top_k"], exhaustive=True) for q in queries]
    answers = ns.search_batch(batch)
    assert len(answers) == len(queries)
    for query, answer in zip(queries, answers, strict=True):
        assert isinstance(answer, itzma.SearchResponse), answer
        assert [hit.id for hit in answer.hits] == query["expected"]


def test_a_batch_answers_from_one_snapshot_and_equals_single_searches(tmp_path: Path) -> None:
    ns, queries = load(tmp_path)
    batch = [SearchQuery(Dense(q["vector"]), q["top_k"]) for q in queries]
    answers = ns.search_batch(batch)
    snapshots = {
        (a.snapshot.generation, a.snapshot.seq)
        for a in answers
        if isinstance(a, itzma.SearchResponse)
    }
    assert len(snapshots) == 1
    for query, answer in zip(queries, answers, strict=True):
        alone = ns.search(Dense(query["vector"]), top_k=query["top_k"])
        assert isinstance(answer, itzma.SearchResponse), answer
        assert [hit.id for hit in answer.hits] == [hit.id for hit in alone.hits]
