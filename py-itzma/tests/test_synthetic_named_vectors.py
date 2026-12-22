"""Search each named vector field of the generated records and check it against brute force."""

import json
from pathlib import Path

import synthetic

import itzma
from itzma import Named


def load(tmp_path: Path) -> tuple[itzma.Namespace, list[dict]]:
    synthetic.build(["named-vectors"], "small", tmp_path)
    directory = tmp_path / "named-vectors"
    rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    queries = [json.loads(line) for line in (directory / "queries.jsonl").read_text().splitlines()]
    schema = itzma.Schema(
        dim=4,
        metric=itzma.Metric.L2,
        vector_fields={
            "title": itzma.VectorField(dim=3, metric=itzma.Metric.COSINE),
            "image": itzma.VectorField(dim=2, metric=itzma.Metric.L2),
        },
    )
    ns = itzma.Namespace.create(itzma.Store("memory://"), "named", schema)
    ns.upsert(rows)
    ns.compact()
    return ns, queries


def test_each_field_ranks_by_its_own_metric_and_skips_records_without_it(tmp_path: Path) -> None:
    ns, queries = load(tmp_path)
    for query in queries:
        response = ns.search(Named(query["field"], query["vector"]), top_k=5)
        assert [hit.id for hit in response.hits] == query["expected"], query["field"]


def test_an_index_over_a_field_answers_as_the_flat_read_does(tmp_path: Path) -> None:
    ns, queries = load(tmp_path)
    ns.index(field="title", min_rows=0)
    for query in (q for q in queries if q["field"] == "title"):
        response = ns.search(Named(query["field"], query["vector"], exact=True), top_k=5)
        assert [hit.id for hit in response.hits] == query["expected"]
