"""Batch search, labels, best-rank fusion and source caps from Python."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import itzma
from itzma import BestRank, Dense, Lookup, SearchQuery, Sparse

SCHEMA = itzma.Schema(
    dim=4,
    metric=itzma.Metric.L2,
    attrs={"tag": itzma.AttrType.STRING, "sku": itzma.AttrType.STRING},
    indexed=frozenset({"sku"}),
)
QUERY = [0.5, -0.25, 1.0, 0.0]
OTHER = [-1.0, 0.5, 0.0, 0.25]
TERMS = [(1, 1.0), (3, 0.5)]


def rows(n: int = 60) -> list[dict[str, Any]]:
    rng = np.random.default_rng(5)
    return [
        {
            "id": f"d{i:03d}",
            "vector": rng.standard_normal(4).astype(np.float32).tolist(),
            "attrs": {"tag": "even" if i % 2 == 0 else "odd", "sku": f"sku-{i}"},
            "sparse": [(i % 7, 1.0 + i % 3), (10 + i % 5, 0.5)],
        }
        for i in range(n)
    ]


def namespace(store: itzma.Store, ns_id: str) -> itzma.Namespace:
    ns = itzma.Namespace.create(store, ns_id, SCHEMA)
    ns.upsert(rows())
    return ns


def ids(response: itzma.SearchResponse | itzma.ItzmaError) -> list[str]:
    assert isinstance(response, itzma.SearchResponse), response
    return [h.id for h in response.hits]


def test_search_batch_matches_single_searches(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    queries = [
        SearchQuery(Dense(QUERY), 5),
        SearchQuery(Sparse(TERMS), 5),
        SearchQuery([Dense(OTHER), Sparse(TERMS)], 5, fusion=itzma.Rrf()),
        SearchQuery(Dense(QUERY), 5, filter=itzma.attr("tag") == "odd"),
        SearchQuery(Dense(OTHER), 4, exhaustive=True),
    ]
    answers = ns.search_batch(queries)
    assert len(answers) == len(queries)
    for query, answer in zip(queries, answers, strict=True):
        alone = ns.search(
            query.sources,
            query.top_k,
            filter=query.filter,
            fusion=query.fusion,
            exhaustive=query.exhaustive,
        )
        assert ids(answer) == [h.id for h in alone.hits]
        assert isinstance(answer, itzma.SearchResponse)
        assert answer.snapshot == alone.snapshot


def test_a_failing_member_is_returned_and_the_rest_run(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    answers = ns.search_batch(
        [
            SearchQuery(Dense(QUERY), 3),
            SearchQuery(Dense([1.0, 2.0]), 3),
            SearchQuery(Dense(QUERY), 3),
        ]
    )
    assert isinstance(answers[1], itzma.InvalidVector)
    assert ids(answers[0]) == ids(answers[2])


def test_an_empty_or_oversized_batch_raises(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    with pytest.raises(itzma.InvalidQuery):
        ns.search_batch([])
    with pytest.raises(itzma.InvalidQuery):
        ns.search_batch([SearchQuery(Dense(QUERY), 1)] * 257)
    with pytest.raises(itzma.InvalidInput):
        ns.search_batch([Dense(QUERY)])  # type: ignore[list-item]


def test_labels_round_trip(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    response = ns.search(
        [Dense(QUERY, label="meaning"), Sparse(TERMS, label="keywords")],
        5,
        trace="counts",
    )
    labels = {m.label for hit in response.hits for m in hit.sources}
    assert labels <= {"meaning", "keywords"} and labels
    assert response.trace is not None
    seen = {s.get("label") for s in response.trace["sources"]}
    assert {"meaning", "keywords"} <= seen
    plain = ns.search(Dense(QUERY), 3)
    assert all(m.label is None for hit in plain.hits for m in hit.sources)
    with pytest.raises(itzma.InvalidQuery):
        ns.search([Dense(QUERY, label="a"), Sparse(TERMS, label="a")], 3)


def test_best_rank(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    response = ns.search([Dense(QUERY), Dense(OTHER)], 6, fusion=BestRank())
    assert response.hits
    for hit in response.hits:
        best = min(m.rank for m in hit.sources)
        assert hit.score == pytest.approx(1.0 / best, rel=1e-6)
    scores = [h.score for h in response.hits]
    assert scores == sorted(scores, reverse=True)


def test_truncated_sources(store: itzma.Store, ns_id: str) -> None:
    ns = namespace(store, ns_id)
    free = ns.search(Dense(QUERY), 5)
    assert free.truncated_sources == []
    roomy = ns.search(Dense(QUERY, max_bytes=1 << 30), 5)
    assert roomy.truncated_sources == []
    assert [h.id for h in roomy.hits] == [h.id for h in free.hits]
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY, max_bytes=0), 5)
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY, max_bytes=10), 5, exhaustive=True)
    with pytest.raises(itzma.InvalidInput):
        ns.search(Lookup("sku", ["sku-1"], label=3), 5)  # type: ignore[arg-type]


async def test_async_search_batch(store: itzma.Store, ns_id: str) -> None:
    ns = await itzma.AsyncNamespace.create(store, ns_id, SCHEMA)
    await ns.upsert(rows())
    answers = await ns.search_batch([SearchQuery(Dense(QUERY), 5), SearchQuery(Sparse(TERMS), 5)])
    assert ids(answers[0]) == (await ns.query(QUERY, 5)).ids
    assert len(answers) == 2


def test_an_invalid_query_is_returned_for_its_slot_not_raised(
    store: itzma.Store, ns_id: str
) -> None:
    ns = namespace(store, ns_id)
    good = SearchQuery(Dense(QUERY), 3)
    answers = ns.search_batch(
        [good, SearchQuery(Dense(QUERY), -1), SearchQuery(Dense([float("nan")] * 4), 3), good]
    )
    assert isinstance(answers[0], itzma.SearchResponse)
    assert isinstance(answers[1], itzma.InvalidQuery)
    assert isinstance(answers[2], itzma.ItzmaError)
    assert ids(answers[0]) == ids(answers[3])
    only_bad = ns.search_batch([SearchQuery(Dense(QUERY), -1), SearchQuery(Dense(QUERY), -2)])
    assert all(isinstance(a, itzma.InvalidQuery) for a in only_bad)
    assert len(only_bad) == 2
