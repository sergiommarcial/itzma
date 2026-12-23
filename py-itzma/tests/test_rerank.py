"""A reranking model supplied from Python."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

import itzma
from itzma import Dense, GeoPoint, Proximity, Rerank, RerankBatch, SearchQuery

SCHEMA = itzma.Schema(
    dim=2,
    metric=itzma.Metric.L2,
    attrs={"price": itzma.AttrType.NUMBER, "place": itzma.AttrType.GEO_POINT},
)
QUERY = [0.0, 0.0]
IDS = ["a", "b", "c", "d", "e", "f"]


def world(store: itzma.Store, ns_id: str) -> itzma.Namespace:
    """Six records at distance 1 to 6 from the query: ``a`` is nearest. ``c``
    has no location and ``d`` sits at the origin of the proximity boost."""
    ns = itzma.Namespace.create(store, ns_id, SCHEMA, maintenance=None)
    ns.upsert(
        [
            {
                "id": id,
                "vector": [float(i + 1), 0.0],
                "attrs": {
                    "price": float(10 * (i + 1)),
                    **({} if id == "c" else {"place": GeoPoint(0.0, 0.0 if id == "d" else 1.0)}),
                },
                "payload": f"body-{id}".encode(),
            }
            for i, id in enumerate(IDS)
        ]
    )
    return ns


class Cheapest:
    """Scores by the ``attr:price`` column, lowest price first."""

    features = ["attr:price"]
    name = "cheapest-1"

    def __init__(self) -> None:
        self.seen: list[RerankBatch] = []

    def rerank(self, batch: RerankBatch) -> Any:
        self.seen.append(batch)
        return -batch.values[:, 0]


def test_a_python_model_reorders_the_search(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    plain = ns.search(Dense(QUERY, depth=6), 6)
    assert [h.id for h in plain.hits] == IDS

    class Dearest(Cheapest):
        def rerank(self, batch: RerankBatch) -> Any:
            return batch.values[:, 0]

    response = ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Dearest(), window=6))
    assert [h.id for h in response.hits] == IDS[::-1]
    assert response.rerank is not None
    assert response.rerank.name == "cheapest-1"
    assert (response.rerank.window, response.rerank.scored) == (6, 6)
    assert not response.rerank.fell_back


def test_the_batch_is_a_matrix_with_nan_and_a_mask(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)

    class Near(Cheapest):
        features = ["attr:price", "boost:near", "geo_distance"]

    model = Near()
    ns.search(
        Dense(QUERY, depth=6),
        6,
        boosts=[Proximity("place", GeoPoint(0.0, 0.0), 1000.0, 1.0, label="near")],
        geo_distance=itzma.GeoDistance("place", GeoPoint(0.0, 0.0)),
        rerank=Rerank(model, window=6),
    )
    [batch] = model.seen
    assert sorted(batch.ids) == IDS
    assert batch.features == ["attr:price", "boost:near", "geo_distance"]
    assert batch.values.shape == (6, 3)
    assert batch.values.dtype == np.float32
    assert batch.missing.shape == (6, 3)
    assert batch.missing.dtype == np.bool_
    row = {id: i for i, id in enumerate(batch.ids)}
    geo = 2
    assert batch.missing[row["c"], geo]
    assert np.isnan(batch.values[row["c"], geo])
    assert not batch.missing[row["d"], geo]
    assert batch.values[row["d"], geo] == 0.0
    assert not batch.missing[:, 0].any()
    assert np.array_equal(np.isnan(batch.values), batch.missing)


def test_attrs_and_payloads_arrive_as_arrow(store: itzma.Store, ns_id: str) -> None:
    pa = pytest.importorskip("pyarrow")
    ns = world(store, ns_id)
    model = Cheapest()
    ns.search(
        Dense(QUERY, depth=6),
        6,
        rerank=Rerank(model, window=6, attrs=["price"], payloads=True),
    )
    [batch] = model.seen
    table = pa.table(batch.attrs)
    assert table.column_names == ["id", "price"]
    assert table.column("id").to_pylist() == batch.ids
    by_id = dict(zip(batch.ids, table.column("price").to_pylist(), strict=True))
    assert by_id == {id: float(10 * (i + 1)) for i, id in enumerate(IDS)}
    assert batch.payloads == [f"body-{id}".encode() for id in batch.ids]


def test_a_batch_without_attrs_or_payloads_has_none(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    model = Cheapest()
    ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(model, window=6))
    [batch] = model.seen
    assert batch.attrs is None
    assert batch.payloads is None
    assert len(batch.query.sources) == 1
    assert np.array_equal(batch.query.sources[0], np.array(QUERY, dtype=np.float32))


class Raises(Cheapest):
    def rerank(self, batch: RerankBatch) -> Any:
        raise ValueError("the model is down")


def test_a_model_exception_is_rerank_failed(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    with pytest.raises(itzma.RerankFailed, match="the model is down"):
        ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Raises(), window=6))


def test_fallback_keeps_the_order_and_says_so(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = ns.search(
        Dense(QUERY, depth=6), 6, rerank=Rerank(Raises(), window=6, on_error="fallback")
    )
    assert [h.id for h in response.hits] == IDS
    assert response.rerank is not None
    assert response.rerank.fell_back
    assert response.rerank.scored == 0


class Short(Cheapest):
    def rerank(self, batch: RerankBatch) -> Any:
        return [1.0, 2.0]


def test_a_wrong_length_answer_is_rerank_failed(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    with pytest.raises(itzma.RerankFailed):
        ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Short(), window=6))


class NotANumber(Cheapest):
    def rerank(self, batch: RerankBatch) -> Any:
        return np.full(len(batch.ids), np.nan, dtype=np.float32)


def test_a_nan_score_is_rerank_failed(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    with pytest.raises(itzma.RerankFailed):
        ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(NotANumber(), window=6))


class Strings(Cheapest):
    def rerank(self, batch: RerankBatch) -> Any:
        return ["high"] * len(batch.ids)


def test_an_answer_that_is_not_numbers_is_rerank_failed(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    with pytest.raises(itzma.RerankFailed):
        ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Strings(), window=6))


def test_a_model_without_features_or_rerank_is_refused(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(object(), window=6))  # type: ignore[arg-type]
    with pytest.raises(itzma.InvalidInput):
        ns.search(Dense(QUERY, depth=6), 6, rerank="model")  # type: ignore[arg-type]


def test_a_feature_name_the_core_does_not_know_is_invalid_query(
    store: itzma.Store, ns_id: str
) -> None:
    ns = world(store, ns_id)

    class Typo(Cheapest):
        features = ["attr_price"]

    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Typo(), window=6))


def test_a_window_below_the_page_is_invalid_query(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    with pytest.raises(itzma.InvalidQuery):
        ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Cheapest(), window=2))


def test_a_trace_carries_the_stage(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = ns.search(
        Dense(QUERY, depth=6),
        6,
        trace="counts",
        rerank=Rerank(Raises(), window=6, on_error="fallback"),
    )
    assert response.trace is not None
    assert "the model is down" in response.trace["rerank_failure"]


def test_the_explanation_carries_the_model_score(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    plain = ns.search(Dense(QUERY, depth=6), 3, explain=True)
    assert all(h.explanation and h.explanation.reranked is None for h in plain.hits)
    response = ns.search(
        Dense(QUERY, depth=6), 3, explain=True, rerank=Rerank(Cheapest(), window=6)
    )
    assert [h.id for h in response.hits] == ["a", "b", "c"]
    assert [h.explanation.reranked for h in response.hits if h.explanation] == pytest.approx(
        [-10.0, -20.0, -30.0]
    )


class Async(Cheapest):
    async def rerank(self, batch: RerankBatch) -> Any:  # type: ignore[override]
        await asyncio.sleep(0)
        return np.asarray(batch.values[:, 0])


async def test_the_async_namespace_runs_an_async_model(store: itzma.Store, ns_id: str) -> None:
    sync = world(store, ns_id)
    ns = await itzma.AsyncNamespace.open(store, ns_id, maintenance=None)
    response = await ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Async(), window=6))
    assert [h.id for h in response.hits] == IDS[::-1]
    del sync


def test_the_sync_namespace_runs_an_async_model(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)
    response = ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Async(), window=6))
    assert [h.id for h in response.hits] == IDS[::-1]


async def test_an_async_model_failure_is_rerank_failed(store: itzma.Store, ns_id: str) -> None:
    world(store, ns_id)
    ns = await itzma.AsyncNamespace.open(store, ns_id, maintenance=None)

    class Broken(Async):
        async def rerank(self, batch: RerankBatch) -> Any:  # type: ignore[override]
            raise RuntimeError("async down")

    with pytest.raises(itzma.RerankFailed, match="async down"):
        await ns.search(Dense(QUERY, depth=6), 6, rerank=Rerank(Broken(), window=6))


def test_a_batch_member_can_rerank(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)

    class Dearest(Cheapest):
        def rerank(self, batch: RerankBatch) -> Any:
            self.seen.append(batch)
            return batch.values[:, 0]

    model = Dearest()
    answers = ns.search_batch(
        [
            SearchQuery(Dense(QUERY, depth=6), 6),
            SearchQuery(Dense(QUERY, depth=6), 6, rerank=Rerank(model, window=6)),
        ]
    )
    plain, reranked = answers
    assert isinstance(plain, itzma.SearchResponse) and plain.rerank is None
    assert isinstance(reranked, itzma.SearchResponse)
    assert [h.id for h in plain.hits] == IDS
    assert [h.id for h in reranked.hits] == IDS[::-1]
    assert reranked.rerank is not None and reranked.rerank.scored == 6
    assert len(model.seen) == 1


def test_a_batch_members_failing_model_does_not_fail_the_others(
    store: itzma.Store, ns_id: str
) -> None:
    ns = world(store, ns_id)
    answers = ns.search_batch(
        [
            SearchQuery(Dense(QUERY, depth=6), 6, rerank=Rerank(Raises(), window=6)),
            SearchQuery(Dense(QUERY, depth=6), 6),
            SearchQuery(
                Dense(QUERY, depth=6), 6, rerank=Rerank(Raises(), window=6, on_error="fallback")
            ),
        ]
    )
    assert isinstance(answers[0], itzma.RerankFailed)
    assert isinstance(answers[1], itzma.SearchResponse)
    assert isinstance(answers[2], itzma.SearchResponse) and answers[2].rerank.fell_back  # type: ignore[union-attr]


def test_a_batch_members_bad_model_is_that_slots_error(store: itzma.Store, ns_id: str) -> None:
    ns = world(store, ns_id)

    class Typo(Cheapest):
        features = ["attr_price"]

    answers = ns.search_batch(
        [
            SearchQuery(Dense(QUERY, depth=6), 6, rerank=Rerank(object(), window=6)),  # type: ignore[arg-type]
            SearchQuery(Dense(QUERY, depth=6), 6, rerank=Rerank(Typo(), window=6)),
            SearchQuery(Dense(QUERY, depth=6), 6),
        ]
    )
    assert isinstance(answers[0], itzma.InvalidInput)
    assert isinstance(answers[1], itzma.InvalidQuery)
    assert isinstance(answers[2], itzma.SearchResponse)


async def test_the_async_batch_runs_an_async_model(store: itzma.Store, ns_id: str) -> None:
    world(store, ns_id)
    ns = await itzma.AsyncNamespace.open(store, ns_id, maintenance=None)
    [answer] = await ns.search_batch(
        [SearchQuery(Dense(QUERY, depth=6), 6, rerank=Rerank(Async(), window=6))]
    )
    assert isinstance(answer, itzma.SearchResponse)
    assert [h.id for h in answer.hits] == IDS[::-1]
