"""A reranking model supplied by the application.

``search(..., rerank=Rerank(model))`` hands the best boosted candidates to
``model.rerank(batch)`` once per request. The model returns one score per
candidate, in the batch's order, and the engine sorts by it (ties by id).
Anything else (a wrong length, a NaN, an exception) is ``RerankFailed``, or
the boosted order under ``on_error="fallback"``.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from itzma.exceptions import InvalidInput, RerankFailed

QuerySource = (
    npt.NDArray[np.float32] | tuple[str, npt.NDArray[np.float32]] | dict[int, float] | None
)


@dataclass(frozen=True)
class RerankQuery:
    """What a model may know of the request.

    ``sources`` has one entry per request source, in order: a float32 array
    for a ``Dense`` source, ``(field, array)`` for a ``Named`` one, a
    ``{term: weight}`` dict for a ``Sparse`` one and ``None`` for the rest.
    ``origin`` is the ``geo_distance`` origin as ``(lat, lon)``, ``now`` the
    request's ``now`` and ``text`` the spec's ``query_text``. The filter and
    the log context never reach a model.
    """

    sources: list[QuerySource]
    origin: tuple[float, float] | None
    now: int
    text: str | None


@dataclass(frozen=True)
class RerankBatch:
    """The candidate window, best boosted first.

    ``values`` is a float32 matrix with one row per id and one column per
    name in ``features``. A value a record does not have is NaN in ``values``
    and ``True`` in ``missing``, so a record with no location is told apart
    from one at the origin (a distance of 0.0). ``attrs`` is an Arrow table
    (``id`` and the requested attributes, anything with
    ``__arrow_c_stream__``) and ``payloads`` a list of ``bytes | None``, each
    only when the spec asked for it.
    """

    query: RerankQuery
    ids: list[str]
    features: list[str]
    values: npt.NDArray[np.float32]
    missing: npt.NDArray[np.bool_]
    attrs: Any
    payloads: list[bytes | None] | None


class Reranker(Protocol):
    """A model: ``features`` names the columns it needs, ``rerank`` scores a
    batch (``async def`` works too), and an optional ``name`` is reported in
    the response and checked by a cursor. ``rerank`` must be deterministic: a
    cursor walk or a diversity round calls it again."""

    features: Sequence[str]

    def rerank(self, batch: RerankBatch) -> Sequence[float] | npt.NDArray[Any] | Awaitable[Any]: ...


@dataclass(frozen=True)
class Rerank:
    """How a request reranks: the ``model``, the ``window`` of best boosted
    candidates it sees (at least ``top_k``, at most 1,000; the rest keep their
    order after it) and what a failing model does (``on_error`` is ``"fail"``
    or ``"fallback"``). ``attrs`` names attributes to hand the model, and
    ``payloads`` its candidates' payloads. ``query_text`` is the question for
    a model that reads text."""

    model: Reranker
    window: int = 100
    on_error: Literal["fail", "fallback"] = "fail"
    attrs: Sequence[str] = ()
    payloads: bool = False
    query_text: str | None = None

    def _to_wire(self) -> dict[str, Any]:
        if self.on_error not in ("fail", "fallback"):
            raise InvalidInput('on_error is "fail" or "fallback"')
        if isinstance(self.attrs, (str, bytes)):
            raise InvalidInput("attrs is a list of attribute names")
        if self.query_text is not None and not isinstance(self.query_text, str):
            raise InvalidInput("query_text is a string")
        try:
            window = int(self.window)
        except (TypeError, ValueError):
            raise InvalidInput(f"window must be an integer, got {self.window!r}") from None
        return {
            "window": window,
            "on_error": self.on_error,
            "attrs": list(self.attrs),
            "payloads": bool(self.payloads),
            "query_text": self.query_text,
        }

    def _features(self) -> list[str]:
        features = getattr(self.model, "features", None)
        if (
            isinstance(features, (str, bytes))
            or not isinstance(features, Sequence)
            or not all(isinstance(f, str) for f in features)
        ):
            raise InvalidInput("a reranking model has a `features` list of names")
        if not callable(getattr(self.model, "rerank", None)):
            raise InvalidInput("a reranking model has a `rerank(batch)` method")
        return list(features)

    def _name(self) -> str:
        name = getattr(self.model, "name", None)
        return name if isinstance(name, str) and name else type(self.model).__name__


def _rerank_arg(rerank: Rerank | None) -> Rerank | None:
    if rerank is not None and not isinstance(rerank, Rerank):
        raise InvalidInput(f"rerank is a Rerank, got {type(rerank).__name__}")
    return rerank


def _wire(rerank: Rerank | None) -> dict[str, Any]:
    rerank = _rerank_arg(rerank)
    return {} if rerank is None else {"rerank": rerank._to_wire()}


def _handle(
    rerank: Rerank | None, loop: asyncio.AbstractEventLoop | None
) -> tuple[Any, list[str], str] | None:
    """What the bridge needs to call the model: a function taking the batch's
    parts, the feature names and the model's name. ``loop`` is the event loop an
    ``async def rerank`` runs on (the caller's, for ``AsyncNamespace``)."""
    rerank = _rerank_arg(rerank)
    if rerank is None:
        return None
    features = rerank._features()
    model = rerank.model

    def call(
        sources: list[QuerySource],
        origin: tuple[float, float] | None,
        now: int,
        text: str | None,
        ids: list[str],
        names: list[str],
        values: npt.NDArray[np.float32],
        missing: npt.NDArray[np.bool_],
        attrs: Any,
        payloads: list[bytes | None] | None,
    ) -> npt.NDArray[np.float32]:
        query = RerankQuery(sources, origin, now, text)
        batch = RerankBatch(query, ids, names, values, missing, attrs, payloads)
        answer = model.rerank(batch)
        if inspect.isawaitable(answer):
            answer = _await(answer, loop)
        return _scores(answer)

    return call, features, rerank._name()


def _await(answer: Awaitable[Any], loop: asyncio.AbstractEventLoop | None) -> Any:
    """Run a model's coroutine. This thread is the bridge's own blocking one,
    never the event loop's, so waiting here cannot stall the loop."""
    if loop is None:
        return asyncio.run(_as_coroutine(answer))
    return asyncio.run_coroutine_threadsafe(_as_coroutine(answer), loop).result()


async def _as_coroutine(answer: Awaitable[Any]) -> Any:
    return await answer


def _scores(answer: Any) -> npt.NDArray[np.float32]:
    """The model's answer as a float32 vector. The core checks its length and
    that every value is finite, so one too big for 32 bits is refused there."""
    try:
        scores = np.asarray(answer, dtype=np.float64)
    except (TypeError, ValueError):
        raise RerankFailed("the model returned something that is not a list of numbers") from None
    if scores.ndim != 1:
        raise RerankFailed(
            f"the model returned an array of shape {scores.shape}, not one score each"
        )
    return scores.astype(np.float32)
