from __future__ import annotations

import dataclasses
import inspect
import json
from datetime import timedelta
from typing import Any

import pytest

import itzma
from itzma import _itzma

D = json.loads(_itzma.default_options())


def secs(v: Any) -> Any:
    return v.total_seconds() if isinstance(v, timedelta) else v


MAINTAIN = {
    "tail_objects": D["maintain"]["tail_objects"],
    "tail_bytes": D["maintain"]["tail_bytes"],
    "tail_age": D["maintain"]["tail_age_secs"],
    "max_segments": D["maintain"]["max_segments"],
    "max_segment_bytes": D["maintain"]["max_segment_bytes"],
    "gc": D["maintain"]["gc"] is not None,
    "gc_min_age": D["maintain"]["gc"]["min_age_secs"],
    "gc_dry_run": D["maintain"]["gc"]["dry_run"],
    "fence_wal": D["maintain"]["gc"]["fence_wal"],
}

# (method, parameter) -> the core default it must equal
EXPECTED: dict[tuple[str, str], Any] = {
    ("query", "rerank"): D["query"]["rerank"],
    ("query", "nprobe"): D["query"]["nprobe"],
    ("query", "exact"): D["query"]["exact"],
    ("filter", "limit"): D["filter"]["limit"],
    ("filter", "after"): D["filter"]["after"],
    ("scan", "batch_rows"): D["scan"]["batch_rows"],
    ("scan", "parallel"): D["scan"]["parallel"],
    ("scan", "read_ahead"): D["scan"]["read_ahead"],
    ("index", "kind"): D["index"]["kind"],
    ("index", "min_rows"): D["index"]["min_rows"],
    ("index", "nlist"): D["index"]["nlist"],
    ("index", "rebuild"): D["index"]["rebuild"],
    ("index", "field"): D["index"]["field"],
    ("index_sparse", "rebuild"): D["index_sparse"]["rebuild"],
    ("index_attrs", "rebuild"): D["index_attrs"]["rebuild"],
    ("get", "vectors"): D["get"]["vectors"],
    ("get", "sparse"): D["get"]["sparse"],
    ("get", "payload"): D["get"]["payload"],
    ("lookup", "vectors"): D["get"]["vectors"],
    ("lookup", "sparse"): D["get"]["sparse"],
    ("lookup", "payload"): D["get"]["payload"],
    ("compact", "max_segments"): D["compaction"]["max_segments"],
    ("compact", "max_segment_bytes"): D["compaction"]["max_segment_bytes"],
    ("gc", "min_age"): D["gc"]["min_age_secs"],
    ("gc", "dry_run"): D["gc"]["dry_run"],
    ("gc", "fence_wal"): D["gc"]["fence_wal"],
    ("upsert", "target_bytes"): D["stream"]["target_bytes"],
    ("upsert", "depth"): D["stream"]["depth"],
    **{("maintain", k): v for k, v in MAINTAIN.items()},
    **{("start_maintenance", k): v for k, v in MAINTAIN.items()},
}


@pytest.mark.parametrize("cls", [itzma.Namespace, itzma.AsyncNamespace])
@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_signature_defaults_match_the_core(cls: type, key: tuple[str, str]) -> None:
    method, param = key
    default = inspect.signature(getattr(cls, method)).parameters[param].default
    assert secs(default) == EXPECTED[key]


def test_cache_default_matches_the_core() -> None:
    assert itzma.Cache().ram_bytes == D["cache"]["ram_bytes"]


def test_fetch_policy_default_matches_the_core() -> None:
    assert itzma.FetchPolicy.object_store() == itzma.FetchPolicy(
        min_gap=D["fetch"]["min_gap"],
        max_gap=D["fetch"]["max_gap"],
        gap_divisor=D["fetch"]["gap_divisor"],
        split_above=D["fetch"]["split_above"],
        part_size=D["fetch"]["part_size"],
        align=D["fetch"]["align"],
    )


def test_fetch_policy_local_matches_the_core() -> None:
    # Finding 11: only object_store() (the actual signature default) went
    # through this lockstep check; local()'s six numbers had no check
    # against the Rust side at all, so a future edit to one side could
    # silently drift from the other.
    assert itzma.FetchPolicy.local() == itzma.FetchPolicy(
        min_gap=D["fetch_local"]["min_gap"],
        max_gap=D["fetch_local"]["max_gap"],
        gap_divisor=D["fetch_local"]["gap_divisor"],
        split_above=D["fetch_local"]["split_above"],
        part_size=D["fetch_local"]["part_size"],
        align=D["fetch_local"]["align"],
    )


@pytest.mark.parametrize("cls", [itzma.Namespace, itzma.AsyncNamespace])
@pytest.mark.parametrize("method", ["create", "open"])
def test_staleness_defaults_to_strict(cls: type, method: str) -> None:
    assert inspect.signature(getattr(cls, method)).parameters["staleness"].default is None


def test_maintenance_defaults_match_start_maintenance() -> None:
    params = inspect.signature(itzma.Namespace.start_maintenance).parameters
    m = itzma.Maintenance()
    for field in dataclasses.fields(m):
        if field.name in ("renew", "ttl"):
            continue
        assert getattr(m, field.name) == params[field.name].default, field.name


def test_maintenance_lease_defaults_match_the_core() -> None:
    m = itzma.Maintenance()
    assert m.renew.total_seconds() == D["lease"]["renew_secs"]
    assert m.ttl.total_seconds() == D["lease"]["ttl_secs"]


@pytest.mark.parametrize("cls", [itzma.Namespace, itzma.AsyncNamespace])
@pytest.mark.parametrize("method", ["create", "open"])
def test_maintenance_is_on_by_default(cls: type, method: str) -> None:
    default = inspect.signature(getattr(cls, method)).parameters["maintenance"].default
    assert default == itzma.Maintenance()


def test_fusion_defaults_match_the_core() -> None:
    assert itzma.Rrf().k == D["fusion"]["rrf_k"]
    assert itzma.Dense([0.0]).rerank == D["query"]["rerank"]
    policy = itzma.DepthPolicy()
    assert policy.min == D["fusion"]["source_depth_min"]
    assert policy.factor == D["fusion"]["source_depth_factor"]


def test_graph_defaults_match_the_core() -> None:
    graph = itzma.Graph(seeds=[], edges=itzma.EdgeSpec(None), vector=[0.0])  # type: ignore[arg-type]
    assert graph.fan_out == D["graph"]["fan_out"]
    assert graph.rerank == D["query"]["rerank"]
    assert graph.hops == 1
    assert itzma.NearestSeeds(None).k == D["graph"]["nearest_seeds"]  # type: ignore[arg-type]
    assert itzma.SeedsFromSource(0).k == D["graph"]["nearest_seeds"]


def test_diversity_defaults_match_the_core() -> None:
    expansion = itzma.Expansion()
    assert expansion.max_rounds == D["diversity"]["expansion_rounds"]
    assert expansion.max_candidates == D["diversity"]["expansion_candidates"]
    assert D["diversity"]["mmr_lambda"] == pytest.approx(0.7)
    assert itzma.Mmr().lambda_ is None


def test_context_defaults_match_the_core() -> None:
    hydrate = itzma.ContextHydrate()
    assert hydrate.payload == D["context"]["payload"]
    assert hydrate.vectors == D["context"]["vectors"]
    assert hydrate.attrs is True
    assembly = itzma.ContextAssembly(window=1)
    assert assembly.parents == "none" and assembly.budget is None
    # The core refuses a window over its limit; the wire carries what was asked.
    assert assembly._to_wire()["window"] == 1
    assert D["context"]["max_window"] == 32


def test_rerank_defaults_match_the_core() -> None:
    assert itzma.Rerank(model=object()).window == D["rerank"]["window"]  # type: ignore[arg-type]
    assert itzma.Rerank(model=object()).on_error == "fail"  # type: ignore[arg-type]
    assert D["rerank"]["max_window"] == 1_000
