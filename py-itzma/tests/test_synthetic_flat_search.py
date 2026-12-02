"""The 0.1.0 flat-search demo, run on the `small` dataset built into a temp dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import flat_search
import pytest
import synthetic


@pytest.fixture(scope="module")
def data(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = tmp_path_factory.mktemp("synthetic")
    synthetic.build(["flat-search"], "small", out)
    return flat_search.load(out / "flat-search")


def test_the_dataset_has_the_awkward_cases(
    data: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    rows, queries = data
    ids = {row["id"] for row in rows}
    assert {"tie-a", "tie-b", "zero", "huge", "tiny"} <= ids
    assert queries[-1]["vector"] == [0.0] * synthetic.FLAT_DIM


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_exact_search_agrees_with_an_f64_reference(
    data: tuple[list[dict[str, Any]], list[dict[str, Any]]], metric: str
) -> None:
    result = flat_search.run(*data)[metric]
    assert result["finite"] == result["queries"]
    assert result["agree_with_reference"] == result["queries"]


def test_only_cosine_refuses_a_zero_vector(
    data: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    result = flat_search.run(*data)
    assert result["cosine"]["zero_document_refused"]
    assert result["cosine"]["zero_query_refused"]
    assert not result["l2"]["zero_document_refused"]
    assert not result["dot"]["zero_document_refused"]


def test_main_reports_a_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert flat_search.main([str(tmp_path / "nope")]) == 1
    assert "make synthetic" in capsys.readouterr().err
