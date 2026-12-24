"""Tests for synthetic.py, run by `make release-test`."""

import json
from pathlib import Path

import pytest

import synthetic


def hashes(out: Path) -> dict[str, str]:
    return {
        str(path.relative_to(out)): synthetic.sha256(path)
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }


def test_two_builds_are_byte_identical(tmp_path: Path) -> None:
    synthetic.build(None, "small", tmp_path / "a")
    synthetic.build(None, "small", tmp_path / "b")
    assert hashes(tmp_path / "a") == hashes(tmp_path / "b")


def test_full_has_more_rows_than_small(tmp_path: Path) -> None:
    small = synthetic.build(["filters"], "small", tmp_path / "s")[0]["rows"]
    assert small == synthetic.FILTER_ROWS["small"]
    assert synthetic.FILTER_ROWS["full"] > small


def test_every_dataset_has_a_unique_name_and_a_version() -> None:
    names = [d.name for d in synthetic.REGISTRY]
    assert len(names) == len(set(names))
    assert all(d.since.count(".") == 2 for d in synthetic.REGISTRY)


def test_datasets_draw_from_their_own_seed() -> None:
    assert synthetic.rng_for("a").random() != synthetic.rng_for("b").random()
    assert synthetic.rng_for("a").random() == synthetic.rng_for("a").random()


def test_filters_rows_are_skewed_and_well_formed(tmp_path: Path) -> None:
    synthetic.build(["filters"], "small", tmp_path)
    rows = [
        json.loads(line)
        for line in (tmp_path / "filters" / "docs.jsonl").read_text().splitlines()
    ]
    assert len({row["id"] for row in rows}) == len(rows)
    assert all(len(row["vector"]) == synthetic.FILTER_DIM for row in rows)
    tags = [row["attrs"]["tag"] for row in rows]
    assert 0 < tags.count("rare") < tags.count("common")


def test_index_and_readme_name_what_was_built(tmp_path: Path) -> None:
    synthetic.build(["filters"], "small", tmp_path)
    index = (tmp_path / "INDEX.md").read_text()
    assert "[filters](filters/README.md)" in index
    readme = (tmp_path / "filters" / "README.md").read_text()
    assert "scripts/synthetic.py build --only filters --size small" in readme
    meta = json.loads((tmp_path / "filters" / synthetic.META).read_text())
    assert meta["files"]["docs.jsonl"] in readme


def test_building_one_leaves_the_index_of_the_others(tmp_path: Path) -> None:
    synthetic.build(None, "small", tmp_path)
    before = (tmp_path / "INDEX.md").read_text()
    synthetic.build(["filters"], "small", tmp_path)
    assert (tmp_path / "INDEX.md").read_text() == before


def test_unknown_name_and_size_are_refused(tmp_path: Path) -> None:
    with pytest.raises(synthetic.SyntheticError, match="no dataset named"):
        synthetic.build(["nope"], "small", tmp_path)
    with pytest.raises(synthetic.SyntheticError, match="size must be"):
        synthetic.build(None, "huge", tmp_path)


def test_cli_builds_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert synthetic.main(["build", "--only", "filters", "--out", str(tmp_path)]) == 0
    assert "filters: 500 rows (small)" in capsys.readouterr().out
    assert synthetic.main(["build", "--only", "nope", "--out", str(tmp_path)]) == 1
    assert "no dataset named" in capsys.readouterr().err


def test_a_test_only_entry_has_a_reason_and_no_builder() -> None:
    entry = synthetic.Dataset(
        name="x", since="0.3.1", summary="s", test_only="covered by tests/x.rs"
    )
    assert entry.build is None
    with pytest.raises(synthetic.SyntheticError):
        synthetic.Dataset(name="x", since="0.3.1", summary="s")
    with pytest.raises(synthetic.SyntheticError):
        synthetic.Dataset(
            name="x", since="0.3.1", summary="s", test_only="why", build=lambda *_: None
        )


def test_a_built_dataset_names_its_demo_and_a_test_only_entry_has_none() -> None:
    with pytest.raises(synthetic.SyntheticError, match="demo"):
        synthetic.Dataset(name="x", since="0.3.1", summary="s", build=lambda *_: None)
    with pytest.raises(synthetic.SyntheticError, match="no demo"):
        synthetic.Dataset(
            name="x", since="0.3.1", summary="s", test_only="t.rs", shown_by="demos/x.py"
        )


def test_a_built_dataset_names_a_readme_section() -> None:
    with pytest.raises(synthetic.SyntheticError, match="README"):
        synthetic.Dataset(
            name="x", since="0.3.1", summary="s", build=lambda *_: None, shown_by="demos/x.py"
        )


def test_every_demo_a_dataset_names_exists() -> None:
    root = Path(__file__).resolve().parent.parent
    for dataset in synthetic.REGISTRY:
        if dataset.shown_by:
            assert (root / dataset.shown_by).is_file(), dataset.name


def test_every_test_only_entry_names_the_test_that_covers_it() -> None:
    entries = [d for d in synthetic.REGISTRY if d.test_only]
    assert entries
    assert all(".rs" in d.test_only for d in entries)


def test_build_all_skips_test_only_entries(tmp_path: Path) -> None:
    built = {meta["name"] for meta in synthetic.build(None, "small", tmp_path)}
    skipped = {d.name for d in synthetic.REGISTRY if d.test_only}
    assert skipped and not built & skipped


def test_a_test_only_entry_cannot_be_built_by_name(tmp_path: Path) -> None:
    name = next(d.name for d in synthetic.REGISTRY if d.test_only)
    with pytest.raises(synthetic.SyntheticError, match="test only"):
        synthetic.build([name], "small", tmp_path)


def test_the_index_lists_test_only_entries_beside_the_built_ones(tmp_path: Path) -> None:
    synthetic.build(["filters"], "small", tmp_path)
    lines = (tmp_path / "INDEX.md").read_text().splitlines()
    for entry in (d for d in synthetic.REGISTRY if d.test_only):
        row = next(line for line in lines if line.startswith(f"| {entry.name} |"))
        assert "test only" in row and entry.since in row


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_graph_walk_grades_match_an_independent_walk_of_the_edges(tmp_path: Path) -> None:
    synthetic.build(["graph-walk"], "small", tmp_path)
    directory = tmp_path / "graph-walk"
    edges = _jsonl(directory / "edges.jsonl")
    chunks = _jsonl(directory / "chunks.jsonl")
    queries = json.loads((directory / "queries.json").read_text())
    assert len(queries) == synthetic.GRAPH_QUERIES["small"]

    neighbours: dict[str, set[str]] = {}
    for edge in edges:
        src, dst = edge["attrs"]["src"], edge["attrs"]["dst"]
        neighbours.setdefault(src, set()).add(dst)
        neighbours.setdefault(dst, set()).add(src)
    community = {chunk["attrs"]["link"][0]: chunk["attrs"]["community"] for chunk in chunks}
    for query in queries:
        seed, near = query["seed"], neighbours[query["seed"]]
        want, bridge = {}, set()
        for chunk in chunks:
            linked = set(chunk["attrs"]["link"])
            if seed in linked:
                want[chunk["id"]] = 2
            elif linked & near:
                want[chunk["id"]] = 1
                if any(community[e] != community[seed] for e in linked & near):
                    bridge.add(chunk["id"])
        assert query["grades"] == want
        assert set(query["bridge"]) == bridge
        assert bridge, "a query with no bridge chunk tests nothing"


def test_graph_walk_hubs_have_more_edges_than_a_walk_keeps(tmp_path: Path) -> None:
    synthetic.build(["graph-walk"], "small", tmp_path)
    directory = tmp_path / "graph-walk"
    degree: dict[str, int] = {}
    for edge in _jsonl(directory / "edges.jsonl"):
        for end in (edge["attrs"]["src"], edge["attrs"]["dst"]):
            degree[end] = degree.get(end, 0) + 1
    hubs = json.loads((directory / "hubs.json").read_text())
    assert len(hubs) == 2
    assert all(degree[hub] > 200 for hub in hubs)
    assert all(degree[seed] <= 40 for seed in (q["seed"] for q in json.loads((directory / "queries.json").read_text())))
