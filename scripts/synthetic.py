"""Deterministic synthetic data for itzma's tests and demos.

Every functionality gets a dataset: a registry entry here, a demo or test that
reads it, and a line in `synthetic/INDEX.md`. The data is generated, never
committed (`synthetic/` is in .gitignore). Same seed, same bytes: no clock, no
environment, only the standard library's `random.Random` seeded from the
dataset's name.

    synthetic.py list                              what exists and since when
    synthetic.py build --all [--size small|full]   build every dataset
    synthetic.py build --only NAME [NAME ...]      build some, leave the rest
    synthetic.py build ... --out DIR               write somewhere else

A fix or invisible speedup with nothing to show is a registry entry with a
`test_only` reason naming its test, instead of a builder. It builds no data and
shows as "test only" in the index. A new API or feature never takes it.

`small` is for tests (a temp dir, a second or two); `full` is for demos and
benchmarks.
"""

import argparse
import hashlib
import json
import math
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

SIZES = ("small", "full")
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "synthetic"
META = "meta.json"


class SyntheticError(Exception):
    """A request the generator cannot serve."""


@dataclass(frozen=True)
class Built:
    """What a builder wrote: the files (relative to its directory) and a row count."""

    files: tuple[str, ...]
    rows: int


@dataclass(frozen=True)
class Dataset:
    """One registry entry."""

    name: str
    since: str
    summary: str
    build: Callable[[Path, str, random.Random], Built] | None = None
    # `demo: none` in the release plan's words: a fix or invisible speedup with
    # nothing to show. Names the test that covers it, builds no dataset, and
    # shows as "test only" in the index. A new API or feature never takes it.
    test_only: str = ""
    # The demo (or test) that reads a built dataset, a path from the repo root.
    # Release metadata and the drift checks point at it.
    shown_by: str = ""
    # The README section that describes the functionality, checked by
    # `readme_check.py`. A test only entry has none.
    readme: str = ""

    def __post_init__(self) -> None:
        if (self.build is None) == (not self.test_only):
            raise SyntheticError(
                f"{self.name}: give either a builder or a test_only reason, not both or neither"
            )
        if self.build is not None and not self.shown_by:
            raise SyntheticError(f"{self.name}: a built dataset names the demo that reads it")
        if self.test_only and self.shown_by:
            raise SyntheticError(f"{self.name}: a test only entry has no demo")
        if self.build is not None and not self.readme:
            raise SyntheticError(f"{self.name}: a built dataset names the README section for it")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """One JSON object per line, keys sorted, so the bytes never depend on dict order."""
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, sort_keys=True, separators=(",", ":")))
            out.write("\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- builders ----------------------------------------------------------------

FILTER_DIM = 8
FILTER_ROWS = {"small": 500, "full": 100_000}


def build_filters(directory: Path, size: str, rng: random.Random) -> Built:
    """Skewed attribute values: a rare tag, a common one and a numeric range."""
    rows = []
    for number in range(FILTER_ROWS[size]):
        draw = rng.random()
        tag = "rare" if draw < 0.01 else "common" if draw < 0.61 else "other"
        rows.append(
            {
                "id": f"doc-{number:07d}",
                "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(FILTER_DIM)],
                "attrs": {"tag": tag, "price": round(rng.uniform(0.0, 1000.0), 2)},
            }
        )
    write_jsonl(directory / "docs.jsonl", rows)
    return Built(files=("docs.jsonl",), rows=len(rows))


BATCH_DIM = 4
BATCHES = {"small": (20, 10), "full": (400, 50)}


def build_small_batches(directory: Path, size: str, rng: random.Random) -> Built:
    """Many small writes, one WAL object each: `batch` says which write a row belongs to."""
    batches, per_batch = BATCHES[size]
    rows = []
    for batch in range(batches):
        for item in range(per_batch):
            rows.append(
                {
                    "id": f"b{batch:04d}-{item:03d}",
                    "batch": batch,
                    "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(BATCH_DIM)],
                    "attrs": {"tag": ["a", "b", "c"][(batch + item) % 3]},
                }
            )
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


KEYED_DIM = 4
KEYED_BATCHES = {"small": 30, "full": 400}
KEYED_PER_BATCH = 5
MAX_ID_BYTES = 512


def build_wal_keys(directory: Path, size: str, rng: random.Random) -> Built:
    """Keyed writes with repeated ids, some sent twice, and ids at the length limits.

    `batch` is the write a row belongs to and `key` its idempotency key. A batch
    with `retry` true is submitted a second time by the demo, as a client would
    after a lost ack. Ids come from a pool half the size of the rows, so later
    batches overwrite earlier ones. Batch 0 holds a one byte id and batch 1 an id
    of exactly 512 bytes.
    """
    batches = KEYED_BATCHES[size]
    pool = batches * KEYED_PER_BATCH // 2
    rows = []
    for batch in range(batches):
        for item in range(KEYED_PER_BATCH):
            if batch == 0 and item == 0:
                doc_id = "a"
            elif batch == 1 and item == 0:
                doc_id = "x" * MAX_ID_BYTES
            else:
                doc_id = f"doc-{rng.randrange(pool):06d}"
            rows.append(
                {
                    "id": doc_id,
                    "batch": batch,
                    "key": f"write-{batch:05d}",
                    "retry": batch % 5 == 4,
                    "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(KEYED_DIM)],
                }
            )
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


BOUNDED_DIM = 16
BOUNDED_ROWS = {"small": 600, "full": 60_000}


def build_bounded_reads(directory: Path, size: str, rng: random.Random) -> Built:
    """One namespace's worth of vectors, big enough to pass a low read budget."""
    rows = [
        {
            "id": f"vec-{number:07d}",
            "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(BOUNDED_DIM)],
        }
        for number in range(BOUNDED_ROWS[size])
    ]
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


COMPACT_DIM = 4
COMPACT_BATCHES = {"small": 12, "full": 300}
COMPACT_PER_BATCH = 20


def build_compaction_shadowing(directory: Path, size: str, rng: random.Random) -> Built:
    """Writes whose id ranges overlap, with deletes, so newer data shadows older data.

    One JSON object per line, in write order: `{"op": "upsert", "rows": [...]}` or
    `{"op": "delete", "ids": [...]}`. Ids come from a pool a third the size of the
    rows written, and every fourth write deletes some of them.
    """
    batches = COMPACT_BATCHES[size]
    pool = batches * COMPACT_PER_BATCH // 3
    ops = []
    for batch in range(batches):
        if batch % 4 == 3:
            ids = sorted({f"doc-{rng.randrange(pool):06d}" for _ in range(COMPACT_PER_BATCH // 4)})
            ops.append({"op": "delete", "batch": batch, "ids": ids})
            continue
        rows = [
            {
                "id": f"doc-{rng.randrange(pool):06d}",
                "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(COMPACT_DIM)],
            }
            for _ in range(COMPACT_PER_BATCH)
        ]
        ops.append({"op": "upsert", "batch": batch, "rows": rows})
    write_jsonl(directory / "ops.jsonl", ops)
    return Built(files=("ops.jsonl",), rows=len(ops))



def build_lifecycle(directory: Path, size: str, rng: random.Random) -> Built:
    """The compaction dataset's shape with its own seed, for a namespace's whole life.

    Overlapping writes and deletes. The `lifecycle` example folds it, collects
    what compaction left dead, loses the manifest and recovers it.
    """
    return build_compaction_shadowing(directory, size, rng)


COLUMNAR_DIM = 8
COLUMNAR_ROWS = {"small": 800, "full": 200_000}


def build_columnar_ingest(directory: Path, size: str, rng: random.Random) -> Built:
    """Rows to load as Arrow batches, numpy columns or plain dicts, with typed attributes."""
    rows = [
        {
            "id": f"row-{number:08d}",
            "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(COLUMNAR_DIM)],
            "attrs": {"tag": rng.choice(["a", "b", "c", "d"]), "year": 1990 + rng.randrange(35)},
        }
        for number in range(COLUMNAR_ROWS[size])
    ]
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


FORMAT3_DIM = 4
FORMAT3_ROWS = {"small": 1_200, "full": 200_000}
FORMAT3_SCHEMA = {
    "active": "bool",
    "price": "number",
    "tag": "string",
    "labels": "set<string>",
    "scores": "set<number>",
}


def _format3_predicates() -> list[tuple[str, dict, Callable[[dict], bool]]]:
    """Each predicate as the filter's JSON and as a plain Python test: two oracles for one answer.

    A missing attribute compares false and `Not` flips the result, as in the filter.
    """

    def num(attrs: dict, name: str) -> float | None:
        value = attrs.get(name)
        return None if value is None else float(value)

    def price_under(attrs: dict) -> bool:
        price = num(attrs, "price")
        return price is not None and price < 100.0

    return [
        ("active", {"IsTrue": "active"}, lambda a: a.get("active") is True),
        (
            "cheap",
            {"Number": {"field": "price", "op": "Lt", "value": 100.0}},
            price_under,
        ),
        (
            "mid-range",
            {"Between": {"field": "price", "low": 400.0, "high": 500.0}},
            lambda a: num(a, "price") is not None and 400.0 <= num(a, "price") <= 500.0,  # type: ignore[operator]
        ),
        (
            "rare-tag",
            {"Text": {"field": "tag", "op": "Eq", "value": "rare"}},
            lambda a: a.get("tag") == "rare",
        ),
        ("no-price", {"IsNull": "price"}, lambda a: a.get("price") is None),
        (
            "active-and-cheap",
            {
                "And": [
                    {"IsTrue": "active"},
                    {"Number": {"field": "price", "op": "Lt", "value": 100.0}},
                ]
            },
            lambda a: a.get("active") is True and price_under(a),
        ),
        (
            "not-common",
            {"Not": {"Text": {"field": "tag", "op": "Eq", "value": "common"}}},
            lambda a: a.get("tag") != "common",
        ),
        (
            "has-red",
            {"Contains": {"field": "labels", "value": {"Text": "red"}}},
            lambda a: "red" in (a.get("labels") or []),
        ),
        (
            "has-score-3",
            {"Contains": {"field": "scores", "value": {"Number": 3.0}}},
            lambda a: 3.0 in (a.get("scores") or []),
        ),
    ]


def build_segment_format_3(directory: Path, size: str, rng: random.Random) -> Built:
    """Every attribute type with missing values, in two orders: sorted by price and shuffled.

    `docs-sorted.jsonl` and `docs-shuffled.jsonl` hold the same rows, so a
    format 3 segment's zone maps can skip blocks in one and not the other while
    the answers stay equal. `predicates.json` lists filters with the count each
    must return, worked out here without the filter.
    """
    rows = []
    for number in range(FORMAT3_ROWS[size]):
        attrs: dict = {}
        if rng.random() > 0.1:
            attrs["active"] = rng.random() < 0.4
        if rng.random() > 0.1:
            attrs["price"] = round(rng.uniform(0.0, 1000.0), 2)
        if rng.random() > 0.1:
            draw = rng.random()
            attrs["tag"] = "rare" if draw < 0.02 else "common" if draw < 0.6 else "other"
        attrs["labels"] = rng.sample(["red", "green", "blue", "gold"], rng.randrange(0, 4))
        attrs["scores"] = sorted(rng.sample([1.0, 2.0, 3.0, 4.0, 5.0], rng.randrange(0, 4)))
        rows.append(
            {
                "id": f"item-{number:08d}",
                "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(FORMAT3_DIM)],
                "attrs": attrs,
            }
        )
    shuffled = list(rows)
    rng.shuffle(shuffled)
    by_price = sorted(
        rows,
        key=lambda r: (r["attrs"].get("price") is None, r["attrs"].get("price") or 0.0, r["id"]),
    )
    write_jsonl(directory / "docs-shuffled.jsonl", shuffled)
    write_jsonl(directory / "docs-sorted.jsonl", by_price)
    predicates = [
        {
            "name": name,
            "predicate": predicate,
            "expected": sum(1 for row in rows if test(row["attrs"])),
        }
        for name, predicate, test in _format3_predicates()
    ]
    (directory / "predicates.json").write_text(
        json.dumps(predicates, indent=2, sort_keys=True) + "\n"
    )
    (directory / "schema.json").write_text(json.dumps(FORMAT3_SCHEMA, indent=2, sort_keys=True) + "\n")
    return Built(
        files=("docs-shuffled.jsonl", "docs-sorted.jsonl", "predicates.json", "schema.json"),
        rows=len(rows),
    )


ATTR_INDEX_DIM = 4
ATTR_INDEX_ROWS = {"small": 2_000, "full": 50_000}
ATTR_INDEX_VALUES = 1_000
ATTR_INDEX_SCHEMA = {
    "unique": {"type": "string", "indexed": True},
    "by1000": {"type": "string", "indexed": True},
    "by10": {"type": "string", "indexed": True},
    "price": {"type": "number", "indexed": True},
    "filler": "string",
}


def build_attr_indexes(directory: Path, size: str, rng: random.Random) -> Built:
    """Rows whose indexed attributes have cardinality 1:1, 1,000 and 10, and a price range.

    Every value is assigned from a shuffle, so no attribute follows the id
    order and a block's zone map cannot rule it out. `filler` is incompressible
    and not indexed, which makes reading a row's attributes cost real bytes.
    `predicates.json` lists one filter per attribute with the count it must
    return, worked out here without the filter.
    """
    count = ATTR_INDEX_ROWS[size]
    slots = list(range(count))
    rng.shuffle(slots)
    prices = [round(rng.uniform(0.0, 1000.0), 2) for _ in range(count)]
    rows = []
    for number in range(count):
        slot = slots[number]
        rows.append(
            {
                "id": f"item-{number:08d}",
                "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(ATTR_INDEX_DIM)],
                "attrs": {
                    "unique": f"u-{slot:08d}",
                    "by1000": f"k-{slot % ATTR_INDEX_VALUES:04d}",
                    "by10": f"t-{slot % 10}",
                    "price": prices[number],
                    "filler": "".join(f"{rng.randrange(65536):04x}" for _ in range(60)),
                },
            }
        )
    write_jsonl(directory / "docs.jsonl", rows)

    def equals(field: str, value: str) -> dict:
        return {"Text": {"field": field, "op": "Eq", "value": value}}

    def matching(test: Callable[[dict], bool]) -> int:
        return sum(1 for row in rows if test(row["attrs"]))

    cut = 50.0
    predicates = [
        {
            "name": "unique-eq",
            "field": "unique",
            "cardinality": count,
            "predicate": equals("unique", f"u-{count // 2:08d}"),
            "expected": matching(lambda a: a["unique"] == f"u-{count // 2:08d}"),
        },
        {
            "name": "by1000-eq",
            "field": "by1000",
            "cardinality": ATTR_INDEX_VALUES,
            "predicate": equals("by1000", "k-0007"),
            "expected": matching(lambda a: a["by1000"] == "k-0007"),
        },
        {
            "name": "by10-eq",
            "field": "by10",
            "cardinality": 10,
            "predicate": equals("by10", "t-3"),
            "expected": matching(lambda a: a["by10"] == "t-3"),
        },
        {
            "name": "price-range",
            "field": "price",
            "cardinality": None,
            "predicate": {"Number": {"field": "price", "op": "Lt", "value": cut}},
            "expected": matching(lambda a: a["price"] < cut),
        },
    ]
    (directory / "predicates.json").write_text(
        json.dumps(predicates, indent=2, sort_keys=True) + "\n"
    )
    (directory / "schema.json").write_text(
        json.dumps(ATTR_INDEX_SCHEMA, indent=2, sort_keys=True) + "\n"
    )
    return Built(files=("docs.jsonl", "predicates.json", "schema.json"), rows=len(rows))


PRICE_DIM = 4
PRICE_ROWS = {"small": 5_000, "full": 20_000}
PRICE_SCHEMA = {"price": "number"}
PRICE_CUT = {"align-behind-cache": 20.0, "block-verdicts": 100.0}


def _price_rows(rng: random.Random, count: int, prices: list[float]) -> list[dict]:
    return [
        {
            "id": f"item-{number:08d}",
            "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(PRICE_DIM)],
            "attrs": {"price": prices[number]},
        }
        for number in range(count)
    ]


def _write_price_files(directory: Path, name: str, files: tuple[str, ...], count: int) -> Built:
    cut = PRICE_CUT[name]
    predicate = {"Number": {"field": "price", "op": "Lt", "value": cut}}
    # Prices are 0 .. count - 1, each once, so the filter matches `cut` rows.
    expected = sum(1 for price in range(count) if price < cut)
    (directory / "predicate.json").write_text(
        json.dumps({"predicate": predicate, "expected": expected}, indent=2, sort_keys=True) + "\n"
    )
    (directory / "schema.json").write_text(json.dumps(PRICE_SCHEMA, indent=2, sort_keys=True) + "\n")
    return Built(files=(*files, "predicate.json", "schema.json"), rows=count)


def build_align_behind_cache(directory: Path, size: str, rng: random.Random) -> Built:
    """Rows whose price is their position, so a selective filter reads a few small blocks.

    Reading them with and without a cache under the handle, at the default
    fetch policy and with `align` 1, shows where the rounding out of block
    reads costs bytes and where it does not.
    """
    count = PRICE_ROWS[size]
    write_jsonl(directory / "rows.jsonl", _price_rows(rng, count, [float(n) for n in range(count)]))
    return _write_price_files(directory, "align-behind-cache", ("rows.jsonl",), count)


def build_block_verdicts(directory: Path, size: str, rng: random.Random) -> Built:
    """The same prices twice, in order and shuffled, behind ids that stay in order.

    In order, a block's zone map says whether any of its rows can match, so a
    selective filter skips most blocks. Shuffled, every block holds a bit of
    every price and none can be skipped.
    """
    count = PRICE_ROWS[size]
    ordered = [float(n) for n in range(count)]
    shuffled = ordered[:]
    rng.shuffle(shuffled)
    write_jsonl(directory / "rows.jsonl", _price_rows(rng, count, ordered))
    write_jsonl(directory / "rows-shuffled.jsonl", _price_rows(rng, count, shuffled))
    return _write_price_files(directory, "block-verdicts", ("rows.jsonl", "rows-shuffled.jsonl"), count)


STREAMED_DIM = 4
STREAMED_ROWS = {"small": 3_000, "full": 70_000}
STREAMED_SCHEMA = {"n": "number", "filler": "string"}


def build_streamed_uploads(directory: Path, size: str, rng: random.Random) -> Built:
    """Rows heavy enough that one segment passes the default streaming threshold at `full`.

    Every row carries 1,000 characters of random hex that does not compress,
    so a segment's stored size follows the row count: about 2.5 MB at `small`
    and about 70 MB at `full`, over the 64 MiB a segment may be before it is
    sent in parts. `n` is the row's position, for checking an answer without
    reading the filler.
    """
    rows = [
        {
            "id": f"row-{number:08d}",
            "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(STREAMED_DIM)],
            "attrs": {"n": number, "filler": format(rng.getrandbits(4000), "01000x")},
        }
        for number in range(STREAMED_ROWS[size])
    ]
    write_jsonl(directory / "rows.jsonl", rows)
    (directory / "schema.json").write_text(
        json.dumps(STREAMED_SCHEMA, indent=2, sort_keys=True) + "\n"
    )
    return Built(files=("rows.jsonl", "schema.json"), rows=len(rows))


SCAN_DIM = 4
SCAN_ROWS = {"small": 3_000, "full": 200_000}
SCAN_GROUPS = 3
SCAN_SCHEMA = {"n": "number", "group": "string"}


def build_public_scan(directory: Path, size: str, rng: random.Random) -> Built:
    """A bulk set: rows to read back in id order, each with its position and one of three groups.

    `n` is the row's position and `group` is `g-<n mod 3>`, so the count a
    filter must return is known without running it. `queries.json` lists the
    reads the demo makes: every row, and one group of the three.
    """
    count = SCAN_ROWS[size]
    rows = [
        {
            "id": f"row-{number:08d}",
            "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(SCAN_DIM)],
            "attrs": {"n": number, "group": f"g-{number % SCAN_GROUPS}"},
        }
        for number in range(count)
    ]
    write_jsonl(directory / "rows.jsonl", rows)
    (directory / "schema.json").write_text(json.dumps(SCAN_SCHEMA, indent=2, sort_keys=True) + "\n")
    queries = [
        {
            "name": "all-rows",
            "predicate": {"Number": {"field": "n", "op": "Ge", "value": 0}},
            "expected": count,
        },
        {
            "name": "one-group",
            "predicate": {"Text": {"field": "group", "op": "Eq", "value": "g-1"}},
            "expected": sum(1 for row in rows if row["attrs"]["group"] == "g-1"),
        },
    ]
    (directory / "queries.json").write_text(json.dumps(queries, indent=2, sort_keys=True) + "\n")
    return Built(files=("rows.jsonl", "schema.json", "queries.json"), rows=count)


OWNER_DIM = 4
OWNER_ROWS = {"small": 300, "full": 20_000}
OWNER_SCHEMA = {"n": "number"}


def build_cache_owner(directory: Path, size: str, rng: random.Random) -> Built:
    """The rows of two stores that hold a namespace of one name, to share a cache directory.

    `rows.jsonl` has ids `a-<n>` and `rows-b.jsonl` ids `b-<n>`, the same
    length, with the same vectors in both, so the two stores' segments have the
    same layout and a cache entry of one fits the other's path and range.
    """
    count = OWNER_ROWS[size]
    vectors = [[round(rng.gauss(0.0, 1.0), 6) for _ in range(OWNER_DIM)] for _ in range(count)]
    for name, prefix in (("rows.jsonl", "a"), ("rows-b.jsonl", "b")):
        write_jsonl(
            directory / name,
            [
                {"id": f"{prefix}-{number:08d}", "vector": vector, "attrs": {"n": number}}
                for number, vector in enumerate(vectors)
            ],
        )
    (directory / "schema.json").write_text(json.dumps(OWNER_SCHEMA, indent=2, sort_keys=True) + "\n")
    return Built(files=("rows.jsonl", "rows-b.jsonl", "schema.json"), rows=count)


SPARSE_DIM = 4
SPARSE_ROWS = {"small": 400, "full": 100_000}
SPARSE_QUERIES = {"small": 10, "full": 100}
SPARSE_VOCABULARY = {"small": 200, "full": 20_000}


def _zipf_terms(rng: random.Random, vocabulary: int, count: int) -> list[tuple[int, float]]:
    """Distinct term ids drawn with weight 1/(rank+1): a few terms in nearly every row."""
    weights = [1.0 / (rank + 1) for rank in range(vocabulary)]
    chosen: set[int] = set()
    while len(chosen) < count:
        chosen.update(rng.choices(range(vocabulary), weights=weights, k=count - len(chosen)))
    return [(term, round(rng.uniform(0.1, 1.0), 4)) for term in sorted(chosen)]


def build_sparse_vectors(directory: Path, size: str, rng: random.Random) -> Built:
    """Rows with a dense vector and a sparse one whose terms follow a Zipf law, and sparse queries."""
    vocabulary = SPARSE_VOCABULARY[size]
    rows = [
        {
            "id": f"doc-{number:07d}",
            "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(SPARSE_DIM)],
            "sparse": _zipf_terms(rng, vocabulary, rng.randrange(3, 13)),
        }
        for number in range(SPARSE_ROWS[size])
    ]
    queries = [
        {"id": f"q-{number}", "terms": _zipf_terms(rng, vocabulary, rng.randrange(2, 6))}
        for number in range(SPARSE_QUERIES[size])
    ]
    write_jsonl(directory / "rows.jsonl", rows)
    write_jsonl(directory / "queries.jsonl", queries)
    return Built(files=("rows.jsonl", "queries.jsonl"), rows=len(rows))


ANN_DIM = 128
ANN_ROWS = {"small": 2_000, "full": 20_000}
ANN_QUERIES = {"small": 20, "full": 50}
ANN_CLUSTERS = 20
ANN_NEIGHBOURS = 10


def build_ann_clusters(directory: Path, size: str, rng: random.Random) -> Built:
    """Gaussian clusters in 128 dimensions with each query's true nearest neighbours.

    The truth is a brute-force L2 ranking in `float`, ties by id, so recall is
    measured against something no index touched.
    """
    centres = [[rng.gauss(0.0, 3.0) for _ in range(ANN_DIM)] for _ in range(ANN_CLUSTERS)]

    def point(centre: list[float]) -> list[float]:
        return [round(c + rng.gauss(0.0, 1.0), 4) for c in centre]

    rows = [
        {"id": f"vec-{number:07d}", "vector": point(centres[number % ANN_CLUSTERS])}
        for number in range(ANN_ROWS[size])
    ]
    queries = []
    for number in range(ANN_QUERIES[size]):
        vector = point(rng.choice(centres))
        ranked = sorted(
            (sum((a - b) ** 2 for a, b in zip(vector, row["vector"], strict=True)), row["id"])
            for row in rows
        )
        queries.append(
            {
                "id": f"q-{number}",
                "vector": vector,
                "neighbours": [doc_id for _, doc_id in ranked[:ANN_NEIGHBOURS]],
            }
        )
    write_jsonl(directory / "rows.jsonl", rows)
    write_jsonl(directory / "queries.jsonl", queries)
    return Built(files=("rows.jsonl", "queries.jsonl"), rows=len(rows))


ZIPF_DIM = 32
ZIPF_ROWS = {"small": 3_000, "full": 100_000}
ZIPF_POOL = {"small": 40, "full": 500}
ZIPF_LOG = {"small": 200, "full": 20_000}


def build_zipf_queries(directory: Path, size: str, rng: random.Random) -> Built:
    """Rows, a pool of distinct query vectors and a log that asks for them with Zipf weights.

    A few queries repeat all the time and most come rarely, so what one query
    reads is read again soon: the case a cache is for. `log.json` is a list of
    indexes into `pool.jsonl`.
    """

    def vector() -> list[float]:
        return [round(rng.gauss(0.0, 1.0), 4) for _ in range(ZIPF_DIM)]

    rows = [{"id": f"vec-{number:07d}", "vector": vector()} for number in range(ZIPF_ROWS[size])]
    pool = [{"id": f"q-{number}", "vector": vector()} for number in range(ZIPF_POOL[size])]
    weights = [1.0 / (rank + 1) for rank in range(len(pool))]
    log = rng.choices(range(len(pool)), weights=weights, k=ZIPF_LOG[size])
    write_jsonl(directory / "rows.jsonl", rows)
    write_jsonl(directory / "pool.jsonl", pool)
    (directory / "log.json").write_text(json.dumps(log) + "\n")
    return Built(files=("rows.jsonl", "pool.jsonl", "log.json"), rows=len(rows))


BLOB_UNIT = {"small": 64 * 1024, "full": 8 * 1024 * 1024}


def build_store_blobs(directory: Path, size: str, rng: random.Random) -> Built:
    """Blobs whose sizes sit on the edges of a part and of two parts, and ranges on those edges.

    A multipart upload cuts a blob into parts of `unit` bytes, and a ranged read
    that crosses a part boundary is where a store's code is most likely wrong.
    `unit` is 8 MiB at `full` (itzma's default part size) and 64 KiB at `small`.
    `blobs.json` lists each blob with its size, and `ranges.json` the `[start,
    end)` windows and suffix lengths to read back from it.
    """
    unit = BLOB_UNIT[size]
    sizes = [0, 1, unit - 1, unit, unit + 1, 2 * unit - 1, 2 * unit, 2 * unit + 1]
    (directory / "blobs").mkdir(exist_ok=True)
    blobs, ranges = [], []
    for length in sizes:
        name = f"blob-{length:010d}"
        (directory / "blobs" / f"{name}.bin").write_bytes(rng.randbytes(length))
        blobs.append({"name": name, "size": length})
        windows: list[list[int]] = []
        if length >= 1:
            windows += [[0, 1], [length - 1, length], [0, length]]
        for edge in (unit, 2 * unit):
            if 1 <= edge - 1 and edge + 1 <= length:
                windows += [[edge - 1, edge + 1], [edge - 1, edge], [edge, edge + 1]]
        suffixes = [n for n in (1, unit + 1) if n <= length]
        ranges.append({"name": name, "windows": windows, "suffixes": suffixes})
    (directory / "blobs.json").write_text(
        json.dumps({"unit": unit, "blobs": blobs}, indent=2, sort_keys=True) + "\n"
    )
    (directory / "ranges.json").write_text(json.dumps(ranges, indent=2, sort_keys=True) + "\n")
    files = tuple(f"blobs/{blob['name']}.bin" for blob in blobs) + ("blobs.json", "ranges.json")
    return Built(files=files, rows=len(blobs))


FLAT_DIM = 4
FLAT_ROWS = {"small": 60, "full": 5_000}
FLAT_QUERIES = {"small": 5, "full": 50}


def build_flat_search(directory: Path, size: str, rng: random.Random) -> Built:
    """Small sets for each metric with the awkward cases: ties, a zero vector, huge and tiny values.

    `rows.jsonl` is shared by every metric. The first rows are the special ones;
    `queries.jsonl` ends with the zero vector.
    """
    special = [
        ("tie-a", [1.0, 2.0, 3.0, 4.0]),
        ("tie-b", [1.0, 2.0, 3.0, 4.0]),
        ("zero", [0.0, 0.0, 0.0, 0.0]),
        ("huge", [1e18, -1e18, 1e18, -1e18]),
        ("tiny", [1e-30, -1e-30, 1e-30, 1e-30]),
    ]
    rows = [{"id": name, "vector": vector} for name, vector in special]
    for number in range(FLAT_ROWS[size] - len(rows)):
        rows.append(
            {
                "id": f"vec-{number:07d}",
                "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(FLAT_DIM)],
            }
        )
    queries = [
        {"id": f"q-{number}", "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(FLAT_DIM)]}
        for number in range(FLAT_QUERIES[size] - 1)
    ]
    queries.append({"id": "q-zero", "vector": [0.0] * FLAT_DIM})
    write_jsonl(directory / "rows.jsonl", rows)
    write_jsonl(directory / "queries.jsonl", queries)
    return Built(files=("rows.jsonl", "queries.jsonl"), rows=len(rows))


def build_geo_catalogue(directory: Path, size: str, rng: random.Random) -> Built:
    """A catalogue with points on either side of the antimeridian."""
    rows = [
        {"id": "east", "vector": [0.0], "attrs": {"key": "coast", "loc": {"lat": 0, "lon": 179}}},
        {"id": "west", "vector": [1.0], "attrs": {"key": "coast", "loc": {"lat": 0, "lon": -179}}},
        {"id": "missing", "vector": [0.0], "attrs": {"key": "coast"}},
    ]
    for number in range(300 if size == "small" else 10_000):
        rows.append(
            {
                "id": f"inland-{number:06d}",
                "vector": [round(rng.random(), 6)],
                "attrs": {"key": "inland", "loc": {"lat": 45, "lon": 0}},
            }
        )
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


def build_hybrid_documents(directory: Path, size: str, rng: random.Random) -> Built:
    rows = [
        {"id": "dense", "vector": [0.0], "sparse": [[8, 1.0]]},
        {"id": "both", "vector": [0.1], "sparse": [[7, 1.0]]},
        {"id": "sparse", "vector": [5.0], "sparse": [[7, 2.0]]},
    ]
    for number in range(40 if size == "small" else 4_000):
        rows.append(
            {"id": f"other-{number:06d}", "vector": [10.0 + rng.random()], "sparse": [[8, 1.0]]}
        )
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


def build_ranked_documents(directory: Path, size: str, rng: random.Random) -> Built:
    rows = [
        {"id": "near", "vector": [0.1], "attrs": {"time": 100, "loc": {"lat": 0, "lon": 0}}},
        {"id": "fresh", "vector": [0.4], "attrs": {"time": 1000, "loc": {"lat": 3, "lon": 1}}},
        {"id": "pinned", "vector": [9.0], "attrs": {"time": 50, "loc": {"lat": 16, "lon": 20}}},
    ]
    for number in range(40 if size == "small" else 4_000):
        rows.append(
            {
                "id": f"older-{number:06d}",
                "vector": [10.0 + rng.random()],
                "attrs": {"time": number % 40, "loc": {"lat": 40, "lon": 1}},
            }
        )
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


def build_diverse_clusters(directory: Path, size: str, rng: random.Random) -> Built:
    rows = [
        {
            "id": f"first-{index:04d}",
            "vector": [1.0 + round(rng.random() / 100, 6), 0.0],
            "attrs": {"group": "first"},
        }
        for index in range(18 if size == "small" else 180)
    ]
    rows.extend([
        {"id": "second", "vector": [0.0, 1.0], "attrs": {"group": "second"}},
        {"id": "third", "vector": [-1.0, 0.0], "attrs": {"group": "third"}},
    ])
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


_PAYLOAD_WORDS = ("amber", "birch", "cinder", "dune", "ember", "fjord", "grove", "harbor")


def _payload_text(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(_PAYLOAD_WORDS) for _ in range(words))


def build_record_payloads(directory: Path, size: str, rng: random.Random) -> Built:
    """Records with a payload of every kind: none, empty, a line, a paragraph and a long page.

    `payload` is the text the record carries (null for none, "" for an empty one), so a
    reader can tell no payload from an empty one after a round trip.
    """
    kinds = (None, "", "line", "paragraph", "page")
    words = {"line": 6, "paragraph": 120, "page": 2_500}
    rows = []
    for number in range(30 if size == "small" else 10_000):
        kind = kinds[number % len(kinds)]
        payload = kind if kind in (None, "") else _payload_text(rng, words[kind])
        rows.append(
            {
                "id": f"rec-{number:06d}",
                "vector": [round(rng.random(), 6) for _ in range(4)],
                "attrs": {"kind": kind or ("none" if kind is None else "empty")},
                "payload": payload,
            }
        )
    write_jsonl(directory / "rows.jsonl", rows)
    return Built(files=("rows.jsonl",), rows=len(rows))


def build_chunked_documents(directory: Path, size: str, rng: random.Random) -> Built:
    """Parent documents split into numbered chunks, with a parent record each and queries.

    Chunk `doc-007#0012` is chunk 12 of `doc-007`. A chunk's vector sits in its document's
    cluster and moves along the first axis with its position, so a query copied from a
    chunk finds that chunk first. `queries.jsonl` names the chunk each query was copied
    from. Even chunks belong to tenant `a`, odd ones to `b`.
    """
    parents = 6 if size == "small" else 400
    per_parent = 12 if size == "small" else 40
    rows = []
    queries = []
    for parent in range(parents):
        center = [round(rng.uniform(-50, 50), 3) for _ in range(4)]
        parent_id = f"doc-{parent:03d}"
        rows.append(
            {
                "id": parent_id,
                "vector": [1000.0, 0.0, 0.0, 0.0],
                "attrs": {"tenant": "a", "tokens": 4},
                "payload": f"title of {parent_id}",
            }
        )
        for position in range(per_parent):
            vector = [round(center[0] + position * 0.01, 6), *center[1:]]
            rows.append(
                {
                    "id": f"{parent_id}#{position:04d}",
                    "vector": vector,
                    "attrs": {"tenant": "ab"[position % 2], "tokens": 10},
                    "payload": _payload_text(rng, 40),
                }
            )
        if parent % 2 == 0:
            at = 3 + parent % (per_parent - 6)
            queries.append({"vector": rows[-per_parent + at]["vector"], "parent": parent_id, "position": at})
    write_jsonl(directory / "rows.jsonl", rows)
    write_jsonl(directory / "queries.jsonl", queries)
    return Built(files=("rows.jsonl", "queries.jsonl"), rows=len(rows))


def build_batch_queries(directory: Path, size: str, rng: random.Random) -> Built:
    """Records and queries that overlap, for batch search on one snapshot.

    Every record has a dense vector and a `tag`. `queries.jsonl` holds dense queries, a
    third of them repeated with another `top_k`, so several members of a batch ask for the
    same partitions. Each query lists `expected`, the ids of its nearest records by squared
    distance, ties broken by id, so a batch can be checked against brute force.
    """
    count = 60 if size == "small" else 20_000
    rows = [
        {
            "id": f"rec-{number:06d}",
            "vector": [round(rng.uniform(-1, 1), 6) for _ in range(4)],
            "attrs": {"tag": "even" if number % 2 == 0 else "odd"},
        }
        for number in range(count)
    ]
    queries = []
    for number in range(12 if size == "small" else 200):
        vector = [round(rng.uniform(-1, 1), 6) for _ in range(4)]
        for top_k in ((3,) if number % 3 else (3, 7)):
            ranked = sorted(
                rows,
                key=lambda row: (sum((a - b) ** 2 for a, b in zip(row["vector"], vector, strict=True)), row["id"]),
            )
            queries.append({"vector": vector, "top_k": top_k, "expected": [row["id"] for row in ranked[:top_k]]})
    write_jsonl(directory / "rows.jsonl", rows)
    write_jsonl(directory / "queries.jsonl", queries)
    return Built(files=("rows.jsonl", "queries.jsonl"), rows=len(rows))


def build_named_vectors(directory: Path, size: str, rng: random.Random) -> Built:
    """Records with a default vector and two named vector fields of their own size and metric.

    `title` has 3 dimensions under cosine and `image` has 2 under L2; every third record has
    no `image`. `queries.jsonl` holds a query per field with `expected`, the nearest ids by
    that field's own metric among the records that have it, ties broken by id.
    """
    count = 45 if size == "small" else 10_000
    rows = []
    for number in range(count):
        named = {"title": [round(rng.uniform(-1, 1), 6) for _ in range(3)]}
        if number % 3:
            named["image"] = [round(rng.uniform(-1, 1), 6) for _ in range(2)]
        rows.append(
            {
                "id": f"rec-{number:06d}",
                "vector": [round(rng.uniform(-1, 1), 6) for _ in range(4)],
                "named": named,
            }
        )

    def cosine_distance(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        return 1 - dot / (sum(x * x for x in a) ** 0.5 * sum(y * y for y in b) ** 0.5)

    def l2_squared(a: list[float], b: list[float]) -> float:
        return sum((x - y) ** 2 for x, y in zip(a, b, strict=True))

    queries = []
    for field, dim, distance in (("title", 3, cosine_distance), ("image", 2, l2_squared)):
        for _ in range(4 if size == "small" else 50):
            vector = [round(rng.uniform(-1, 1), 6) for _ in range(dim)]
            having = [row for row in rows if field in row["named"]]
            ranked = sorted(having, key=lambda row: (distance(row["named"][field], vector), row["id"]))
            queries.append({"field": field, "vector": vector, "expected": [row["id"] for row in ranked[:5]]})
    write_jsonl(directory / "rows.jsonl", rows)
    write_jsonl(directory / "queries.jsonl", queries)
    return Built(files=("rows.jsonl", "queries.jsonl"), rows=len(rows))


# --- phase 7: facets, similar items, nearest-first geo ------------------------

FACET_DIM = 4
FACET_ROWS = {"small": 600, "full": 100_000}
FACET_SCHEMA = {"brand": "string", "color": "string", "price": "number", "note": "string"}
FACET_BRANDS = ("acme", "borealis", "cobalt", "delta", "ember", "fjord", "garnet", "harbor")
FACET_COLORS = ("red", "green", "blue", "black", "white")
FACET_BELOW = 500.0


def _facet_attr(
    rng: random.Random, name: str, values: tuple[str, ...], null: float, missing: float
) -> dict:
    """A low-cardinality value, a `null` or no key at all, with skewed weights."""
    draw = rng.random()
    if draw < missing:
        return {}
    if draw < missing + null:
        return {name: None}
    weights = [1.0 / (rank + 1) for rank in range(len(values))]
    return {name: rng.choices(values, weights)[0]}


def _facet_counts(rows: list[dict], field: str, keep: Callable[[dict], bool]) -> dict:
    """What an `eligible` facet must return: values by count then value, and the two gaps."""
    counts: dict[str, int] = {}
    null = missing = 0
    for row in rows:
        attrs = row["attrs"]
        if not keep(attrs):
            continue
        if field not in attrs:
            missing += 1
        elif attrs[field] is None:
            null += 1
        else:
            counts[attrs[field]] = counts.get(attrs[field], 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {"counts": [[value, count] for value, count in ordered], "null": null, "missing": missing}


def build_facet_attributes(directory: Path, size: str, rng: random.Random) -> Built:
    """Low-cardinality attributes with nulls and missing keys, behind a wide `note`.

    `brand` has eight values with a skew, 6% null and 6% missing; `color` has five,
    4% and 4%. Every row has a price and a 120 character note, so reading attributes
    whole costs far more than reading the one column a facet needs. `facets.json`
    holds what each facet must count, over every row and over the rows under a price.
    """
    rows = []
    for number in range(FACET_ROWS[size]):
        attrs = {
            **_facet_attr(rng, "brand", FACET_BRANDS, 0.06, 0.06),
            **_facet_attr(rng, "color", FACET_COLORS, 0.04, 0.04),
            "price": round(rng.uniform(0.0, 1000.0), 2),
            "note": "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789 ", k=120)),
        }
        rows.append(
            {
                "id": f"item-{number:07d}",
                "vector": [round(rng.gauss(0.0, 1.0), 6) for _ in range(FACET_DIM)],
                "attrs": attrs,
            }
        )
    write_jsonl(directory / "rows.jsonl", rows)
    below = lambda attrs: attrs["price"] < FACET_BELOW  # noqa: E731
    everything = lambda attrs: True  # noqa: E731
    facets = {
        "eligible": {f: _facet_counts(rows, f, everything) for f in ("brand", "color")},
        "below": {
            "price_lt": FACET_BELOW,
            "brand": _facet_counts(rows, "brand", below),
        },
    }
    (directory / "facets.json").write_text(json.dumps(facets, indent=2, sort_keys=True) + "\n")
    (directory / "schema.json").write_text(json.dumps(FACET_SCHEMA, indent=2, sort_keys=True) + "\n")
    return Built(files=("rows.jsonl", "facets.json", "schema.json"), rows=len(rows))


SIMILAR_DIM = 4
SIMILAR_ROWS = {"small": 300, "full": 20_000}
SIMILAR_SEEDS = 12
SIMILAR_K = 5


def build_similar_seeds(directory: Path, size: str, rng: random.Random) -> Built:
    """Clustered records on a grid of eighths, and seeds with their exact neighbours.

    Every component is a multiple of 0.125, so squared L2 distances are exact in
    `f32` and `f64` and the answer cannot depend on rounding. Ties fall to the id,
    as the engine's do. `seeds.json` lists each seed and its nearest `SIMILAR_K`
    other records, the seed itself left out.
    """
    centres = [[rng.randrange(-80, 80) / 8 for _ in range(SIMILAR_DIM)] for _ in range(4)]
    rows = []
    for number in range(SIMILAR_ROWS[size]):
        centre = centres[number % len(centres)]
        vector = [centre[axis] + rng.randrange(-16, 17) / 8 for axis in range(SIMILAR_DIM)]
        rows.append({"id": f"rec-{number:06d}", "vector": vector, "attrs": {"group": number % 4}})
    write_jsonl(directory / "rows.jsonl", rows)

    def distance(left: list[float], right: list[float]) -> float:
        return sum((a - b) ** 2 for a, b in zip(left, right, strict=True))

    seeds = []
    for row in rng.sample(rows, SIMILAR_SEEDS):
        ranked = sorted(
            (distance(row["vector"], other["vector"]), other["id"])
            for other in rows
            if other["id"] != row["id"]
        )
        seeds.append({"id": row["id"], "nearest": [identifier for _, identifier in ranked[:SIMILAR_K]]})
    (directory / "seeds.json").write_text(json.dumps(seeds, indent=2, sort_keys=True) + "\n")
    return Built(files=("rows.jsonl", "seeds.json"), rows=len(rows))


RERANK_DIM = 4
RERANK_ROWS = {"small": 2_000, "full": 50_000}
RERANK_QUERIES = {"small": 8, "full": 20}
RERANK_CANDIDATES = 50
RERANK_SCHEMA = {"rating": "number"}


def build_rerank_grades(directory: Path, size: str, rng: random.Random) -> Built:
    """Records with a rating and a text, and queries with a grade for each nearest record.

    Every vector component is a multiple of 0.125, so squared L2 distances are
    exact and ties fall to the id, as the engine's do. A record's grade is its
    rating less two, from 0 to 3, so a model that weighs the rating beats the
    plain nearest-first order. `queries.json` lists each query vector and, for
    its `RERANK_CANDIDATES` nearest records, the feature columns a model is
    fitted on (`distance`, `rating`) beside the `grade`. Records outside that
    list have grade 0.
    """
    rows = []
    for number in range(RERANK_ROWS[size]):
        rating = 1 + rng.randrange(5)
        rows.append(
            {
                "id": f"doc-{number:07d}",
                "vector": [rng.randrange(-16, 17) / 8 for _ in range(RERANK_DIM)],
                "attrs": {"rating": rating},
                "payload": f"document {number} " + "lorem ipsum " * 20,
            }
        )
    write_jsonl(directory / "rows.jsonl", rows)
    queries = []
    for _ in range(RERANK_QUERIES[size]):
        vector = [rng.randrange(-16, 17) / 8 for _ in range(RERANK_DIM)]
        ranked = sorted(
            (sum((a - b) ** 2 for a, b in zip(vector, row["vector"], strict=True)), row["id"], row)
            for row in rows
        )[:RERANK_CANDIDATES]
        queries.append(
            {
                "vector": vector,
                "candidates": [
                    {
                        "id": identifier,
                        "distance": distance,
                        "rating": row["attrs"]["rating"],
                        "grade": row["attrs"]["rating"] - 2 if row["attrs"]["rating"] > 2 else 0,
                    }
                    for distance, identifier, row in ranked
                ],
            }
        )
    (directory / "queries.json").write_text(json.dumps(queries, indent=2, sort_keys=True) + "\n")
    (directory / "schema.json").write_text(json.dumps(RERANK_SCHEMA, indent=2, sort_keys=True) + "\n")
    return Built(files=("rows.jsonl", "queries.json", "schema.json"), rows=len(rows))


GEO_SCHEMES = ("zorder", "lat_band", "cell_1deg", "city_major", "random")
GEO_ROWS = {"small": 2_000, "full": 200_000}
GEO_ORIGINS = {"small": 8, "full": 40}
GEO_CITIES = 20
GEO_SCHEMA = {"loc": "geo_point"}


def _spread(value: int) -> int:
    """Spread the low 16 bits of `value` over the even bits."""
    value &= 0xFFFF
    value = (value | (value << 8)) & 0x00FF00FF
    value = (value | (value << 4)) & 0x0F0F0F0F
    value = (value | (value << 2)) & 0x33333333
    return (value | (value << 1)) & 0x55555555


def _mix(number: int) -> int:
    return ((number * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) ^ (number >> 29)


def _geo_row(scheme: str, number: int, rows: int, rng: random.Random, cities: list[tuple[float, float]]) -> dict:
    """One point in the box 40 to 50 north, 0 to 10 east, and its id under `scheme`."""
    if scheme == "city_major":
        city = number * GEO_CITIES // max(rows, 1)
        lat = min(max(cities[city][0] + (sum(rng.random() for _ in range(4)) - 2.0) * 0.3, 40.0), 50.0)
        lon = min(max(cities[city][1] + (sum(rng.random() for _ in range(4)) - 2.0) * 0.3, 0.0), 10.0)
    else:
        lat, lon = 40.0 + 10.0 * rng.random(), 10.0 * rng.random()
    if scheme == "zorder":
        y, x = int((lat - 40.0) / 10.0 * 65_535), int(lon / 10.0 * 65_535)
        identifier = f"z-{_spread(y) | (_spread(x) << 1):08x}-{number:08d}"
    elif scheme == "lat_band":
        identifier = f"b-{int(lat * 1e4):06d}-{int(lon * 1e4):06d}-{number:08d}"
    elif scheme == "cell_1deg":
        identifier = f"c-{int(lat - 40.0):02d}{int(lon):02d}-{_mix(number):016x}"
    elif scheme == "city_major":
        identifier = f"m-{number * GEO_CITIES // max(rows, 1):02d}-{_mix(number):016x}"
    else:
        identifier = f"r-{_mix(number):016x}"
    return {
        "id": identifier,
        "vector": [0.0, 0.0],
        "attrs": {"loc": {"lat": round(lat, 6), "lon": round(lon, 6)}},
    }


def build_geo_nearest(directory: Path, size: str, rng: random.Random) -> Built:
    """The same kind of points under five id schemes, and seeded origins to ask from.

    How much an id says about where its point is decides whether a block's bounding
    box is small, so how many blocks a nearest-first search can skip. `zorder` leads
    the id with the point's Morton code, `lat_band` with the latitude, `cell_1deg`
    with its one-degree cell, `city_major` with the city the point was drawn around,
    `random` with a hash (no locality).
    """
    rows = GEO_ROWS[size]
    cities = [(41.0 + 8.0 * rng.random(), 1.0 + 8.0 * rng.random()) for _ in range(GEO_CITIES)]
    files = []
    for scheme in GEO_SCHEMES:
        points = [_geo_row(scheme, number, rows, rng, cities) for number in range(rows)]
        write_jsonl(directory / f"geo-{scheme}.jsonl", points)
        files.append(f"geo-{scheme}.jsonl")
    origins = [[round(40.0 + 10.0 * rng.random(), 6), round(10.0 * rng.random(), 6)] for _ in range(GEO_ORIGINS[size])]
    (directory / "origins.json").write_text(json.dumps(origins, indent=2) + "\n")
    (directory / "schema.json").write_text(json.dumps(GEO_SCHEMA, indent=2, sort_keys=True) + "\n")
    return Built(files=(*files, "origins.json", "schema.json"), rows=rows * len(GEO_SCHEMES))


GRAPH_DIM = 16
GRAPH_ENTITIES = {"small": 400, "full": 4_000}
GRAPH_QUERIES = {"small": 8, "full": 20}
GRAPH_HUB_EDGES = {"small": 300, "full": 1_200}
GRAPH_PER_COMMUNITY = 50
GRAPH_CHUNKS_PER_ENTITY = 5
GRAPH_RELATIONS = ("works_with", "part_of", "cites", "located_in", "owned_by")
GRAPH_SCHEMA = {
    "edges": {
        "src": {"type": "string", "indexed": True},
        "dst": {"type": "string", "indexed": True},
        "rel": "string",
        "weight": "number",
    },
    "chunks": {"link": {"type": "set<string>", "indexed": True}, "community": "string"},
}


def _graph_unit(rng: random.Random, dim: int) -> list[float]:
    return _graph_normal([rng.random() - 0.5 for _ in range(dim)])


def _graph_normal(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm > 0 else vector


def _graph_noisy(rng: random.Random, base: list[float], amplitude: float) -> list[float]:
    return _graph_normal([x + (rng.random() - 0.5) * amplitude for x in base])


def _graph_round(vector: list[float]) -> list[float]:
    return [round(x, 6) for x in vector]


def build_graph_walk(directory: Path, size: str, rng: random.Random) -> Built:
    """Entities in communities, edge records between them and chunks that name entities.

    An edge is a record with a one-dimensional vector and indexed `src` and `dst`;
    a chunk lists the entities it mentions in the indexed `link` set and the community
    of the entity it is about in `community`, the field a group cap counts. Most edges stay
    inside a community, a few cross it, and two hubs have more edges than a walk's
    fan-out keeps. A query asks for what is connected to one entity: a chunk that
    mentions it has grade 2, a chunk that mentions one of its neighbours grade 1, and
    `bridge` lists the grade 1 chunks that reach across a community. Similarity to the
    entity's own vector finds the grade 2 chunks and buries most of the others.
    """
    entities = GRAPH_ENTITIES[size]
    communities = max(entities // GRAPH_PER_COMMUNITY, 2)
    per = entities // communities

    def community_of(entity: int) -> int:
        return min(entity // per, communities - 1)

    def members(community: int) -> tuple[int, int]:
        low = community * per
        return low, (entities - low if community == communities - 1 else per)

    centroids = [_graph_unit(rng, GRAPH_DIM) for _ in range(communities)]
    comm = [community_of(entity) for entity in range(entities)]
    vectors = [_graph_noisy(rng, centroids[c], 0.5) for c in comm]

    edges: dict[tuple[int, int, str], float] = {}

    def add(src: int, dst: int, rel: str) -> bool:
        if src == dst or (src, dst, rel) in edges:
            return False
        edges[(src, dst, rel)] = round(0.1 + 0.9 * rng.random(), 3)
        return True

    for src in range(entities):
        low, count = members(comm[src])
        for _ in range(3):
            add(src, low + rng.randrange(count), GRAPH_RELATIONS[rng.randrange(len(GRAPH_RELATIONS))])
    for _ in range(entities * 3 // 20):
        a, b = rng.randrange(entities), rng.randrange(entities)
        if comm[a] != comm[b]:
            add(a, b, "bridges_to")
    hubs = [0, min(per, entities - 1)]
    for hub in hubs:
        added = 0
        while added < min(GRAPH_HUB_EDGES[size], entities - 1):
            added += add(hub, rng.randrange(entities), "hub_link")

    neighbours: list[set[int]] = [set() for _ in range(entities)]
    for src, dst, _ in edges:
        neighbours[src].add(dst)
        neighbours[dst].add(src)

    chunks: list[tuple[str, list[int], list[float]]] = []
    for anchor in range(entities):
        low, count = members(comm[anchor])
        for k in range(GRAPH_CHUNKS_PER_ENTITY):
            linked = [anchor]
            for _ in range(1 + rng.randrange(3)):
                other = low + rng.randrange(count)
                if other not in linked:
                    linked.append(other)
            mean = [sum(vectors[e][axis] for e in linked) / len(linked) for axis in range(GRAPH_DIM)]
            chunks.append((f"c{anchor:05d}_{k}", linked, _graph_noisy(rng, mean, 0.1)))

    eligible = [
        e
        for e in range(entities)
        if 1 <= len(neighbours[e]) <= 40 and any(comm[o] != comm[e] for o in neighbours[e])
    ]
    queries = []
    for _ in range(GRAPH_QUERIES[size]):
        seed = eligible[rng.randrange(len(eligible))]
        grades, bridge = {}, []
        for identifier, linked, _ in chunks:
            if seed in linked:
                grades[identifier] = 2
            elif any(e in neighbours[seed] for e in linked):
                grades[identifier] = 1
                if any(e in neighbours[seed] and comm[e] != comm[seed] for e in linked):
                    bridge.append(identifier)
        queries.append(
            {
                "seed": f"e{seed:05d}",
                "vector": _graph_round(_graph_noisy(rng, vectors[seed], 0.1)),
                "grades": grades,
                "bridge": sorted(bridge),
            }
        )

    write_jsonl(
        directory / "edges.jsonl",
        [
            {
                "id": f"e{src:05d}|{rel}|e{dst:05d}",
                "vector": [0.0],
                "attrs": {"src": f"e{src:05d}", "dst": f"e{dst:05d}", "rel": rel, "weight": weight},
            }
            for (src, dst, rel), weight in edges.items()
        ],
    )
    write_jsonl(
        directory / "chunks.jsonl",
        [
            {
                "id": identifier,
                "vector": _graph_round(vector),
                "attrs": {"link": [f"e{e:05d}" for e in linked], "community": f"k{comm[linked[0]]}"},
            }
            for identifier, linked, vector in chunks
        ],
    )
    (directory / "queries.json").write_text(json.dumps(queries, indent=2, sort_keys=True) + "\n")
    (directory / "hubs.json").write_text(json.dumps([f"e{hub:05d}" for hub in hubs]) + "\n")
    (directory / "schema.json").write_text(json.dumps(GRAPH_SCHEMA, indent=2, sort_keys=True) + "\n")
    return Built(
        files=("edges.jsonl", "chunks.jsonl", "queries.json", "hubs.json", "schema.json"),
        rows=len(edges) + len(chunks),
    )


REGISTRY: tuple[Dataset, ...] = (
    Dataset(
        name="filters",
        since="0.1.0",
        summary="Typed attributes with skewed values for filters: a rare tag, a common tag, a price range",
        build=build_filters,
        shown_by="py-itzma/demos/filters.py",
        readme="Filtering",
    ),
    Dataset(
        name="wal-keys",
        since="0.1.0",
        summary="Keyed writes with repeated ids, retried keys and ids of 1 and 512 bytes, for the WAL, idempotency keys and fences",
        build=build_wal_keys,
        shown_by="py-itzma/demos/wal_keys.py",
        readme="Writing",
    ),
    Dataset(
        name="bounded-reads",
        since="0.1.0",
        summary="A namespace bigger than a low read budget, for bounded reads and read-your-writes",
        build=build_bounded_reads,
        shown_by="py-itzma/demos/bounded_reads.py",
        readme="Caching and read budgets",
    ),
    Dataset(
        name="compaction-shadowing",
        since="0.1.0",
        summary="Writes with overlapping id ranges and deletes, so compaction and merges have newer data shadowing older",
        build=build_compaction_shadowing,
        shown_by="py-itzma/demos/compaction_shadowing.py",
        readme="Compaction, garbage collection and maintenance",
    ),
    Dataset(
        name="lifecycle",
        since="0.1.0",
        summary="Overlapping writes and deletes for a namespace's whole life: compaction, GC, a lost manifest, recovery and inspect",
        build=build_lifecycle,
        shown_by="crates/itzma-core/examples/lifecycle.rs",
        readme="Compaction, garbage collection and maintenance",
    ),
    Dataset(
        name="columnar-ingest",
        since="0.1.0",
        summary="The same rows as dicts, numpy columns, an Arrow table and a streamed Arrow reader, for columnar ingest and the Python bridge's input",
        build=build_columnar_ingest,
        shown_by="py-itzma/demos/columnar_ingest.py",
        readme="Writing",
    ),
    Dataset(
        name="segment-format-3",
        since="0.1.0",
        summary="Every attribute type with missing values, sorted by price and shuffled, with the count each filter must return, for typed columns and zone maps",
        build=build_segment_format_3,
        shown_by="crates/itzma-core/examples/segment_format.rs",
        readme="Storage layout and formats",
    ),
    Dataset(
        name="sparse-vectors",
        since="0.1.0",
        summary="Rows with a sparse vector whose terms follow a Zipf law, so a few terms overlap almost everywhere, and sparse queries",
        build=build_sparse_vectors,
        shown_by="py-itzma/demos/sparse_vectors.py",
        readme="Sparse vectors",
    ),
    Dataset(
        name="ann-clusters",
        since="0.1.0",
        summary="Gaussian clusters in 128 dimensions with each query's true nearest neighbours, to measure the recall of SQ8 and HNSW",
        build=build_ann_clusters,
        shown_by="py-itzma/demos/ann_recall.py",
        readme="Indexing",
    ),
    Dataset(
        name="zipf-queries",
        since="0.1.0",
        summary="Rows and a Zipf query log, where a few queries repeat all the time, for the fetch planner, the RAM cache, the decoded cache and the compute pool",
        build=build_zipf_queries,
        shown_by="crates/itzma-core/examples/caches.rs",
        readme="Caching and read budgets",
    ),
    Dataset(
        name="flat-search",
        since="0.1.0",
        summary="Small sets for each metric with ties, a zero vector and huge and near-zero values, for flat search and the kernels",
        build=build_flat_search,
        shown_by="py-itzma/demos/flat_search.py",
        readme="Querying",
    ),
    Dataset(
        name="diverse-clusters",
        since="0.5.0",
        summary="A leading cluster of near-duplicate vectors and two smaller groups to exercise expansion",
        build=build_diverse_clusters,
        shown_by="py-itzma/tests/test_synthetic_diverse_clusters.py",
        readme="Diversity and expansion",
    ),
    Dataset(
        name="record-payloads",
        since="0.6.0",
        summary="Records whose payload is absent, empty, a line, a paragraph or a long page, for payload storage and reads",
        build=build_record_payloads,
        shown_by="py-itzma/tests/test_synthetic_record_payloads.py",
        readme="Record payloads",
    ),
    Dataset(
        name="chunked-documents",
        since="0.6.0",
        summary="Parent documents split into numbered chunks with a parent record each and queries copied from chunks, for context assembly",
        build=build_chunked_documents,
        shown_by="py-itzma/tests/test_synthetic_chunked_documents.py",
        readme="Context assembly",
    ),
    Dataset(
        name="batch-queries",
        since="0.6.0",
        summary="Overlapping dense queries, some repeated at another depth, with each one's brute-force answer, for batch search on one snapshot",
        build=build_batch_queries,
        shown_by="py-itzma/tests/test_synthetic_batch_queries.py",
        readme="Batch search",
    ),
    Dataset(
        name="named-vectors",
        since="0.6.0",
        summary="Records with a default vector and two named vector fields of their own dimension and metric, one missing on every third record, with each field's brute-force answer",
        build=build_named_vectors,
        shown_by="py-itzma/tests/test_synthetic_named_vectors.py",
        readme="Named vector fields",
    ),
    Dataset(
        name="ranked-documents",
        since="0.5.0",
        summary="Dense vectors, timestamps, and points for score boosts, thresholds, and pins",
        build=build_ranked_documents,
        shown_by="py-itzma/tests/test_synthetic_ranked_documents.py",
        readme="Ranking controls",
    ),
    Dataset(
        name="hybrid-documents",
        since="0.5.0",
        summary="Dense and sparse queries with different first choices and one record strong in both",
        build=build_hybrid_documents,
        shown_by="py-itzma/tests/test_synthetic_hybrid_documents.py",
        readme="Hybrid search",
    ),
    Dataset(
        name="geo-catalogue",
        since="0.5.0",
        summary="An indexed catalogue with points on both sides of the antimeridian and a missing location",
        build=build_geo_catalogue,
        shown_by="py-itzma/tests/test_synthetic_geo_catalogue.py",
        readme="Record lookup and geographic filters",
    ),
    Dataset(
        name="search-snapshots",
        since="0.5.0",
        summary="Dense vectors with tied scores for snapshot, exhaustive search, and trace checks",
        build=build_flat_search,
        shown_by="py-itzma/tests/test_synthetic_search_snapshots.py",
        readme="Search with snapshots and tracing",
    ),
    Dataset(
        name="store-blobs",
        since="0.2.0",
        summary="Blobs sized on the edges of a multipart part and of two parts, with ranged and suffix reads on those edges, for the store adapters and the conformance suite",
        build=build_store_blobs,
        shown_by="crates/itzma-core/examples/store_blobs.rs",
        readme="Storage backends",
    ),
    Dataset(
        name="small-batches",
        since="0.3.0",
        summary="Many small writes, one WAL object each, for the maintenance lease, bounded staleness and the IO gate",
        build=build_small_batches,
        shown_by="py-itzma/demos/small_batches.py",
        readme="Compaction, garbage collection and maintenance",
    ),
    Dataset(
        name="sparse-score-order",
        since="0.3.1",
        summary="An indexed sparse query sums a row's terms in ascending term id, so it scores the flat path's bits",
        test_only="same bits on every run; the test builds its own sparse data, `tests/sparse_query.rs`",
    ),
    Dataset(
        name="write-key-body-compare",
        since="0.3.1",
        summary="A write key reused for a different batch of the same size is a conflict, not a retry",
        test_only="a refusal with nothing to show; `tests/wal.rs`",
    ),
    Dataset(
        name="merge-budget-fit",
        since="0.3.1",
        summary="Merge groups are sized by what each segment charges, so no group goes past the read budget",
        test_only="a limit that is never reached; `tests/compaction.rs` and the planner's unit tests",
    ),
    Dataset(
        name="align-behind-cache",
        since="0.3.1",
        summary="Block reads are rounded out to the fetch policy's align only behind a cache, so an uncached filter reads exact bytes",
        build=build_align_behind_cache,
        shown_by="crates/itzma-core/examples/align.rs",
        readme="Caching and read budgets",
    ),
    Dataset(
        name="block-verdicts",
        since="0.3.1",
        summary="On segment format 3 a filter skips blocks by zone map and evaluates the rest on columns, reading attributes only for matching rows",
        build=build_block_verdicts,
        shown_by="crates/itzma-core/examples/block_verdicts.rs",
        readme="Filtering",
    ),
    Dataset(
        name="upload-checksums",
        since="0.4.0",
        summary="Every S3 PUT and multipart part carries a SHA-256 and every Azure write a Content-MD5, so a body damaged on the way is refused",
        test_only="moves no data a chart could show; unit tests in the adapters' `src/store.rs` and live runs in `tests/aws.rs` and `tests/azure.rs` (`make test-aws`, `make test-azure`)",
    ),
    Dataset(
        name="hnsw-resume",
        since="0.3.1",
        summary="A widening HNSW query resumes its walk instead of starting a fresh search",
        test_only="same rows as a fresh search, speedup not measured; unit tests in `src/domain/dense/index/hnsw.rs`",
    ),
    Dataset(
        name="attr-indexes",
        since="0.4.0",
        summary="Rows whose indexed attributes have 1:1, 1,000 and 10 distinct values and a price range, with the count each filter must return, for attribute indexes",
        build=build_attr_indexes,
        shown_by="crates/itzma-core/examples/attr_index.rs",
        readme="Attribute indexes",
    ),
    Dataset(
        name="streamed-uploads",
        since="0.4.0",
        summary="Rows with incompressible attributes, enough that a segment is large, to compare a streamed upload with one PUT",
        build=build_streamed_uploads,
        shown_by="crates/itzma-core/examples/streamed_upload.rs",
        readme="Compaction, garbage collection and maintenance",
    ),
    Dataset(
        name="public-scan",
        since="0.4.0",
        summary="Rows read back in id order, with the count of every read worked out, to compare one scan with paging filter",
        build=build_public_scan,
        shown_by="crates/itzma-core/examples/scan.rs",
        readme="Scanning",
    ),
    Dataset(
        name="cache-owner",
        since="0.4.0",
        summary="The rows of two stores with a namespace of one name and the same layout, to share one NVMe cache directory with and without an owner",
        build=build_cache_owner,
        shown_by="crates/itzma-core/examples/cache_owner.rs",
        readme="Caching and read budgets",
    ),
    Dataset(
        name="facet-attributes",
        since="0.7.0",
        summary="Low-cardinality brand and colour attributes with nulls and missing keys behind a wide note, with each facet's expected counts, for facets and the cost of reading their column",
        build=build_facet_attributes,
        shown_by="crates/itzma-core/examples/facet_cost.rs",
        readme="Facets",
    ),
    Dataset(
        name="similar-seeds",
        since="0.7.0",
        summary="Clustered records on a grid of eighths and seeds with their exact nearest neighbours, for similar-item search",
        build=build_similar_seeds,
        shown_by="py-itzma/tests/test_synthetic_similar_seeds.py",
        readme="Similar items",
    ),
    Dataset(
        name="geo-nearest",
        since="0.7.0",
        summary="Points under five id schemes, from Morton order to a hash, and seeded origins, to see how many blocks nearest-first geo search can skip",
        build=build_geo_nearest,
        shown_by="crates/itzma-core/examples/geo_sweep.rs",
        readme="Nearest-first geographic search",
    ),
    Dataset(
        name="rerank-grades",
        since="0.7.0",
        summary="Records with a rating and a text, and queries whose nearest records carry a grade and the feature columns a model is fitted on, to see what a rerank window reads",
        build=build_rerank_grades,
        shown_by="crates/itzma-core/examples/rerank_cost.rs",
        readme="Reranking",
    ),
    Dataset(
        name="graph-walk",
        since="0.8.0",
        summary="Entities in communities, edge records between them and chunks that name entities, with each query's graded answers and the two hubs whose edges outnumber a walk's fan-out, to see what a graph walk finds that similarity buries and what it reads",
        build=build_graph_walk,
        shown_by="crates/itzma-core/examples/graph_cost.rs",
        readme="Graph retrieval",
    ),
)


# --- driver ------------------------------------------------------------------


def find(name: str) -> Dataset:
    for dataset in REGISTRY:
        if dataset.name == name:
            return dataset
    known = ", ".join(d.name for d in REGISTRY)
    raise SyntheticError(f"no dataset named {name!r} (known: {known})")


def rng_for(name: str) -> random.Random:
    # A str seed is hashed with SHA-512 by `random`, the same on every Python.
    return random.Random(f"itzma-synthetic/{name}")


def command_line(dataset: Dataset, size: str) -> str:
    return f"python3 scripts/synthetic.py build --only {dataset.name} --size {size}"


def build_one(dataset: Dataset, size: str, out: Path) -> dict:
    directory = out / dataset.name
    directory.mkdir(parents=True, exist_ok=True)
    built = dataset.build(directory, size, rng_for(dataset.name))
    meta = {
        "name": dataset.name,
        "since": dataset.since,
        "size": size,
        "rows": built.rows,
        "summary": dataset.summary,
        "files": {name: sha256(directory / name) for name in sorted(built.files)},
    }
    (directory / META).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    (directory / "README.md").write_text(readme(dataset, meta, size))
    return meta


def readme(dataset: Dataset, meta: dict, size: str) -> str:
    lines = [
        f"# {dataset.name}",
        "",
        dataset.summary + ".",
        "",
        f"Since itzma {dataset.since}. Size `{size}`, {meta['rows']} rows.",
        "",
        "Rebuild:",
        "",
        "```sh",
        command_line(dataset, size),
        "```",
        "",
        "| file | sha256 |",
        "|---|---|",
    ]
    lines += [f"| `{name}` | `{digest}` |" for name, digest in meta["files"].items()]
    return "\n".join(lines) + "\n"


def write_index(out: Path) -> None:
    """INDEX.md lists every dataset built under `out`, in registry order."""
    metas = {}
    for dataset in REGISTRY:
        path = out / dataset.name / META
        if path.exists():
            metas[dataset.name] = json.loads(path.read_text())
    lines = [
        "# Synthetic data",
        "",
        "Generated by `scripts/synthetic.py`. Not committed.",
        "",
        "| dataset | since | size | rows | what |",
        "|---|---|---|---|---|",
    ]
    for dataset in REGISTRY:
        meta = metas.get(dataset.name)
        if dataset.test_only:
            lines.append(
                f"| {dataset.name} | {dataset.since} | - | - | {dataset.summary} "
                f"(test only: {dataset.test_only}) |"
            )
        elif meta:
            lines.append(
                f"| [{dataset.name}]({dataset.name}/README.md) | {meta['since']} | "
                f"{meta['size']} | {meta['rows']} | {meta['summary']} |"
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "INDEX.md").write_text("\n".join(lines) + "\n")


def build(names: list[str] | None, size: str, out: Path) -> list[dict]:
    """Build the named datasets, or all of them when `names` is None."""
    if size not in SIZES:
        raise SyntheticError(f"size must be one of {', '.join(SIZES)}")
    chosen = [d for d in REGISTRY if d.build] if names is None else [find(name) for name in names]
    for dataset in chosen:
        if dataset.test_only:
            raise SyntheticError(
                f"{dataset.name} is test only ({dataset.test_only}); it has no dataset"
            )
    metas = [build_one(dataset, size, out) for dataset in chosen]
    write_index(out)
    return metas


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the registry")
    builder = commands.add_parser("build", help="generate datasets")
    which = builder.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true")
    which.add_argument("--only", nargs="+", metavar="NAME")
    builder.add_argument("--size", choices=SIZES, default="small")
    builder.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            for dataset in REGISTRY:
                kind = "  [test only]" if dataset.test_only else ""
                print(f"{dataset.name:<24} {dataset.since:<7} {dataset.summary}{kind}")
            return 0
        for meta in build(None if args.all else args.only, args.size, args.out):
            print(f"{meta['name']}: {meta['rows']} rows ({meta['size']})")
    except SyntheticError as error:
        print(f"synthetic: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
