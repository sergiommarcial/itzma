"""Namespace.scan: typed Arrow batches, ranges in parallel, sync and async."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import uuid

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from conftest import S3_ENDPOINT, Model, random_rows, schema

import itzma
from itzma import attr

BAD_ARGS = [
    {"parallel": 0},
    {"parallel": -1},
    {"parallel": 1025},
    {"read_ahead": 0},
    {"read_ahead": -1},
    {"columns": ["nope"]},
    {"batch_rows": 0},
    {"batch_rows": -1},
    {"batch_rows": 65537},
    {"limit": -1},
]

COLUMNS = ["id", "vector", "flag", "labels", "scores", "tag", "year", "sparse"]


def build(
    store: itzma.Store, ns_id: str, n: int = 900, compact: bool = True
) -> tuple[itzma.Namespace, Model]:
    ns = itzma.Namespace.create(store, ns_id, schema())
    model = Model()
    for part in range(3):
        rows = random_rows(n // 3, seed=part, prefix=f"p{part}-")
        ns.upsert(rows)
        model.upsert(rows)
        if compact:
            ns.compact()
    return ns, model


def table(reader: itzma.ScanReader) -> pa.Table:
    return pa.Table.from_batches(
        [pa.record_batch(b) for b in reader], schema=pa.schema(reader.schema)
    )


def assert_matches(t: pa.Table, model: Model) -> None:
    ids = sorted(model.docs)
    assert t.column("id").to_pylist() == ids
    vectors = np.asarray(t.column("vector").to_pylist(), dtype=np.float32)
    want = np.asarray([model.docs[i]["vector"] for i in ids], dtype=np.float32)
    np.testing.assert_array_equal(vectors, want)
    assert t.column("year").to_pylist() == [float(model.docs[i]["attrs"]["year"]) for i in ids]
    assert t.column("labels").to_pylist() == [model.docs[i]["attrs"]["labels"] for i in ids]


@pytest.mark.parametrize("parallel", [1, 4, 64])
def test_scan_equals_the_model(cas_store: itzma.Store, ns_id: str, parallel: int) -> None:
    ns, model = build(cas_store, ns_id)
    t = table(ns.scan(batch_rows=97, parallel=parallel))
    assert t.column_names == COLUMNS
    assert_matches(t, model)


def test_scan_after_index_and_with_a_tail(cas_store: itzma.Store, ns_id: str) -> None:
    ns, model = build(cas_store, ns_id)
    ns.index(min_rows=1)
    extra = random_rows(50, seed=9, prefix="tail-")
    ns.upsert(extra)
    model.upsert(extra)
    ns.delete(["p0-00001"])
    model.delete(["p0-00001"])
    assert_matches(table(ns.scan(parallel=4)), model)


async def test_async_scan_equals_sync(cas_store: itzma.Store, ns_id: str) -> None:
    sync_ns, model = build(cas_store, ns_id)
    ns = await itzma.AsyncNamespace.open(cas_store, ns_id)
    batches = []
    async with await ns.scan(parallel=4, batch_rows=100) as reader:
        async for b in reader:
            batches.append(pa.record_batch(b))
    assert_matches(pa.Table.from_batches(batches), model)


def test_projection_where_and_bounds(cas_store: itzma.Store, ns_id: str) -> None:
    ns, model = build(cas_store, ns_id)
    t = table(
        ns.scan(columns=["tag"], where=attr("tag").eq("a"), after="p1", until="p2", parallel=4)
    )
    assert t.column_names == ["id", "tag"]
    want = sorted(i for i, d in model.docs.items() if "p1" < i <= "p2" and d["attrs"]["tag"] == "a")
    assert t.column("id").to_pylist() == want
    assert set(t.column("tag").to_pylist()) == {"a"}


def test_limit(cas_store: itzma.Store, ns_id: str) -> None:
    ns, model = build(cas_store, ns_id)
    t = table(ns.scan(limit=123, batch_rows=50, parallel=4))
    assert t.column("id").to_pylist() == sorted(model.docs)[:123]
    assert table(ns.scan(limit=0)).num_rows == 0


def test_empty_namespace_has_a_schema(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, schema())
    reader = ns.scan(parallel=4)
    assert pa.schema(reader.schema).names == COLUMNS
    assert list(reader) == []
    assert pl.DataFrame(ns.scan()).columns == COLUMNS


def test_reader_feeds_pyarrow_and_polars(cas_store: itzma.Store, ns_id: str) -> None:
    ns, model = build(cas_store, ns_id)
    assert ns.scan().to_arrow().num_rows == len(model.docs)
    df = ns.scan().to_polars()
    assert df.schema["vector"] == pl.Array(pl.Float32, 4)
    assert df.height == len(model.docs)


def test_vectors_are_not_copied_into_polars(cas_store: itzma.Store, ns_id: str) -> None:
    ns, _ = build(cas_store, ns_id)
    batch = pa.record_batch(next(iter(ns.scan(batch_rows=50))))
    before = batch.column("vector").values.buffers()[1].address
    df = pl.from_arrow(batch, rechunk=False)
    assert isinstance(df, pl.DataFrame)
    after = df["vector"].to_arrow().values.buffers()[1].address
    assert before == after


def test_renamed_fields(store: itzma.Store, ns_id: str) -> None:
    attrs = {"id": itzma.AttrType.STRING, "vector": itzma.AttrType.NUMBER}
    ns = itzma.Namespace.create(
        store, ns_id, itzma.Schema(dim=2, metric=itzma.Metric.L2, attrs=attrs)
    )
    ns.upsert([{"id": "a", "vector": [1.0, 2.0], "attrs": {"id": "x", "vector": 3}}])
    t = table(ns.scan(columns=["attr_id", "attr_vector"]))
    assert t.column_names == ["id", "attr_id", "attr_vector"]
    assert t.column("attr_id").to_pylist() == ["x"]


@pytest.mark.parametrize("kwargs", BAD_ARGS)
def test_bad_arguments_are_refused_before_io(store: itzma.Store, ns_id: str, kwargs: dict) -> None:
    ns = itzma.Namespace.create(store, ns_id, schema())
    with pytest.raises(itzma.InvalidQuery):
        ns.scan(**kwargs)


@pytest.mark.parametrize("kwargs", BAD_ARGS)
async def test_bad_arguments_are_refused_before_io_async(
    store: itzma.Store, ns_id: str, kwargs: dict
) -> None:
    await itzma.AsyncNamespace.create(store, ns_id, schema())
    ns = await itzma.AsyncNamespace.open(store, ns_id)
    with pytest.raises(itzma.InvalidQuery):
        await ns.scan(**kwargs)


def test_columns_must_be_a_list(store: itzma.Store, ns_id: str) -> None:
    ns = itzma.Namespace.create(store, ns_id, schema())
    with pytest.raises(itzma.InvalidInput):
        ns.scan(columns="tag")


def test_breaking_out_cancels_and_the_namespace_still_works(
    cas_store: itzma.Store, ns_id: str
) -> None:
    ns, model = build(cas_store, ns_id)
    for _ in ns.scan(batch_rows=10, parallel=4):
        break
    gc.collect()
    with ns.scan(batch_rows=10, parallel=4) as reader:
        next(iter(reader))
    assert list(reader) == [], "a closed reader handed out more batches"
    assert table(ns.scan()).num_rows == len(model.docs)


EXIT_SCRIPT = """
import sys, time
import itzma
from conftest import random_rows, schema

ns = itzma.Namespace.create(itzma.Store("memory://"), "exit", schema())
for part in range(3):
    ns.upsert(random_rows(300, seed=part, prefix=f"p{part}-"))
    ns.compact()
for _ in ns.scan(batch_rows=10, parallel=4, read_ahead=1):
    break
held = ns.scan(batch_rows=10, parallel=4, read_ahead=1)
next(held)
print(time.time(), flush=True)
"""


def test_exit_after_breaking_out_of_a_scan_is_quick() -> None:
    tests = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(
        [sys.executable, "-c", EXIT_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
        cwd=tests,
        timeout=60,
    )
    ended = time.time()
    exiting = float(out.stdout.split()[-1])
    assert ended - exiting < 5, f"the process took {ended - exiting:.1f} s to exit"


async def test_cancelling_an_async_scan(cas_store: itzma.Store, ns_id: str) -> None:
    import asyncio

    _, model = build(cas_store, ns_id)
    ns = await itzma.AsyncNamespace.open(cas_store, ns_id)
    started = asyncio.Event()

    reader = await ns.scan(batch_rows=5, parallel=4, read_ahead=1)

    async def consume() -> None:
        async for _ in reader:
            started.set()
            await asyncio.sleep(0.01)

    task = asyncio.create_task(consume())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await reader.aclose()
    rows = 0
    async for b in await ns.scan():
        rows += pa.record_batch(b).num_rows
    assert rows == len(model.docs)


def test_writes_during_a_parallel_scan_never_repeat_an_id(
    cas_store: itzma.Store, ns_id: str
) -> None:
    ns, _ = build(cas_store, ns_id, n=3000)
    stop = threading.Event()

    def writer() -> None:
        i = 0
        while not stop.is_set():
            ns.upsert(random_rows(20, seed=100 + i, prefix=f"w{i:03d}-"))
            i += 1

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        ids = table(ns.scan(batch_rows=37, parallel=4, read_ahead=1)).column("id").to_pylist()
    finally:
        stop.set()
        thread.join()
    assert ids == sorted(set(ids))


@pytest.mark.skipif(sys.platform == "win32", reason="no fork on Windows")
@pytest.mark.filterwarnings("ignore:.*use of fork:DeprecationWarning")
def test_a_scan_after_fork_is_refused(cas_store: itzma.Store, ns_id: str) -> None:
    ns, _ = build(cas_store, ns_id)
    reader = ns.scan()
    pid = os.fork()
    if pid == 0:
        try:
            next(iter(reader))
            os._exit(1)
        except itzma.ItzmaError:
            os._exit(0)
        except BaseException:
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(status) == 0
    reader.close()


def test_close_from_another_thread_ends_the_scan_early(cas_store: itzma.Store, ns_id: str) -> None:
    ns, model = build(cas_store, ns_id)
    reader = ns.scan(batch_rows=1, parallel=4, read_ahead=1)
    first = threading.Event()
    rows = 0

    def consume() -> None:
        nonlocal rows
        for b in reader:
            rows += pa.record_batch(b).num_rows
            first.set()
            time.sleep(0.005)

    thread = threading.Thread(target=consume)
    thread.start()
    assert first.wait(10)
    reader.close()
    thread.join(5)
    assert not thread.is_alive()
    assert rows < len(model.docs)


def test_a_failed_batch_finishes_the_reader(cas_store: itzma.Store, ns_id: str) -> None:
    build(cas_store, ns_id)
    ns = itzma.Namespace.open(cas_store, ns_id, read_budget=1024)
    with ns.scan(batch_rows=100, parallel=1) as reader:
        with pytest.raises(itzma.ReadBudgetExceeded):
            next(reader)
        with pytest.raises(StopIteration):
            next(reader)


async def test_a_failed_batch_finishes_the_async_reader(cas_store: itzma.Store, ns_id: str) -> None:
    build(cas_store, ns_id)
    ns = await itzma.AsyncNamespace.open(cas_store, ns_id, read_budget=1024)
    async with await ns.scan(batch_rows=100, parallel=1) as reader:
        with pytest.raises(itzma.ReadBudgetExceeded):
            await reader.__anext__()
        with pytest.raises(StopAsyncIteration):
            await reader.__anext__()


@pytest.mark.skipif(S3_ENDPOINT is None, reason="needs ITZMA_TEST_S3_ENDPOINT")
def test_memory_stays_bounded() -> None:
    bucket = os.environ.get("ITZMA_TEST_S3_BUCKET", "itzma-test")
    url = f"s3://{bucket}/scanmem-{uuid.uuid4().hex[:12]}"
    s3 = dict(
        endpoint=S3_ENDPOINT,
        region="us-east-1",
        access_key_id=os.environ.get("ITZMA_TEST_S3_ACCESS_KEY", "itzma"),
        secret_access_key=os.environ.get("ITZMA_TEST_S3_SECRET_KEY", "itzma-test-secret"),
        allow_http=True,
        env=False,
    )
    dim, rows = 128, 400_000
    ns = itzma.Namespace.create(
        itzma.Store(url, **s3), "scanmem", itzma.Schema(dim=dim, metric=itzma.Metric.L2)
    )
    rng = np.random.default_rng(0)
    for start in range(0, rows, 50_000):
        v = rng.standard_normal((50_000, dim), dtype=np.float32)
        ids = pa.array([f"d{start + i:07d}" for i in range(50_000)])
        vectors = pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), dim)
        ns.upsert(pa.table({"id": ids, "vector": vectors}))
        ns.compact()
    script = textwrap.dedent(
        """
        import resource, sys, json
        import itzma
        import pyarrow as pa
        ns = itzma.Namespace.open(itzma.Store(sys.argv[1], **json.loads(sys.argv[2])), "scanmem")
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rows = sum(pa.record_batch(batch).num_rows for batch in ns.scan(parallel=4, read_ahead=2))
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Bytes on macOS, KiB on Linux.
        print(rows, (after - before) * (1 if sys.platform == "darwin" else 1024))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script, url, json.dumps(s3)],
        capture_output=True,
        text=True,
        check=True,
    )
    scanned, grew = (int(x) for x in out.stdout.split())
    assert scanned == rows
    # 13 batches (parallel * (read_ahead + 1) + 1) of
    # 8,192 rows * (512 B of vector + 8 B of id + an i32 offset each for the
    # id and the sparse column) = 4.1 MiB each, about 54 MiB, plus the merge's
    # windows: four ranges over eight disjoint segments reach 11 segment
    # windows of 1 MiB stored, about 1.4 MiB held each = about 15 MiB, plus
    # about 15 MiB of runtime, pool and reads in flight. About 84 MiB;
    # measured 83.5 to 86.3 MiB on MinIO. 100 MiB is that and about 15% more.
    assert grew < 100 * 1024 * 1024, f"the scan grew the peak RSS by {grew} bytes"
