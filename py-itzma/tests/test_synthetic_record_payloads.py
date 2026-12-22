"""Write the generated records with every kind of payload, fold them, and read them back."""

import json
from pathlib import Path

import synthetic

import itzma


def test_every_kind_of_payload_survives_a_fold(tmp_path: Path) -> None:
    synthetic.build(["record-payloads"], "small", tmp_path)
    rows_file = tmp_path / "record-payloads" / "rows.jsonl"
    rows = [json.loads(line) for line in rows_file.read_text().splitlines()]
    schema = itzma.Schema(dim=4, metric=itzma.Metric.L2, attrs={"kind": itzma.AttrType.STRING})
    ns = itzma.Namespace.create(itzma.Store("memory://"), "payloads", schema)
    ns.upsert(
        [
            {
                "id": row["id"],
                "vector": row["vector"],
                "attrs": row["attrs"],
                "payload": None if row["payload"] is None else row["payload"].encode(),
            }
            for row in rows
        ]
    )
    ns.compact()

    ids = [row["id"] for row in rows]
    got = ns.get(ids, payload=True)
    for row, record in zip(rows, got.records, strict=True):
        want = None if row["payload"] is None else row["payload"].encode()
        assert record.payload == want, row["id"]
    # An empty payload is present and none is absent, whatever the fold did.
    kinds = {row["attrs"]["kind"]: row["id"] for row in rows}
    by_id = {record.id: record for record in got.records}
    assert by_id[kinds["empty"]].payload == b""
    assert by_id[kinds["none"]].payload is None
    # A plain get does not read the sidecar.
    assert all(record.payload is None for record in ns.get(ids).records)
