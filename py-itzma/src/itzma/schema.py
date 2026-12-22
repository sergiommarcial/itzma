"""A namespace's shape: vector length, distance, and typed attributes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum


class Metric(str, Enum):
    """How distance is measured. Lower is closer for all three."""

    COSINE = "cosine"
    L2 = "l2"
    DOT = "dot"


class AttrType(str, Enum):
    """The type of one attribute field."""

    BOOL = "bool"
    NUMBER = "number"
    STRING = "string"
    SET_STRING = "set<string>"
    SET_NUMBER = "set<number>"
    GEO_POINT = "geo_point"


@dataclass(frozen=True)
class ChunkIds:
    """The id convention that makes records chunks of a parent document:
    an id ending in ``separator`` and exactly ``width`` digits is chunk ``position``
    of the parent named by what comes before, as ``doc-17#0004`` is chunk 4 of
    ``doc-17`` with ``ChunkIds("#", 4)``. Positions are zero-padded, so a parent's
    chunks sort together and a chunk's neighbours are found by computed ids. The
    separator is one character that is not a digit, a slash or a control character;
    the width is 1 to 9. Any other id is not a chunk (it may be a parent record);
    writes never refuse an id for its shape."""

    separator: str
    width: int

    def split(self, id: str) -> tuple[str, int] | None:
        """The parent and position of ``id`` when it is a chunk."""
        digits = id[len(id) - self.width :] if len(id) >= self.width else ""
        parent = id[: len(id) - self.width]
        if (
            len(digits) != self.width
            or not (digits.isascii() and digits.isdigit())
            or not parent.endswith(self.separator)
            or len(parent) == len(self.separator)
        ):
            return None
        return parent[: -len(self.separator)], int(digits)

    def id(self, parent: str, position: int) -> str | None:
        """The id of chunk ``position`` of ``parent``; ``None`` when the position needs
        more digits than the width."""
        digits = str(position)
        if position < 0 or len(digits) > self.width:
            return None
        return f"{parent}{self.separator}{digits.zfill(self.width)}"


@dataclass(frozen=True)
class VectorField:
    """A named vector field: a second dense vector a record can carry,
    with its own dimension and metric (a title embedding beside the body's)."""

    dim: int
    metric: Metric


@dataclass(frozen=True)
class Schema:
    """Declared once at ``create`` and never changed.

    ``attrs`` maps each field name to its type. At ``create``, ``None`` means
    no attributes. ``Namespace.schema`` reports ``attrs=None`` only for a
    namespace made before typed attributes existed. ``indexed`` names the
    fields that get an attribute index (built by ``index_attrs``), each one in
    ``attrs``. It is chosen here and cannot change, and a namespace created
    with one cannot be opened by a release before 0.4. ``chunks`` declares that
    records are chunks of parent documents; ``None`` is no such convention.
    ``vector_fields`` declares named vector fields, each a ``VectorField`` with
    its own dimension and metric; a record may carry a vector for any of them.
    """

    dim: int
    metric: Metric
    attrs: Mapping[str, AttrType] | None = None
    indexed: frozenset[str] = frozenset()
    chunks: ChunkIds | None = None
    vector_fields: Mapping[str, VectorField] | None = None

    def _vector_fields_json(self) -> str | None:
        if not self.vector_fields:
            return None
        return json.dumps(
            {
                name: {"dim": field.dim, "metric": Metric(field.metric).value}
                for name, field in self.vector_fields.items()
            }
        )

    def _chunks_json(self) -> str | None:
        if self.chunks is None:
            return None
        return json.dumps({"separator": self.chunks.separator, "width": self.chunks.width})

    def _attr_names(self) -> dict[str, str]:
        return {name: AttrType(ty).value for name, ty in (self.attrs or {}).items()}

    @staticmethod
    def _from_json(text: str) -> Schema:
        raw = json.loads(text)
        attrs = raw.get("attrs")
        # An indexed field is written {"type": ..., "indexed": true}.
        detailed = {k: v for k, v in (attrs or {}).items() if isinstance(v, dict)}
        return Schema(
            dim=raw["dim"],
            metric=Metric(raw["metric"]),
            attrs=None
            if attrs is None
            else {k: AttrType(v["type"] if isinstance(v, dict) else v) for k, v in attrs.items()},
            indexed=frozenset(k for k, v in detailed.items() if v.get("indexed")),
            chunks=None
            if raw.get("chunks") is None
            else ChunkIds(raw["chunks"]["separator"], raw["chunks"]["width"]),
            vector_fields=(
                {
                    name: VectorField(field["dim"], Metric(field["metric"]))
                    for name, field in raw["vector_fields"].items()
                }
                if raw.get("vector_fields")
                else None
            ),
        )
