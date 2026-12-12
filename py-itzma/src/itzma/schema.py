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
class Schema:
    """Declared once at ``create`` and never changed.

    ``attrs`` maps each field name to its type. At ``create``, ``None`` means
    no attributes. ``Namespace.schema`` reports ``attrs=None`` only for a
    namespace made before typed attributes existed. ``indexed`` names the
    fields that get an attribute index (built by ``index_attrs``), each one in
    ``attrs``. It is chosen here and cannot change, and a namespace created
    with one cannot be opened by a release before 0.4.
    """

    dim: int
    metric: Metric
    attrs: Mapping[str, AttrType] | None = None
    indexed: frozenset[str] = frozenset()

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
        )
