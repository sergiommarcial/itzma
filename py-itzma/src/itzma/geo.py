"""Geographic points."""

from __future__ import annotations

import math
from dataclasses import dataclass

from itzma.exceptions import InvalidInput


@dataclass(frozen=True)
class GeoPoint:
    """A point on the sphere, latitude and longitude in degrees. Experimental.

    ``lat`` is -90 to 90 and ``lon`` -180 to 180, both finite numbers;
    anything else raises ``InvalidInput``. A ``geo_point`` attribute is
    written as a ``GeoPoint``, as ``{"lat": ..., "lon": ...}``, or in Arrow
    as a struct of two numbers (read as ``float64``, so an integer written
    that way is stored as a float).
    """

    lat: float
    lon: float

    def __post_init__(self) -> None:
        for name, value in (("latitude", self.lat), ("longitude", self.lon)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidInput(f"a geo point's {name} must be a number, got {value!r}")
        if not (math.isfinite(self.lat) and math.isfinite(self.lon)):
            raise InvalidInput("a geo point's latitude and longitude must be finite")
        if not -90 <= self.lat <= 90:
            raise InvalidInput(f"latitude {self.lat} is outside -90 to 90")
        if not -180 <= self.lon <= 180:
            raise InvalidInput(f"longitude {self.lon} is outside -180 to 180")
        object.__setattr__(self, "lat", float(self.lat))
        object.__setattr__(self, "lon", float(self.lon))

    def __itzma_attr__(self) -> dict[str, float]:
        """The value a write stores: ``{"lat": ..., "lon": ...}``."""
        return {"lat": self.lat, "lon": self.lon}
