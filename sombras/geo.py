"""Geodesy helpers: WGS84 <-> ETRS89 / UTM 30N."""

import math
from functools import cache

from pyproj import Transformer


@cache
def _transformer() -> Transformer:
    return Transformer.from_crs("EPSG:4326", "EPSG:25830", always_xy=True)


@cache
def _inverse() -> Transformer:
    return Transformer.from_crs("EPSG:25830", "EPSG:4326", always_xy=True)


def to_utm(lat: float, lon: float) -> tuple[float, float]:
    e, n = _transformer().transform(lon, lat)
    return e, n


def from_utm(e: float, n: float) -> tuple[float, float]:
    lon, lat = _inverse().transform(e, n)
    return lat, lon


def km_cell(e: float, n: float) -> tuple[int, int]:
    """1 km tile grid cell (E, N) containing the UTM coordinate."""
    return math.floor(e / 1000), math.floor(n / 1000)
