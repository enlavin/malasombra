"""House outline polygon: parse a points file and convert coordinates."""

import csv
from functools import cache
from pathlib import Path

from pyproj import Transformer


@cache
def _to_wgs84(src_epsg: str) -> Transformer:
    return Transformer.from_crs(src_epsg, "EPSG:4326", always_xy=True)


def load_house(path: str | Path) -> dict:
    """Parse a house points CSV with columns Point,X,Y,Alt,EPSG.

    Returns {"points": [(lat, lon, alt), ...], "center": (lat, lon)} where
    center is the vertex centroid, used to center the study grid.
    """
    rows: list[tuple[float, float, float]] = []
    try:
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if not row or not row[0].strip().isdigit():
                    continue  # header or blank line
                x, y = float(row[1]), float(row[2])
                alt = float(row[3]) if len(row) > 3 and row[3].strip() else 0.0
                epsg = (row[4].strip() if len(row) > 4 and row[4].strip()
                        else "EPSG:3857")
                lon, lat = _to_wgs84(epsg).transform(x, y)
                rows.append((lat, lon, alt))
    except (OSError, ValueError, IndexError) as ex:
        raise SystemExit(f"{path}: invalid house points file: {ex}") from ex
    if len(rows) < 3:
        raise SystemExit(f"{path}: need at least 3 points for a polygon")
    center = (sum(p[0] for p in rows) / len(rows),
              sum(p[1] for p in rows) / len(rows))
    return {"points": rows, "center": center}


def house_polygon_utm(house: dict) -> list[tuple[float, float]]:
    """House outline vertices in UTM 30N (E, N), study grid coordinates."""
    from .geo import to_utm

    return [to_utm(lat, lon) for lat, lon, _ in house["points"]]
