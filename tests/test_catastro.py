"""Catastro parcel parsing and geometry tests (offline fixtures)."""

from pathlib import Path

import numpy as np
import pytest

from sombras.catastro import (
    _boundary_points,
    _num,
    _parse_poslist,
    _poly_area,
    _snap_shift,
    apply_shift,
    parcel_contains_point,
    parcel_info,
    parse_parcel_gml,
    point_in_ring,
    refcat_from_point,
)

# test grid: res 0.5 m, origin (0, 0), 200x200 cells = 100x100 m
GRID = {"res": 0.5, "x0": 0.0, "y0": 0.0}

# trimmed from a real GetParcel response (Puerta del Sol 3, Madrid)
GML_1SURFACE = b"""<?xml version="1.0" encoding="ISO-8859-1"?>
<FeatureCollection xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
  xmlns:gml="http://www.opengis.net/gml/3.2"
  xmlns:cp="http://inspire.ec.europa.eu/schemas/cp/4.0"
  xmlns="http://www.opengis.net/wfs/2.0"
  numberMatched="1" numberReturned="1">
  <member>
    <cp:CadastralParcel gml:id="ES.SDGC.CP.0443504VK4704C">
      <cp:areaValue uom="m2">319</cp:areaValue>
      <cp:geometry>
        <gml:MultiSurface srsName="urn:ogc:def:crs:EPSG::25830">
          <gml:surfaceMember>
            <gml:Surface>
              <gml:patches>
                <gml:PolygonPatch>
                  <gml:exterior>
                    <gml:LinearRing>
                      <gml:posList srsDimension="2" count="5">440400 4474235 440410 4474235 440410 4474245 440400 4474245 440400 4474235</gml:posList>
                    </gml:LinearRing>
                  </gml:exterior>
                  <gml:interior>
                    <gml:LinearRing>
                      <gml:posList srsDimension="2" count="5">440402 4474237 440408 4474237 440408 4474243 440402 4474243 440402 4474237</gml:posList>
                    </gml:LinearRing>
                  </gml:interior>
                </gml:PolygonPatch>
              </gml:patches>
            </gml:Surface>
          </gml:surfaceMember>
        </gml:MultiSurface>
      </cp:geometry>
      <cp:nationalCadastralReference>0443504VK4704C</cp:nationalCadastralReference>
    </cp:CadastralParcel>
  </member>
</FeatureCollection>
"""

# refcat XML fixture ( Consulta_RCCOOR success)
RC_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<consulta_coordenadas xmlns="http://www.catastro.meh.es/">
  <control><cucoor>1</cucoor><cuerr>0</cuerr></control>
  <coordenadas><coord>
    <pc><pc1>0443504</pc1><pc2>VK4704C</pc2></pc>
    <geo><xcen>-3.70256</xcen><ycen>40.4165</ycen><srs>EPSG:4258</srs></geo>
    <ldt>PZ PUERTA DEL SOL 3 MADRID (MADRID)</ldt>
  </coord></coordenadas>
</consulta_coordenadas>
"""

# DNP error response
DNP_ERR = b"""<?xml version="1.0" encoding="utf-8"?>
<consulta_dnp xmlns="http://www.catastro.meh.es/">
  <control><cudnp>0</cudnp><cuerr>1</cuerr></control>
  <lerr><err><cod>11</cod><des>LA REFERENCIA CATASTRAL NO EXISTE</des></err></lerr>
</consulta_dnp>
"""


def _resp(monkeypatch, data: bytes):
    import sombras.catastro as cat

    class R:
        content = data

        def raise_for_status(self):
            pass

    monkeypatch.setattr(cat.requests, "get", lambda *a, **k: R())


def test_parse_parcel_gml_single_surface():
    ps = parse_parcel_gml(GML_1SURFACE)
    assert len(ps) == 1
    p = ps[0]
    assert p["refcat"] == "0443504VK4704C"
    assert p["area_m2"] == 319.0
    assert len(p["rings"]) == 1
    surf = p["rings"][0]
    assert len(surf["outer"]) == 5
    assert len(surf["holes"]) == 1


def test_parse_parcel_gml_empty():
    assert parse_parcel_gml(b"<FeatureCollection/>") == []


def test_point_in_ring_and_surface():
    ring = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert point_in_ring((5, 5), ring)
    assert not point_in_ring((15, 5), ring)
    parcel = {
        "rings": [
            {"outer": ring, "holes": [[(4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0)]]}
        ]
    }
    assert parcel_contains_point((2, 2), parcel)
    assert not parcel_contains_point((5, 5), parcel)  # inside the hole
    assert not parcel_contains_point((15, 5), parcel)


def test_poly_area():
    assert _poly_area([(0, 0), (10, 0), (10, 10), (0, 10)]) == 100.0
    # clockwise orientation still gives a positive area
    assert _poly_area([(0, 10), (10, 10), (10, 0), (0, 0)]) == 100.0


def test_parse_poslist_3d():
    ring = _parse_poslist("1 2 9 3 4 9 5 6 9", {"srsDimension": "3"})
    assert ring == [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]


def test_parse_poslist_2d_default():
    ring = _parse_poslist("1 2 3 4", {})
    assert ring == [(1.0, 2.0), (3.0, 4.0)]


def test_num():
    assert _num("12") == 12
    assert _num("12.5") == 12.5
    assert _num("") is None
    assert _num(None) is None
    assert _num("abc") is None


# ---- parcel alignment ------------------------------------------------------


def _rectangle_parcel(x0: float, y0: float, x1: float, y1: float) -> dict:
    return {"rings": [{"outer": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "holes": []}]}


def test_apply_shift():
    parcel = _rectangle_parcel(0.0, 0.0, 10.0, 10.0)
    apply_shift(parcel, 5.0, -2.0)
    assert parcel["rings"][0]["outer"][0] == (5.0, -2.0)
    assert parcel["shift"] == [5.0, -2.0]
    apply_shift(parcel, 1.0, 1.0)
    assert parcel["shift"] == [6.0, -1.0]


def test_boundary_points_spacing():
    parcel = _rectangle_parcel(0.0, 0.0, 10.0, 10.0)
    pts = _boundary_points(parcel, spacing_m=1.0)
    assert len(pts) >= 40
    assert pts[:, 0].min() >= 0.0 and pts[:, 0].max() <= 10.0
    assert pts[:, 1].min() >= 0.0 and pts[:, 1].max() <= 10.0


def _rect_grad(edges: list[tuple[float, float, float, float]]) -> np.ndarray:
    """Gradient image with bright 1-cell lines along the given rectangles."""
    g = np.zeros((200, 200))
    for x0, y0, x1, y1 in edges:
        for x in np.arange(x0, x1 + 0.01, 0.5):
            g[int(y0 / 0.5), int(x / 0.5)] = 100.0
            g[int(y1 / 0.5), int(x / 0.5)] = 100.0
        for y in np.arange(y0, y1 + 0.01, 0.5):
            g[int(y / 0.5), int(x0 / 0.5)] = 100.0
            g[int(y / 0.5), int(x1 / 0.5)] = 100.0
    return g


def test_snap_shift_recovers_offset():
    # a strong-edged rectangle at x 40..64, y 50..66; the parcel is the same
    # rectangle displaced by (+3, +2) m: the snap must undo the offset
    grad = _rect_grad([(40.0, 50.0, 64.0, 66.0)])
    parcel = _rectangle_parcel(43.0, 52.0, 67.0, 68.0)
    pts = _boundary_points(parcel)
    dx, dy, status, best, base, second = _snap_shift(pts, grad, GRID)
    assert status == "snapped"
    assert dx == pytest.approx(-3.0, abs=0.26)
    assert dy == pytest.approx(-2.0, abs=0.26)


def test_snap_shift_weak_without_edges():
    grad = np.zeros((200, 200))
    parcel = _rectangle_parcel(43.0, 52.0, 67.0, 68.0)
    pts = _boundary_points(parcel)
    dx, dy, status, *_ = _snap_shift(pts, grad, GRID)
    assert status == "weak"
    assert dx == 0.0 and dy == 0.0


def test_refcat_from_point(monkeypatch):
    _resp(monkeypatch, RC_XML)
    rc = refcat_from_point(40.4165, -3.70256)
    assert rc == {
        "refcat": "0443504VK4704C",
        "address": "PZ PUERTA DEL SOL 3 MADRID (MADRID)",
    }


def test_refcat_error_returns_none(monkeypatch):
    err = RC_XML.replace(b"<cuerr>0", b"<cuerr>1").replace(b"<cucoor>1", b"<cucoor>0")
    _resp(monkeypatch, err)
    assert refcat_from_point(40.4165, -3.70256) is None


def test_parcel_info_error_returns_none(monkeypatch):
    _resp(monkeypatch, DNP_ERR)
    assert parcel_info("00000000000000") is None


def test_cache_roundtrip(tmp_path: Path, monkeypatch):
    import sombras.catastro as cat

    monkeypatch.setattr(cat, "CATASTRO_DIR", tmp_path)
    parcel = {"refcat": "X", "area_m2": 1.0, "rings": []}
    cat._store_cached("X", parcel)
    assert cat._load_cached("X") == parcel
    assert cat._load_cached("Y") is None
