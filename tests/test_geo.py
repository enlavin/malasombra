"""Geodesy helpers: WGS84 <-> UTM 30N round trips and tile cells."""

import pytest

from sombras.geo import from_utm, km_cell, to_utm

# README example location (Granada area)
LAT, LON = 37.176, -3.598
E, N = 446914.9363632944, 4114564.31373141


def test_to_utm_known_value():
    e, n = to_utm(LAT, LON)
    assert e == pytest.approx(E, abs=0.01)
    assert n == pytest.approx(N, abs=0.01)


def test_round_trip():
    lat, lon = from_utm(E, N)
    assert lat == pytest.approx(LAT, abs=1e-9)
    assert lon == pytest.approx(LON, abs=1e-9)


def test_km_cell_interior():
    assert km_cell(E, N) == (446, 4114)


def test_km_cell_floor_boundaries():
    assert km_cell(446000.0, 4112000.0) == (446, 4112)
    assert km_cell(445999.9, 4111999.9) == (445, 4111)
    assert km_cell(-100.0, 4112000.0) == (-1, 4112)
