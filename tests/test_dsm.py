"""DSM cache helpers and LiDAR tile filename parsing."""

from pathlib import Path

import numpy as np
import pytest

from sombras.dsm import (
    _bin_median,
    _fill_nan,
    _loc_tag,
    _validate_cache,
    tiles_signature,
)
from sombras.fetch import tile_bounds


def _npz(path: Path, **fields) -> Path:
    np.savez_compressed(path, **fields)
    return path


class TestTilesSignature:
    def test_same_name_same_content_same_signature(self, tmp_path):
        a = tmp_path / "a" / "tile.LAZ"
        b = tmp_path / "b" / "tile.LAZ"
        a.parent.mkdir()
        b.parent.mkdir()
        a.write_bytes(b"x")
        b.write_bytes(b"x")
        assert tiles_signature([a]) == tiles_signature([b])

    def test_different_content_different_signature(self, tmp_path):
        a = tmp_path / "a.LAZ"
        b = tmp_path / "b.LAZ"
        a.write_bytes(b"x")
        b.write_bytes(b"y")
        assert tiles_signature([a]) != tiles_signature([b])

    def test_different_names_different_signature(self, tmp_path):
        a = tmp_path / "a.LAZ"
        b = tmp_path / "b.LAZ"
        a.write_bytes(b"x")
        b.write_bytes(b"x")
        assert tiles_signature([a]) != tiles_signature([b])

    def test_signature_is_short(self, tmp_path):
        a = tmp_path / "a.LAZ"
        a.write_bytes(b"x")
        assert len(tiles_signature([a])) == 12


def test_loc_tag_format():
    assert _loc_tag(37.176, -3.598) == "37.1760000_-3.5980000"


class TestValidateCache:
    def _fields(self, **overrides):
        fields = {"tiles_sig": "abc", "x0": 1.0, "y0": 2.0, "res": 0.5,
                  "radius": 200.0}
        fields.update(overrides)
        return fields

    def _check(self, tmp_path, sig, exp, **fields):
        path = _npz(tmp_path / "c.npz", **self._fields(**fields))
        with np.load(path, allow_pickle=False) as data:
            return _validate_cache(data, exp, sig)

    def test_valid(self, tmp_path):
        exp = {"x0": 1.0, "y0": 2.0, "res": 0.5, "radius": 200.0}
        assert self._check(tmp_path, "abc", exp)

    def test_wrong_signature(self, tmp_path):
        exp = {"x0": 1.0, "y0": 2.0, "res": 0.5, "radius": 200.0}
        assert not self._check(tmp_path, "zzz", exp)

    def test_wrong_origin(self, tmp_path):
        exp = {"x0": 9.0, "y0": 2.0, "res": 0.5, "radius": 200.0}
        assert not self._check(tmp_path, "abc", exp)

    def test_small_tolerance_is_accepted(self, tmp_path):
        exp = {"x0": 1.005, "y0": 2.0, "res": 0.5, "radius": 200.0}
        assert self._check(tmp_path, "abc", exp)

    def test_missing_field_fails(self, tmp_path):
        fields = {"tiles_sig": "abc", "x0": 1.0, "y0": 2.0, "res": 0.5}
        path = _npz(tmp_path / "c.npz", **fields)
        with np.load(path, allow_pickle=False) as data:
            exp = {"x0": 1.0, "y0": 2.0, "res": 0.5, "radius": 200.0}
            assert not _validate_cache(data, exp, "abc")


class TestFillNan:
    def test_fills_with_nearest_finite(self):
        a = np.array([[1.0, np.nan], [np.nan, 4.0]])
        out = _fill_nan(a)
        assert out[0, 1] == pytest.approx(1.0)
        assert out[1, 0] == pytest.approx(1.0)

    def test_no_nan_is_identity(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]])
        assert (_fill_nan(a) == a).all()


class TestBinMedian:
    def test_median_per_bin(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        idx = np.array([0, 0, 1, 1, 2, 2])
        out = _bin_median(values, idx, 3)
        assert out[0] == pytest.approx(1.5)
        assert out[1] == pytest.approx(3.5)
        assert out[2] == pytest.approx(5.5)

    def test_empty_bins_are_nan(self):
        values = np.array([1.0, 2.0])
        idx = np.array([0, 2])
        out = _bin_median(values, idx, 3)
        assert np.isnan(out[1])


class TestTileBounds:
    def test_parses_tile_name(self):
        name = "PNOA_2023_ANDALUCIA_445-4148_H30_CLS3_R_RGB.LAZ"
        assert tile_bounds(name) == (445000.0, 446000.0, 4147000.0, 4148000.0)

    def test_north_range_is_lower_inclusive(self):
        # convention: N spans [N_km-1, N_km), verified against LAS headers
        bounds = tile_bounds("PNOA_2023_X_445-4148_H30_A.LAZ")
        assert bounds is not None
        e0, e1, n0, n1 = bounds
        assert (n0, n1) == (4147.0 * 1000, 4148.0 * 1000)

    def test_non_tile_name_returns_none(self):
        assert tile_bounds("readme.txt") is None
        assert tile_bounds("PNOA_2023_445_H30.LAZ") is None
