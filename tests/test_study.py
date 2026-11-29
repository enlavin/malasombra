"""Study-level helpers: grid downsampling."""

import numpy as np
import pytest

from sombras.study import _regrid


def _grid(res: float = 0.5) -> dict:
    dsm = np.arange(64, dtype=float).reshape(8, 8) / 10.0
    dtm = np.full((8, 8), 3.0)
    return {
        "dsm": dsm,
        "dtm": dtm,
        "height": dsm - dtm,
        "x0": 445000.0,
        "y0": 4147000.0,
        "res": res,
        "radius": 4.0,
    }


def test_regrid_max_pools_dsm_and_means_dtm():
    g = _grid()
    g2 = _regrid(g, 1.0)
    assert g2["dsm"].shape == (4, 4)
    assert g2["dtm"].shape == (4, 4)
    # top-left 2x2 block of dsm holds 0.0, 0.1, 0.8, 0.9 -> max 0.9
    assert g2["dsm"][0, 0] == pytest.approx(0.9)
    assert g2["dtm"][0, 0] == pytest.approx(3.0)
    assert g2["height"][0, 0] == pytest.approx(0.9 - 3.0)


def test_regrid_last_block_max():
    g = _grid()
    g2 = _regrid(g, 1.0)
    assert g2["dsm"][-1, -1] == pytest.approx(6.3)


def test_regrid_preserves_origin_and_metadata():
    g = _grid()
    g2 = _regrid(g, 1.0)
    assert g2["x0"] == g["x0"]
    assert g2["y0"] == g["y0"]
    assert g2["radius"] == g["radius"]
    assert g2["res"] == 1.0


def test_regrid_noop_when_factor_is_one():
    g = _grid()
    assert _regrid(g, 0.5) is g


@pytest.mark.filterwarnings("ignore:All-NaN slice:RuntimeWarning")
def test_regrid_handles_nan_blocks():
    g = _grid()
    g["dsm"][0:2, 0:2] = np.nan
    g2 = _regrid(g, 1.0)
    assert np.isnan(g2["dsm"][0, 0])  # all-NaN block stays NaN
    assert not np.isnan(g2["dsm"][0, 1])
