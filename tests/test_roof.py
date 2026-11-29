"""Roof segmentation and plane fitting on synthetic point clouds."""

import json

import numpy as np
import pytest

from sombras.roof import _fit_planes, _plane, find_building, save_report


def _plane_points(a: float, b: float, c: float, res: float = 0.5):
    """Grid of points on z = a*x + b*y + c."""
    xs = np.arange(0, 40) * res
    ys = np.arange(0, 40) * res
    gx, gy = np.meshgrid(xs, ys)
    px = gx.ravel()
    py = gy.ravel()
    pz = a * px + b * py + c
    return px, py, pz


class TestPlaneFit:
    def test_flat_roof(self):
        px, py, pz = _plane_points(0.0, 0.0, 5.0)
        p = _plane(px, py, pz, 0.5)
        assert p["tilt_deg"] == pytest.approx(0.0, abs=1e-6)
        assert p["area_m2"] == pytest.approx(len(px) * 0.25)
        assert p["mean_height_m"] == pytest.approx(5.0)

    def test_single_tilt(self):
        # z = 0.5*x: downhill along -x, which the aspect formula maps to az 270
        px, py, pz = _plane_points(0.5, 0.0, 5.0)
        p = _plane(px, py, pz, 0.5)
        assert p["tilt_deg"] == pytest.approx(26.565, abs=0.05)
        assert p["azimuth_deg"] == pytest.approx(270.0, abs=0.5)
        assert p["mean_height_m"] == pytest.approx(9.875)

    def test_two_level_roof_splits_into_two_planes(self):
        # same slope, two height levels (e.g. main roof + annex): the
        # residual-sign split separates the levels. The split is a
        # heuristic, so only pin the count and approximate geometry.
        px, py, pz = _plane_points(0.0, 0.0, 0.0)
        pz = 0.2 * px + np.where(py < 5.0, 5.0, 8.0)
        planes = _fit_planes(px, py, pz, 0.5)
        assert len(planes) == 2
        heights = sorted(p["mean_height_m"] for p in planes)
        assert heights[1] > heights[0]
        assert all(10.0 < p["tilt_deg"] < 16.0 for p in planes)

    def test_single_roof_does_not_split(self):
        px, py, pz = _plane_points(0.1, 0.1, 5.0)
        planes = _fit_planes(px, py, pz, 0.5)
        assert len(planes) == 1


class TestFindBuilding:
    def test_point_on_roof(self, flat_grid):
        g = flat_grid
        g["height"][15:25, 15:25] = 8.0
        g["dsm"] = g["height"].copy()
        roof = find_building(g)
        assert roof["mask"].sum() == 100
        assert roof["area_m2"] == pytest.approx(100 * 0.25)
        assert len(roof["planes"]) >= 1
        assert roof["planes"][0]["tilt_deg"] == pytest.approx(0.0, abs=1e-6)
        assert len(roof["polygon_utm"]) >= 4
        xs = [p[0] for p in roof["polygon_utm"]]
        ys = [p[1] for p in roof["polygon_utm"]]
        assert min(xs) >= g["x0"] and max(xs) <= g["x0"] + 40 * g["res"]
        assert min(ys) >= g["y0"] and max(ys) <= g["y0"] + 40 * g["res"]
        assert roof["label_id"] == 1

    def test_point_near_roof_snaps_to_nearest(self, flat_grid):
        g = flat_grid
        # building 5 cells (2.5 m) east of the center: within the 10 m fallback
        g["height"][15:25, 25:35] = 8.0
        g["dsm"] = g["height"].copy()
        roof = find_building(g)
        assert roof["mask"].sum() == 100

    def test_no_building_nearby_fails(self, flat_grid):
        g = flat_grid
        # nearest building cell is 15 cells (7.5 m)... use > 10 cells away
        g["height"][15:25, 35:40] = 8.0
        g["dsm"] = g["height"].copy()
        with pytest.raises(SystemExit, match="No building found"):
            find_building(g)


def test_save_report(tmp_path, flat_grid):
    g = flat_grid
    g["height"][15:25, 15:25] = 8.0
    g["dsm"] = g["height"].copy()
    roof = find_building(g)
    path = tmp_path / "roof.json"
    save_report(roof, path)
    data = json.loads(path.read_text())
    assert set(data) == {"area_m2", "planes", "polygon_utm"}
    assert data["area_m2"] == pytest.approx(25.0)
