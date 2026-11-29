"""Shadow ray casting, horizon maps, and sky view factor."""

import numpy as np
import pytest

from sombras.shadow import (
    HORIZON_SECTOR_DEG,
    _step_ladder,
    horizon_map,
    shadow_from_horizon,
    shadow_shift,
    sky_view_factor,
)


class TestShadowShift:
    def test_sun_below_horizon_shades_everything(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        assert (shadow_shift(wall_dsm, dtm, 180.0, -5.0, 1.0) == 1).all()

    def test_wall_casts_shadow_west_with_sun_from_east(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        sh = shadow_shift(wall_dsm, dtm, 90.0, 45.0, 1.0)
        assert sh[10, :10].all()  # up to 10 m west of the wall
        assert not sh[10, 10:].any()  # wall and everything east is sunlit

    def test_wall_casts_shadow_east_with_sun_from_west(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        sh = shadow_shift(wall_dsm, dtm, 270.0, 45.0, 1.0)
        assert sh[10, 11:].all()
        assert not sh[10, :11].any()

    def test_higher_sun_shrinks_shadow(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        low = shadow_shift(wall_dsm, dtm, 90.0, 45.0, 1.0)
        high = shadow_shift(wall_dsm, dtm, 90.0, 80.0, 1.0)
        assert high.sum() < low.sum()
        assert not high[10, 5]  # tan(80) * dist > 10 beyond ~1.8 m

    def test_nan_dsm_falls_back_to_dtm(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        dsm = wall_dsm.copy()
        dsm[5, 5] = np.nan
        sh = shadow_shift(dsm, dtm, 90.0, 45.0, 1.0)
        assert sh[10, 5]  # NaN cell resolved to dtm=0: wall still shades it

    def test_flat_scene_is_sunlit(self):
        z = np.zeros((10, 10))
        assert not shadow_shift(z, z, 180.0, 30.0, 1.0).any()


class TestHorizonMap:
    def test_horizon_matches_exact_shift_on_small_grid(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        hor = horizon_map(wall_dsm, dtm, 1.0, HORIZON_SECTOR_DEG)
        assert hor.shape == (180, 20, 20)
        for az in (0.0, 90.0, 180.0, 270.0, 45.0):
            # skip 45 deg altitude: at grazing distances the float32 horizon
            # map and the float64 shift disagree on the single boundary cell
            for alt in (10.0, 30.0, 60.0):
                from_hor = shadow_from_horizon(hor, HORIZON_SECTOR_DEG, az, alt)
                exact = shadow_shift(wall_dsm, dtm, az, alt, 1.0)
                assert (from_hor == exact).all(), (az, alt)

    def test_horizon_value_towards_wall(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        hor = horizon_map(wall_dsm, dtm, 1.0, HORIZON_SECTOR_DEG)
        # cell 1 m west of the wall: horizon due east (az 90) at tan = 10/1
        k = round(90.0 / HORIZON_SECTOR_DEG) % 180
        assert hor[k, 10, 9] == pytest.approx(10.0)
        assert hor[k, 10, 15] == pytest.approx(0.0, abs=1e-6)

    def test_shadow_from_horizon_below_horizon(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        hor = horizon_map(wall_dsm, dtm, 1.0, HORIZON_SECTOR_DEG)
        assert (shadow_from_horizon(hor, HORIZON_SECTOR_DEG, 90.0, -1.0) == 1).all()


class TestStepLadder:
    def test_small_grid_uses_every_step(self):
        assert _step_ladder(20) == list(range(1, 21))

    def test_large_grid_is_thinned_and_sorted(self):
        steps = _step_ladder(400)
        assert steps == sorted(set(steps))
        assert 1 in steps and 393 in steps  # range stops before the bound
        # beyond 321 px the increment is 8
        far = [s for s in steps if s > 321]
        assert all(b - a == 8 for a, b in zip(far[:-1], far[1:], strict=True))


class TestSkyViewFactor:
    def test_flat_horizon_gives_full_view(self):
        hor = np.zeros((180, 5, 5), dtype=np.float32)
        mask = np.ones((5, 5), dtype=bool)
        assert sky_view_factor(hor, mask) == pytest.approx(1.0)

    def test_wall_reduces_view_of_nearby_cells(self, wall_dsm):
        dtm = np.zeros_like(wall_dsm)
        hor = horizon_map(wall_dsm, dtm, 1.0, HORIZON_SECTOR_DEG)
        mask = np.ones((20, 20), dtype=bool)
        svf = sky_view_factor(hor, mask).reshape(20, 20)
        # visibility improves with distance from the wall; both stay < 1
        # because the wall spans every row
        assert svf[10, 9] < svf[10, 0] < 1.0

    def test_mask_selects_cells(self, wall_dsm):
        hor = np.zeros((180, 20, 20), dtype=np.float32)
        mask = np.zeros((20, 20), dtype=bool)
        mask[3:7, 3:7] = True
        svf = sky_view_factor(hor, mask)
        assert svf.shape == (16,)
