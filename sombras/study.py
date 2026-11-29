"""Study orchestration: grid + roof + shadow strategies, yield summary."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DSM_DIR
from .dsm import load_or_build
from .geo import to_utm
from .roof import find_building
from .shadow import (
    HORIZON_SECTOR_DEG,
    clearsky_irradiance,
    horizon_map,
    location,
    parse_hour_range,
    poa_on_plane,
    shadow_from_horizon,
    shadow_shift,
    sky_view_factor,
    solar_positions,
    solar_times,
    solar_times_fixed_hour,
)


class Study:
    def __init__(self, lat: float, lon: float, radius_m: float,
                 res: float | None = None):
        from .fetch import tile_bounds
        from .progress import step

        self.lat = lat
        self.lon = lon
        self.radius = radius_m
        candidates = sorted(Path.home().glob(
            ".cache/sombras/pnoa/PNOA_*NPC*.LAZ"))
        if not candidates:
            raise SystemExit("No LiDAR tiles cached. Run `sombras fetch` first.")
        # keep only tiles whose 1 km footprint intersects the study bbox
        e, n = to_utm(lat, lon)
        bbox = (e - radius_m, e + radius_m, n - radius_m, n + radius_m)
        laz = []
        for p in candidates:
            b = tile_bounds(p.name)
            if b and b[0] < bbox[1] and bbox[0] < b[1] \
                    and b[2] < bbox[3] and bbox[2] < b[3]:
                laz.append(p)
        if not laz:
            raise SystemExit(
                f"No cached tile intersects the study bbox. Run "
                f"`sombras fetch --lat {lat} --long {lon} --radius {radius_m:g}`."
            )
        self._laz = laz
        skipped = len(candidates) - len(laz)
        extra = f" ({skipped} unrelated skipped)" if skipped else ""
        step(f"{len(laz)} tile(s) intersect the study area{extra}")
        self._warn_if_not_covered(bbox, laz)
        self.grid = load_or_build(laz, lat, lon, radius_m)
        if res is not None and res != self.grid["res"]:
            step(f"Regridding to {res} m for faster rendering")
            self.grid = _regrid(self.grid, res)
        step("Segmenting the building under the GPS point")
        self.roof = find_building(self.grid)
        e, n = to_utm(lat, lon)
        z = np.where(np.isnan(self.grid["dsm"]), self.grid["dtm"],
                     self.grid["dsm"])
        self.altitude_m = float(np.nanmedian(z))
        self.loc = location(lat, lon, self.altitude_m)

    @staticmethod
    def _warn_if_not_covered(bbox: tuple[float, float, float, float],
                             laz: list[Path]) -> None:
        """Warn when parts of the bbox lie outside all cached tiles."""
        from .fetch import tile_bounds

        e0, e1, n0, n1 = bbox
        probes = [(e0, n0), (e1, n0), (e0, n1), (e1, n1),
                  ((e0 + e1) / 2, n0), ((e0 + e1) / 2, n1),
                  (e0, (n0 + n1) / 2), (e1, (n0 + n1) / 2)]
        missing = []
        for pe, pn in probes:
            if not any(
                b and b[0] <= pe < b[1] and b[2] <= pn < b[3]
                for b in (tile_bounds(p.name) for p in laz)
            ):
                missing.append((pe, pn))
        if missing:
            print(
                "WARNING: study bbox extends beyond cached tile coverage "
                f"(e.g. E {missing[0][0]:.0f} N {missing[0][1]:.0f}); areas "
                "outside coverage are treated as flat ground. Run "
                "`sombras fetch` with a larger --radius to cover them.",
                flush=True,
            )

    # ---- day mode: exact per-frame casting
    def shadow_fn_day(self):
        grid = self.grid

        def fn(az: float, alt: float) -> np.ndarray:
            return shadow_shift(grid["dsm"], grid["dtm"], az, alt, grid["res"])

        return fn

    # ---- year mode: cached horizon map
    def shadow_fn_year(self):
        from .dsm import _loc_tag, tiles_signature
        from .progress import done, step

        sig = tiles_signature(self._laz)
        hor_path = DSM_DIR / (
            f"horizon_{_loc_tag(self.lat, self.lon)}"
            f"_r{self.radius:g}_res{self.grid['res']:g}_{sig}.npz"
        )
        exp = {"x0": self.grid["x0"], "y0": self.grid["y0"],
               "res": self.grid["res"], "radius": self.grid["radius"]}
        hor = None
        if hor_path.exists():
            step(f"Loading cached horizon map ({hor_path.name})")
            data = np.load(hor_path, allow_pickle=False)
            from .dsm import _validate_cache

            if _validate_cache(data, exp, sig):
                hor = data["hor"]
            else:
                step("Cached horizon map is stale or for another "
                     "location/radius — recomputing")
                data.close()
        if hor is None:
            step(f"Computing horizon map ({HORIZON_SECTOR_DEG:.0f}° sectors, "
                 f"one-time)")
            hor = horizon_map(self.grid["dsm"], self.grid["dtm"],
                              self.grid["res"], HORIZON_SECTOR_DEG)
            DSM_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(hor_path, hor=hor, tiles_sig=sig, **exp)
            done(f"cached -> {hor_path.name}")
        done(f"horizon map: {hor.shape[0]} sectors x {hor.shape[1]}x{hor.shape[2]} cells")
        self._horizon = hor
        sd = HORIZON_SECTOR_DEG

        def fn(az: float, alt: float) -> np.ndarray:
            return shadow_from_horizon(hor, sd, az, alt)

        return fn

    def times_solpos(self, date: str | None, year: int | None,
                     step_min: int,
                     months: list[tuple[int, int]] | None = None,
                     hour: str | None = None):
        if hour is not None:
            if date is not None:
                times = solar_times(date=date, step_min=step_min,
                                    hours=parse_hour_range(hour))
            else:
                times = solar_times_fixed_hour(year=year, months=months,
                                               hour=hour)
        else:
            times = solar_times(year=year, date=date, step_min=step_min)
        sp = solar_positions(self.loc, times)
        return times, sp

    def yield_summary(self, times: pd.DatetimeIndex, sp: pd.DataFrame,
                      step_min: int) -> dict:
        """Annual insolation on the study roof with shading, per plane."""
        cs = clearsky_irradiance(self.loc, times)
        shadow_fn = self.shadow_fn_year()
        hor = self._horizon
        svf = sky_view_factor(hor, self.roof["mask"])
        hours = step_min / 60.0
        rows = []
        from .progress import Progress, done, step

        for pi, plane in enumerate(self.roof["planes"], 1):
            step(f"Plane {pi}/{len(self.roof['planes'])}: tilt "
                 f"{plane['tilt_deg']:.1f}° az {plane['azimuth_deg']:.0f}° — "
                 "computing shaded plane irradiance")
            poa = poa_on_plane(cs, sp, plane["tilt_deg"], plane["azimuth_deg"])
            beam = np.nan_to_num(poa["poa_direct"].to_numpy())
            diff = np.nan_to_num(poa["poa_diffuse"].to_numpy())
            sunlit = np.zeros((len(times), int(self.roof["mask"].sum())),
                              dtype=bool)
            prog = Progress(len(times), "sun")
            for i in range(len(times)):
                alt = float(sp["apparent_elevation"].iloc[i])
                if alt > 0:
                    sunlit[i] = ~shadow_fn(
                        float(sp["azimuth"].iloc[i]), alt
                    )[self.roof["mask"]]
                prog.update(i + 1)
            prog.finish()
            frac = sunlit.mean(axis=1)
            insol = float(np.sum(beam * frac * hours + diff * svf.mean() * hours)
                          ) / 1000.0
            rows.append({
                "tilt_deg": round(plane["tilt_deg"], 1),
                "azimuth_deg": round(plane["azimuth_deg"], 1),
                "area_m2": round(plane["area_m2"], 1),
                "sun_hours_day_avg": round(float((frac > 0).mean() * 24), 2),
                "annual_insolation_kwh_m2": round(insol, 1),
                "annual_yield_kwh_pr80": round(
                    insol * plane["area_m2"] * 0.80, 0
                ),
            })
            done(f"plane {pi}: {insol:.0f} kWh/m2/yr shaded insolation")
        return {"planes": rows, "svf_mean": round(float(svf.mean()), 3)}


def _regrid(grid: dict, res: float) -> dict:
    """Downsample the grid to a coarser resolution (max-pool the DSM)."""
    f = int(round(res / grid["res"]))
    if f <= 1:
        return grid
    dsm = grid["dsm"]
    dtm = grid["dtm"]
    h, w = dsm.shape
    hh, ww = (h // f) * f, (w // f) * f
    d2 = dsm[:hh, :ww].reshape(hh // f, f, ww // f, f)
    t2 = dtm[:hh, :ww].reshape(hh // f, f, ww // f, f)
    dsm2 = np.nanmax(d2, axis=(1, 3))
    dtm2 = np.nanmean(np.where(np.isnan(t2), np.nanmean(t2), t2), axis=(1, 3))
    return {
        "dsm": dsm2,
        "dtm": dtm2,
        "height": dsm2 - dtm2,
        "x0": grid["x0"],
        "y0": grid["y0"],
        "res": res,
        "radius": grid["radius"],
    }
