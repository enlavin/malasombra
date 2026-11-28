"""Shadow computation: per-frame ray casting and horizon maps; solar geometry."""

import calendar
import math
from typing import cast

import numpy as np
import pandas as pd
import pytz
from pvlib import irradiance
from pvlib.location import Location

TZ = "Europe/Madrid"
HORIZON_SECTOR_DEG = 2.0


def location(lat: float, lon: float, altitude: float) -> Location:
    return Location(lat, lon, tz=TZ, altitude=altitude)


def solar_times(year: int | None = None, date: str | None = None,
                step_min: int = 60) -> pd.DatetimeIndex:
    if date:
        start = f"{date} 00:00"
        end = f"{date} 23:59"
    else:
        start = f"{year}-01-01 00:00"
        end = f"{year}-12-31 23:59"
    return pd.date_range(start, end, freq=f"{step_min}min", tz=TZ)


def solar_times_fixed_hour(
    year: int | None = None, month: int | None = None, hour: str = "12:00"
) -> pd.DatetimeIndex:
    """Daily timestamps at one fixed local time, for a month or a year."""
    parts = hour.split(":")
    if len(parts) > 2 or not all(p.isdigit() for p in parts):
        raise SystemExit(f"Invalid --hour {hour!r}: use HH or HH:MM (e.g. 15)")
    if len(parts) == 1:
        hh, mm = int(parts[0]), 0
    else:
        hh, mm = int(parts[0]), int(parts[1])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise SystemExit(f"Invalid --hour {hour!r}: use HH or HH:MM (e.g. 15)")
    if year is None:
        if month is None:
            raise SystemExit("--year is required with --hour (annual mode)")
        year = pd.Timestamp.today().year
    if month is None:
        start, end = f"{year}-01-01", f"{year}-12-31"
    else:
        last = calendar.monthrange(year, month)[1]
        start, end = f"{year}-{month:02d}-01", f"{year}-{month:02d}-{last:02d}"
    days = pd.date_range(start, end, freq="D")
    times = days + pd.Timedelta(hours=hh, minutes=mm)
    try:
        return times.tz_localize(TZ)
    except pytz.exceptions.AmbiguousTimeError:
        return times.tz_localize(TZ, ambiguous=True)
    except pytz.exceptions.NonExistentTimeError:
        return times.tz_localize(TZ, nonexistent="shift_forward")


def solar_positions(loc: Location, times: pd.DatetimeIndex) -> pd.DataFrame:
    return cast(pd.DataFrame, loc.get_solarposition(times))


# ---------------------------------------------------------------- per-frame


def shadow_shift(
    dsm: np.ndarray, dtm: np.ndarray, az_deg: float, alt_deg: float, res: float
) -> np.ndarray:
    """Boolean shaded mask via iterative direction shifts (exact per frame)."""
    H, W = dsm.shape
    if alt_deg <= 0:
        return np.ones((H, W), dtype=bool)
    z = np.where(np.isnan(dsm), dtm, dsm)
    tan_alt = math.tan(math.radians(alt_deg))
    zmax = float(np.nanmax(z)) - float(np.min(z))
    nmax = int(math.ceil(zmax / (tan_alt * res))) if tan_alt > 0 else 0
    nmax = min(nmax, max(H, W))
    a = math.radians(az_deg)
    dr_f, dc_f = math.cos(a), math.sin(a)
    sh = np.zeros((H, W), dtype=bool)
    for i in range(1, nmax + 1):
        dr, dc = round(dr_f * i), round(dc_f * i)
        if dr == 0 and dc == 0:
            continue
        dist = math.hypot(dr, dc) * res
        if dr >= 0:
            dr_src, dr_dst = slice(dr, H), slice(0, H - dr)
        else:
            dr_src, dr_dst = slice(0, H + dr), slice(-dr, H)
        if dc >= 0:
            dc_src, dc_dst = slice(dc, W), slice(0, W - dc)
        else:
            dc_src, dc_dst = slice(0, W + dc), slice(-dc, W)
        diff = z[dr_src, dc_src] - z[dr_dst, dc_dst]
        sh[dr_dst, dc_dst] |= diff / dist > tan_alt
    return sh


# ---------------------------------------------------------------- horizon map


def _step_ladder(max_px: int) -> list[int]:
    steps: list[int] = []
    for lo, hi, inc in ((1, 41, 1), (41, 121, 2), (121, 321, 4), (321, max_px + 1, 8)):
        steps.extend(range(lo, min(hi, max_px + 1), inc))
    return sorted(set(steps))


def horizon_map(
    dsm: np.ndarray, dtm: np.ndarray, res: float, sector_deg: float = HORIZON_SECTOR_DEG
) -> np.ndarray:
    """tan(elevation) of the horizon per (sector, cell). Sectors start at N."""
    H, W = dsm.shape
    z = np.where(np.isnan(dsm), dtm, dsm)
    nsec = int(round(360.0 / sector_deg))
    hor = np.zeros((nsec, H, W), dtype=np.float32)
    ladder = _step_ladder(max(H, W))
    from .progress import Progress

    prog = Progress(nsec, "horizon")
    for k in range(nsec):
        a = math.radians(k * sector_deg)
        dr_f, dc_f = math.cos(a), math.sin(a)
        hk = hor[k]
        for i in ladder:
            dr, dc = round(dr_f * i), round(dc_f * i)
            if dr == 0 and dc == 0:
                continue
            dist = math.hypot(dr, dc) * res
            if dr >= 0:
                dr_src, dr_dst = slice(dr, H), slice(0, H - dr)
            else:
                dr_src, dr_dst = slice(0, H + dr), slice(-dr, H)
            if dc >= 0:
                dc_src, dc_dst = slice(dc, W), slice(0, W - dc)
            else:
                dc_src, dc_dst = slice(0, W + dc), slice(-dc, W)
            diff = z[dr_src, dc_src] - z[dr_dst, dc_dst]
            np.maximum(
                hk[dr_dst, dc_dst],
                (diff / dist).astype(np.float32),
                out=hk[dr_dst, dc_dst],
            )
        prog.update(k + 1)
    prog.finish()
    return hor


def shadow_from_horizon(
    hor: np.ndarray, sector_deg: float, az_deg: float, alt_deg: float
) -> np.ndarray:
    H, W = hor.shape[1], hor.shape[2]
    if alt_deg <= 0:
        return np.ones((H, W), dtype=bool)
    nsec = hor.shape[0]
    k = int(round((az_deg % 360.0) / sector_deg)) % nsec
    return hor[k] > math.tan(math.radians(alt_deg))


def sky_view_factor(hor: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """SVF per cell (over mask) from horizon angles: mean cos^2."""
    ang = np.arctan(np.clip(hor, 0, None))
    svf_map = np.mean(np.cos(ang) ** 2, axis=0)
    return svf_map[mask]


# ---------------------------------------------------------------- irradiance


def clearsky_irradiance(loc: Location, times: pd.DatetimeIndex) -> pd.DataFrame:
    return cast(pd.DataFrame, loc.get_clearsky(times))


def poa_on_plane(
    cs: pd.DataFrame, sp: pd.DataFrame, tilt: float, azimuth: float
) -> pd.DataFrame:
    poa = cast(
        pd.DataFrame,
        irradiance.get_total_irradiance(
            surface_tilt=tilt,
            surface_azimuth=azimuth,
            solar_zenith=sp["apparent_zenith"],
            solar_azimuth=sp["azimuth"],
            dni=cs["dni"],
            ghi=cs["ghi"],
            dhi=cs["dhi"],
        ),
    )
    return poa
