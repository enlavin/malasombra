"""Shadow computation: per-frame ray casting and horizon maps; solar geometry."""

import calendar
import math
import re
from typing import cast

import numpy as np
import pandas as pd
from pvlib import irradiance
from pvlib.location import Location

TZ = "Europe/Madrid"
HORIZON_SECTOR_DEG = 2.0


def location(lat: float, lon: float, altitude: float) -> Location:
    return Location(lat, lon, tz=TZ, altitude=altitude)


def solar_times(year: int | None = None, date: str | None = None,
                step_min: int = 60,
                hours: list[tuple[int, int]] | None = None) -> pd.DatetimeIndex:
    if date:
        if hours:
            ha, ma = hours[0]
            hb, mb = hours[-1]
            end_min = 59 if mb == 0 else mb
            start = f"{date} {ha:02d}:{ma:02d}"
            end = f"{date} {hb:02d}:{end_min:02d}"
        else:
            start = f"{date} 00:00"
            end = f"{date} 23:59"
    else:
        start = f"{year}-01-01 00:00"
        end = f"{year}-12-31 23:59"
    return pd.date_range(start, end, freq=f"{step_min}min", tz=TZ)


def _parse_clock(s: str, what: str) -> tuple[int, int]:
    parts = s.split(":")
    if len(parts) > 2 or not all(p.isdigit() for p in parts):
        raise SystemExit(f"Invalid {what} {s!r}: use HH or HH:MM")
    hh = int(parts[0])
    mm = int(parts[1]) if len(parts) == 2 else 0
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise SystemExit(f"Invalid {what} {s!r}: use HH or HH:MM")
    return hh, mm


def parse_hour_range(hour: str) -> list[tuple[int, int]]:
    """Parse '15' or '13-17' into a list of (hour, minute) pairs."""
    if "-" in hour:
        a, b = hour.split("-", 1)
        ha, ma = _parse_clock(a, "--hour")
        hb, mb = _parse_clock(b, "--hour")
        if hb < ha:
            raise SystemExit(f"--hour range {hour!r} must be ascending")
        if ma != mb:
            raise SystemExit(f"--hour range {hour!r} endpoints must share "
                             "minutes")
        return [(h, ma) for h in range(ha, hb + 1)]
    return [_parse_clock(hour, "--hour")]


_YM_RE = re.compile(r"\d{4}-\d{2}")


def _parse_year_month(s: str) -> tuple[int, int]:
    m = _YM_RE.fullmatch(s)
    if not m:
        raise SystemExit(f"Invalid --month endpoint {s!r}: use YYYY-MM")
    y, mo = int(s[:4]), int(s[5:7])
    if not (1 <= mo <= 12):
        raise SystemExit(f"Invalid --month {s!r}: months are 1-12")
    if not (1900 <= y <= 2100):
        raise SystemExit(f"Invalid --month {s!r}: year must be 1900-2100")
    return y, mo


def month_uses_explicit_years(month: str) -> bool:
    return ":" in month or bool(_YM_RE.fullmatch(month))


def parse_month_range(month: str,
                      year: int | None = None) -> list[tuple[int, int]]:
    """Parse a --month value into a list of (year, month) pairs.

    Forms:
      M               -> single month of `year` (default: current year)
      M-N             -> ascending months M..N of `year` (same year)
      YYYY-MM         -> single explicit month
      YYYY-MM:YYYY-MM -> chronological range, may span years
    """
    if ":" in month:
        a, b = month.split(":", 1)
        ya, ma = _parse_year_month(a)
        yb, mb = _parse_year_month(b)
        if (yb, mb) < (ya, ma):
            raise SystemExit(f"--month range {month!r} must be chronological")
        months = []
        y, m = ya, ma
        while (y, m) <= (yb, mb):
            months.append((y, m))
            m += 1
            if m > 12:
                y, m = y + 1, 1
        return months
    if _YM_RE.fullmatch(month):
        return [_parse_year_month(month)]
    if year is None:
        year = pd.Timestamp.today().year
    if "-" in month:
        a, b = month.split("-", 1)
        if _YM_RE.fullmatch(a):
            raise SystemExit(f"Invalid --month {month!r}: use "
                             "YYYY-MM:YYYY-MM for a range across years")
        if not (a.isdigit() and b.isdigit()):
            raise SystemExit(f"Invalid --month {month!r}: use M, M-N, "
                             "YYYY-MM or YYYY-MM:YYYY-MM")
        ma, mb = int(a), int(b)
        if not (1 <= ma <= 12 and 1 <= mb <= 12):
            raise SystemExit(f"Invalid --month {month!r}: months are 1-12")
        if mb < ma:
            raise SystemExit(f"--month range {month!r} must be ascending; "
                             "use YYYY-MM:YYYY-MM for a range across years")
        return [(year, m) for m in range(ma, mb + 1)]
    if not month.isdigit() or not (1 <= int(month) <= 12):
        raise SystemExit(f"Invalid --month {month!r}: use M, M-N, YYYY-MM "
                         "or YYYY-MM:YYYY-MM")
    return [(year, int(month))]


def solar_times_fixed_hour(year: int | None = None,
                           months: list[tuple[int, int]] | None = None,
                           hour: str = "12:00") -> pd.DatetimeIndex:
    """Timestamps at fixed hour(s) for each day of the given (year, month)s.

    ``months`` may span years; ``year`` is only used when ``months`` is None
    (all twelve months of that year).
    """
    hours = parse_hour_range(hour)
    if months is None:
        if year is None:
            year = pd.Timestamp.today().year
        months = [(year, m) for m in range(1, 13)]
    day_parts = []
    for y, m in months:
        last = calendar.monthrange(y, m)[1]
        day_parts.append(pd.date_range(f"{y}-{m:02d}-01",
                                       f"{y}-{m:02d}-{last:02d}",
                                       freq="D"))
    if len(day_parts) == 1:
        days = day_parts[0]
    else:
        days = pd.DatetimeIndex(
            np.concatenate([dp.values for dp in day_parts]))
    stamps = [days + pd.Timedelta(hours=h, minutes=mm) for h, mm in hours]
    times = pd.DatetimeIndex(np.concatenate([s.values for s in stamps]))
    times = times.sort_values()
    try:
        return times.tz_localize(TZ)
    except ValueError:
        # DST edge times: nonexistent (spring) shift forward, ambiguous
        # (autumn) take the first occurrence (DST).
        return times.tz_localize(TZ, ambiguous=True,
                                 nonexistent="shift_forward")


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
