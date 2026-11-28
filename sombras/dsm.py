"""Digital surface/terrain model from PNOA LiDAR tiles."""

from pathlib import Path

import numpy as np
from scipy import ndimage

RES = 0.5  # m
LAS_GROUND = 2


def build_dsm(laz_paths: list, lat: float, lon: float, radius_m: float,
              res: float = RES) -> dict:
    """Return grid dict {dtm, dsm, height, x0, y0, res} covering the bbox."""
    import laspy

    from .geo import to_utm

    e, n = to_utm(lat, lon)
    x0, y0 = e - radius_m, n - radius_m
    w = int(round(2 * radius_m / res))
    h = int(round(2 * radius_m / res))
    x1, y1 = x0 + w * res, y0 + h * res

    points = []
    for path in laz_paths:
        las = laspy.read(str(path))
        xs = np.asarray(las.x)
        ys = np.asarray(las.y)
        zs = np.asarray(las.z)
        cls = np.asarray(las.classification)
        m = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        points.append(np.stack([xs[m], ys[m], zs[m], cls[m]], axis=1))
    pts = np.concatenate(points)
    if len(pts) == 0:
        raise SystemExit("No LiDAR points inside the study bbox.")

    # ---- DSM: max height per cell
    ix = np.clip(((pts[:, 0] - x0) / res).astype(np.int64), 0, w - 1)
    jy = np.clip(((pts[:, 1] - y0) / res).astype(np.int64), 0, h - 1)
    flat = jy * w + ix
    dsm = np.full(w * h, -np.inf)
    with np.errstate(invalid="ignore"):
        np.maximum.at(dsm, flat, pts[:, 2])
    dsm = dsm.reshape(h, w)
    dsm[np.isneginf(dsm)] = np.nan

    # ---- DTM: ground points binned at 2 m (median), then upsampled
    g = pts[pts[:, 3] == LAS_GROUND]
    if len(g) < 100:
        raise SystemExit("Too few ground points; cannot build DTM.")
    co = int(round(2.0 / res))
    cw, ch = int(round(w / co)), int(round(h / co))
    gx = np.clip(((g[:, 0] - x0) / 2.0).astype(np.int64), 0, cw - 1)
    gy = np.clip(((g[:, 1] - y0) / 2.0).astype(np.int64), 0, ch - 1)
    dtm_grid = _bin_median(g[:, 2], gy * cw + gx, cw * ch).reshape(ch, cw)
    filled = _fill_nan(dtm_grid)
    dtm = np.kron(filled, np.ones((co, co)))[:h, :w]
    dtm = ndimage.gaussian_filter(dtm, sigma=1.0, mode="nearest")

    # ---- fill DSM gaps
    known = ~np.isnan(dsm)
    if (~known).any():
        near = _fill_nan(dsm)
        dsm = np.where(known, dsm, near)
        dist = np.asarray(ndimage.distance_transform_edt(~known))
        dsm = np.where(dist > 2.0, dtm, dsm)

    height = dsm - dtm
    return {
        "dtm": dtm,
        "dsm": dsm,
        "height": height,
        "x0": x0,
        "y0": y0,
        "res": res,
        "radius": radius_m,
    }


def _bin_median(values: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    """Median of values per bin index (no pandas dependency)."""
    out = np.full(n, np.nan)
    order = np.argsort(values)
    v = values[order]
    b = idx[order]
    starts = np.searchsorted(b, np.arange(n), side="left")
    ends = np.searchsorted(b, np.arange(n), side="right")
    for i in range(n):
        if ends[i] > starts[i]:
            out[i] = np.median(v[starts[i]:ends[i]])
    return out


def _fill_nan(a: np.ndarray) -> np.ndarray:
    """Fill NaNs with the nearest finite value."""
    idx = np.asarray(
        ndimage.distance_transform_edt(
            np.isnan(a), return_distances=False, return_indices=True
        )
    )
    return a[idx[0], idx[1]]


def cache_path(radius_m: float) -> Path:
    from .config import DSM_DIR

    DSM_DIR.mkdir(parents=True, exist_ok=True)
    return DSM_DIR / f"dsm_r{int(radius_m)}_res{RES}.npz"


def load_or_build(laz_paths: list, lat: float, lon: float, radius_m: float) -> dict:
    path = cache_path(radius_m)
    if path.exists():
        data = np.load(path)
        return {k: data[k] for k in data.files}
    grid = build_dsm(laz_paths, lat, lon, radius_m)
    np.savez_compressed(path, **grid)
    return grid
