"""Segment the building containing the GPS point and fit its roof geometry."""

import json
from pathlib import Path
from typing import cast

import numpy as np
from scipy import ndimage

HEIGHT_THRESHOLD_M = 2.5


def find_building(grid: dict) -> dict:
    from .progress import done, step

    h = grid["height"]
    dsm = grid["dsm"]
    res = grid["res"]
    step("Labeling building components (height > 2.5 m)")
    mask = h > HEIGHT_THRESHOLD_M
    labeled = ndimage.label(mask)
    lab = cast(np.ndarray, labeled[0] if isinstance(labeled, tuple) else labeled)
    r, c = h.shape[0] // 2, h.shape[1] // 2
    lid = int(lab[r, c])
    if lid == 0:
        # point not on a roof cell; take nearest building cell within 10 m
        edt = cast(
            tuple[np.ndarray, np.ndarray],
            ndimage.distance_transform_edt(
                lab == 0, return_distances=True, return_indices=True
            ),
        )
        dist = edt[0]
        idx = edt[1]
        nearest = int(lab[idx[0][r, c], idx[1][r, c]])
        if nearest == 0 or float(dist[r, c]) > 10.0:
            raise SystemExit("No building found under/near the GPS point.")
        lid = nearest
    bmask = lab == lid
    done(f"study building: component {lid}, {int(bmask.sum()):,} cells")

    area = float(bmask.sum()) * res * res

    # ---- roof plane fit(s): least squares on (east, north, z), outlier-robust
    ys, xs = np.nonzero(bmask)
    px = xs * res
    py = ys * res
    pz = dsm[ys, xs]
    step("Fitting roof plane(s)")
    planes = _fit_planes(px, py, pz, res)
    done(f"{len(planes)} plane(s)")

    # ---- boundary polygon (matplotlib contour on the mask)
    step("Tracing boundary polygon")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure()
    cs = plt.contour(
        np.arange(bmask.shape[1]) * res,
        np.arange(bmask.shape[0]) * res,
        bmask.astype(float),
        levels=[0.5],
    )
    segs = list(cs.allsegs[0])
    plt.close(fig)
    seg = max(segs, key=len) if segs else np.zeros((0, 2))
    done(f"largest contour: {len(seg)} points")
    # contour coords are (x_px, y_px) in grid units; to UTM
    poly_utm = [
        [float(grid["x0"] + x), float(grid["y0"] + y)] for x, y in seg
    ]

    return {
        "mask": bmask,
        "area_m2": area,
        "planes": planes,
        "polygon_utm": poly_utm,
        "label_id": int(lid),
    }


def _fit_planes(px, py, pz, res) -> list[dict]:
    """Fit one or two roof planes (split by residual sign if bimodal)."""
    coef = _lstsq(px, py, pz)
    resid = pz - (coef[0] * px + coef[1] * py + coef[2])
    pos, neg = resid > 0.3, resid < -0.3
    if pos.mean() > 0.15 and neg.mean() > 0.15:
        p1 = _plane(px[pos], py[pos], pz[pos], res)
        p2 = _plane(px[neg], py[neg], pz[neg], res)
        return [p1, p2]
    return [_plane(px, py, pz, res)]


def _lstsq(x, y, z) -> np.ndarray:
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return coef


def _plane(x, y, z, res) -> dict:
    coef = _lstsq(x, y, z)
    a, b = float(coef[0]), float(coef[1])
    n = np.array([a, b, 1.0])
    n /= np.linalg.norm(n)
    tilt = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))
    # PV azimuth: horizontal direction of the downward slope (aspect)
    az = float(np.degrees(np.arctan2(-a, -b))) % 360.0
    return {
        "tilt_deg": tilt,
        "azimuth_deg": az,
        "area_m2": float(len(x)) * res * res,
        "mean_height_m": float(np.mean(z)),
    }


def save_report(roof: dict, path: Path) -> None:
    out = {
        "area_m2": roof["area_m2"],
        "planes": roof["planes"],
        "polygon_utm": roof["polygon_utm"],
    }
    path.write_text(json.dumps(out, indent=2))
