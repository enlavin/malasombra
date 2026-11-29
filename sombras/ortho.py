"""PNOA ortho imagery base map: IGN WMTS tiles mosaicked onto the DSM grid.

Fetches keyless WMTS tiles (LAYER OI.OrthoimageCoverage, matrix set
EPSG:25830) covering the study bbox, mosaics them, resamples to the DSM
grid (row 0 = south) and caches the result as a PNG.
"""

import io
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from .config import (
    ORTHO_DIR,
    ORTHO_FORMAT,
    ORTHO_LAYER,
    ORTHO_STYLE,
    ORTHO_TMS,
    ORTHO_URL,
)
from .fetch import UA

TILE_PX = 256
MAX_TILES = 64
GAP_COLOR = (235, 232, 226)  # fill for imagery gaps, matches BASE_COLOR

_GEOM: dict[str, dict[int, dict]] = {}


def _loc_tag(lat: float, lon: float) -> str:
    return f"{lat:.7f}_{lon:.7f}"


def cache_path(lat: float, lon: float, radius_m: float, res: float) -> Path:
    return ORTHO_DIR / f"ortho_{_loc_tag(lat, lon)}_r{radius_m:g}_res{res:g}.png"


# ---- WMTS tile matrix geometry -------------------------------------------


def _tms_geometry(epsg: str) -> dict[int, dict]:
    """Parse GetCapabilities once: level -> {res, ox, oy} per matrix set."""
    if epsg in _GEOM:
        return _GEOM[epsg]
    resp = requests.get(
        ORTHO_URL,
        params={"SERVICE": "WMTS", "REQUEST": "GetCapabilities",
                "VERSION": "1.0.0"},
        headers={"User-Agent": UA},
        timeout=30,
    )
    resp.raise_for_status()
    xml = resp.text
    geom: dict[int, dict] = {}
    for section in re.split(r"<TileMatrixSet>", xml)[1:]:
        ident = re.search(r"<ows:Identifier>([^<]+)</ows:Identifier>", section)
        if not ident or ident.group(1) != epsg:
            continue
        for block in re.findall(r"<TileMatrix>(.*?)</TileMatrix>", section,
                                re.S):
            lvl = re.search(r"<ows:Identifier>([^<]+)<", block)
            scale = re.search(r"<ScaleDenominator>([^<]+)<", block)
            corner = re.search(r"<TopLeftCorner>([^<]+)<", block)
            if not (lvl and scale and corner):
                continue
            ox, oy = (float(v) for v in corner.group(1).split())
            geom[int(lvl.group(1))] = {
                "res": float(scale.group(1)) * 0.28e-3,
                "ox": ox,
                "oy": oy,
            }
    if not geom:
        raise ValueError(f"matrix set {epsg} not found in capabilities")
    _GEOM[epsg] = geom
    return geom


def _tile_count(geo: dict, x0: float, y0: float, x1: float, y1: float) -> int:
    span = geo["res"] * TILE_PX
    cols = math.ceil((x1 - x0) / span) + 1
    rows = math.ceil((y1 - y0) / span) + 1
    return cols * rows


def _pick_level(geom: dict[int, dict], grid_res: float,
                x0: float, y0: float, x1: float, y1: float) -> tuple[int, float]:
    """Finest level with res <= grid_res, coarsened until tile count fits."""
    order = sorted(geom, key=lambda lv: geom[lv]["res"])  # finest first
    ok = [lv for lv in order if geom[lv]["res"] <= grid_res]
    level = ok[0] if ok else order[0]
    i = order.index(level)
    while i + 1 < len(order) \
            and _tile_count(geom[level], x0, y0, x1, y1) > MAX_TILES:
        i += 1
        level = order[i]
    return level, geom[level]["res"]


# ---- tile fetching --------------------------------------------------------


def _get_tile(level: int, row: int, col: int) -> Image.Image | None:
    params = {
        "SERVICE": "WMTS", "REQUEST": "GetTile", "VERSION": "1.0.0",
        "LAYER": ORTHO_LAYER, "STYLE": ORTHO_STYLE,
        "TILEMATRIXSET": ORTHO_TMS, "TILEMATRIX": str(level),
        "FORMAT": ORTHO_FORMAT, "TILEROW": str(row), "TILECOL": str(col),
    }
    last_err = "unknown error"
    for _ in range(3):
        try:
            resp = requests.get(ORTHO_URL, params=params,
                                headers={"User-Agent": UA}, timeout=30)
            ctype = resp.headers.get("Content-Type", "")
            if resp.status_code == 200 and ctype.startswith("image/"):
                return Image.open(io.BytesIO(resp.content)).convert("RGB")
            last_err = f"HTTP {resp.status_code} {ctype or 'no content-type'}"
        except Exception as ex:
            last_err = str(ex)
        time.sleep(0.5)
    print(f"WARNING: tile {level}/{row}/{col} failed after 3 attempts "
          f"({last_err}); filling with fallback color", flush=True)
    return None


# ---- cache ----------------------------------------------------------------


def _load_cache(path: Path, x0: float, y0: float, res: float,
                w: int, h: int) -> np.ndarray | None:
    meta = path.with_suffix(".json")
    if not (path.exists() and meta.exists()):
        return None
    try:
        exp = {"x0": x0, "y0": y0, "res": res, "w": w, "h": h}
        if json.loads(meta.read_text()) != exp:
            return None
        rgb = np.asarray(Image.open(path))
        if rgb.shape[:2] != (h, w):
            return None
        return rgb
    except Exception:
        return None


def _save_cache(path: Path, rgb: np.ndarray, x0: float, y0: float,
                res: float, w: int, h: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    path.with_suffix(".json").write_text(json.dumps(
        {"x0": x0, "y0": y0, "res": res, "w": w, "h": h}))


# ---- public API ------------------------------------------------------------


def _normalize(rgb: np.ndarray) -> np.ndarray:
    """Global 2-98 percentile stretch (keeps the color balance intact)."""
    f = rgb.astype(np.float32)
    lo, hi = np.percentile(f, (2.0, 98.0))
    if hi - lo < 1e-3:
        return rgb
    return np.clip((f - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def fetch_ortho(grid: dict, lat: float, lon: float,
                radius_m: float) -> np.ndarray | None:
    """Ortho RGB aligned to the DSM grid (row 0 = south), or None on failure.

    Grid geometry comes from the grid dict (x0, y0 = SW corner in UTM,
    res = m/px); NaN-free, gaps filled with GAP_COLOR.
    """
    from .progress import done, step

    h, w = grid["dsm"].shape
    res = float(grid["res"])
    x0, y0 = float(grid["x0"]), float(grid["y0"])
    x1, y1 = x0 + w * res, y0 + h * res

    path = cache_path(lat, lon, radius_m, res)
    cached = _load_cache(path, x0, y0, res, w, h)
    if cached is not None:
        step(f"Ortho imagery: cache hit ({path.name})")
        return cached

    try:
        geom = _tms_geometry(ORTHO_TMS)
        level, tres = _pick_level(geom, res, x0, y0, x1, y1)
    except Exception as ex:
        print(f"WARNING: PNOA WMTS unavailable ({ex}); "
              "falling back to hillshade base map", flush=True)
        return None

    geo = geom[level]
    c0 = math.floor((x0 - geo["ox"]) / (tres * TILE_PX))
    c1 = math.floor((x1 - geo["ox"]) / (tres * TILE_PX))
    r0 = math.floor((geo["oy"] - y1) / (tres * TILE_PX))
    r1 = math.floor((geo["oy"] - y0) / (tres * TILE_PX))
    tiles = [(c, r) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    step(f"Fetching PNOA ortho imagery: {len(tiles)} tile(s) @ {tres:.2f} m/px")
    with ThreadPoolExecutor(max_workers=8) as pool:
        imgs = list(pool.map(lambda cr: _get_tile(level, cr[1], cr[0]), tiles))
    got = sum(i is not None for i in imgs)
    if got == 0:
        print("WARNING: no ortho tiles returned; "
              "falling back to hillshade base map", flush=True)
        return None

    canvas = Image.new(
        "RGB", ((c1 - c0 + 1) * TILE_PX, (r1 - r0 + 1) * TILE_PX), GAP_COLOR)
    for (c, r), img in zip(tiles, imgs, strict=True):
        if img is not None:
            canvas.paste(img, ((c - c0) * TILE_PX, (r - r0) * TILE_PX))

    # crop to the study bbox (canvas is north-up, row 0 at top = north)
    left = (x0 - geo["ox"]) / tres - c0 * TILE_PX
    right = (x1 - geo["ox"]) / tres - c0 * TILE_PX
    top = (geo["oy"] - y1) / tres - r0 * TILE_PX
    bottom = (geo["oy"] - y0) / tres - r0 * TILE_PX
    crop = canvas.crop((round(left), round(top), round(right), round(bottom)))
    rgb = np.asarray(crop.resize((w, h), Image.Resampling.LANCZOS))[::-1]
    rgb = _normalize(np.ascontiguousarray(rgb))
    _save_cache(path, rgb, x0, y0, res, w, h)
    done(f"Ortho imagery: {got}/{len(tiles)} tiles -> {path.name}")
    return rgb
