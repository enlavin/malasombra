"""Spanish Catastro parcel lookup: refcat, polygon and data for a GPS point.

Primary path: OVC Coordinates REST (lat/lon -> refcat) then INSPIRE WFS CP
GetParcel (refcat -> GML polygon, EPSG:25830). Fallback: WFS BBOX query with
point-in-polygon selection. Covers all Spain except País Vasco and Navarra.

All geometry is returned in UTM 30N (E, N), matching the study grid.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import requests
from defusedxml import ElementTree as SafeET

from .config import CATASTRO_DIR
from .fetch import UA

COORD_URL = ("https://ovc.catastro.meh.es/OVCServWeb/OVCWcfCallejero/"
             "COVCCoordenadas.svc/rest/Consulta_RCCOOR")
DNP_URL = ("https://ovc.catastro.meh.es/OVCServWeb/OVCWcfCallejero/"
           "COVCCallejero.svc/rest/Consulta_DNPRC")
WFS_URL = "https://ovc.catastro.meh.es/INSPIRE/wfsCP.aspx"

_TIMEOUT = 30
BBOX_PAD_M = 150.0  # fallback bbox half-size around the point

# parcel auto-snap to ortho imagery edges: catastro vector graphics carry a
# systematic georeferencing offset (often 1-5 m) vs PNOA/LiDAR.
SNAP_RANGE_M = 6.0
SNAP_STEP_M = 0.5
SNAP_MIN_IMPROVE = 1.25  # best score must beat the unshifted score by this
SNAP_AMBIGUITY = 0.85    # a second peak this strong -> refuse to snap
SNAP_MIN_PEAK_DIST_M = 2.0

Point = tuple[float, float]
Ring = list[Point]


# ---- low-level fetch ------------------------------------------------------


def _get(url: str, params: dict[str, str]) -> bytes:
    resp = requests.get(url, params=params, headers={"User-Agent": UA},
                        timeout=_TIMEOUT)
    resp.raise_for_status()
    return resp.content


# ---- OVC Coordinates REST: lat/lon -> refcat ------------------------------


def refcat_from_point(lat: float, lon: float) -> dict | None:
    """Cadastral reference + address of the parcel at (lat, lon), or None.

    SRS must carry the EPSG: prefix (EPSG:4258, ETRS89 ~= WGS84 here).
    """
    xml = _get(COORD_URL, {"SRS": "EPSG:4258", "CoorX": f"{lon:.6f}",
                           "CoorY": f"{lat:.6f}"})
    root = SafeET.fromstring(xml)
    cuerr = root.findtext("{*}control/{*}cuerr")
    if cuerr is not None and cuerr.strip() != "0":
        return None
    coord = root.find(".//{*}coord")
    if coord is None:
        return None
    pc1 = coord.findtext("{*}pc/{*}pc1") or ""
    pc2 = coord.findtext("{*}pc/{*}pc2") or ""
    if not (pc1 and pc2):
        return None
    return {"refcat": pc1 + pc2, "address": coord.findtext("{*}ldt")}


# ---- OVC DNP REST: refcat -> alphanumeric data -----------------------------


def parcel_info(refcat: str) -> dict | None:
    """Non-protected alphanumeric data for a parcel (use, surfaces, year)."""
    xml = _get(DNP_URL, {"RefCat": refcat, "Provincia": "", "Municipio": ""})
    root = SafeET.fromstring(xml)
    if root.find(".//{*}lerr") is not None:
        return None
    return {
        "address": root.findtext(".//{*}ldt"),
        "use": root.findtext(".//{*}luso"),
        "sfc_m2": _num(root.findtext(".//{*}sfc")),
        "year_built": _num(root.findtext(".//{*}ant")),
    }


def _num(text: str | None) -> float | int | None:
    if text is None or not text.strip():
        return None
    try:
        v = float(text)
        return int(v) if v == int(v) else v
    except ValueError:
        return None


# ---- INSPIRE WFS CP: parcel polygon(s) -------------------------------------


def _parse_poslist(text: str, attrs: dict[str, str]) -> Ring:
    """Parse a gml:posList into [(E, N), ...] handling 2D and 3D."""
    try:
        nums = [float(v) for v in text.split()]
    except ValueError:
        return []
    dim_text = attrs.get("srsDimension") or ""
    count = attrs.get("count") or ""
    try:
        dim = int(dim_text)
    except ValueError:
        dim = 0
    if dim not in (2, 3) and count.strip():
        try:
            dim = len(nums) // int(count)
        except ValueError:
            dim = 0
    if dim not in (2, 3):
        dim = 3 if len(nums) % 3 == 0 and len(nums) % 2 else 2
    stride = (2, 3)[dim == 3]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums), stride)]


def parse_parcel_gml(xml: bytes) -> list[dict]:
    """Parse WFS CP GetFeature GML into [{refcat, area_m2, rings}, ...].

    rings is a list of surfaces; each surface is {"outer": Ring,
    "holes": [Ring, ...]} in EPSG:25830 (E, N).
    """
    root = SafeET.fromstring(xml)
    parcels = []
    for member in root.findall(".//{*}member"):
        node = member[0] if len(member) else None
        if node is None:
            continue
        parcel = _parse_parcel_node(node)
        if parcel:
            parcels.append(parcel)
    return parcels


def _parse_parcel_node(node) -> dict | None:
    """Parse one cp:CadastralParcel element into the parcel dict."""
    rings: list[dict] = []
    for patch in node.findall(".//{*}PolygonPatch"):
        exterior = patch.find("{*}exterior")
        if exterior is None:
            continue
        pl = exterior.find("{*}LinearRing/{*}posList")
        if pl is None:
            continue
        holes = []
        for interior in patch.findall("{*}interior"):
            ip = interior.find("{*}LinearRing/{*}posList")
            if ip is not None:
                holes.append(_parse_poslist(ip.text or "", ip.attrib))
        rings.append({"outer": _parse_poslist(pl.text or "", pl.attrib),
                      "holes": holes})
    if not rings:
        return None
    area = None
    av = node.find("{*}areaValue")
    if av is not None and av.text:
        try:
            area = float(av.text)
        except ValueError:
            area = None
    if area is None:
        area = sum(_poly_area(r["outer"]) - sum(_poly_area(h)
                                                for h in r["holes"])
                   for r in rings)
    refcat = (node.findtext("{*}nationalCadastralReference")
              or node.get("{http://www.opengis.net/gml/3.2}id") or "")
    return {"refcat": refcat, "area_m2": area, "rings": rings}


def parcel_from_refcat(refcat: str) -> dict | None:
    """Fetch one parcel polygon via the GetParcel stored query."""
    xml = _get(WFS_URL, {
        "service": "WFS", "version": "2.0.0", "request": "GetFeature",
        "STOREDQUERIE_ID": "GetParcel", "refcat": refcat,
        "srsname": "EPSG::25830",
    })
    ps = parse_parcel_gml(xml)
    return ps[0] if ps else None


def parcels_from_bbox(e: float, n: float) -> list[dict]:
    """Fetch parcels in a small bbox around a UTM 30N point."""
    pad = BBOX_PAD_M
    bbox = f"{e - pad:.0f},{n - pad:.0f},{e + pad:.0f},{n + pad:.0f}"
    xml = _get(WFS_URL, {
        "service": "WFS", "version": "2.0.0", "request": "GetFeature",
        "typenames": "cp.cadastralparcel", "SRSname": "EPSG::25830",
        "bbox": bbox,
    })
    return parse_parcel_gml(xml)


# ---- geometry helpers (no shapely; stdlib only) ----------------------------


def _poly_area(ring: Ring) -> float:
    """Shoelace area, positive regardless of ring orientation."""
    s = 0.0
    for i in range(len(ring)):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % len(ring)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def point_in_ring(pt: Point, ring: Ring) -> bool:
    """Ray casting; boundary tolerance ignored."""
    x, y = pt
    inside = False
    for i in range(len(ring)):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % len(ring)]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xin > x:
                inside = not inside
    return inside


def point_in_surface(pt: Point, surface: dict) -> bool:
    return (point_in_ring(pt, surface["outer"])
            and not any(point_in_ring(pt, h) for h in surface["holes"]))


def parcel_contains_point(pt: Point, parcel: dict) -> bool:
    return any(point_in_surface(pt, s) for s in parcel["rings"])


# ---- parcel alignment: manual shift + ortho-edge auto-snap -----------------


def apply_shift(parcel: dict, dx: float, dy: float) -> None:
    """Translate every ring of the parcel by (dx, dy) meters (UTM E/N)."""
    parcel["rings"] = [
        {"outer": [(x + dx, y + dy) for x, y in s["outer"]],
         "holes": [[(x + dx, y + dy) for x, y in h] for h in s["holes"]]}
        for s in parcel["rings"]
    ]
    prev = parcel.get("shift") or [0.0, 0.0]
    parcel["shift"] = [prev[0] + dx, prev[1] + dy]


def _boundary_points(parcel: dict, spacing_m: float = 0.25) -> np.ndarray:
    """Points sampled along all outer rings, every ~spacing_m meters."""
    segs = []
    for s in parcel["rings"]:
        r = s["outer"]
        for i in range(len(r)):
            x1, y1 = r[i]
            x2, y2 = r[(i + 1) % len(r)]
            n = max(2, int(np.hypot(x2 - x1, y2 - y1) / spacing_m))
            t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
            segs.append(np.array([x1, y1]) + t * np.array([x2 - x1, y2 - y1]))
    return np.vstack(segs) if segs else np.zeros((0, 2))


def _snap_shift(pts: np.ndarray, grad: np.ndarray,
                grid: dict) -> tuple[float, float, str, float, float, float]:
    """Best (dx, dy) aligning boundary points onto high-gradient cells.

    Returns (dx, dy, status, best_score, base_score, second_score) with
    status one of "snapped", "weak", "no_edges", "ambiguous".
    """
    res = grid["res"]
    x0, y0 = grid["x0"], grid["y0"]
    H, W = grad.shape

    def score(dx: float, dy: float) -> float:
        px = ((pts[:, 0] + dx - x0) / res).astype(int)
        py = ((pts[:, 1] + dy - y0) / res).astype(int)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        if not ok.any():
            return 0.0
        return float(grad[py[ok], px[ok]].mean())

    base = score(0.0, 0.0)
    r = SNAP_RANGE_M
    cands = [(score(dx, dy), float(dx), float(dy))
             for dx in np.arange(-r, r + 1e-9, SNAP_STEP_M)
             for dy in np.arange(-r, r + 1e-9, SNAP_STEP_M)
             if abs(dx) < r - 1e-9 and abs(dy) < r - 1e-9]
    if not cands:
        return 0.0, 0.0, "no_edges", 0.0, base, 0.0
    best_s, bx, by = max(cands)
    d2 = SNAP_MIN_PEAK_DIST_M ** 2
    second = max((s for s, dx, dy in cands
                  if (dx - bx) ** 2 + (dy - by) ** 2 >= d2),
                 default=0.0)
    if base <= 1e-6 or best_s < SNAP_MIN_IMPROVE * base:
        return 0.0, 0.0, "weak", best_s, base, second
    if second > SNAP_AMBIGUITY * best_s:
        return 0.0, 0.0, "ambiguous", best_s, base, second
    return bx, by, "snapped", best_s, base, second


def snap_parcel_to_ortho(parcel: dict, grid: dict, ortho: np.ndarray | None) -> None:
    """Shift the parcel so its boundary sits on ortho imagery edges.

    Pure translation estimated by scoring ortho gradient magnitude under the
    parcel boundary over a +/- SNAP_RANGE_M window. On weak/ambiguous scores
    the parcel is left unshifted and a warning is printed.
    """
    from .progress import done, step

    if ortho is None:
        step("WARNING: no ortho imagery available; parcel not snapped")
        parcel["snap"] = {"status": "no_ortho", "dx": 0.0, "dy": 0.0}
        return
    arr = ortho.astype(np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    gy, gx = np.gradient(arr)
    grad = np.hypot(gx, gy)
    pts = _boundary_points(parcel)
    dx, dy, status, best, base, second = _snap_shift(pts, grad, grid)
    parcel["snap"] = {"status": status, "dx": dx, "dy": dy,
                      "score_best": round(best, 2),
                      "score_unshifted": round(base, 2),
                      "score_second": round(second, 2)}
    if status == "snapped":
        apply_shift(parcel, dx, dy)
        done(f"parcel snapped to ortho edges: shift {dx:+.1f}, {dy:+.1f} m")
    else:
        step(f"WARNING: parcel auto-snap {status} (best {best:.1f} vs "
             f"unshifted {base:.1f}, second {second:.1f}); using unshifted "
             "geometry -- use --parcel-shift to correct manually")


# ---- cache -----------------------------------------------------------------


def _cache_path(refcat: str) -> Path:
    return CATASTRO_DIR / f"parcel_{refcat}.json"


def _load_cached(refcat: str) -> dict | None:
    p = _cache_path(refcat)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _store_cached(refcat: str, parcel: dict) -> None:
    CATASTRO_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(refcat).write_text(json.dumps(parcel, indent=2))


# ---- orchestrator ----------------------------------------------------------


def fetch_parcel(lat: float, lon: float) -> dict | None:
    """Parcel containing (lat, lon): polygon + alphanumeric data, or None.

    Returns {refcat, address, use, sfc_m2, year_built, area_m2, rings,
    source} with rings in UTM 30N; None when the service is unreachable or
    no parcel covers the point (with a warning printed).
    """
    from .geo import to_utm
    from .progress import done, step

    e, n = to_utm(lat, lon)
    pt = (e, n)
    rc: dict | None = None
    try:
        step("Catastro: looking up refcat at the point")
        rc = refcat_from_point(lat, lon)
    except requests.RequestException as ex:
        step(f"WARNING: coordinates service failed ({ex})")
    if rc:
        done(f"refcat {rc['refcat']}"
             + (f" ({rc['address']})" if rc["address"] else ""))
    else:
        step("no refcat at this point; falling back to WFS BBOX")

    parcel = None
    if rc:
        refcat = rc["refcat"]
        parcel = _load_cached(refcat)
        if parcel is None:
            try:
                parcel = parcel_from_refcat(refcat)
            except requests.RequestException as ex:
                step(f"WARNING: WFS GetParcel failed ({ex})")
            if parcel:
                parcel["fetched"] = date.today().isoformat()
                _store_cached(refcat, parcel)
    if parcel is None:
        try:
            step("Catastro: WFS BBOX query around the point")
            found = False
            for p in parcels_from_bbox(e, n):
                if parcel_contains_point(pt, p):
                    parcel = p
                    found = True
                    break
            if not found:
                step("no parcel geometry covers the point in the bbox")
        except requests.RequestException as ex:
            step(f"WARNING: WFS BBOX failed ({ex})")
    if parcel is None:
        step("WARNING: no catastro parcel found (País Vasco/Navarra or "
             "unmapped point)")
        return None

    info = {}
    if rc:
        try:
            info = parcel_info(rc["refcat"]) or {}
        except requests.RequestException as ex:
            step(f"WARNING: alphanumeric query failed ({ex})")
    done(f"parcel area: {parcel['area_m2']:.0f} m2 "
         f"({len(parcel['rings'])} surface(s))")
    return {
        "refcat": rc["refcat"] if rc else parcel["refcat"],
        "address": (info.get("address") or rc["address"] if rc
                    else None),
        "use": info.get("use"),
        "sfc_m2": info.get("sfc_m2"),
        "year_built": info.get("year_built"),
        "area_m2": parcel["area_m2"],
        "rings": parcel["rings"],
        "source": "refcat" if rc else "bbox",
    }
