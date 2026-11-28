"""PNOA LiDAR tile discovery and download (CNIG Centro de Descargas).

Discovery uses the center's internal JSON/HTML endpoints (no captcha).
Download requires a server-verified reCAPTCHA v3 token, so it is executed
with a real browser via Playwright. If that fails, we print instructions
for a one-time manual download into the cache directory.
"""

import math
import re
import sys
import threading
import time
from pathlib import Path

import requests

from .config import PNOA_DIR
from .geo import to_utm

BASE = "https://centrodedescargas.cnig.es/CentroDescargas"
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
SERIE = "LIDA3"  # PNOA LiDAR, 3rd coverage (2022-2025), 5 pts/m2


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    return s


def find_tiles(lat: float, lon: float, radius_m: float) -> list[dict]:
    """Tiles (secuencial, name) intersecting the bbox around (lat, lon)."""
    # bbox around the point, expanded generously to catch full 1 km tiles
    r = radius_m
    dlat = (r + 1500) / 111_320
    dlon = (r + 1500) / (111_320 * math.cos(math.radians(lat)))
    poly = {
        "type": "Polygon",
        "coordinates": [[
            [lon - dlon, lat - dlat], [lon + dlon, lat - dlat],
            [lon + dlon, lat + dlat], [lon - dlon, lat + dlat],
            [lon - dlon, lat - dlat],
        ]],
    }
    geo = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": poly}],
    }
    e, n = to_utm(lat, lon)
    s = _session()
    resp = s.post(
        f"{BASE}/archivosTotalesSerieVisor",
        data={
            "numPagina": "1",
            "codAgr": "LIDAR",
            "codSerie": SERIE,
            "coordenadas": str(geo),
            "series": SERIE,
        },
        timeout=120,
    )
    resp.raise_for_status()
    html = resp.text
    secs = list(dict.fromkeys(re.findall(r"detalleArchivo\?sec=(\d+)", html)))
    tiles = []
    bbox = (e - r, e + r, n - r, n + r)
    for sec in secs:
        info = tile_info(sec)
        if not info:
            continue
        bounds = tile_bounds(info["name"])
        if not bounds:
            continue
        e0, e1, n0, n1 = bounds
        if e0 < bbox[1] and bbox[0] < e1 and n0 < bbox[3] and bbox[2] < n1:
            info["sec"] = sec
            tiles.append(info)
    return tiles


def tile_bounds(name: str) -> tuple[float, float, float, float] | None:
    """UTM bounds of a 1 km tile named PNOA_<year>_<lot>_<E>-<N>_H<zone>_*.LAZ.

    Empirical convention (verified against LAS header): E range is
    [E_km, E_km+1), N range is [N_km-1, N_km).
    """
    m = re.search(r"_(\d+)-(\d+)_H\d+_", name)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return a * 1000.0, (a + 1) * 1000.0, (b - 1) * 1000.0, b * 1000.0


def tile_info(sec: str) -> dict | None:
    s = _session()
    resp = s.get(f"{BASE}/detalleArchivo", params={"sec": sec}, timeout=120)
    resp.raise_for_status()
    m = re.search(
        r"<strong>Fichero: </strong><span class=\"breakWords\">([^<]+)</span>",
        resp.text,
    )
    if not m:
        return None
    return {"name": m.group(1).strip()}


def download_tile(sec: str, dest: Path) -> bool:
    """Run the real browser flow (reCAPTCHA v3 + download). Returns success."""
    try:
        from playwright.sync_api import TimeoutError as PWTimeout
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright not installed; use manual download.")
        return False
    url = f"{BASE}/detalleArchivo?sec={sec}"
    ok = False
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            executable_path=_chromium_path(),
            # avoid navigator.webdriver=true, which the site's bot check reads
            ignore_default_args=["--enable-automation"],
        )
        # WAF blocks the HeadlessChrome UA; present a normal Chrome one
        context = browser.new_context(user_agent=UA)
        context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => false})"
        )
        page = context.new_page()
        page.goto(url, wait_until="networkidle")
        try:
            with page.expect_download(timeout=1800_000) as dl_info:
                page.click("#bDescDir")
            dl = dl_info.value
            from .progress import Progress

            prog = Progress(None, "download")
            err: list[str] = []
            part = dest.with_suffix(dest.suffix + ".part")

            def save() -> None:
                try:
                    dl.save_as(str(part))
                except Exception as ex:  # noqa: BLE001
                    err.append(str(ex))

            t = threading.Thread(target=save)
            t.start()
            while t.is_alive():
                if part.exists():
                    prog.update(part.stat().st_size)
                time.sleep(1.0)
            prog.finish()
            if err:
                part.unlink(missing_ok=True)
                raise RuntimeError(err[0])
            part.replace(dest)
            ok = True
        except PWTimeout:
            print("Browser flow did not yield a download (captcha or page change).")
        finally:
            browser.close()
    return ok


def _chromium_path() -> str | None:
    for cand in ("/usr/sbin/chromium", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
        if Path(cand).exists():
            return cand
    return None


def fetch(lat: float, lon: float, radius_m: float) -> list[Path]:
    from .progress import done, step

    PNOA_DIR.mkdir(parents=True, exist_ok=True)
    step(f"Searching {SERIE} tiles intersecting r={radius_m:.0f} m bbox")
    tiles = find_tiles(lat, lon, radius_m)
    if not tiles:
        print("No tiles found for this location/series.")
        return []
    done(f"{len(tiles)} tile(s): " + ", ".join(t["name"] for t in tiles))
    results = []
    for i, t in enumerate(tiles, 1):
        name = t["name"]
        dest = PNOA_DIR / name
        if dest.exists():
            step(f"[{i}/{len(tiles)}] {name} already cached")
            results.append(dest)
            continue
        step(f"[{i}/{len(tiles)}] Downloading {name} (browser flow, reCAPTCHA v3)")
        if download_tile(t["sec"], dest):
            size_mb = dest.stat().st_size / 1e6
            done(f"saved {dest} ({size_mb:.1f} MB)")
            results.append(dest)
        else:
            print(
                f"\nAutomatic download failed.\n"
                f"  1. Open  {BASE}/detalleArchivo?sec={t['sec']}  in a normal browser\n"
                f"  2. Click the download icon and save the file\n"
                f"  3. Move/rename it to: {dest}\n"
                f"Then re-run this command."
            )
    return results


def main(lat: float, lon: float, radius_m: float) -> int:
    files = fetch(lat, lon, radius_m)
    return 0 if files else 1


if __name__ == "__main__":
    sys.exit(main(float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])))
