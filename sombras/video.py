"""Shadow video rendering: frames -> ffmpeg -> MP4."""

import math
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PAD_BOTTOM = 34
MIN_MAP_PX = 480  # upscale small grids so the video stays readable
BASE_COLOR = np.array([235, 232, 226], dtype=np.float32)
# warm brown: shadowed ground stays cool-gray, so buildings read as buildings
BUILDING_TINT = np.array([176, 128, 88], dtype=np.float32)
# fraction of ortho imagery blended into the building tint (0 = tint only)
BUILDING_ORTHO_MIX = 0.4
SHADOW_FACTOR = 0.45   # brightness multiplier of fully shadowed pixels
SHADOW_OPACITY = 1.0   # shadow strength: 1 = full, <1 blends toward lit color
SHADOW_FEATHER_PX = 1.0  # soft shadow edge radius, in grid pixels
NO_BEAM_COLOR = np.array([110, 110, 115], dtype=np.float32)
NIGHT_COLOR = np.array([24, 28, 44], dtype=np.float32)
PARCEL_COLOR = np.array([200, 40, 40], dtype=np.float32)  # catastro outline (red)
PARCEL_ALPHA = 0.6  # blend of the catastro outline with the base map


def parse_parcel_color(spec: str) -> tuple[np.ndarray, float]:
    """Parse "r,g,b[,a]" into (RGB array 0-255, alpha 0-1)."""
    parts = spec.split(",")
    if len(parts) not in (3, 4):
        raise ValueError("expected r,g,b or r,g,b,a")
    try:
        vals = [float(p) for p in parts]
    except ValueError as ex:
        raise ValueError("values must be numbers") from ex
    r, g, b = vals[:3]
    if not all(0 <= v <= 255 for v in vals[:3]):
        raise ValueError("r,g,b must be in 0-255")
    a = vals[3] if len(vals) == 4 else PARCEL_ALPHA
    if not 0 <= a <= 1:
        raise ValueError("a must be in 0-1")
    return np.array([r, g, b], dtype=np.float32), a
# incidence-angle colormap stops (deg): perpendicular -> grazing
INC_STOPS = [0.0, 45.0, 90.0]
INC_COLORS = np.array([[70, 200, 90], [235, 210, 70], [215, 60, 45]],
                      dtype=np.float32)


def _fit_font(draw: ImageDraw.ImageDraw, text: str,
              max_w: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Largest font size (18 down to 10) whose rendering fits max_w."""
    for size in (18, 16, 14, 12, 10):
        f = _font(size)
        if draw.textlength(text, font=f) <= max_w:
            return f
    return _font(10)


def _font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        import matplotlib

        p = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(p), size)
    except Exception:
        return ImageFont.load_default()


def _surface_normals(dsm: np.ndarray, dtm: np.ndarray) -> np.ndarray:
    """Unit surface normals per cell in (E, N, up) coords, from DSM gradient."""
    z = np.where(np.isnan(dsm), dtm, dsm)
    gy, gx = np.gradient(z)
    normal = np.stack([-gx, -gy, np.ones_like(z)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return normal


def _hillshade(dsm: np.ndarray, dtm: np.ndarray) -> np.ndarray:
    normal = _surface_normals(dsm, dtm)
    # light from NW, 45 deg: direction toward light = (sin la, cos la) in (E, N)
    la = math.radians(315)
    alt = math.radians(45)
    light = np.array([math.sin(la) * math.cos(alt),
                      math.cos(la) * math.cos(alt),
                      math.sin(alt)])
    shade = np.clip((normal @ light), 0, 1)
    return shade


def _sun_vector(az_deg: float, alt_deg: float) -> np.ndarray:
    """Unit direction toward the sun in (E, N, up) coords."""
    a = math.radians(az_deg)
    e = math.radians(alt_deg)
    return np.array([math.sin(a) * math.cos(e),
                     math.cos(a) * math.cos(e),
                     math.sin(e)], dtype=np.float32)


def _incidence_rgb(aoi: np.ndarray) -> np.ndarray:
    """RGB per pixel for a sun incidence angle map (deg; >90 = no beam)."""
    rgb = np.empty(aoi.shape + (3,), dtype=np.float32)
    for c in range(3):
        rgb[..., c] = np.interp(aoi, INC_STOPS, INC_COLORS[:, c])
    rgb[aoi > 90.0] = NO_BEAM_COLOR
    return rgb


def _base_image(z: np.ndarray, shade: np.ndarray, res: float) -> np.ndarray:
    """RGB base map: ground in light tone, shaded by hillshade."""
    H, W = z.shape
    img = np.ones((H, W, 3), dtype=np.float32) * BASE_COLOR
    img *= (0.30 + 0.70 * shade)[..., None]
    return img


def _ortho_base(ortho: np.ndarray, shade: np.ndarray) -> np.ndarray:
    """RGB base map from ortho imagery, mildly modulated by hillshade.

    The ortho already carries its own sun shading, so only a light
    hillshade mix is applied to keep terrain legible under trees.
    """
    return ortho.astype(np.float32) * (0.75 + 0.25 * shade)[..., None]


def _building_tint(h: np.ndarray, shade: np.ndarray) -> np.ndarray:
    """RGB tint per building pixel, brightness mapped from relative height.

    Low buildings render dark, tall ones bright; gamma < 1 spreads
    mid-range heights for better visual separation.
    """
    t = np.clip((h - 2.5) / max(h.max() - 2.5, 1e-3), 0.0, 1.0) ** 0.6
    tint = BUILDING_TINT * (0.30 + 0.90 * t)[:, None]
    return tint * (0.6 + 0.4 * shade)[:, None]


def _apply_tint_contrast(tint: np.ndarray, ground_ref: np.ndarray,
                         factor: float) -> np.ndarray:
    """Push the building tint away from the ground color (factor != 1)."""
    return np.clip(ground_ref + factor * (tint - ground_ref), 0, 255)


def _outline_mask(bmask: np.ndarray) -> np.ndarray:
    """Edge cells of the building mask."""
    up = np.zeros_like(bmask)
    up[1:] = bmask[:-1]
    down = np.zeros_like(bmask)
    down[:-1] = bmask[1:]
    left = np.zeros_like(bmask)
    left[:, 1:] = bmask[:, :-1]
    right = np.zeros_like(bmask)
    right[:, :-1] = bmask[:, 1:]
    return bmask & ~(up & down & left & right)


def _shadow_alpha(mask: np.ndarray) -> np.ndarray:
    """Per-pixel shadow opacity in [0, 1]: feathered mask * SHADOW_OPACITY."""
    img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    if SHADOW_FEATHER_PX > 0:
        img = img.filter(ImageFilter.GaussianBlur(SHADOW_FEATHER_PX))
    a = np.asarray(img, dtype=np.float32) * (SHADOW_OPACITY / 255.0)
    return a


def _encoder_args(codec: str) -> tuple[str, list[str]]:
    """Container extension + ffmpeg encoder args per codec."""
    if codec == "h264":
        return ".mp4", ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    if codec == "mpeg4":
        return ".mp4", ["-c:v", "mpeg4", "-q:v", "5"]
    if codec == "vp9":
        return ".webm", ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0"]
    raise ValueError(f"unknown codec {codec}")


def _poly_outline(poly_px: list[tuple[float, float]], H: int,
                  W: int, width: int = 2) -> np.ndarray:
    """Boolean mask with the closed polygon drawn on the grid."""
    img = Image.new("L", (W, H), 0)
    pts = [(x, y) for x, y in poly_px]
    ImageDraw.Draw(img).line(pts + [pts[0]], fill=255, width=width)
    return np.asarray(img) > 0


class FrameRenderer:
    """Precomputes the static base map once; renders one frame per sun pos."""

    def __init__(self, grid: dict, bmask: np.ndarray, shadow_fn,
                 outline_poly: list[tuple[float, float]] | None = None,
                 show_incidence: bool = False,
                 ortho: np.ndarray | None = None,
                 building_contrast: float = 1.0,
                 parcel_polys: list[list[tuple[float, float]]] | None = None,
                 show_outline: bool = True,
                 parcel_color: np.ndarray | None = None,
                 parcel_alpha: float | None = None,
                 annotations: list | None = None,
                 center_xy: tuple[float, float] | None = None) -> None:
        from .progress import step

        step("Building base map (hillshade + building tint)")
        self.grid = grid
        self.center_xy = center_xy
        self.annotations = annotations or []
        self.shadow_fn = shadow_fn
        self.parcel_color = (PARCEL_COLOR if parcel_color is None
                             else parcel_color)
        self.parcel_alpha = (PARCEL_ALPHA if parcel_alpha is None
                             else parcel_alpha)
        self.show_incidence = show_incidence
        z = np.where(np.isnan(grid["dsm"]), grid["dtm"], grid["dsm"])
        H, W = z.shape
        H -= H % 2  # yuv420p needs even dimensions
        W -= W % 2
        self.grid_h, self.grid_w = H, W
        self.scale = max(1, math.ceil(MIN_MAP_PX / max(W, H)))
        self.out_w, self.out_h = W * self.scale, H * self.scale
        res = grid["res"]
        shade = _hillshade(grid["dsm"], grid["dtm"])[:H, :W]
        self.normals = _surface_normals(grid["dsm"], grid["dtm"])[:H, :W]
        if ortho is not None:
            base = _ortho_base(ortho[:H, :W], shade)
        else:
            base = _base_image(z, shade, res)
        self.building_px = grid["height"][:H, :W] > 2.5
        tint = _building_tint(
            grid["height"][:H, :W][self.building_px],
            shade[self.building_px],
        )
        if ortho is not None:
            o = ortho[:H, :W].astype(np.float32)
            tint = (BUILDING_ORTHO_MIX * o[self.building_px]
                    + (1.0 - BUILDING_ORTHO_MIX) * tint)
        if building_contrast != 1.0:
            ground_ref = base[~self.building_px].mean(axis=0)
            tint = _apply_tint_contrast(tint, ground_ref, building_contrast)
        base[self.building_px] = tint
        self.base = base
        self.bmask_t = bmask[:H, :W]
        if outline_poly is not None:
            px = [((e - grid["x0"]) / res, (n - grid["y0"]) / res)
                  for e, n in outline_poly]
            self.outline = _poly_outline(px, H, W)[:H, :W] if show_outline else None
        else:
            self.outline = _outline_mask(bmask)[:H, :W] if show_outline else None
        if parcel_polys:
            self.parcel_outline = np.zeros((H, W), dtype=bool)
            for poly in parcel_polys:
                px = [((e - grid["x0"]) / res, (n - grid["y0"]) / res)
                      for e, n in poly]
                self.parcel_outline |= _poly_outline(px, H, W, width=1)[:H, :W]
        else:
            self.parcel_outline = None
        self.roof_color = np.array([30, 200, 255], dtype=np.float32)
        self.resample = (Image.Resampling.LANCZOS if ortho is not None
                         else Image.Resampling.NEAREST)

    def _to_px(self, de: float, dn: float) -> tuple[float, float]:
        """Meter offset (E, N) from the study center -> output pixel (x, y)."""
        assert self.center_xy is not None
        res = self.grid["res"]
        e, n = self.center_xy
        x = ((e + de - self.grid["x0"]) / res) * self.scale
        y = (self.grid_h - (n + dn - self.grid["y0"]) / res) * self.scale
        return x, y

    def render(self, t: pd.Timestamp, alt: float, az: float,
               label: str = "") -> Image.Image:
        """Compose one frame image (with caption bar) for a solar position."""
        H, W = self.grid_h, self.grid_w
        mask = self.shadow_fn(az, alt)[:H, :W]
        frame = self.base.copy()
        inc_txt = ""
        if self.show_incidence and alt > 0:
            aoi = np.degrees(np.arccos(np.clip(
                self.normals @ _sun_vector(az, alt), -1.0, 1.0)))
            sunlit = self.building_px & ~mask
            frame[sunlit] = _incidence_rgb(aoi[sunlit])
            vals = aoi[self.bmask_t & ~mask & (aoi <= 90.0)]
            inc_txt = (f"  inc {vals.mean():5.1f}°" if vals.size
                       else "  inc    —")
        alpha = _shadow_alpha(mask)
        frame *= (1.0 - alpha * (1.0 - SHADOW_FACTOR))[..., None]
        if alt <= 0:
            frame = frame * 0.35 + NIGHT_COLOR * 0.65
        if self.parcel_outline is not None:
            frame[self.parcel_outline] = (
                frame[self.parcel_outline] * (1.0 - self.parcel_alpha)
                + self.parcel_color * self.parcel_alpha)
        if self.outline is not None:
            frame[self.outline] = self.roof_color
        # grid row 0 = south, ffmpeg rows run top-down: flip so north is up
        img = Image.fromarray(np.clip(frame[::-1], 0, 255).astype(np.uint8))
        if self.scale > 1:
            img = img.resize((self.out_w, self.out_h), self.resample)
        canvas = np.ones((self.out_h + PAD_BOTTOM, self.out_w, 3),
                         dtype=np.uint8) * 20
        canvas[:self.out_h] = np.asarray(img)
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        stamp = t.strftime("%Y-%m-%d %H:%M")
        info = f"  sun alt {alt:5.1f}°  az {az:5.1f}°" + inc_txt
        text = stamp + info + ("  " + label if label else "")
        font = _fit_font(draw, text, self.out_w - 16)
        draw.text((8, self.out_h + 7), text, fill=(240, 240, 240), font=font)
        if self.annotations:
            from .annotations import draw_annotations

            img = draw_annotations(img, self.annotations, self._to_px)
        return img


def render_video(grid: dict, bmask: np.ndarray, times: pd.DatetimeIndex,
                 solpos: pd.DataFrame, masks: list[np.ndarray] | None,
                 shadow_fn, out_path: Path, fps: int = 10,
                 label: str = "", codec: str = "h264",
                 outline_poly: list[tuple[float, float]] | None = None,
                 show_incidence: bool = False,
                 ortho: np.ndarray | None = None,
                 building_contrast: float = 1.0,
                 parcel_polys: list[list[tuple[float, float]]] | None = None,
                 show_outline: bool = True,
                 parcel_color: np.ndarray | None = None,
                 parcel_alpha: float | None = None,
                 annotations: list | None = None,
                 center_xy: tuple[float, float] | None = None) -> None:
    """Encode one frame per timestep. shadow_fn(az, alt) -> bool mask.

    ortho: optional RGB base imagery aligned to the grid (row 0 = south).
    annotations: --annotate overlays, meters E/N from the study center.
    """
    from .progress import Progress, done, step

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fr = FrameRenderer(grid, bmask, shadow_fn, outline_poly=outline_poly,
                       show_incidence=show_incidence, ortho=ortho,
                       building_contrast=building_contrast,
                       parcel_polys=parcel_polys,
                       show_outline=show_outline,
                       parcel_color=parcel_color,
                       parcel_alpha=parcel_alpha,
                       annotations=annotations,
                       center_xy=center_xy)

    n = len(times)
    ext, enc_args = _encoder_args(codec)
    out_path = out_path.with_suffix(ext)
    step(f"Encoding {n} frames -> {out_path} ({codec})")
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{fr.out_w}x{fr.out_h + PAD_BOTTOM}", "-r", str(fps), "-i", "-",
            *enc_args,
            "-pix_fmt", "yuv420p", str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    prog = Progress(n, "frames")
    for idx in range(n):
        t = cast(pd.Timestamp, times[idx])
        alt = float(solpos["apparent_elevation"].iloc[idx])
        az = float(solpos["azimuth"].iloc[idx])
        img = fr.render(t, alt, az, label=label)
        proc.stdin.write(img.tobytes())
        prog.update(idx + 1)
    prog.finish()
    proc.stdin.close()
    proc.wait()
    size_mb = out_path.stat().st_size / 1e6
    done(f"{out_path} ({size_mb:.1f} MB, {n} frames @ {fps} fps)")
