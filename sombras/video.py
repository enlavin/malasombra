"""Shadow video rendering: frames -> ffmpeg -> MP4."""

import math
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = Path("sombras-output")

PAD_BOTTOM = 34
MIN_MAP_PX = 480  # upscale small grids so the video stays readable
BASE_COLOR = np.array([235, 232, 226], dtype=np.float32)
# warm brown: shadowed ground stays cool-gray, so buildings read as buildings
BUILDING_TINT = np.array([176, 128, 88], dtype=np.float32)
SHADOW_FACTOR = 0.45   # brightness multiplier of fully shadowed pixels
SHADOW_OPACITY = 1.0   # shadow strength: 1 = full, <1 blends toward lit color
SHADOW_FEATHER_PX = 1.0  # soft shadow edge radius, in grid pixels
NIGHT_COLOR = np.array([24, 28, 44], dtype=np.float32)


def _font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        import matplotlib

        p = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        return ImageFont.truetype(str(p), size)
    except Exception:
        return ImageFont.load_default()


def _hillshade(dsm: np.ndarray, dtm: np.ndarray) -> np.ndarray:
    z = np.where(np.isnan(dsm), dtm, dsm)
    gy, gx = np.gradient(z)
    normal = np.stack([-gx, -gy, np.ones_like(z)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    # light from NW, 45 deg: direction toward light = (sin la, cos la) in (E, N)
    la = math.radians(315)
    alt = math.radians(45)
    light = np.array([math.sin(la) * math.cos(alt),
                      math.cos(la) * math.cos(alt),
                      math.sin(alt)])
    shade = np.clip((normal @ light), 0, 1)
    return shade


def _base_image(z: np.ndarray, shade: np.ndarray, res: float) -> np.ndarray:
    """RGB base map: ground in light tone, shaded by hillshade."""
    H, W = z.shape
    img = np.ones((H, W, 3), dtype=np.float32) * BASE_COLOR
    img *= (0.30 + 0.70 * shade)[..., None]
    return img


def _building_tint(h: np.ndarray, shade: np.ndarray) -> np.ndarray:
    """RGB tint per building pixel, brightness mapped from relative height.

    Low buildings render dark, tall ones bright; gamma < 1 spreads
    mid-range heights for better visual separation.
    """
    t = np.clip((h - 2.5) / max(h.max() - 2.5, 1e-3), 0.0, 1.0) ** 0.6
    tint = BUILDING_TINT * (0.30 + 0.90 * t)[:, None]
    return tint * (0.6 + 0.4 * shade)[:, None]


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
                  W: int) -> np.ndarray:
    """Boolean mask with the closed polygon drawn on the grid."""
    img = Image.new("L", (W, H), 0)
    pts = [(x, y) for x, y in poly_px]
    ImageDraw.Draw(img).line(pts + [pts[0]], fill=255, width=2)
    return np.asarray(img) > 0


def render_video(grid: dict, bmask: np.ndarray, times: pd.DatetimeIndex,
                 solpos: pd.DataFrame, masks: list[np.ndarray] | None,
                 shadow_fn, out_path: Path, fps: int = 10,
                 label: str = "", codec: str = "h264",
                 outline_poly: list[tuple[float, float]] | None = None) -> None:
    """Encode one frame per timestep. shadow_fn(az, alt) -> bool mask."""
    from .progress import Progress, done, step

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    step("Building base map (hillshade + building tint)")
    z = np.where(np.isnan(grid["dsm"]), grid["dtm"], grid["dsm"])
    H, W = z.shape
    H -= H % 2  # yuv420p needs even dimensions
    W -= W % 2
    scale = max(1, math.ceil(MIN_MAP_PX / max(W, H)))
    out_w, out_h = W * scale, H * scale
    res = grid["res"]
    shade = _hillshade(grid["dsm"], grid["dtm"])
    base = _base_image(z, shade, res)
    building_px = grid["height"][:H, :W] > 2.5
    base[building_px] = _building_tint(
        grid["height"][:H, :W][building_px], shade[building_px]
    )
    if outline_poly is not None:
        px = [((e - grid["x0"]) / res, (n - grid["y0"]) / res)
              for e, n in outline_poly]
        outline = _poly_outline(px, H, W)[:H, :W]
    else:
        outline = _outline_mask(bmask)[:H, :W]
    base = base[:H, :W]
    font = _font(18)
    roof_color = np.array([30, 200, 255], dtype=np.float32)

    n = len(times)
    ext, enc_args = _encoder_args(codec)
    out_path = out_path.with_suffix(ext)
    step(f"Encoding {n} frames -> {out_path} ({codec})")
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{out_w}x{out_h + PAD_BOTTOM}", "-r", str(fps), "-i", "-",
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
        mask = shadow_fn(az, alt)[:H, :W]
        frame = base.copy()
        alpha = _shadow_alpha(mask)
        frame *= (1.0 - alpha * (1.0 - SHADOW_FACTOR))[..., None]
        if alt <= 0:
            frame = frame * 0.35 + NIGHT_COLOR * 0.65
        frame[outline] = roof_color
        # grid row 0 = south, ffmpeg rows run top-down: flip so north is up
        img = Image.fromarray(np.clip(frame[::-1], 0, 255).astype(np.uint8))
        if scale > 1:
            img = img.resize((out_w, out_h), Image.Resampling.NEAREST)
        canvas = np.ones((out_h + PAD_BOTTOM, out_w, 3), dtype=np.uint8) * 20
        canvas[:out_h] = np.asarray(img)
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        stamp = t.strftime("%Y-%m-%d %H:%M")
        info = f"  sun alt {alt:5.1f}°  az {az:5.1f}°"
        draw.text((8, out_h + 7), stamp + info + ("  " + label if label else ""),
                  fill=(240, 240, 240), font=font)
        proc.stdin.write(img.tobytes())
        prog.update(idx + 1)
    prog.finish()
    proc.stdin.close()
    proc.wait()
    size_mb = out_path.stat().st_size / 1e6
    done(f"{out_path} ({size_mb:.1f} MB, {n} frames @ {fps} fps)")
