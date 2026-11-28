"""Shadow video rendering: frames -> ffmpeg -> MP4."""

import math
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("sombras-output")

PAD_BOTTOM = 34
BASE_COLOR = np.array([235, 232, 226], dtype=np.float32)
BUILDING_TINT = np.array([170, 170, 178], dtype=np.float32)
SHADOW_FACTOR = 0.45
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
    """RGB base map: ground in light tone, buildings tinted by height."""
    H, W = z.shape
    # relative height for tinting (roofs stand out)
    img = np.ones((H, W, 3), dtype=np.float32) * BASE_COLOR
    img *= (0.55 + 0.45 * shade)[..., None]
    return img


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


def _encoder_args(codec: str) -> tuple[str, list[str]]:
    """Container extension + ffmpeg encoder args per codec."""
    if codec == "h264":
        return ".mp4", ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    if codec == "mpeg4":
        return ".mp4", ["-c:v", "mpeg4", "-q:v", "5"]
    if codec == "vp9":
        return ".webm", ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0"]
    raise ValueError(f"unknown codec {codec}")


def render_video(grid: dict, bmask: np.ndarray, times: pd.DatetimeIndex,
                 solpos: pd.DataFrame, masks: list[np.ndarray] | None,
                 shadow_fn, out_path: Path, fps: int = 10,
                 label: str = "", codec: str = "h264") -> None:
    """Encode one frame per timestep. shadow_fn(az, alt) -> bool mask."""
    from .progress import Progress, done, step

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    step("Building base map (hillshade + building tint)")
    z = np.where(np.isnan(grid["dsm"]), grid["dtm"], grid["dsm"])
    h = grid["height"]
    res = grid["res"]
    H, W = z.shape
    shade = _hillshade(grid["dsm"], grid["dtm"])
    base = _base_image(z, shade, res)
    building_px = h > 2.5
    base[building_px] = (
        BUILDING_TINT * (0.6 + 0.4 * shade[building_px])[:, None]
    )
    outline = _outline_mask(bmask)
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
            "-s", f"{W}x{H + PAD_BOTTOM}", "-r", str(fps), "-i", "-",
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
        mask = shadow_fn(az, alt)
        frame = base.copy()
        frame[mask] *= SHADOW_FACTOR
        if alt <= 0:
            frame = frame * 0.35 + NIGHT_COLOR * 0.65
        frame[outline] = roof_color
        canvas = np.ones((H + PAD_BOTTOM, W, 3), dtype=np.uint8) * 20
        # grid row 0 = south, ffmpeg rows run top-down: flip so north is up
        canvas[:H] = np.clip(frame[::-1], 0, 255).astype(np.uint8)
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        stamp = t.strftime("%Y-%m-%d %H:%M")
        info = f"  sun alt {alt:5.1f}°  az {az:5.1f}°"
        draw.text((8, H + 7), stamp + info + ("  " + label if label else ""),
                  fill=(240, 240, 240), font=font)
        proc.stdin.write(img.tobytes())
        prog.update(idx + 1)
    prog.finish()
    proc.stdin.close()
    proc.wait()
    size_mb = out_path.stat().st_size / 1e6
    done(f"{out_path} ({size_mb:.1f} MB, {n} frames @ {fps} fps)")
