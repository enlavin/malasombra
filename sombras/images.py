"""Shadow snapshots laid out as YYYY/mm/DD/HH.jpg (JPEG) for dashboards."""

from pathlib import Path
from typing import cast

import pandas as pd

from .video import FrameRenderer

JPEG_QUALITY = 90


def render_images(grid: dict, bmask, times: pd.DatetimeIndex,
                  solpos: pd.DataFrame, shadow_fn, out_dir: Path,
                  outline_poly: list[tuple[float, float]] | None = None,
                  show_incidence: bool = False,
                  ortho=None,
                  building_contrast: float = 1.0,
                  parcel_polys: list[list[tuple[float, float]]] | None = None,
                  show_outline: bool = True,
                  parcel_color=None,
                  parcel_alpha: float | None = None,
                  annotations: list | None = None,
                  center_xy: tuple[float, float] | None = None) -> None:
    """Write one JPEG per timestamp under ``out_dir/YYYY/mm/DD/``.

    Filename is the hour (``HH.jpg``), plus ``-MM`` minutes only when a
    frame does not fall on the hour (e.g. ``13-30.jpg``).
    """
    from .progress import Progress, done, step

    out_dir.mkdir(parents=True, exist_ok=True)
    fr = FrameRenderer(grid, bmask, shadow_fn, outline_poly=outline_poly,
                       show_incidence=show_incidence, ortho=ortho,
                       building_contrast=building_contrast,
                       parcel_polys=parcel_polys,
                       show_outline=show_outline,
                       parcel_color=parcel_color,
                       parcel_alpha=parcel_alpha,
                       annotations=annotations,
                       center_xy=center_xy)
    csfx = (f"_c{building_contrast:g}"
            if building_contrast != 1.0 else "")
    sfx = ("_inc" if show_incidence else "") + csfx
    if annotations:
        sfx += "_ann"
    n = len(times)
    step(f"Rendering {n} images -> {out_dir}/YYYY/mm/DD/HH.jpg")
    prog = Progress(n, "images")
    for idx in range(n):
        t = cast(pd.Timestamp, times[idx])
        alt = float(solpos["apparent_elevation"].iloc[idx])
        az = float(solpos["azimuth"].iloc[idx])
        img = fr.render(t, alt, az)
        day = out_dir / f"{t:%Y}" / f"{t:%m}" / f"{t:%d}"
        day.mkdir(parents=True, exist_ok=True)
        stem = f"{t:%H}" if t.minute == 0 else f"{t:%H}-{t:%M}"
        img.save(day / f"{stem}{sfx}.jpg", quality=JPEG_QUALITY)
        prog.update(idx + 1)
    prog.finish()
    done(f"{n} images under {out_dir}")
