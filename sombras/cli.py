"""sombras CLI."""

import argparse
import datetime
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .config import DEFAULT_OUT_DIR, DEFAULT_RADIUS_M
from .config import out_dir as resolve_out_dir
from .shadow import month_uses_explicit_years, parse_month_range

if TYPE_CHECKING:
    import numpy as np

ENV_LAT = "SOMBRA_LAT"
ENV_LONG = "SOMBRA_LONG"
ENV_OUT = "SOMBRA_OUT"


def _geo_tag(lat: float, lon: float) -> str:
    return f"lat{lat:.5f}_lon{lon:.5f}"


def _out_dir(args: argparse.Namespace) -> Path:
    d = resolve_out_dir(getattr(args, "out", None))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _house(args: argparse.Namespace) -> dict | None:
    path = getattr(args, "house", None)
    if path is None:
        return None
    from .house import load_house

    return load_house(path)


def _parse_shift(spec: str) -> tuple[float, float]:
    try:
        dx_s, dy_s = spec.split(",")
        return float(dx_s), float(dy_s)
    except ValueError as ex:
        raise SystemExit(f"--parcel-shift must be DX,DY in meters "
                         f"(got {spec!r})") from ex


def _parcel_style(args: argparse.Namespace) -> "tuple[np.ndarray, float] | None":
    """(RGB, alpha) from --catastro-color, or None when not given."""
    spec = getattr(args, "catastro_color", None)
    if spec is None:
        return None
    from .video import parse_parcel_color

    try:
        return parse_parcel_color(spec)
    except ValueError as ex:
        raise SystemExit(f"--catastro-color must be R,G,B[,A] with r,g,b "
                         f"in 0-255 and a in 0-1 (got {spec!r}: {ex})") from ex


def _annotations(args: argparse.Namespace) -> list:
    """Parsed --annotate overlays, or [] when none given."""
    specs = getattr(args, "annotate", None)
    if not specs:
        return []
    from .annotations import parse_annotations

    try:
        return parse_annotations(specs)
    except ValueError as ex:
        raise SystemExit(f"--annotate must be 'rect CX,CY,W,H', "
                         f"'ellipse CX,CY,RX,RY' or 'arrow X1,Y1,X2,Y2', "
                         f"optionally followed by COLOR [WIDTH]; coordinates "
                         f"are meters E/N from the study center "
                         f"(got {ex})") from ex


def _parcel_for_render(lat: float, lon: float, st, ortho,
                       args: argparse.Namespace,
                       parcel: dict | None = None
                       ) -> tuple[list | None, dict | None]:
    """Fetch the catastro parcel and apply manual shift or ortho auto-snap."""
    from .catastro import apply_shift, fetch_parcel, snap_parcel_to_ortho

    if parcel is None:
        parcel = fetch_parcel(lat, lon)
    if parcel is None:
        return None, None
    shift = getattr(args, "parcel_shift", None)
    if shift:
        dx, dy = _parse_shift(shift)
        apply_shift(parcel, dx, dy)
    else:
        snap_parcel_to_ortho(parcel, st.grid, ortho)
    polys = [ring for surf in parcel["rings"]
             for ring in [surf["outer"], *surf["holes"]]]
    return polys, parcel


def _coords(args: argparse.Namespace) -> tuple[float, float]:
    house = _house(args)
    if house is not None:
        return house["center"]
    lat = args.lat if args.lat is not None else os.environ.get(ENV_LAT)
    lon = args.long if args.long is not None else os.environ.get(ENV_LONG)
    if lat is None or lon is None:
        raise SystemExit(
            "Coordinates required. Pass --lat <lat> --long <long> (WGS84 "
            "decimal degrees, longitude negative in Spain) or set env vars "
            f"{ENV_LAT} and {ENV_LONG}."
        )
    try:
        return float(lat), float(lon)
    except ValueError as ex:
        raise SystemExit(
            f"Invalid coordinates ({lat!r}, {lon!r}): must be decimal degrees."
        ) from ex


def cmd_catastro(args: argparse.Namespace) -> int:
    """Fetch the cadastral parcel at the point and compare with the roof."""
    import json

    import numpy as np
    from matplotlib.path import Path as MplPath

    from .study import Study

    lat, lon = _coords(args)
    st = Study(lat, lon, args.radius, res=getattr(args, "res", None))
    from .catastro import fetch_parcel

    parcel = fetch_parcel(lat, lon)
    if parcel is None:
        return 1
    ortho = None
    if not getattr(args, "parcel_shift", None):
        from .ortho import fetch_ortho

        ortho = fetch_ortho(st.grid, lat, lon, args.radius)
    parcel_polys, parcel = _parcel_for_render(lat, lon, st, ortho, args,
                                              parcel=parcel)
    if parcel is None:
        return 1
    if parcel["refcat"]:
        print(f"refcat: {parcel['refcat']}")
    if parcel["address"]:
        print(f"address: {parcel['address']}")
    if parcel["use"]:
        print(f"use: {parcel['use']}")
    if parcel["year_built"]:
        print(f"year built: {parcel['year_built']}")
    if parcel["sfc_m2"]:
        print(f"built surface: {parcel['sfc_m2']} m2")
    print(f"parcel area: {parcel['area_m2']:.0f} m2 "
          f"({len(parcel['rings'])} surface(s), source: {parcel['source']})")
    shift = parcel.get("shift")
    if shift and (abs(shift[0]) > 1e-9 or abs(shift[1]) > 1e-9):
        print(f"parcel shifted by {shift[0]:+.1f}, {shift[1]:+.1f} m "
              f"({parcel['snap']['status'] if 'snap' in parcel else 'manual'})")

    out = _out_dir(args) / f"catastro_{_geo_tag(lat, lon)}.json"
    # compare with the LiDAR roof: area of the segmented building mask that
    # falls inside the parcel polygon (handles merged-block segmentation)
    grid = st.grid
    res = grid["res"]
    ys, xs = np.nonzero(st.roof["mask"])
    cells = np.column_stack([grid["x0"] + xs * res,
                             grid["y0"] + ys * res])
    inside_total = 0
    for surf in parcel["rings"]:
        path = MplPath([*surf["outer"], surf["outer"][0]])
        hit = path.contains_points(cells)
        for hole in surf["holes"]:
            hit &= ~MplPath([*hole, hole[0]]).contains_points(cells)
        inside_total += int(hit.sum())
    b_in = inside_total * res * res
    b_area = st.roof["area_m2"]
    print(f"LiDAR building component: {b_area:.0f} m2"
          + (" (merged block: contiguous roofs are one component)"
             if b_area > 3 * parcel["area_m2"] else ""))
    print(f"building area inside parcel: {b_in:.0f} m2 "
          f"({100 * b_in / parcel['area_m2']:.0f}% of the parcel)")
    parcel["roof"] = {
        "component_area_m2": b_area,
        "area_inside_parcel_m2": b_in,
    }
    out.write_text(json.dumps(parcel, indent=2))
    print(f"report: {out}")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    from .fetch import main as fetch_main

    lat, lon = _coords(args)
    return fetch_main(lat, lon, args.radius)


def cmd_dsm(args: argparse.Namespace) -> int:
    from .study import Study

    lat, lon = _coords(args)
    st = Study(lat, lon, args.radius, res=getattr(args, "res", None))
    g = st.grid
    print(f"grid {g['dsm'].shape[1]}x{g['dsm'].shape[0]} @ {g['res']} m")
    print(f"DTM  {g['dtm'].min():.1f}..{g['dtm'].max():.1f} m")
    print(f"DSM  {g['dsm'].min():.1f}..{g['dsm'].max():.1f} m")
    return 0


def cmd_roof(args: argparse.Namespace) -> int:
    from .roof import save_report
    from .study import Study

    lat, lon = _coords(args)
    st = Study(lat, lon, args.radius, res=getattr(args, "res", None))
    r = st.roof
    house = _house(args)
    if house is not None:
        from .house import house_polygon_utm

        r["house_polygon_utm"] = house_polygon_utm(house)
    print(f"building area: {r['area_m2']:.0f} m2  ({len(r['polygon_utm'])} boundary pts)")
    for i, p in enumerate(r["planes"], 1):
        print(
            f"plane {i}: tilt {p['tilt_deg']:.1f} deg, azimuth "
            f"{p['azimuth_deg']:.0f} deg, area {p['area_m2']:.0f} m2, "
            f"height {p['mean_height_m']:.1f} m"
        )
    out = _out_dir(args) / f"roof_{_geo_tag(lat, lon)}.json"
    save_report(r, out)
    print(f"report: {out}")
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    from .study import Study
    from .video import render_video

    lat, lon = _coords(args)
    geo = _geo_tag(lat, lon)
    out_dir = _out_dir(args)
    res = args.res
    st = Study(lat, lon, args.radius, res=res)
    from .geo import to_utm

    center_xy = to_utm(lat, lon)
    annots = _annotations(args)
    ortho_rgb = None
    snap_ortho = None
    if args.ortho or (args.catastro
                      and not getattr(args, "parcel_shift", None)):
        from .ortho import fetch_ortho

        snap_ortho = fetch_ortho(st.grid, lat, lon, args.radius)
    ortho_rgb = snap_ortho if args.ortho else None
    house = _house(args)
    from .house import house_polygon_utm

    outline = (house_polygon_utm(house) if house is not None else None)
    parcel_polys = None
    if args.catastro:
        parcel_polys, _ = _parcel_for_render(lat, lon, st, snap_ortho, args)
    from .progress import step

    if args.month and args.year and month_uses_explicit_years(args.month):
        raise SystemExit("--year cannot be combined with --month given as "
                         "YYYY-MM or YYYY-MM:YYYY-MM")
    if args.month and args.date:
        raise SystemExit("--month cannot be combined with --date")
    if args.month and not args.hour:
        raise SystemExit("--month requires --hour HH[:MM] or HH-HH")
    if args.hour and not (args.date or args.month or args.year):
        raise SystemExit("--hour requires --date, --month and/or --year")
    if not (args.date or args.year or args.month):
        raise SystemExit("one of --date, --year, or --month (with --hour) "
                         "is required")
    sfx = "_inc" if args.incidence else ""
    if args.building_contrast != 1.0:
        sfx += f"_c{args.building_contrast:g}"
    if annots:
        sfx += "_ann"
    pc, pa = _parcel_style(args) or (None, None)

    if args.hour:
        hr = args.hour.replace(":", "")
        months = parse_month_range(args.month) if args.month else None
        if args.date:
            times, sp = st.times_solpos(date=args.date, year=None,
                                        step_min=args.step_min,
                                        hour=args.hour)
            fn = st.shadow_fn_day()
            scope = args.date
        else:
            year = args.year if args.year else datetime.date.today().year
            times, sp = st.times_solpos(date=None, year=year,
                                        step_min=args.step_min,
                                        months=months, hour=args.hour)
            fn = st.shadow_fn_year()
            if months is None:
                scope = str(year)
            elif len(months) == 1:
                my, mm = months[0]
                scope = f"{my}-{mm:02d}"
            else:
                (y0, m0), (y1, m1) = months[0], months[-1]
                if y0 == y1:
                    scope = f"{y0}_m{m0:02d}-{m1:02d}"
                else:
                    scope = f"{y0}m{m0:02d}-{y1}m{m1:02d}"
        step(f"Solar positions: {len(times)} frames at {args.hour} "
             "(Europe/Madrid)")
        alts = sp["apparent_elevation"].to_numpy()
        if float(alts.max()) <= 0:
            step("WARNING: sun is below the horizon at this hour on every "
                 "frame — the video will be all night frames")
        render_video(st.grid, st.roof["mask"], times, sp, None, fn,
                     out_dir / f"shadow_{scope}_h{hr}_r{int(args.radius)}{sfx}_{geo}.mp4",
                     fps=args.fps,
                     label=f"r={int(args.radius)}m h={args.hour}",
                     codec=args.codec, outline_poly=outline,
                     show_incidence=args.incidence, ortho=ortho_rgb,
                     building_contrast=args.building_contrast,
                     parcel_polys=parcel_polys,
                     show_outline=args.show_outline,
                     parcel_color=pc, parcel_alpha=pa,
                     annotations=annots, center_xy=center_xy)
        return 0
    if args.date:
        times, sp = st.times_solpos(date=args.date, year=None,
                                    step_min=args.step_min)
        fn = st.shadow_fn_day()
        name = f"shadow_{args.date}_r{int(args.radius)}{sfx}_{geo}.mp4"
        step(f"Solar positions: {len(times)} timesteps "
             f"({args.step_min} min apart, Europe/Madrid)")
        render_video(st.grid, st.roof["mask"], times, sp, None, fn,
                     out_dir / name, fps=args.fps,
                     label=f"r={int(args.radius)}m", codec=args.codec,
                     outline_poly=outline, show_incidence=args.incidence,
                     ortho=ortho_rgb,
                     building_contrast=args.building_contrast,
                     parcel_polys=parcel_polys,
                     show_outline=args.show_outline,
                     parcel_color=pc, parcel_alpha=pa,
                     annotations=annots, center_xy=center_xy)
    else:
        times, sp = st.times_solpos(date=None, year=args.year,
                                    step_min=args.step_min)
        fn = st.shadow_fn_year()
        name = f"shadow_{args.year}_r{int(args.radius)}{sfx}_{geo}.mp4"
        step(f"Solar positions: {len(times)} timesteps "
             f"({args.step_min} min apart, Europe/Madrid)")
        render_video(st.grid, st.roof["mask"], times, sp, None, fn,
                     out_dir / name, fps=args.fps,
                     label=f"r={int(args.radius)}m", codec=args.codec,
                     outline_poly=outline, show_incidence=args.incidence,
                     ortho=ortho_rgb,
                     building_contrast=args.building_contrast,
                     parcel_polys=parcel_polys,
                     show_outline=args.show_outline,
                     parcel_color=pc, parcel_alpha=pa,
                     annotations=annots, center_xy=center_xy)
        summ = st.yield_summary(times, sp, args.step_min)
        print(f"sky view factor (roof): {summ['svf_mean']}")
        for row in summ["planes"]:
            print(row)
        import json

        out = out_dir / f"yield_{args.year}_r{int(args.radius)}_{geo}.json"
        out.write_text(json.dumps(summ, indent=2))
        print(f"report: {out}")
    return 0


def cmd_image(args: argparse.Namespace) -> int:
    from .images import render_images
    from .progress import step
    from .study import Study

    lat, lon = _coords(args)
    out_dir = _out_dir(args)
    st = Study(lat, lon, args.radius, res=getattr(args, "res", None))
    from .geo import to_utm

    center_xy = to_utm(lat, lon)
    annots = _annotations(args)
    ortho_rgb = None
    snap_ortho = None
    if args.ortho or (args.catastro
                      and not getattr(args, "parcel_shift", None)):
        from .ortho import fetch_ortho

        snap_ortho = fetch_ortho(st.grid, lat, lon, args.radius)
    ortho_rgb = snap_ortho if args.ortho else None
    house = _house(args)
    from .house import house_polygon_utm

    outline = (house_polygon_utm(house) if house is not None else None)
    parcel_polys = None
    if args.catastro:
        parcel_polys, _ = _parcel_for_render(lat, lon, st, snap_ortho, args)
    if args.month and args.year and month_uses_explicit_years(args.month):
        raise SystemExit("--year cannot be combined with --month given as "
                         "YYYY-MM or YYYY-MM:YYYY-MM")
    if args.month and args.date:
        raise SystemExit("--month cannot be combined with --date")
    if args.hour and not (args.date or args.month or args.year):
        raise SystemExit("--hour requires --date, --month and/or --year")
    if not (args.date or args.year or args.month):
        raise SystemExit("one of --date, --year, or --month is required")
    # --month without --hour: default to all 24 hours of each day
    hour_spec = args.hour
    if args.month and not hour_spec:
        hour_spec = "0-23"
    if hour_spec:
        # fixed-hour mode: one (or a few) frames per day, step-min is unused
        if args.date:
            times, sp = st.times_solpos(date=args.date, year=None,
                                        step_min=60, hour=hour_spec)
            fn = st.shadow_fn_day()
        else:
            year = args.year if args.year else datetime.date.today().year
            months = parse_month_range(args.month) if args.month else None
            times, sp = st.times_solpos(date=None, year=year, step_min=60,
                                        months=months, hour=hour_spec)
            fn = st.shadow_fn_year()
        if args.hour:
            alts = sp["apparent_elevation"].to_numpy()
            if float(alts.max()) <= 0:
                step("WARNING: sun is below the horizon at this hour on every "
                     "frame — the images will be all night frames")
    else:
        # full-day (--date) or full-year: every timestep of the day
        if args.date:
            times, sp = st.times_solpos(date=args.date, year=None,
                                        step_min=args.step_min)
            fn = st.shadow_fn_day()
        else:
            times, sp = st.times_solpos(date=None, year=args.year,
                                        step_min=args.step_min)
            fn = st.shadow_fn_year()
    pc, pa = _parcel_style(args) or (None, None)
    render_images(st.grid, st.roof["mask"], times, sp, fn, out_dir,
                  outline_poly=outline,
                  show_incidence=args.incidence, ortho=ortho_rgb,
                  building_contrast=args.building_contrast,
                  parcel_polys=parcel_polys,
                  show_outline=args.show_outline,
                  parcel_color=pc, parcel_alpha=pa,
                  annotations=annots, center_xy=center_xy)
    return 0


def cmd_ortho(args: argparse.Namespace) -> int:
    """Debug: dump the ortho base map aligned to the grid as a PNG."""
    from PIL import Image as PILImage

    from .ortho import fetch_ortho
    from .study import Study

    lat, lon = _coords(args)
    st = Study(lat, lon, args.radius, res=getattr(args, "res", None))
    rgb = fetch_ortho(st.grid, lat, lon, args.radius)
    if rgb is None:
        return 1
    out = _out_dir(args) / f"ortho_{_geo_tag(lat, lon)}_r{int(args.radius)}.png"
    PILImage.fromarray(rgb[::-1]).save(out)  # flip: north up for viewing
    print(f"ortho map: {out}")
    return 0


def cmd_yield(args: argparse.Namespace) -> int:
    import json

    from .study import Study

    lat, lon = _coords(args)
    geo = _geo_tag(lat, lon)
    out_dir = _out_dir(args)
    st = Study(lat, lon, args.radius, res=getattr(args, "res", None))
    times, sp = st.times_solpos(date=args.date, year=args.year,
                                step_min=args.step_min)
    summ = st.yield_summary(times, sp, args.step_min)
    print(f"sky view factor (roof): {summ['svf_mean']}")
    for row in summ["planes"]:
        print(row)
    name = (f"yield_{args.year}_r{int(args.radius)}_{geo}" if args.year
            else f"yield_{args.date}_r{int(args.radius)}_{geo}")
    out = out_dir / f"{name}.json"
    out.write_text(json.dumps(summ, indent=2))
    print(f"report: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    # shared flags accepted before or after the subcommand
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--lat", type=float, default=argparse.SUPPRESS,
                        help="latitude, WGS84 decimal degrees (or env "
                             f"{ENV_LAT})")
    common.add_argument("--long", type=float, default=argparse.SUPPRESS,
                        help="longitude, WGS84 decimal degrees (or env "
                             f"{ENV_LONG})")
    common.add_argument("--radius", type=float, default=argparse.SUPPRESS,
                        help="study radius in meters")
    common.add_argument("--house", default=argparse.SUPPRESS,
                        help="house outline file (CSV: Point,X,Y,Alt,EPSG); "
                             "centers the study on the polygon and draws it "
                             "instead of the detected roof outline")
    common.add_argument("--out", default=argparse.SUPPRESS,
                        help="output directory (or set env "
                             f"{ENV_OUT}; default: {DEFAULT_OUT_DIR})")
    common.add_argument("--no-outline", dest="show_outline",
                        action="store_false", default=argparse.SUPPRESS,
                        help="do not draw the blueish roof outline")

    p = argparse.ArgumentParser(prog="sombras", parents=[common],
                                description="PNOA LiDAR shadow study")
    # NOTE: do not set_defaults() lat/long/radius here. It mutates the shared
    # action objects from `common` (default=SUPPRESS -> real default), and the
    # subparser would then fill None into its namespace and clobber values
    # given before the subcommand on copy-back. Defaults are applied in main().
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", parents=[common],
                   help="download PNOA LiDAR tiles into cache").set_defaults(func=cmd_fetch)
    sub.add_parser("dsm", parents=[common],
                   help="build/cached DSM summary").set_defaults(func=cmd_dsm)
    sub.add_parser("roof", parents=[common],
                   help="segment building of interest, fit roof planes").set_defaults(func=cmd_roof)

    c = sub.add_parser("catastro", parents=[common],
                       help="fetch the catastro parcel at the point and "
                            "compare it with the roof report (if any)")
    c.add_argument("--parcel-shift", metavar="DX,DY",
                   help="shift the parcel by DX,DY meters (UTM E/N); "
                        "overrides the ortho-edge auto-snap")
    c.set_defaults(func=cmd_catastro)

    v = sub.add_parser("video", parents=[common],
                       help="render shadow simulation MP4")
    g = v.add_mutually_exclusive_group()
    g.add_argument("--date", help="single day, YYYY-MM-DD")
    g.add_argument("--year", type=int, help="all days of a year, or with "
                                            "--hour one frame per day")
    v.add_argument("--month", help="month M or ascending range M-N (1-12, "
                                   "same year; requires --hour; anchor year "
                                   "via --year, default current) or explicit "
                                   "YYYY-MM or range YYYY-MM:YYYY-MM (may "
                                   "span years)")
    v.add_argument("--hour", help="fixed local time HH[:MM] or range HH-HH; "
                                  "combine with --date, --month and/or "
                                  "--year")
    v.add_argument("--step-min", type=int, default=60, help="minutes between frames")
    v.add_argument("--fps", type=int, default=10, help="video fps")
    v.add_argument("--res", type=float, default=None, help="grid resolution override (m)")
    v.add_argument("--codec", default="h264", choices=["h264", "mpeg4", "vp9"],
                   help="video codec (mpeg4/vp9 for players without H.264)")
    v.add_argument("--incidence", action="store_true",
                   help="color sunlit roofs by sun incidence angle "
                        "(green=perpendicular ... red=grazing)")
    v.add_argument("--ortho", dest="ortho", action="store_true",
                   default=False,
                   help="use PNOA ortho imagery as the ground base map")
    v.add_argument("--no-ortho", dest="ortho", action="store_false",
                   help="plain hillshade base map (default)")
    v.add_argument("--building-contrast", type=float, default=1.0,
                   help="visual contrast of the fake building color against "
                        "the ground (1.0 = default; rendering only)")
    v.add_argument("--catastro", action="store_true",
                   help="draw the Spanish catastro parcel outline (red) "
                        "around the study building")
    v.add_argument("--catastro-color", metavar="R,G,B[,A]",
                   help="parcel outline color and optional alpha, e.g. "
                        "200,40,40,0.6 (default red, alpha 0.6)")
    v.add_argument("--parcel-shift", metavar="DX,DY",
                   help="shift the catastro parcel by DX,DY meters (UTM "
                        "E/N); overrides the ortho-edge auto-snap")
    v.add_argument("--annotate", action="append", metavar="SPEC",
                   help="overlay, repeatable: 'rect CX,CY,W,H', 'ellipse "
                        "CX,CY,RX,RY' or 'arrow X1,Y1,X2,Y2', optionally "
                        "followed by COLOR [WIDTH]; coordinates are meters "
                        "E/N from the study center, COLOR is R,G,B[,A] "
                        "(A 0-1), #RRGGBB[AA] or a named color (default "
                        "white, WIDTH 3 px)")
    v.set_defaults(func=cmd_video)

    i = sub.add_parser("image", parents=[common],
                       help="render one PNG per day at a fixed hour, named "
                            "by date only (for dashboards)")
    ig = i.add_mutually_exclusive_group()
    ig.add_argument("--date", help="single day, YYYY-MM-DD")
    ig.add_argument("--year", type=int, help="all days of a year")
    i.add_argument("--month", help="month M or ascending range M-N (1-12, "
                                   "same year; anchor year via --year, "
                                   "default current) or explicit YYYY-MM or "
                                   "range YYYY-MM:YYYY-MM (may span years)")
    i.add_argument("--hour", help="fixed local time HH[:MM] or range HH-HH; "
                                  "omit with --date/--year for every timestep "
                                  "of the day; --month defaults to all 24 "
                                  "hours of each day")
    i.add_argument("--step-min", type=int, default=60,
                   help="minutes between frames when --hour is omitted")
    i.add_argument("--res", type=float, default=None,
                   help="grid resolution override (m)")
    i.add_argument("--incidence", action="store_true",
                   help="color sunlit roofs by sun incidence angle")
    i.add_argument("--ortho", dest="ortho", action="store_true",
                   default=False,
                   help="use PNOA ortho imagery as the ground base map")
    i.add_argument("--no-ortho", dest="ortho", action="store_false",
                   help="plain hillshade base map (default)")
    i.add_argument("--building-contrast", type=float, default=1.0,
                   help="visual contrast of the fake building color against "
                        "the ground (1.0 = default; rendering only)")
    i.add_argument("--catastro", action="store_true",
                   help="draw the Spanish catastro parcel outline (red) "
                        "around the study building")
    i.add_argument("--catastro-color", metavar="R,G,B[,A]",
                   help="parcel outline color and optional alpha, e.g. "
                        "200,40,40,0.6 (default red, alpha 0.6)")
    i.add_argument("--parcel-shift", metavar="DX,DY",
                   help="shift the catastro parcel by DX,DY meters (UTM "
                        "E/N); overrides the ortho-edge auto-snap")
    i.add_argument("--annotate", action="append", metavar="SPEC",
                   help="overlay, repeatable: 'rect CX,CY,W,H', 'ellipse "
                        "CX,CY,RX,RY' or 'arrow X1,Y1,X2,Y2', optionally "
                        "followed by COLOR [WIDTH]; coordinates are meters "
                        "E/N from the study center, COLOR is R,G,B[,A] "
                        "(A 0-1), #RRGGBB[AA] or a named color (default "
                        "white, WIDTH 3 px)")
    i.set_defaults(func=cmd_image)

    o = sub.add_parser("ortho", parents=[common],
                       help="dump the ortho base map as PNG (debug)")
    o.add_argument("--res", type=float, default=None,
                   help="grid resolution override (m)")
    o.set_defaults(func=cmd_ortho)

    y = sub.add_parser("yield", parents=[common],
                       help="annual/monthly insolation summary (no video)")
    yg = y.add_mutually_exclusive_group(required=True)
    yg.add_argument("--date", help="single day, YYYY-MM-DD")
    yg.add_argument("--year", type=int, help="full year")
    y.add_argument("--step-min", type=int, default=60)
    y.add_argument("--res", type=float, default=None, help="grid resolution override (m)")
    y.set_defaults(func=cmd_yield)
    return p


def main() -> int:
    args = build_parser().parse_args()
    # SUPPRESS defaults leave shared flags absent when not given
    if not hasattr(args, "lat"):
        args.lat = None
    if not hasattr(args, "long"):
        args.long = None
    if not hasattr(args, "radius"):
        args.radius = DEFAULT_RADIUS_M
    if not hasattr(args, "out"):
        args.out = None
    if not hasattr(args, "show_outline"):
        args.show_outline = True
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
