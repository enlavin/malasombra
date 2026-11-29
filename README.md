# sombras

Shadow study for a rooftop solar project using free PNOA LiDAR data (IGN/CNIG, Spain).

Coordinates (WGS84 decimal degrees, longitude negative in Spain) are given per run via
`--lat/--long` or the `SOMBRA_LAT`/`SOMBRA_LONG` environment variables. Default study
radius: 200 m (configurable via `--radius`).

## Pipeline

```text
export SOMBRA_LAT=37.176 SOMBRA_LONG=-3.598   # or pass --lat/--long each time
sombras fetch          # discover + download PNOA LiDAR LAZ tiles (~140 MB each) into ~/.cache/sombras/pnoa
sombras dsm            # DTM + DSM at 0.5 m from ground/all returns  (~/.cache/sombras/dsm)
sombras roof           # segment the building containing the point, fit roof planes (tilt/azimuth/area)
sombras video --date 2025-12-21            # one-day shadow animation (24 frames, hourly)
sombras video --year 2025 --res 1.0        # whole-year animation, one frame per hour (8760 frames)
sombras video --month 2026-10:2027-03 --hour 12   # fixed-hour range spanning years
sombras image --year 2025 --hour 13:00 --res 1.0  # one PNG per day at a fixed hour (for dashboards)
sombras image --date 2025-06-21 --hour 9-18      # one PNG per matched hour of that day
sombras image --month 2025-06 --res 1.0          # 24 JPEGs per day (every hour) for the month
sombras image --date 2025-06-21 --step-min 180   # every timestep of the day (no --hour)
sombras yield --year 2025 --res 1.0        # annual insolation summary, no video
sombras ortho                              # dump the ortho base map as PNG (debug)
```

Video options: `--step-min` (minutes per frame, default 60), `--fps`, `--res` (grid resolution in m; year mode defaults well at 1.0), `--incidence` (color sunlit roofs by sun incidence angle computed from the per-pixel DSM slope: green = perpendicular, yellow ≈ 45°, red = grazing, gray = sun behind the slope; the label bar shows the mean incidence angle over the study roof), `--ortho`
(render the ground from PNOA ortho imagery instead of the hillshade base).

By default the ground is rendered as a plain hillshade base; pass `--ortho`
to render it from PNOA ortho imagery (keyless IGN WMTS, ~15–30 cm/px, same
CNIG infrastructure as the LiDAR data; buildings keep the tint so the
outline and incidence coloring stay readable). Ortho tiles are mosaicked
onto the DSM grid and cached in `~/.cache/sombras/ortho` (keyed by location
+ radius + resolution, validated against the grid geometry; `sombras ortho`
dumps the cached map). If the WMTS is unreachable, rendering falls back to
the hillshade base with a warning. Note: ortho and LiDAR capture dates may
differ, so new construction can appear in imagery but not in the DSM.

`--building-contrast` (video and image) scales the visual contrast of the fake
building color against the ground (1.0 = default look, >1 makes buildings pop,
<1 flattens them toward the background). It is purely cosmetic: shadows,
incidence coloring and yield calculations are unaffected. Non-default values
add a `_c<factor>` suffix to output filenames so renders don't collide.

sombras image options: `--hour` (fixed local time `HH[:MM]` or range `HH-HH`, same semantics as `video`; `--month` without `--hour` defaults to all 24 hours of each day; with `--date`/`--year`, omitting `--hour` renders every `--step-min` timestep of the day), `--step-min`, `--res`, `--incidence`, `--ortho`. Images are written as JPEG (quality 90) in a date hierarchy — `YYYY/mm/DD/HH.jpg` (e.g. `output/2025/06/01/13.jpg`), so no folder holds hundreds of files; frames off the hour get `HH-MM.jpg` (e.g. `13-30.jpg`).

Outputs go to `output/` by default; override per run with `--out DIR` or the `SOMBRA_OUT` env var.

Every command prints `==>` step lines and live progress bars (percentage + ETA; downloads show MB + rate). Piped output degrades to periodic lines.

## Outputs (`output/`, see `--out` / `SOMBRA_OUT`)

- `roof_<latXX.XXXXX_lonYY.YYYYY>.json` — building boundary polygon (UTM), roof planes (tilt, azimuth, area)
- `shadow_<date|year>_r<radius>_<lat-long>.mp4` — shadow animation; timestamp and sun position overlay; cyan outline = study roof
- `yield_<year>_r<radius>_<lat-long>.json` — per-plane annual insolation (kWh/m²) with shading, estimated generation at PR 0.80

Coordinate-dependent outputs embed a `latXX.XXXXX_lonYY.YYYYY` tag (5 decimal places ≈ 1 m) so files from different locations never collide.

## Notes

- **Cache keys include location, radius, resolution and a signature of the source tiles** (names/sizes/mtimes). Re-running with a different `--lat/--long/--radius` builds separate cache entries; if a tile is re-fetched or a cache file is corrupt/mismatched, it is detected and rebuilt. Only tiles intersecting the study bbox are read.
- Tile download uses a headless Chromium flow (the CNIG endpoint requires a server-verified reCAPTCHA v3 token); if automation fails, manual-download instructions are printed. Downloads go through a `.part` file and are renamed only when complete.
- Shadow engine: per-frame ray casting (day mode) or a cached horizon map (year mode, 2° sectors).
- Irradiance uses the clear-sky (Ineichen) model — expect ~15–25 % lower real-world figures due to weather; multiply accordingly.
