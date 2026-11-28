# sombras

Shadow study for a rooftop solar project using free PNOA LiDAR data (IGN/CNIG, Spain).

Location of interest: `location.csv` (lat/long). Default study radius: 200 m (configurable via `--radius`).

## Pipeline

```
sombras fetch          # discover + download PNOA LiDAR LAZ tiles (~140 MB each) into ~/.cache/sombras/pnoa
sombras dsm            # DTM + DSM at 0.5 m from ground/all returns  (~/.cache/sombras/dsm)
sombras roof           # segment the building containing the point, fit roof planes (tilt/azimuth/area)
sombras video --date 2025-12-21            # one-day shadow animation (24 frames, hourly)
sombras video --year 2025 --res 1.0        # whole-year animation, one frame per hour (8760 frames)
sombras yield --year 2025 --res 1.0        # annual insolation summary, no video
```

Global flags before the subcommand: `--lat`, `--long`, `--radius`.

Video options: `--step-min` (minutes per frame, default 60), `--fps`, `--res` (grid resolution in m; year mode defaults well at 1.0).

Every command prints `==>` step lines and live progress bars (percentage + ETA; downloads show MB + rate). Piped output degrades to periodic lines.

## Outputs (`sombras-output/`)

- `roof.json` — building boundary polygon (UTM), roof planes (tilt, azimuth, area)
- `shadow_<date|year>_r<radius>.mp4` — shadow animation; timestamp and sun position overlay; cyan outline = study roof
- `yield_<year>_r<radius>.json` — per-plane annual insolation (kWh/m²) with shading, estimated generation at PR 0.80

## Notes

- Tile download uses a headless Chromium flow (the CNIG endpoint requires a server-verified reCAPTCHA v3 token); if automation fails, manual-download instructions are printed. Cached tiles are reused.
- Shadow engine: per-frame ray casting (day mode) or a cached horizon map (year mode, 2° sectors).
- Irradiance uses the clear-sky (Ineichen) model — expect ~15–25 % lower real-world figures due to weather; multiply accordingly.
