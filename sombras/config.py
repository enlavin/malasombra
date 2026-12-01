import os
from pathlib import Path

CACHE_ROOT = Path.home() / ".cache" / "sombras"
PNOA_DIR = CACHE_ROOT / "pnoa"
DSM_DIR = CACHE_ROOT / "dsm"
ORTHO_DIR = CACHE_ROOT / "ortho"
CATASTRO_DIR = CACHE_ROOT / "catastro"

# PNOA ortho WMTS (keyless; TILEMATRIX ids are bare level numbers)
ORTHO_URL = "https://www.ign.es/wmts/pnoa-ma"
ORTHO_LAYER = "OI.OrthoimageCoverage"
ORTHO_STYLE = "default"
ORTHO_TMS = "EPSG:25830"
ORTHO_FORMAT = "image/jpeg"

DEFAULT_RADIUS_M = 200.0
DEFAULT_OUT_DIR = Path("output")
ENV_OUT = "SOMBRA_OUT"


def out_dir(override: str | None = None) -> Path:
    """Output directory: explicit arg, then env var, then default."""
    if override:
        return Path(override)
    env = os.environ.get(ENV_OUT)
    return Path(env) if env else DEFAULT_OUT_DIR
