import os
from pathlib import Path

CACHE_ROOT = Path.home() / ".cache" / "sombras"
PNOA_DIR = CACHE_ROOT / "pnoa"
DSM_DIR = CACHE_ROOT / "dsm"

DEFAULT_RADIUS_M = 200.0
DEFAULT_OUT_DIR = Path("output")
ENV_OUT = "SOMBRA_OUT"


def out_dir(override: str | None = None) -> Path:
    """Output directory: explicit arg, then env var, then default."""
    if override:
        return Path(override)
    env = os.environ.get(ENV_OUT)
    return Path(env) if env else DEFAULT_OUT_DIR
