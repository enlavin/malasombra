"""Repeatable --annotate overlays: hollow rects/ellipses and arrows.

Spec grammar (one string per --annotate flag, repeatable; drawn on every
frame of a video/image run in the order given):

    rect    CX,CY,W,H    [COLOR [WIDTH]]
    ellipse CX,CY,RX,RY  [COLOR [WIDTH]]
    arrow   X1,Y1,X2,Y2  [COLOR [WIDTH]]

Coordinates are meters, east/north offsets from the study center
(same convention as --parcel-shift; negative = west/south). COLOR is
R,G,B[,A] with A in 0-1 (like --catastro-color), #RRGGBB[AA], or a
named color ("red"). Default color: white ~90% opaque. WIDTH is the
stroke width in output pixels (default 3).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PIL import ImageColor

if TYPE_CHECKING:
    from PIL import Image

DEFAULT_COLOR = (255, 255, 255, 230)
DEFAULT_WIDTH = 3
# shape kind -> number of coordinate fields
KINDS = {"rect": 4, "ellipse": 4, "arrow": 4}


@dataclass(frozen=True)
class Annotation:
    kind: str                          # rect | ellipse | arrow
    coords: tuple[float, ...]          # meters, E/N offsets from study center
    color: tuple[int, int, int, int]   # RGBA, 0-255
    width: int                         # stroke width in output pixels


def parse_color(spec: str, what: str = "color") -> tuple[int, int, int, int]:
    """RGBA 0-255 from R,G,B[,A] (A 0-1), #RRGGBB[AA] or a named color."""
    spec = spec.strip()
    if spec.startswith("#"):
        try:
            rgba = ImageColor.getrgb(spec)
        except ValueError as ex:
            raise ValueError(f"invalid {what} {spec!r}: {ex}") from ex
        if len(rgba) == 3:
            return (*rgba, 255)
        return rgba  # type: ignore[return-value]
    parts = spec.split(",")
    vals: list[float] | None
    if len(parts) in (3, 4):
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            vals = None  # named color below
        else:
            if not all(0 <= v <= 255 for v in vals[:3]):
                raise ValueError(f"{what} r,g,b must be in 0-255 (got {spec!r})")
            r, g, b = (int(round(v)) for v in vals[:3])
            if len(vals) == 4:
                if not 0 <= vals[3] <= 1:
                    raise ValueError(f"{what} alpha must be in 0-1 (got {spec!r})")
                a = int(round(vals[3] * 255))
            else:
                a = 255
            return (r, g, b, a)
    try:
        rgba = ImageColor.getrgb(spec)
    except ValueError as ex:
        raise ValueError(f"invalid {what} {spec!r}: {ex}") from ex
    return (*rgba[:3], 255) if len(rgba) == 3 else rgba  # type: ignore[return-value]


def parse_annotation(spec: str) -> Annotation:
    """Parse one --annotate SPEC string into an Annotation."""
    toks = spec.split()
    if len(toks) < 2:
        raise ValueError(f"expected 'KIND COORDS [COLOR [WIDTH]]' (got {spec!r})")
    kind = toks[0].lower()
    if kind not in KINDS:
        raise ValueError(f"unknown shape {toks[0]!r} "
                         f"(expected one of: {', '.join(sorted(KINDS))})")
    try:
        coords = tuple(float(v) for v in toks[1].split(","))
    except ValueError as ex:
        raise ValueError(f"{kind} coordinates must be numbers "
                         f"(got {toks[1]!r})") from ex
    if len(coords) != KINDS[kind]:
        raise ValueError(f"{kind} takes {KINDS[kind]} comma-separated "
                         f"coordinates (got {len(coords)})")
    color = DEFAULT_COLOR
    if len(toks) > 2:
        color = parse_color(toks[2], what=f"{kind} color")
    width = DEFAULT_WIDTH
    if len(toks) > 3:
        try:
            width = int(toks[3])
        except ValueError as ex:
            raise ValueError(f"{kind} width must be an integer "
                             f"(got {toks[3]!r})") from ex
        if width < 1:
            raise ValueError(f"{kind} width must be >= 1")
    return Annotation(kind=kind, coords=coords, color=color, width=width)


def parse_annotations(specs: list[str]) -> list[Annotation]:
    return [parse_annotation(s) for s in specs]


def draw_annotations(img: "Image.Image", annots: list[Annotation],
                     to_px) -> "Image.Image":
    """Draw annotations onto a PIL RGB image and return the composited copy.

    ``to_px(east, north)`` maps meter offsets from the study center to
    output-image pixel (x, y) coordinates.
    """
    from PIL import Image, ImageDraw

    if not annots:
        return img
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for a in annots:
        c = a.coords
        if a.kind == "rect":
            x0, y0 = to_px(c[0] - c[2] / 2, c[1] - c[3] / 2)
            x1, y1 = to_px(c[0] + c[2] / 2, c[1] + c[3] / 2)
            d.rectangle([min(x0, x1), min(y0, y1),
                         max(x0, x1), max(y0, y1)],
                        outline=a.color, width=a.width)
        elif a.kind == "ellipse":
            x0, y0 = to_px(c[0] - c[2], c[1] - c[3])
            x1, y1 = to_px(c[0] + c[2], c[1] + c[3])
            d.ellipse([min(x0, x1), min(y0, y1),
                       max(x0, x1), max(y0, y1)],
                      outline=a.color, width=a.width)
        else:  # arrow: shaft + solid triangular head at the target
            x0, y0 = to_px(c[0], c[1])
            x1, y1 = to_px(c[2], c[3])
            d.line([x0, y0, x1, y1], fill=a.color, width=a.width)
            head = 4 * a.width
            dx, dy = x1 - x0, y1 - y0
            length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            ux, uy = dx / length, dy / length
            px, py = -uy, ux
            d.polygon([
                (x1 + ux * head, y1 + uy * head),
                (x1 - ux * head * 0.4 + px * head * 0.5,
                 y1 - uy * head * 0.4 + py * head * 0.5),
                (x1 - ux * head * 0.4 - px * head * 0.5,
                 y1 - uy * head * 0.4 - py * head * 0.5),
            ], fill=a.color)
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
