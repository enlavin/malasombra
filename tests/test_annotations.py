"""--annotate overlay parsing and drawing."""

import numpy as np
import pandas as pd
import pytest

from sombras.annotations import (
    Annotation,
    draw_annotations,
    parse_annotation,
    parse_annotations,
    parse_color,
)


class TestParseColor:
    def test_hex_rgb(self):
        assert parse_color("#ff0000") == (255, 0, 0, 255)

    def test_hex_rgba(self):
        assert parse_color("#ff000040") == (255, 0, 0, 64)

    def test_comma_rgb(self):
        assert parse_color("10,20,30") == (10, 20, 30, 255)

    def test_comma_rgba_alpha_is_fraction(self):
        assert parse_color("10,20,30,0.5") == (10, 20, 30, 128)

    def test_named(self):
        assert parse_color("red")[:3] == (255, 0, 0)
        assert parse_color("red")[3] == 255

    @pytest.mark.parametrize("bad", ["#", "#ff", "300,0,0", "0,0,0,2", "not-a-color"])
    def test_invalid(self, bad):
        with pytest.raises(ValueError, match="invalid|0-255|0-1"):
            parse_color(bad)


class TestParseAnnotation:
    def test_rect_minimal(self):
        a = parse_annotation("rect 2,3,10,8")
        assert a == Annotation("rect", (2.0, 3.0, 10.0, 8.0),
                               (255, 255, 255, 230), 3)

    def test_ellipse_with_hex_and_width(self):
        a = parse_annotation("ellipse 0,0,4,4 #ff0000 5")
        assert a.kind == "ellipse"
        assert a.color == (255, 0, 0, 255)
        assert a.width == 5

    def test_arrow_with_comma_rgba(self):
        a = parse_annotation("arrow 10,10,0,0 0,255,0,0.8 2")
        assert a.kind == "arrow"
        assert a.coords == (10.0, 10.0, 0.0, 0.0)
        assert a.color == (0, 255, 0, 204)
        assert a.width == 2

    def test_negative_coords(self):
        assert parse_annotation("rect -2,-3,1,1").coords == (-2.0, -3.0, 1.0, 1.0)

    def test_repeatable_list(self):
        a = parse_annotations(["rect 0,0,1,1", "arrow 0,0,1,1 red"])
        assert [x.kind for x in a] == ["rect", "arrow"]

    def test_case_insensitive_kind(self):
        assert parse_annotation("RECT 0,0,1,1").kind == "rect"

    @pytest.mark.parametrize("bad", [
        "rect",                       # no coords
        "circle 0,0,1",               # unknown kind
        "rect 0,0,1",                 # too few coords
        "rect 0,0,1,1,5",             # too many coords
        "rect a,b,1,1",               # non-numeric coords
        "rect 0,0,1,1 nosuch",        # bad color
        "rect 0,0,1,1 red 0",         # width < 1
        "rect 0,0,1,1 red x",         # non-integer width
    ])
    def test_invalid(self, bad):
        with pytest.raises(ValueError):
            parse_annotation(bad)


@pytest.fixture
def renderer(flat_grid):
    from sombras.video import FrameRenderer

    # FrameRenderer needs at least one building pixel to compute the tint
    g = dict(flat_grid)
    g["height"] = flat_grid["height"].copy()
    g["height"][:4, :4] = 5.0
    bmask = np.zeros(g["dsm"].shape, dtype=bool)
    fr = FrameRenderer(g, bmask,
                       lambda az, alt: np.zeros_like(bmask),
                       center_xy=(445010.0, 4147010.0))
    return fr


class TestToPx:
    def test_center_maps_to_middle(self, renderer):
        x, y = renderer._to_px(0.0, 0.0)
        assert x == pytest.approx(240)
        assert y == pytest.approx(240)

    def test_north_is_up(self, renderer):
        _, y_north = renderer._to_px(0.0, 5.0)
        _, y_south = renderer._to_px(0.0, -5.0)
        assert y_north < y_south

    def test_east_is_right(self, renderer):
        x_east, _ = renderer._to_px(5.0, 0.0)
        x_west, _ = renderer._to_px(-5.0, 0.0)
        assert x_east > x_west


class TestDraw:
    def _frame(self, renderer, annots):
        renderer.annotations = annots
        t = pd.Timestamp("2025-06-21 12:00", tz="Europe/Madrid")
        return np.asarray(renderer.render(t, 60.0, 180.0))

    def test_annotated_frame_differs_from_plain(self, renderer):
        plain = self._frame(renderer, [])
        ann = parse_annotations(["rect 0,0,10,10 red"])
        marked = self._frame(renderer, ann)
        assert (plain != marked).any()

    def test_rect_border_drawn_at_expected_pixels(self, renderer):
        ann = parse_annotations(["rect 0,0,10,10 red 3"])
        marked = self._frame(renderer, ann)
        # rect edge at x=120 (10 m west of center * 12 px/m); center row 240
        px = marked[240, 121, :3].astype(int)
        assert px[0] > 200 and px[1] < 100  # reddish, unlike the gray base

    def test_arrow_head_drawn_at_target(self, renderer):
        ann = parse_annotations(["arrow 5,5,0,0 yellow"])
        marked = self._frame(renderer, ann)
        # arrowhead tip points at the center (240, 240)
        px = marked[240, 238, :3].astype(int)
        assert px[0] > 200 and px[2] < 120  # yellowish

    def test_alpha_blends_with_base(self, renderer):
        plain = self._frame(renderer, [])
        solid = self._frame(renderer, parse_annotations(["rect 0,0,10,10 red 3"]))
        faint = self._frame(renderer, parse_annotations(
            ["rect 0,0,10,10 255,0,0,0.3 3"]))
        edge = (slice(238, 243), slice(120, 124))
        d_solid = np.abs(solid[edge].astype(int)
                         - plain[edge].astype(int)).sum()
        d_faint = np.abs(faint[edge].astype(int)
                         - plain[edge].astype(int)).sum()
        assert d_faint < d_solid

    def test_draw_annotations_passthrough_when_empty(self, renderer):
        from PIL import Image

        img = Image.new("RGB", (10, 10), (1, 2, 3))
        assert draw_annotations(img, [], lambda e, n: (0, 0)) is img
