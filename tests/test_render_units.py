"""Rendering helpers: resolution scaling, corner placement, compositing."""

from __future__ import annotations

import numpy as np
from PIL import Image

from nflclip.config import load_theme_config
from nflclip.models import Rect
from nflclip.render.compose import TextLine, composite, place_in_corner, render_panel
from nflclip.render.style import Style

THEME = load_theme_config()


def test_scale_follows_short_side():
    assert Style(THEME, 1920, 1080).scale == 1.0
    assert Style(THEME, 1280, 720).scale == 720 / 1080
    assert Style(THEME, 1080, 1920).scale == 1.0  # vertical video
    assert Style(THEME, 3840, 2160).px(10) == 20


def test_place_in_corner_avoids_graphics():
    st = Style(THEME, 1920, 1080)
    bug = Rect(x=0, y=0, w=600, h=200)  # score bug in the top-left
    x, y = place_in_corner(st, (300, 100), [bug], ("tl", "tr", "bl", "br"))
    assert x > 600  # moved to top-right


def test_panel_and_composite():
    st = Style(THEME, 1280, 720)
    panel = render_panel(st, [TextLine("Wide game view", "semibold", "title"), TextLine("0.82", numeric=True)])
    assert panel.mode == "RGBA" and panel.size[0] > 0
    frame = np.zeros((720, 1280, 3), np.uint8)
    composite(frame, panel, (10, 10))
    assert frame[10:10 + panel.size[1], 10:10 + panel.size[0]].any()
    composite(frame, Image.new("RGBA", (50, 50), (255, 0, 0, 255)), (1260, 700))  # clipped, no error
    assert tuple(frame[710, 1270]) == (0, 0, 255)  # BGR red
