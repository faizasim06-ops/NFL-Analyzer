"""Panels, placement and fast alpha compositing onto video frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from nflclip.models import Rect
from nflclip.render.style import Style, rounded_panel, text_features, text_size, with_alpha


@dataclass
class TextLine:
    text: str
    weight: str = "regular"  # regular | medium | semibold
    size: str = "body"  # title | body | small
    color: str = "text_primary"  # key in theme colors
    numeric: bool = False  # use tabular figures


def render_panel(style: Style, lines: list[TextLine], alpha: float = 1.0) -> Image.Image:
    """A dark rounded panel holding ``lines`` of text, as an RGBA image."""
    t = style.theme
    sizes = {"title": t.sizes.font_title, "body": t.sizes.font_body, "small": t.sizes.font_small}
    fonts = [style.font(ln.weight, sizes[ln.size]) for ln in lines]
    dims = [text_size(f, ln.text, ln.numeric) for f, ln in zip(fonts, lines, strict=True)]
    pad_x, pad_y, gap = style.px(t.sizes.panel_pad_x), style.px(t.sizes.panel_pad_y), style.px(t.sizes.line_gap)
    w = max(d[0] for d in dims) + 2 * pad_x
    h = sum(d[1] for d in dims) + gap * (len(lines) - 1) + 2 * pad_y
    panel = rounded_panel(
        w, h, style.px(t.sizes.panel_radius), with_alpha(t.colors.panel_bg, alpha),
        with_alpha(t.colors.panel_border, alpha), border_w=style.scale,
    )
    d = ImageDraw.Draw(panel)
    y = pad_y
    for f, ln, (_, lh) in zip(fonts, lines, dims, strict=True):
        color = with_alpha(getattr(t.colors, ln.color), alpha)
        d.text((pad_x, y), ln.text, font=f, fill=color, features=text_features(ln.numeric))
        y += lh + gap
    return panel


def _overlaps(a: tuple[int, int, int, int], b: Rect) -> bool:
    x0, y0, x1, y1 = a
    return not (x1 <= b.x or b.x + b.w <= x0 or y1 <= b.y or b.y + b.h <= y0)


def place_in_corner(
    style: Style, size: tuple[int, int], avoid: list[Rect], prefer: tuple[str, ...] = ("tl", "tr", "bl", "br"),
    reserve_bottom: int = 0,
) -> tuple[int, int]:
    """Top-left position for a box of ``size`` in the first corner that avoids ``avoid``.

    Falls back to the corner with the least overlap when every corner collides.
    """
    w, h = size
    m = style.px(style.theme.sizes.margin)
    W, H = style.width, style.height
    spots = {
        "tl": (m, m), "tr": (W - m - w, m),
        "bl": (m, H - m - h - reserve_bottom), "br": (W - m - w, H - m - h - reserve_bottom),
    }
    best, best_overlap = spots[prefer[0]], None
    for name in prefer:
        x, y = spots[name]
        box = (x, y, x + w, y + h)
        overlap = sum(
            max(0, min(box[2], r.x + r.w) - max(box[0], r.x)) * max(0, min(box[3], r.y + r.h) - max(box[1], r.y))
            for r in avoid
        )
        if overlap == 0:
            return x, y
        if best_overlap is None or overlap < best_overlap:
            best, best_overlap = (x, y), overlap
    return best


def composite(frame_bgr: np.ndarray, layer: Image.Image, xy: tuple[int, int]) -> None:
    """Alpha-blend an RGBA ``layer`` onto ``frame_bgr`` in place at ``xy`` (clipped to the frame)."""
    H, W = frame_bgr.shape[:2]
    x, y = xy
    lw, lh = layer.size
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + lw), min(H, y + lh)
    if x0 >= x1 or y0 >= y1:
        return
    arr = np.asarray(layer, dtype=np.float32)[y0 - y : y1 - y, x0 - x : x1 - x]
    a = arr[..., 3:4] / 255.0
    rgb_as_bgr = arr[..., 2::-1]
    roi = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    frame_bgr[y0:y1, x0:x1] = (roi * (1.0 - a) + rgb_as_bgr * a + 0.5).astype(np.uint8)
