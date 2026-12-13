"""Resolution-aware drawing primitives shared by every overlay element.

Design rules implemented here (see ``config/theme.yaml``):

* All sizes are specified at a 1080-pixel short side and scaled with the
  frame, so the overlay looks the same at 720p, 4K or in vertical video.
* Shapes are drawn super-sampled and downscaled, which anti-aliases them
  (Pillow's own shape drawing is not anti-aliased).
* Numbers use Inter's tabular-figure feature when the Pillow build supports it
  (libraqm), so digits don't jitter as values change.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont, features

from nflclip.config import ThemeConfig

SUPERSAMPLE = 3
_HAS_RAQM = features.check("raqm")


@lru_cache(maxsize=64)
def _font(path: str, size_px: int) -> ImageFont.FreeTypeFont:
    layout = ImageFont.Layout.RAQM if _HAS_RAQM else ImageFont.Layout.BASIC
    return ImageFont.truetype(path, size=max(6, size_px), layout_engine=layout)


@dataclass
class Style:
    """Theme values resolved for one output resolution."""

    theme: ThemeConfig
    width: int
    height: int

    @property
    def scale(self) -> float:
        return min(self.width, self.height) / self.theme.reference_short_side

    def px(self, v: float) -> int:
        """Scale a reference-resolution size to this frame, at least 1 pixel."""
        return max(1, round(v * self.scale))

    def font(self, weight: str, ref_size: float) -> ImageFont.FreeTypeFont:
        return _font(str(self.theme.font_path(weight)), self.px(ref_size))  # type: ignore[arg-type]


def text_features(numeric: bool) -> list[str] | None:
    return ["tnum"] if (numeric and _HAS_RAQM) else None


def text_size(font: ImageFont.FreeTypeFont, text: str, numeric: bool = False) -> tuple[int, int]:
    """Advance width and cap-to-baseline-ish height of ``text``."""
    l, t, r, b = font.getbbox(text, features=text_features(numeric))
    ascent, descent = font.getmetrics()
    return int(round(r - min(0, l))), ascent + descent


def rounded_panel(
    w: int, h: int, radius: int, fill: tuple[int, int, int, int], border: tuple[int, int, int, int] | None,
    border_w: float = 1.0,
) -> Image.Image:
    """An anti-aliased rounded rectangle as an RGBA image of exactly ``w`` x ``h``."""
    s = SUPERSAMPLE
    big = Image.new("RGBA", (w * s, h * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle(
        (0, 0, w * s - 1, h * s - 1), radius=radius * s, fill=fill,
        outline=border, width=max(1, round(border_w * s)) if border else 0,
    )
    return big.resize((w, h), Image.Resampling.LANCZOS)


def draw_rect_outline(
    img: Image.Image, box: tuple[int, int, int, int], color: tuple[int, int, int, int], width: float,
    dash: int = 0,
) -> None:
    """Thin rectangle outline (optionally dashed) composited onto ``img``."""
    x0, y0, x1, y1 = box
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lw = max(1, round(width))
    if not dash:
        d.rectangle(box, outline=color, width=lw)
    else:
        for xa in range(x0, x1, 2 * dash):
            xb = min(xa + dash, x1)
            d.line((xa, y0, xb, y0), fill=color, width=lw)
            d.line((xa, y1, xb, y1), fill=color, width=lw)
        for ya in range(y0, y1, 2 * dash):
            yb = min(ya + dash, y1)
            d.line((x0, ya, x0, yb), fill=color, width=lw)
            d.line((x1, ya, x1, yb), fill=color, width=lw)
    img.alpha_composite(layer)


def with_alpha(color: tuple[int, int, int, int], factor: float) -> tuple[int, int, int, int]:
    """Multiply a colour's alpha by ``factor`` (used for fades)."""
    r, g, b, a = color
    return (r, g, b, int(round(a * max(0.0, min(1.0, factor)))))
