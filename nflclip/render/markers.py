"""Player foot markers: a thin ellipse under each tracked person, in team colour.

Markers sit at the feet so they never cover a body. Until field registration
(Milestone 3) they are drawn in screen space: a flat ellipse sized from the
player's box. Each marker fades in and out over ``fade_frames`` at the start and
end of its track instead of popping.

Colours: team display colour when the team is known with enough confidence,
neutral grey otherwise; referees get a smaller, lighter neutral ring.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from nflclip.models import TrackingResult, TrackRole, TrackSummary
from nflclip.render.compose import composite
from nflclip.render.style import Style, text_features

NEUTRAL = (170, 177, 188)
REFEREE = (225, 228, 232)
SHIFT = 4  # cv2 sub-pixel precision bits
_SUB = 1 << SHIFT


class MarkerOverlay:
    def __init__(self, style: Style, points: pd.DataFrame, tracking: TrackingResult, elements: dict[str, bool]):
        self.style = style
        self.elements = elements
        self.fade = max(1, style.theme.animation.fade_frames)
        self.by_frame = {int(f): g for f, g in points.groupby("frame")} if not points.empty else {}
        self.tracks: dict[int, TrackSummary] = {t.track_id: t for t in tracking.tracks}
        self.team_rgb: dict[tuple[int, int], tuple[int, int, int]] = {
            (s.segment, tc.team): tc.display_rgb for s in tracking.segments for tc in s.teams
        }
        self.line_w = max(1.0, style.theme.sizes.line_width * style.scale)
        self.max_aspect = style.theme.sizes.marker_max_aspect

    def _colour(self, t: TrackSummary | None) -> tuple[int, int, int]:
        if t is None:
            return NEUTRAL
        if t.role == TrackRole.REFEREE:
            return REFEREE
        if t.team is not None:
            return self.team_rgb.get((t.segment, t.team), NEUTRAL)
        return NEUTRAL

    def _alpha(self, t: TrackSummary | None, frame: int) -> float:
        if t is None:
            return 1.0
        k = min(frame - t.start_frame + 1, t.end_frame - frame + 1, self.fade)
        return max(0.0, min(1.0, k / self.fade))

    def _draw_marker(self, img: np.ndarray, cx: float, cy: float, w: float, rgb: tuple[int, int, int],
                     alpha: float, ref: bool) -> None:
        a = max(3.0, 0.62 * w * (0.8 if ref else 1.0))
        b = max(1.5, a * 0.30)
        pad = int(self.line_w) + 3
        x0, y0 = int(cx - a) - pad, int(cy - b) - pad
        x1, y1 = int(cx + a) + pad + 1, int(cy + b) + pad + 1
        H, W = img.shape[:2]
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if X0 >= X1 or Y0 >= Y1:
            return
        mh, mw = y1 - y0, x1 - x0
        fill = np.zeros((mh, mw), np.uint8)
        ring = np.zeros((mh, mw), np.uint8)
        c = (int(round((cx - x0) * _SUB)), int(round((cy - y0) * _SUB)))
        axes = (int(round(a * _SUB)), int(round(b * _SUB)))
        cv2.ellipse(fill, c, axes, 0, 0, 360, 255, -1, cv2.LINE_AA, SHIFT)
        cv2.ellipse(ring, c, axes, 0, 0, 360, 255, max(1, int(round(self.line_w))), cv2.LINE_AA, SHIFT)
        m = np.maximum(fill.astype(np.float32) * 0.22, ring.astype(np.float32) * 0.95) / 255.0 * alpha
        m = m[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0, None]
        bgr = np.array(rgb[::-1], np.float32)
        roi = img[Y0:Y1, X0:X1].astype(np.float32)
        img[Y0:Y1, X0:X1] = (roi * (1 - m) + bgr * m + 0.5).astype(np.uint8)

    @lru_cache(maxsize=512)  # noqa: B019  (one overlay per run; cache is bounded)
    def _id_label(self, text: str) -> Image.Image:
        st = self.style
        font = st.font("medium", st.theme.sizes.font_small * 0.8)
        l, t, r, b = font.getbbox(text, features=text_features(True))
        pad = st.px(4)
        im = Image.new("RGBA", (int(r - l) + 2 * pad, int(b - t) + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=st.px(4), fill=(14, 17, 22, 150))
        d.text((pad - l, pad - t), text, font=font, fill=st.theme.colors.text_secondary,
               features=text_features(True))
        return im

    def render(self, img: np.ndarray, frame: int) -> None:
        rows = self.by_frame.get(frame)
        if rows is None or not self.elements.get("foot_markers", True):
            return
        show_ids = self.elements.get("debug_track_ids", False)
        for r in rows.itertuples():
            t = self.tracks.get(int(r.track_id))
            alpha = self._alpha(t, frame)
            if alpha <= 0:
                continue
            ref = t is not None and t.role == TrackRole.REFEREE
            # Merged boxes (piles, two players side by side) are wider than one body; cap by height.
            w = min(r.x2 - r.x1, self.max_aspect * (r.y2 - r.y1))
            self._draw_marker(img, r.foot_x, r.foot_y, w, self._colour(t), alpha, ref)
            if show_ids and alpha > 0.5:
                lab = self._id_label(("R" if ref else "") + str(int(r.track_id)))
                composite(img, lab, (int(r.foot_x + 0.62 * w + self.style.px(4)), int(r.foot_y - lab.height / 2)))
