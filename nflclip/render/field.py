"""Field-registered overlay elements (Milestone 3).

* ``field_lines``: thin projected yard lines, a check that registration is right
  (they must sit exactly on the painted lines). Off by default after Milestone 3.
* ``line_of_scrimmage``: a thin line across the field at the line of scrimmage,
  drawn only on registered frames.
* ``minimap``: a small top-down field with every tracked player, in team colour.

Everything here is drawn only where the frame's registration quality passes the
threshold; on other frames these elements fade out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from nflclip.field.temporal import H_COLS
from nflclip.models import FieldResult, FieldSegment, TrackingResult, TrackRole
from nflclip.render.compose import Layout, composite
from nflclip.render.draw import blend_polyline, project_field_polyline
from nflclip.render.style import Style

NEUTRAL = (170, 177, 188)
REFEREE = (225, 228, 232)


def oriented_inverse(h: np.ndarray, w: int, hgt: int) -> np.ndarray:
    """Field-to-image homography, signed so points in front of the camera have w > 0."""
    g = np.linalg.inv(h)
    c = h @ np.array([w / 2, hgt * 0.75, 1.0])  # a point on the field near the bottom centre
    if (g @ c)[2] < 0:
        g = -g
    return g


class FieldOverlay:
    def __init__(self, style: Style, field_frames: pd.DataFrame, field: FieldResult, points: pd.DataFrame,
                 tracking: TrackingResult, elements: dict[str, bool], layout: Layout) -> None:
        self.style = style
        self.elements = elements
        self.field = field
        self.layout = layout
        self.fade = max(1, style.theme.animation.fade_frames)
        self.H: dict[int, np.ndarray] = {}
        if not field_frames.empty:
            mats = field_frames[H_COLS].to_numpy(float).reshape(-1, 3, 3)
            self.H = {int(f): m for f, m in zip(field_frames.frame, mats, strict=True)}
        self.seg_info: dict[int, FieldSegment] = {s.segment: s for s in field.segments}
        self.seg_of: dict[int, int] = (
            {int(f): int(s) for f, s in zip(field_frames.frame, field_frames.segment, strict=True)}
            if not field_frames.empty else {}
        )
        self.points = {int(f): g for f, g in points.groupby("frame")} if not points.empty else {}
        self.tracks = {t.track_id: t for t in tracking.tracks}
        self.team_rgb = {(s.segment, tc.team): tc.display_rgb for s in tracking.segments for tc in s.teams}
        self.line_w = max(1.0, style.theme.sizes.line_width * style.scale)
        fc = style.theme.colors
        self.los_rgb = tuple(fc.line_of_scrimmage[:3])
        self.los_alpha = fc.line_of_scrimmage[3] / 255.0
        if elements.get("minimap", False) and self.H:
            layout.reserve("minimap", self.minimap_size(), ("tr", "tl", "br", "bl"))

    # ------------------------------------------------------------------ helpers
    def mapped(self, frame: int) -> bool:
        return frame in self.H

    def _fade(self, frame: int) -> float:
        """1 inside a run of mapped frames, ramping over ``fade`` frames at its ends."""
        k = 0
        while k < self.fade and (frame - k - 1) in self.H:
            k += 1
        j = 0
        while j < self.fade and (frame + j + 1) in self.H:
            j += 1
        return min(1.0, (min(k, j) + 1) / self.fade)

    def _player_colour(self, tid: int) -> tuple[int, int, int]:
        t = self.tracks.get(tid)
        if t is None:
            return NEUTRAL
        if t.role == TrackRole.REFEREE:
            return REFEREE
        if t.team is not None:
            return self.team_rgb.get((t.segment, t.team), NEUTRAL)
        return NEUTRAL

    # ------------------------------------------------------------------ elements
    def _draw_field_lines(self, img: np.ndarray, g: np.ndarray, alpha: float) -> None:
        fl = self.style.theme.field
        H, W = img.shape[:2]
        h = np.linalg.inv(g)
        # Visible x range: project the frame's lower part to the field.
        corners = np.array([[0, H * 0.3, 1], [W, H * 0.3, 1], [0, H, 1], [W, H, 1], [W / 2, H * 0.6, 1]], float)
        fp = corners @ h.T
        fp = fp[:, :2] / fp[:, 2:3]
        x_lo = np.floor(np.nanmin(fp[:, 0]) / 5) * 5 - 5
        x_hi = np.ceil(np.nanmax(fp[:, 0]) / 5) * 5 + 5
        if not np.isfinite([x_lo, x_hi]).all() or x_hi - x_lo > 200:
            return
        ys = np.linspace(0, fl.width_yd, 40)
        for x in np.arange(x_lo, x_hi + 1, 5.0):
            pts = project_field_polyline(g, np.stack([np.full_like(ys, x), ys], 1), W, H)
            if pts is not None:
                blend_polyline(img, pts, (255, 255, 255), fl.grid_alpha * alpha, self.line_w * 0.75)

    def _draw_los(self, img: np.ndarray, g: np.ndarray, x: float, alpha: float) -> None:
        H, W = img.shape[:2]
        ys = np.linspace(0, self.style.theme.field.width_yd, 60)
        pts = project_field_polyline(g, np.stack([np.full_like(ys, x), ys], 1), W, H)
        if pts is not None:
            blend_polyline(img, pts, self.los_rgb, self.los_alpha * alpha, self.line_w * 1.2)

    def minimap_size(self) -> tuple[int, int]:
        st = self.style
        mm = st.theme.minimap
        pw = st.px(mm.width)
        ph = round(pw * st.theme.field.width_yd / mm.window_yd)
        return pw + 2 * st.px(mm.pad), ph + 2 * st.px(mm.pad)

    def _minimap(self, frame: int, seg: FieldSegment, alpha: float) -> Image.Image | None:
        st = self.style
        mm = st.theme.minimap
        pts = self.points.get(frame)
        xs = []
        if pts is not None and "field_x" in pts:
            xs = pts.field_x.dropna().to_numpy()
        centre = seg.los_x if seg.los_x is not None else (float(np.median(xs)) if len(xs) else None)
        if centre is None:
            return None
        span = mm.window_yd
        fw = st.theme.field.width_yd
        pw = st.px(mm.width)
        ph = round(pw * fw / span)
        pad = st.px(mm.pad)
        im = Image.new("RGBA", (pw + 2 * pad, ph + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        bg = st.theme.colors.panel_bg
        d.rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=st.px(st.theme.sizes.panel_radius),
                            fill=(bg[0], bg[1], bg[2], round(255 * mm.opacity * alpha)))
        x0 = centre - span / 2

        def to_px(x: float, y: float) -> tuple[float, float]:
            return pad + (x - x0) / span * pw, pad + (fw - y) / fw * ph

        line = (255, 255, 255, round(60 * alpha))
        d.rectangle((pad, pad, pad + pw, pad + ph), outline=(255, 255, 255, round(90 * alpha)), width=1)
        for x in np.arange(np.ceil(x0 / 5) * 5, x0 + span + 0.01, 5.0):
            a, b = to_px(x, 0), to_px(x, fw)
            d.line((a, b), fill=line, width=1)
        if seg.los_x is not None:
            a, b = to_px(seg.los_x, 0), to_px(seg.los_x, fw)
            c = self.los_rgb
            d.line((a, b), fill=(c[0], c[1], c[2], round(220 * alpha)), width=max(1, st.px(2)))
        r = max(2.0, st.px(mm.dot_radius))
        if pts is not None and "field_x" in pts:
            for p in pts.dropna(subset=["field_x"]).itertuples():
                if not (x0 <= p.field_x <= x0 + span and -2 <= p.field_y <= fw + 2):
                    continue
                t = self.tracks.get(int(p.track_id))
                if t is not None and t.role == TrackRole.OFF_FIELD:
                    continue
                cx, cy = to_px(p.field_x, min(fw, max(0.0, p.field_y)))
                col = self._player_colour(int(p.track_id))
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(col[0], col[1], col[2], round(235 * alpha)))
        return im

    # ------------------------------------------------------------------ render
    def render(self, img: np.ndarray, frame: int) -> None:
        h = self.H.get(frame)
        if h is None:
            return
        seg = self.seg_info.get(self.seg_of.get(frame, -1))
        H, W = img.shape[:2]
        g = oriented_inverse(h, W, H)
        alpha = self._fade(frame)
        if self.elements.get("field_lines", False):
            self._draw_field_lines(img, g, alpha)
        if seg is not None and seg.los_x is not None and self.elements.get("line_of_scrimmage", True):
            self._draw_los(img, g, seg.los_x, alpha)
        if seg is not None and self.elements.get("minimap", False):
            panel = self._minimap(frame, seg, alpha)
            if panel is not None:
                composite(img, panel, self.layout.place("minimap", panel.size))
