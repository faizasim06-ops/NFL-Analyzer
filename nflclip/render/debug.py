"""Milestone 1 overlay: segment debug panel, status tag and graphics-mask outline.

The debug panel shows what Stage 0 decided for the current camera segment
(view type with confidence, slow-motion score, replay flag). The status tag is
the permanent, user-facing element from the final design: a small, honest
statement of what analysis is running on this part of the clip.
"""

from __future__ import annotations

from PIL import Image

from nflclip.models import IngestResult, Segment, SegmentType
from nflclip.render.compose import Layout, TextLine, composite, render_panel
from nflclip.render.style import Style, draw_rect_outline, with_alpha

TYPE_LABEL = {
    SegmentType.WIDE_GAME: "Wide game view",
    SegmentType.TIGHT_GAME: "Close-up game view",
    SegmentType.CROWD: "Crowd",
    SegmentType.SIDELINE: "Sideline",
    SegmentType.GRAPHIC: "Graphic",
    SegmentType.UNKNOWN: "Unclassified view",
}


def status_text(seg: Segment, mapped: bool = False) -> str:
    if seg.is_replay:
        return "Replay — analysis paused"
    if seg.seg_type == SegmentType.WIDE_GAME:
        return "Field mapped" if mapped else "Screen space only — distances disabled"
    if seg.seg_type == SegmentType.TIGHT_GAME:
        return "Close-up — tracking only"
    return "Not a game view — analysis paused"


class DebugOverlay:
    """Draws the Milestone 1 overlay on full-resolution frames."""

    #: Number of discrete alpha levels used for fades (panels are cached per level).
    FADE_LEVELS = 16

    def __init__(self, style: Style, ingest: IngestResult, elements: dict[str, bool],
                 layout: Layout, mapped_frames: set[int] | None = None) -> None:
        self.style = style
        self.mapped = mapped_frames or set()
        self.ingest = ingest
        self.elements = elements
        self.fade = max(1, style.theme.animation.fade_frames)
        self._seg_of_frame: list[int] = []
        for s in ingest.segments:
            self._seg_of_frame.extend([s.index] * s.n_frames)
        self._cache: dict[tuple[str, int, int, bool], Image.Image] = {}
        self._mask_tiles: list[tuple[Image.Image, tuple[int, int]]] | None = None
        self.layout = layout
        # Reserve the largest size each panel can take, status tag first (it's the permanent element).
        top = self.FADE_LEVELS
        if elements.get("status_tag", True) and ingest.segments:
            sizes = [self._panel("status", s, top, m).size for s in ingest.segments for m in (False, True)]
            layout.reserve("status", (max(w for w, _ in sizes), max(h for _, h in sizes)), ("br", "bl", "tr", "tl"))
        if elements.get("debug_segments", True) and ingest.segments:
            sizes = [self._panel("segment", s, top).size for s in ingest.segments]
            layout.reserve("debug", (max(w for w, _ in sizes), max(h for _, h in sizes)), ("tl", "tr", "bl", "br"))

    # ----------------------------------------------------------------- panels
    def _segment_lines(self, seg: Segment) -> list[TextLine]:
        n = len(self.ingest.segments)
        lines = [
            TextLine(f"Segment {seg.index + 1} of {n}", "medium", "small", "text_secondary", numeric=True),
            TextLine(TYPE_LABEL[seg.seg_type] + (" · Replay" if seg.is_replay else ""), "semibold", "title"),
            TextLine(
                f"View confidence {seg.type_confidence:.2f}   Slow motion {seg.slowmo_score:.2f}",
                "regular", "small", "text_secondary", numeric=True,
            ),
            TextLine(f"{seg.start_s:.2f}–{seg.end_s:.2f} s", "regular", "small", "text_secondary", numeric=True),
        ]
        return lines

    def _panel(self, kind: str, seg: Segment, level: int, mapped: bool = False) -> Image.Image:
        key = (kind, seg.index, level, mapped)
        if key not in self._cache:
            alpha = level / self.FADE_LEVELS
            if kind == "segment":
                img = render_panel(self.style, self._segment_lines(seg), alpha)
            else:
                img = render_panel(self.style, [TextLine(status_text(seg, mapped), "medium", "small")], alpha)
            self._cache[key] = img
        return self._cache[key]

    def _alpha_level(self, idx: int, seg: Segment) -> int:
        """Fade in over the first ``fade`` frames of a segment and out over the last ones."""
        k = min(idx - seg.start_frame + 1, seg.end_frame - idx, self.fade)
        return max(1, round(self.FADE_LEVELS * k / self.fade))

    def _graphics_tiles(self) -> list[tuple[Image.Image, tuple[int, int]]]:
        """Dashed outlines of the graphics mask, cropped to each box (cheap to composite)."""
        if self._mask_tiles is None:
            st = self.style
            layer = Image.new("RGBA", (st.width, st.height), (0, 0, 0, 0))
            for r in self.ingest.graphics.boxes:
                draw_rect_outline(
                    layer, (r.x, r.y, r.x + r.w - 1, r.y + r.h - 1),
                    with_alpha(st.theme.colors.graphics_mask, 1.0), st.scale * st.theme.sizes.line_width,
                    dash=st.px(6),
                )
            tiles = []
            for r in self.ingest.graphics.boxes:
                box = (r.x, r.y, min(st.width, r.x + r.w), min(st.height, r.y + r.h))
                tiles.append((layer.crop(box), (r.x, r.y)))
            self._mask_tiles = tiles
        return self._mask_tiles

    # ----------------------------------------------------------------- render
    def render(self, frame_bgr, idx: int) -> None:
        """Draw the overlay for frame ``idx`` onto ``frame_bgr`` in place."""
        if idx >= len(self._seg_of_frame):
            return
        seg = self.ingest.segments[self._seg_of_frame[idx]]
        level = self._alpha_level(idx, seg)
        avoid = self.ingest.graphics.boxes

        if self.elements.get("graphics_mask_outline", True) and avoid:
            for tile, xy in self._graphics_tiles():
                composite(frame_bgr, tile, xy)

        if self.elements.get("debug_segments", True):
            panel = self._panel("segment", seg, level)
            composite(frame_bgr, panel, self.layout.place("debug", panel.size))

        if self.elements.get("status_tag", True):
            tag = self._panel("status", seg, self.FADE_LEVELS, idx in self.mapped)  # status tag stays steady
            composite(frame_bgr, tag, self.layout.place("status", tag.size))
