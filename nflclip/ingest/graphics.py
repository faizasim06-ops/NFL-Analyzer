"""Static broadcast-graphics mask (score bug, network logo, ticker).

Idea: when the camera moves, real scene pixels change, but burned-in graphics
stay put. A pixel that (a) barely changes over sampled frames and (b) is
consistently an edge belongs to a static overlay. We keep only regions near the
frame border (where broadcasters put graphics) and of plausible size, then
return padded bounding boxes in display-resolution pixels.

If the scene barely moves (a locked-off camera), every pixel is "static" and
the test is meaningless, so the mask is returned empty with zero confidence.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from nflclip.config import GraphicsMaskCfg
from nflclip.ingest.features import GraphicsAccumulator
from nflclip.models import GraphicsMask, Rect

log = logging.getLogger(__name__)


def build_graphics_mask(
    acc: GraphicsAccumulator, display_w: int, display_h: int, cfg: GraphicsMaskCfg
) -> GraphicsMask:
    empty = GraphicsMask(width=display_w, height=display_h)
    std = acc.std
    if std is None or acc.edge_hits is None or acc.n < 4:
        return empty
    scene_motion = float(np.median(acc.scene_diffs)) if acc.scene_diffs else 0.0
    if scene_motion < cfg.min_scene_motion:
        log.info("Graphics mask skipped: scene too static (%.2f)", scene_motion)
        return empty

    h, w = std.shape
    persistence = acc.edge_hits / acc.n
    static = ((std < cfg.static_std_max) & (persistence >= cfg.edge_persistence_min)).astype(np.uint8)
    # Join the strokes of text and logos into solid blobs.
    k = max(3, int(round(w * 0.02)) | 1)
    static = cv2.morphologyEx(static, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    static = cv2.dilate(static, np.ones((3, 3), np.uint8))

    band_x, band_y = int(w * cfg.border_band_frac), int(h * cfg.border_band_frac)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(static, connectivity=8)
    mean_img = acc.mean.astype(np.float32)
    gx = np.abs(cv2.Sobel(mean_img, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(mean_img, cv2.CV_32F, 0, 1, ksize=3))
    sx, sy = display_w / w, display_h / h
    pad = int(round(cfg.pad_px_frac * max(display_w, display_h)))
    boxes: list[Rect] = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        frac = area / (w * h)
        if not (cfg.min_area_frac <= frac <= cfg.max_area_frac):
            continue
        in_band = x < band_x or y < band_y or x + bw > w - band_x or y + bh > h - band_y
        if not in_band:
            continue
        region = labels == i
        sx_sum, sy_sum = float(gx[region].sum()), float(gy[region].sum())
        if max(sx_sum, sy_sum) == 0 or min(sx_sum, sy_sum) / max(sx_sum, sy_sum) < cfg.min_gradient_balance:
            continue  # a straight static line, not text or a logo
        X0 = max(0, int(x * sx) - pad)
        Y0 = max(0, int(y * sy) - pad)
        X1 = min(display_w, int((x + bw) * sx) + pad)
        Y1 = min(display_h, int((y + bh) * sy) + pad)
        boxes.append(Rect(x=X0, y=Y0, w=X1 - X0, h=Y1 - Y0))

    # Confidence grows with how much the scene moved (the test is more meaningful).
    conf = float(np.clip(scene_motion / (4 * cfg.min_scene_motion), 0.0, 1.0)) if boxes else 0.0
    return GraphicsMask(width=display_w, height=display_h, boxes=boxes, confidence=round(conf, 3))
