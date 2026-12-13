"""Approximate playing-surface region, used to drop people who are not on the field.

The field is the largest contiguous field-coloured area. Players leave holes in
it, so the mask is closed and then replaced by its convex hull. This keeps
fans, coaches and most sideline personnel out. It cannot separate the team
benches when they stand on the same turf just past the sideline; Milestone 3's
field registration (which knows where the sidelines are) will tighten this.
"""

from __future__ import annotations

import cv2
import numpy as np

from nflclip.config import ClassifyCfg


def field_hull(img_small_bgr: np.ndarray, cls: ClassifyCfg, close_frac: float) -> np.ndarray | None:
    """Convex hull (N x 2 int, in the small image's pixels) of the main field area, or None."""
    hsv = cv2.cvtColor(img_small_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(cls.field_hsv_low), np.array(cls.field_hsv_high))
    h, w = m.shape
    k = max(3, int(round(close_frac * h)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[biggest, cv2.CC_STAT_AREA] < 0.03 * h * w:
        return None
    pts = cv2.findNonZero((labels == biggest).astype(np.uint8))
    return cv2.convexHull(pts).reshape(-1, 2)


def on_field(points_xy: np.ndarray, hull: np.ndarray | None, scale: float, margin_px: float) -> np.ndarray:
    """Boolean per point: inside the hull (given in small-image px; ``scale`` maps to full res) + margin."""
    if hull is None or len(points_xy) == 0:
        return np.ones(len(points_xy), dtype=bool)  # no field found: don't filter
    contour = (hull.astype(np.float32) * scale).reshape(-1, 1, 2)
    return np.array(
        [cv2.pointPolygonTest(contour, (float(x), float(y)), True) >= -margin_px for x, y in points_xy],
        dtype=bool,
    )
