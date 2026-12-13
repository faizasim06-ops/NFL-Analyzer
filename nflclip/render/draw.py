"""Anti-aliased, alpha-blended vector drawing straight onto BGR frames.

Each call works on the bounding box of what it draws only, so drawing many
small markers on a 4K frame stays cheap.
"""

from __future__ import annotations

import cv2
import numpy as np

SHIFT = 4  # cv2 sub-pixel precision bits
_SUB = 1 << SHIFT


def _roi(img: np.ndarray, pts: np.ndarray, pad: int) -> tuple[int, int, int, int] | None:
    H, W = img.shape[:2]
    x0 = max(0, int(np.floor(pts[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - pad)
    x1 = min(W, int(np.ceil(pts[:, 0].max())) + pad + 1)
    y1 = min(H, int(np.ceil(pts[:, 1].max())) + pad + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    return x0, y0, x1, y1


def _blend(img: np.ndarray, box: tuple[int, int, int, int], mask: np.ndarray, rgb: tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = box
    m = mask[..., None]
    bgr = np.array(rgb[::-1], np.float32)
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - m) + bgr * m + 0.5).astype(np.uint8)


def blend_polygon(img: np.ndarray, pts: np.ndarray, rgb: tuple[int, int, int], fill_alpha: float,
                  ring_alpha: float, line_w: float) -> None:
    """Closed polygon with a translucent fill and a stronger outline."""
    if len(pts) < 3 or not np.isfinite(pts).all():
        return
    pad = int(line_w) + 2
    box = _roi(img, pts, pad)
    if box is None:
        return
    x0, y0, x1, y1 = box
    p = np.round((pts - [x0, y0]) * _SUB).astype(np.int32).reshape(-1, 1, 2)
    fill = np.zeros((y1 - y0, x1 - x0), np.uint8)
    ring = np.zeros_like(fill)
    cv2.fillPoly(fill, [p], 255, cv2.LINE_AA, SHIFT)
    cv2.polylines(ring, [p], True, 255, max(1, int(round(line_w))), cv2.LINE_AA, SHIFT)
    m = np.maximum(fill.astype(np.float32) * fill_alpha, ring.astype(np.float32) * ring_alpha) / 255.0
    _blend(img, box, m, rgb)


def blend_polyline(img: np.ndarray, pts: np.ndarray, rgb: tuple[int, int, int], alpha: float, line_w: float,
                   closed: bool = False) -> None:
    """Open (or closed) polyline."""
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 2:
        return
    box = _roi(img, pts, int(line_w) + 2)
    if box is None:
        return
    x0, y0, x1, y1 = box
    p = np.round((pts - [x0, y0]) * _SUB).astype(np.int32).reshape(-1, 1, 2)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [p], closed, 255, max(1, int(round(line_w))), cv2.LINE_AA, SHIFT)
    _blend(img, box, m.astype(np.float32) / 255.0 * alpha, rgb)


def project_field_polyline(h_field_to_img: np.ndarray, field_pts: np.ndarray, img_w: int, img_h: int,
                           margin: float = 0.5) -> np.ndarray | None:
    """Image points of a field polyline, cut where it goes behind the camera or far off-frame.

    Points are kept only when they project in front of the camera (positive w) and
    within ``margin`` x frame size of the frame, so long lines don't explode near
    the horizon.
    """
    ph = np.hstack([field_pts, np.ones((len(field_pts), 1))]) @ h_field_to_img.T
    w = ph[:, 2]
    ok = w > 1e-9
    xy = np.full((len(field_pts), 2), np.nan)
    xy[ok] = ph[ok, :2] / w[ok, None]
    inside = ok & (xy[:, 0] > -margin * img_w) & (xy[:, 0] < (1 + margin) * img_w) \
        & (xy[:, 1] > -margin * img_h) & (xy[:, 1] < (1 + margin) * img_h)
    if inside.sum() < 2:
        return None
    return xy[inside]
