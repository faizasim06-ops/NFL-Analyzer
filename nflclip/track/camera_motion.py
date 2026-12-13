"""Global camera motion between consecutive frames.

Broadcast and All-22 cameras pan, tilt and zoom. Estimating that motion lets
the tracker predict where a player will be *on screen* even while the camera
moves, and lets us smooth trajectories in a stabilised coordinate frame.

Method: corners on the previous frame (excluding player boxes, which move on
their own), Lucas-Kanade optical flow to the current frame, then a RANSAC
similarity transform (translation, rotation, uniform scale). Few inliers means
the estimate is unreliable, so identity is returned with ``inliers = 0``.
"""

from __future__ import annotations

import cv2
import numpy as np

from nflclip.config import CameraMotionCfg

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def estimate_motion(
    prev_gray: np.ndarray, cur_gray: np.ndarray, scale: float, exclude_boxes: np.ndarray | None,
    cfg: CameraMotionCfg,
) -> tuple[np.ndarray, int]:
    """2x3 affine mapping previous-frame pixels to current-frame pixels (full resolution), and inlier count.

    ``prev_gray``/``cur_gray`` are downscaled by ``scale`` (small = full * scale);
    ``exclude_boxes`` are full-resolution x1, y1, x2, y2 boxes to ignore.
    """
    mask = np.full(prev_gray.shape, 255, np.uint8)
    if exclude_boxes is not None and len(exclude_boxes):
        for x1, y1, x2, y2 in (exclude_boxes[:, :4] * scale).astype(int):
            cv2.rectangle(mask, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), 0, -1)
    pts = cv2.goodFeaturesToTrack(prev_gray, cfg.max_corners, cfg.quality_level, cfg.min_distance, mask=mask)
    if pts is None or len(pts) < cfg.min_inliers:
        return IDENTITY.copy(), 0
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts, None, winSize=(21, 21), maxLevel=3)
    ok = st.reshape(-1) == 1
    if ok.sum() < cfg.min_inliers:
        return IDENTITY.copy(), 0
    M, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC,
                                         ransacReprojThreshold=cfg.ransac_px)
    n_in = int(inl.sum()) if inl is not None else 0
    if M is None or n_in < cfg.min_inliers:
        return IDENTITY.copy(), 0
    M = M.astype(np.float64)
    M[:, 2] /= scale  # translation back to full-resolution pixels
    return M, n_in


def to3x3(m: np.ndarray) -> np.ndarray:
    return np.vstack([m, [0.0, 0.0, 1.0]])


def cumulative_to_reference(motions: list[np.ndarray]) -> list[np.ndarray]:
    """Given per-frame prev->cur transforms (first is ignored), return 3x3 maps frame -> first frame."""
    out = [np.eye(3)]
    for m in motions[1:]:
        out.append(out[-1] @ np.linalg.inv(to3x3(m)))
    return out


def apply_h(h: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Apply a 3x3 transform to (N, 2) points."""
    p = np.hstack([xy, np.ones((len(xy), 1))]) @ h.T
    return p[:, :2] / p[:, 2:3]
