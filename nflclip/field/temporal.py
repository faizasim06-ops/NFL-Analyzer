"""Turn per-keyframe homographies into a smooth per-frame registration.

Within a camera segment, ``R_t`` (from camera-motion estimation) maps frame t's
pixels to the segment's first frame. For a keyframe k with a fresh fit H_k
(pixels -> yards), G_k = H_k R_k^-1 maps *reference-frame* pixels to yards. If
camera motion were perfect, G would be constant over the segment; in practice
the similarity model misses perspective change during pans, so G drifts slowly.
We therefore:

1. put every keyframe's G in the same field frame (yard-line indices are only
   relative per frame, so a fit can come out shifted by a multiple of 5 yards,
   or mirrored across the field); the first good keyframe is the anchor;
2. reject keyframes that disagree with their neighbours (a mislabelled row);
3. smooth G over time with quality weights, and hold it for at most
   ``max_hold_s`` past the last good keyframe;
4. H_t = G_t R_t.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from nflclip.config import FieldCfg

H_COLS = [f"h{i}{j}" for i in range(3) for j in range(3)]


def _norm(h: np.ndarray) -> np.ndarray:
    return h / h[2, 2] if abs(h[2, 2]) > 1e-12 else h


def project(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), h).reshape(-1, 2)


def align_to(G: np.ndarray, anchor: np.ndarray, probe: np.ndarray, cfg: FieldCfg) -> tuple[np.ndarray, float]:
    """Re-express ``G`` in the anchor's field frame. Returns (aligned G, median disagreement in yards).

    Candidates: shift x by a multiple of the yard-line spacing, optionally mirror y
    (y -> width - y). The candidate closest to the anchor on the probe points wins.
    """
    pa = project(anchor, probe)
    pg = project(G, probe)
    best, best_err = G, np.inf
    for mirror in (False, True):
        q = pg.copy()
        if mirror:
            q[:, 1] = cfg.width - q[:, 1]
        dx = float(np.median(pa[:, 0] - q[:, 0]))
        shift = cfg.yard_line_spacing * round(dx / cfg.yard_line_spacing)
        q[:, 0] += shift
        err = float(np.median(np.linalg.norm(q - pa, axis=1)))
        if err < best_err:
            T = np.array([[1.0, 0.0, shift], [0.0, -1.0 if mirror else 1.0, cfg.width if mirror else 0.0],
                          [0.0, 0.0, 1.0]])
            best, best_err = T @ G, err
    return _norm(best), best_err


def smooth_segment(
    keys: pd.DataFrame, ref: dict[int, np.ndarray], frames: np.ndarray, times: list[float], probe: np.ndarray,
    cfg: FieldCfg,
) -> pd.DataFrame:
    """Per-frame H (pixels -> yards) and quality for one segment.

    ``keys``: keyframe fits with columns frame, quality, rms_yd, n_points and H_COLS.
    ``ref``: frame -> 3x3 map to the segment's first frame. ``probe``: reference-frame
    pixel points on the field used to compare homographies.
    """
    t = cfg.temporal
    good = keys[keys.quality >= cfg.quality.threshold].sort_values("frame")
    out_cols = ["frame", "quality", "fresh", *H_COLS]
    if len(good) < t.min_keyframes:
        return pd.DataFrame(columns=out_cols)

    Gs, kf, kq = [], [], []
    anchor = None
    for r in good.itertuples():
        Hk = np.array([getattr(r, c) for c in H_COLS]).reshape(3, 3)
        Rk = ref.get(int(r.frame), np.eye(3))
        G = _norm(Hk @ np.linalg.inv(Rk))
        if anchor is None:
            anchor = G
        else:
            G, _ = align_to(G, anchor, probe, cfg)
        Gs.append(G)
        kf.append(int(r.frame))
        kq.append(float(r.quality))
    Gs, kf, kq = np.array(Gs), np.array(kf), np.array(kq)

    # Outliers: a keyframe whose probe projection is far from the median of all keyframes.
    proj = np.array([project(G, probe) for G in Gs])  # (K, P, 2)
    med = np.median(proj, axis=0)
    dev = np.median(np.linalg.norm(proj - med[None], axis=2), axis=1)
    local = np.array([np.median(np.linalg.norm(proj[i] - np.median(proj[max(0, i - 3): i + 4], axis=0), axis=1))
                      for i in range(len(Gs))])
    keep = (local <= t.outlier_yd) | (dev <= t.outlier_yd)
    if keep.sum() < t.min_keyframes:
        return pd.DataFrame(columns=out_cols)
    Gs, kf, kq = Gs[keep], kf[keep], kq[keep]
    kt = np.array([times[f] for f in kf])

    rows = []
    sigma = max(t.smooth_s / 2.0, 1e-3)
    for f in frames:
        ft = times[int(f)]
        d = np.abs(kt - ft)
        if d.min() > t.max_hold_s:
            continue
        # Hold only within the keyframes' span plus max_hold_s on either side.
        w = kq * np.exp(-0.5 * (d / sigma) ** 2)
        if w.sum() < 1e-9:
            w = (d == d.min()).astype(float)
        G = _norm((Gs * w[:, None, None]).sum(0) / w.sum())
        q = float(np.average(kq, weights=w)) * (1.0 - t.hold_decay * d.min() / t.max_hold_s)
        H = _norm(G @ ref.get(int(f), np.eye(3)))
        rows.append([int(f), round(q, 3), bool(d.min() == 0), *H.reshape(-1).tolist()])
    return pd.DataFrame(rows, columns=out_cols)
