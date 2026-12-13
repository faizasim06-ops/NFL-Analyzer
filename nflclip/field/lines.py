"""Field markings in one frame: yard lines, hash marks and hash rows.

Everything here works at the field analysis width (``field.analysis_width``) and
returns coordinates in those pixels; the caller scales back to full resolution.

Method
------
1. **Line pixels**: a white top-hat (thin structures brighter than their
   surroundings), low saturation, inside the grass hull, outside players and
   broadcast graphics.
2. **Yard lines**: long Hough segments. Yard lines are parallel on the field, so
   in the image they meet at one vanishing point (at infinity when the camera
   looks straight down the lines). The vanishing point with the most segment
   length pointing at it (RANSAC) defines the yard-line family; segments of that
   family are clustered by where they cross a reference line and each cluster
   is fitted with one line.
3. **Hash marks**: small, elongated blobs of line pixels that also point at the
   yard-line vanishing point (hash marks are parallel to yard lines).
4. **Hash rows**: straight rows of hash-mark centres (RANSAC). Rows are not
   pointing at the vanishing point.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import cv2
import numpy as np

from nflclip.config import FieldCfg


@dataclass
class FieldFeatures:
    """Markings found in one frame (analysis-width pixels)."""

    vp: np.ndarray | None = None                  # homogeneous vanishing point of the yard lines
    yard_lines: list[np.ndarray] = field(default_factory=list)  # homogeneous lines (a, b, c), unit normal
    yard_support: list[float] = field(default_factory=list)     # summed segment length per yard line
    hashes: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    rows: list[np.ndarray] = field(default_factory=list)        # homogeneous lines through hash marks
    row_members: list[np.ndarray] = field(default_factory=list)  # indices into ``hashes`` per row
    segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    width: int = 0
    height: int = 0
    allowed: np.ndarray | None = None  # where markings could be seen (grass, not players or graphics)


def _norm_line(l: np.ndarray) -> np.ndarray:
    n = np.hypot(l[0], l[1])
    return l / n if n > 0 else l


def seg_line(seg: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = seg
    return _norm_line(np.cross([x1, y1, 1.0], [x2, y2, 1.0]))


def angle_to_vp(segs: np.ndarray, vp: np.ndarray) -> np.ndarray:
    """Angle (degrees) between each segment and the direction from its midpoint to ``vp``."""
    d = segs[:, 2:4] - segs[:, 0:2]
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    mid = (segs[:, 0:2] + segs[:, 2:4]) / 2
    if abs(vp[2]) < 1e-9 * np.linalg.norm(vp[:2]):
        v = np.broadcast_to(vp[:2], mid.shape).astype(float)
    else:
        v = vp[:2] / vp[2] - mid
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    cos = np.clip(np.abs((d * v).sum(axis=1)), 0.0, 1.0)
    return np.degrees(np.arccos(cos))


def line_mask(img: np.ndarray, allowed: np.ndarray, cfg: FieldCfg) -> np.ndarray:
    """uint8 mask of painted-line pixels."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.white.tophat_px, cfg.white.tophat_px))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    return ((th >= cfg.white.tophat_min) & (sat <= cfg.white.max_saturation) & (allowed > 0)).astype(np.uint8) * 255


def _find_vp(segs: np.ndarray, weights: np.ndarray, cfg: FieldCfg, rng: np.random.Generator) -> np.ndarray | None:
    if len(segs) < 2:
        return None
    lines = np.array([seg_line(s) for s in segs])
    best, best_score = None, -1.0
    for _ in range(cfg.vp.iterations):
        i, j = rng.choice(len(segs), 2, replace=False)
        vp = np.cross(lines[i], lines[j])
        n = np.linalg.norm(vp)
        if n < 1e-12:
            continue
        vp = vp / n
        score = float(weights[angle_to_vp(segs, vp) < cfg.vp.angle_tol_deg].sum())
        if score > best_score:
            best, best_score = vp, score
    return best


def _cluster_yard_lines(segs: np.ndarray, lens: np.ndarray, vp: np.ndarray, w: int, h: int,
                        cfg: FieldCfg) -> tuple[list[np.ndarray], list[float]]:
    """Merge segments of the yard-line family into one line per painted yard line."""
    # Reference line across the family: horizontal through the centre, unless the
    # yard lines themselves are near horizontal (end zone camera), then vertical.
    d = segs[:, 2:4] - segs[:, 0:2]
    mostly_horizontal = np.median(np.abs(d[:, 0])) > np.median(np.abs(d[:, 1]))
    ref = np.array([1.0, 0.0, -w / 2]) if mostly_horizontal else np.array([0.0, 1.0, -h / 2])
    pos = []
    for s in segs:
        p = np.cross(seg_line(s), ref)
        if abs(p[2]) < 1e-9:
            pos.append(np.inf)
        else:
            pos.append(p[1] / p[2] if mostly_horizontal else p[0] / p[2])
    pos = np.array(pos)
    order = np.argsort(pos)
    tol = cfg.yard_merge_frac * w
    clusters: list[list[int]] = []
    for i in order:
        if not np.isfinite(pos[i]):
            continue
        if clusters and pos[i] - pos[clusters[-1][-1]] <= tol:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    out, support = [], []
    for c in clusters:
        pts = np.vstack([segs[c, 0:2], segs[c, 2:4]]).astype(np.float32)
        wts = np.repeat(lens[c], 2)
        if wts.sum() < cfg.yard_min_support_frac * w:
            continue
        # Weighted total-least-squares line through the endpoints.
        mu = (pts * wts[:, None]).sum(0) / wts.sum()
        q = (pts - mu) * np.sqrt(wts[:, None])
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        dirv = vt[0]
        normal = np.array([-dirv[1], dirv[0]])
        out.append(_norm_line(np.array([normal[0], normal[1], -normal @ mu])))
        support.append(float(lens[c].sum()))
    return out, support


def _hash_marks(mask: np.ndarray, vp: np.ndarray, cfg: FieldCfg) -> np.ndarray:
    h, w = mask.shape
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    max_len = cfg.hash.max_len_frac * w
    for k in range(1, n):
        x, y, bw, bh, area = st[k]
        if area < cfg.hash.min_area or max(bw, bh) > max_len:
            continue
        ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == k)
        if len(xs) < cfg.hash.min_area:
            continue
        ev, evec = np.linalg.eigh(np.cov(np.vstack([xs, ys]).astype(float)))
        cx, cy = cen[k]
        if ev[1] >= cfg.hash.min_elongation * max(ev[0], 0.05):
            # Elongated: must point at the yard-line vanishing point, like the yard lines.
            dx, dy = evec[:, 1]
            seg = np.array([[cx - dx * 3, cy - dy * 3, cx + dx * 3, cy + dy * 3]])
            if angle_to_vp(seg, vp)[0] <= cfg.hash.angle_tol_deg:
                out.append((cx, cy))
        elif max(bw, bh) <= cfg.hash.max_blob_frac * w and area >= cfg.hash.min_blob_fill * bw * bh:
            # Foreshortened marks (zoomed broadcast views) look like compact dots.
            out.append((cx, cy))
    return np.array(out, float).reshape(-1, 2)


def _hash_rows(pts: np.ndarray, vp: np.ndarray, cfg: FieldCfg,
               rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rows, members = [], []
    remaining = np.arange(len(pts))
    for _ in range(cfg.hash.max_rows):
        if len(remaining) < cfg.hash.row_min_marks:
            break
        best, best_in = None, np.array([], int)
        P = pts[remaining]
        Ph = np.hstack([P, np.ones((len(P), 1))])
        for _ in range(cfg.hash.row_iterations):
            i, j = rng.choice(len(P), 2, replace=False)
            if np.linalg.norm(P[i] - P[j]) < 4:
                continue
            ln = _norm_line(np.cross([*P[i], 1.0], [*P[j], 1.0]))
            seg = np.array([[*P[i], *P[j]]])
            if angle_to_vp(seg, vp)[0] < cfg.hash.min_row_angle_deg:
                continue  # that is a yard-line direction, not a row
            inl = np.nonzero(np.abs(Ph @ ln) <= cfg.hash.row_tol_px)[0]
            if len(inl) > len(best_in):
                best, best_in = ln, inl
        if best is None or len(best_in) < cfg.hash.row_min_marks:
            break
        # Refit on inliers.
        q = P[best_in]
        mu = q.mean(0)
        _, _, vt = np.linalg.svd(q - mu, full_matrices=False)
        normal = np.array([-vt[0][1], vt[0][0]])
        ln = _norm_line(np.array([normal[0], normal[1], -normal @ mu]))
        inl = np.nonzero(np.abs(Ph @ ln) <= cfg.hash.row_tol_px)[0]
        rows.append(ln)
        members.append(remaining[inl])
        remaining = np.delete(remaining, inl)
    return _merge_rows(pts, rows, members, cfg)


def _fit_row(pts: np.ndarray) -> np.ndarray:
    mu = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
    normal = np.array([-vt[0][1], vt[0][0]])
    return _norm_line(np.array([normal[0], normal[1], -normal @ mu]))


def _merge_rows(pts: np.ndarray, rows: list[np.ndarray], members: list[np.ndarray],
                cfg: FieldCfg) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Join rows that are the same painted row split in two (lens distortion bends long rows)."""
    merged = True
    while merged and len(rows) > 1:
        merged = False
        for i, j in itertools.combinations(range(len(rows)), 2):
            ph_j = np.hstack([pts[members[j]], np.ones((len(members[j]), 1))])
            ph_i = np.hstack([pts[members[i]], np.ones((len(members[i]), 1))])
            d = max(float(np.median(np.abs(ph_j @ rows[i]))), float(np.median(np.abs(ph_i @ rows[j]))))
            if d <= cfg.hash.row_merge_px:
                mem = np.concatenate([members[i], members[j]])
                rows[i], members[i] = _fit_row(pts[mem]), mem
                del rows[j], members[j]
                merged = True
                break
    return rows, members


def extract_features(img: np.ndarray, allowed: np.ndarray, cfg: FieldCfg, seed: int = 0) -> FieldFeatures:
    """Find yard lines, hash marks and hash rows in ``img`` (analysis width) where ``allowed`` > 0."""
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    mask = line_mask(img, allowed, cfg)
    raw = cv2.HoughLinesP(mask, 1, np.pi / 360, cfg.hough.threshold,
                          minLineLength=cfg.hough.min_length_frac * w, maxLineGap=cfg.hough.max_gap_px)
    feats = FieldFeatures(width=w, height=h, allowed=allowed)
    if raw is None:
        return feats
    segs = raw.reshape(-1, 4).astype(float)
    feats.segments = segs
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    vp = _find_vp(segs, lens, cfg, rng)
    if vp is None:
        return feats
    fam = angle_to_vp(segs, vp) < cfg.vp.angle_tol_deg
    if fam.sum() < cfg.vp.min_support_segments:
        return feats
    feats.vp = vp
    feats.yard_lines, feats.yard_support = _cluster_yard_lines(segs[fam], lens[fam], vp, w, h, cfg)
    feats.hashes = _hash_marks(mask, vp, cfg)
    if len(feats.hashes) >= cfg.hash.row_min_marks:
        feats.rows, feats.row_members = _hash_rows(feats.hashes, vp, cfg, rng)
    return feats
