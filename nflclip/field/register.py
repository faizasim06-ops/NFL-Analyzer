"""Image-to-field homography for one frame, from yard lines and hash rows.

Field coordinates are yards. ``x`` runs along the field and is **relative**: the
first yard line found in a segment is x = 0, because without reading the painted
yard numbers we can't tell the 20 from the 30. Distances, speeds and the line of
scrimmage only need relative x. ``y`` runs across the field from the near
sideline (0) to the far sideline (53.3).

Correspondences
---------------
* Each yard line crossing each hash row is a point (x = 5 * index, y = row y).
* Yard-line indices come from counting hash marks between neighbouring yard
  lines along a row (4 marks per 5 yards), so a yard line hidden behind
  players becomes a gap of 2 instead of a 5-yard error.
* After a first fit, every hash mark that lands within ``snap_tol_yd`` of a real
  hash position (integer yard on a hash row) becomes a point too, and the
  homography is refitted with RANSAC on all points.

Rows of 1-yard marks exist at four field positions: tick marks just inside each
sideline and the two hash rows. Rows whose marks don't form a 1-yard lattice
between the yard lines (crowd, stands) are dropped. With three or more rows,
their relative spacing identifies which rows they are (see ``label_rows``). With
only two, every labelling fits its own points equally well, so the one that a
real camera could have produced is kept and the quality is capped.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from nflclip.config import FieldCfg
from nflclip.field.lines import FieldFeatures


@dataclass
class FrameFit:
    """Homography for one frame (maps analysis-width pixels to field yards)."""

    H: np.ndarray
    rms_yd: float
    n_points: int
    n_yard_lines: int
    n_rows: int
    mark_ratio: float
    quality: float
    plausibility: float = 1.0


def _intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


def _line_dir(l: np.ndarray) -> np.ndarray:
    return np.array([l[1], -l[0]]) / max(np.hypot(l[0], l[1]), 1e-12)


def _x_direction(row: np.ndarray) -> np.ndarray:
    """Unit vector along a row, pointing towards increasing field x.

    Rows that run across the image (sideline / broadcast views): left to right.
    Rows that run up the image (end-zone camera): upwards, away from the camera.
    """
    u = _line_dir(row)
    if abs(u[0]) >= abs(u[1]):
        return u if u[0] > 0 else -u
    return u if u[1] < 0 else -u


def _near_to_far(rows: list[np.ndarray], anchor: np.ndarray, x_dir: np.ndarray) -> list[int]:
    """Row indices ordered from the near sideline (y small) to the far one."""
    # Direction across the rows in the image, pointing "far": up the image for
    # sideline views, to the left for end-zone views (keeps the frame right-handed).
    across = np.array([x_dir[1], -x_dir[0]])  # x_dir rotated -90 degrees (image y points down)
    offs = []
    for r in rows:
        # Signed distance from anchor to the row, along `across`.
        p = anchor - r[:2] * (r[:2] @ anchor + r[2])  # foot of perpendicular
        offs.append(float((p - anchor) @ across))
    return list(np.argsort(offs))


def _rms(H: np.ndarray, img_pts: np.ndarray, fld_pts: np.ndarray) -> float:
    proj = cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((proj - fld_pts) ** 2, axis=1))))


def _yard_x(t: np.ndarray, row_hash_t: np.ndarray, cfg: FieldCfg) -> np.ndarray:
    """Field x of each yard line from its position ``t`` along a row and the hash marks between them."""
    xs = [0.0]
    spacings = np.diff(t)
    med = float(np.median(spacings)) if len(spacings) else 0.0
    for i, d in enumerate(spacings):
        n_marks = int(((row_hash_t > t[i] + 0.15 * d) & (row_hash_t < t[i + 1] - 0.15 * d)).sum())
        if n_marks >= 2:
            gap = int(np.clip(round(n_marks / 4), 1, cfg.fit.max_gap))
        elif med > 0:
            gap = int(np.clip(round(d / med), 1, cfg.fit.max_gap))  # no marks visible: use spacing
        else:
            gap = 1
        xs.append(xs[-1] + gap * cfg.yard_line_spacing)
    return np.array(xs)


def _drop_crowded(cross: list[tuple[float, int]], support: list[float], cfg: FieldCfg) -> list[tuple[float, int]]:
    """Remove false yard lines (sideline objects, pile edges) that sit much closer to a
    neighbour than yard lines ever do; of a too-close pair, the weaker line goes."""
    cross = list(cross)
    while len(cross) >= 3:
        t = np.array([c[0] for c in cross])
        d = np.diff(t)
        i = int(np.argmin(d))
        if d[i] >= cfg.fit.min_spacing_ratio * float(np.median(d)):
            break
        weaker = i if support[cross[i][1]] < support[cross[i + 1][1]] else i + 1
        del cross[weaker]
    return cross


def _snap_hashes(H: np.ndarray, hashes: np.ndarray, cfg: FieldCfg) -> tuple[np.ndarray, np.ndarray]:
    """Hash marks that project onto a real hash position, with that position."""
    if len(hashes) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    proj = cv2.perspectiveTransform(hashes.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    hy = np.array(row_levels(cfg))
    iy = np.argmin(np.abs(proj[:, 1:2] - hy[None, :]), axis=1)
    ty = hy[iy]
    tx = np.round(proj[:, 0])
    on_line = np.abs(np.mod(tx, cfg.yard_line_spacing)) < 1e-6  # yard lines replace hash marks there
    ok = (np.hypot(proj[:, 0] - tx, proj[:, 1] - ty) <= cfg.fit.snap_tol_yd) & ~on_line
    return hashes[ok], np.stack([tx[ok], ty[ok]], axis=1)


def _quality(rms: float, n: int, cfg: FieldCfg) -> float:
    q = cfg.quality
    r = float(np.clip((q.bad_rms_yd - rms) / (q.bad_rms_yd - q.good_rms_yd), 0.0, 1.0))
    return round(r * min(1.0, n / q.full_points), 3)


def focal_estimates(H: np.ndarray, w: int, h: int) -> tuple[float | None, float | None]:
    """Focal lengths (pixels) implied by ``H`` for a pinhole camera with square pixels and
    the principal point at the image centre, or None where an equation is degenerate.

    With G = H^-1 (field -> image, origin moved to the image centre) and columns g1, g2,
    the field axes must come out perpendicular and equally scaled after removing K:
    perpendicular gives f^2 = -(g1x g2x + g1y g2y) / (g1z g2z); equal length gives
    f^2 = (|g1_xy|^2 - |g2_xy|^2) / (g2z^2 - g1z^2). A negative f^2 means no real camera
    produces ``H``; it is returned as a negative focal length.
    """
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    G = T @ np.linalg.inv(H)
    g1, g2 = G[:, 0], G[:, 1]
    out: list[float | None] = []
    for num, den in ((-(g1[0] * g2[0] + g1[1] * g2[1]), g1[2] * g2[2]),
                     (g1[0] ** 2 + g1[1] ** 2 - g2[0] ** 2 - g2[1] ** 2, g2[2] ** 2 - g1[2] ** 2)):
        if abs(den) < 1e-15:
            out.append(None)
        else:
            f2 = num / den
            out.append(float(np.sign(f2) * np.sqrt(abs(f2))))
    return out[0], out[1]


def camera_plausibility(H: np.ndarray, w: int, h: int) -> float:
    """0..1: how well ``H`` matches a real camera.

    The equal-length equation is the reliable one: a wrong row labelling scales one
    field axis and makes its f^2 negative (score 0). The perpendicularity equation is
    sensitive to an off-centre principal point (cropped or stabilised footage), so it
    only adds confidence when it agrees.
    """
    f_perp, f_len = focal_estimates(H, w, h)
    if f_len is None:
        return 0.5
    if f_len <= 0:
        return 0.0
    if f_perp is None or f_perp <= 0:
        return 0.5
    ratio = max(f_perp, f_len) / min(f_perp, f_len)
    return float(np.clip(0.5 + (3.0 - ratio) / 4.0, 0.5, 1.0))


def row_levels(cfg: FieldCfg) -> list[float]:
    """Field y of every row of 1-yard marks, near to far: sideline ticks, hash rows, sideline ticks."""
    return [cfg.sideline_mark_y, cfg.hash_y[0], cfg.hash_y[1], cfg.width - cfg.sideline_mark_y]


def _ordered_yard_lines(feats: FieldFeatures, row: np.ndarray, x_dir: np.ndarray,
                        cfg: FieldCfg) -> tuple[np.ndarray, list[int]]:
    cross = []
    for i, yl in enumerate(feats.yard_lines):
        p = _intersect(yl, row)
        if p is not None:
            cross.append((float(p @ x_dir), i))
    cross.sort()
    cross = _drop_crowded(cross, feats.yard_support, cfg)
    return np.array([c[0] for c in cross]), [c[1] for c in cross]


def lattice_score(t: np.ndarray, mark_t: np.ndarray, cfg: FieldCfg) -> tuple[float, int]:
    """Share (and count) of a row's marks that sit at whole yards between neighbouring yard lines.

    A real row of 1-yard marks puts them at 1, 2, 3, 4 yards between yard lines; marks
    of a false row (crowd, stands, numbers) land anywhere.
    """
    if len(t) < 2 or len(mark_t) == 0:
        return 0.0, 0
    good = 0
    inside = 0
    for m in mark_t:
        k = np.searchsorted(t, m) - 1
        if k < 0 or k >= len(t) - 1:
            continue
        inside += 1
        d = t[k + 1] - t[k]
        gap = max(1, round(d / np.median(np.diff(t))))
        pos = (m - t[k]) / d * cfg.yard_line_spacing * gap
        if abs(pos - round(pos)) <= cfg.fit.lattice_tol_yd and 0.5 <= pos <= cfg.yard_line_spacing * gap - 0.5:
            good += 1
    return (good / inside if inside else 0.0), good


def _row_param(row: np.ndarray, line: np.ndarray, vp: np.ndarray) -> float | None:
    """Affine coordinate of the row along a yard line: 1 / (s - s_vp), or s when the vp is at infinity."""
    p = _intersect(row, line)
    if p is None:
        return None
    d = _line_dir(line)
    s = float(p @ d)
    if abs(vp[2]) < 1e-9 * np.linalg.norm(vp[:2]):
        return s
    s_vp = float((vp[:2] / vp[2]) @ d)
    return 1.0 / (s - s_vp) if abs(s - s_vp) > 1e-9 else None


def label_rows(feats: FieldFeatures, rows: list[int],
               cfg: FieldCfg) -> tuple[list[int], list[float], float] | None:
    """(rows kept, their field y, error) from the rows' relative spacing, using three or more rows.

    Along a yard line, field y is an affine function of 1 / (distance to the yard-line
    vanishing point), so the relative spacing of three rows is a camera-independent
    fingerprint: hash-hash-sideline looks nothing like sideline-hash-hash.
    """
    levels = np.array(row_levels(cfg))
    rel_all: list[np.ndarray] = []
    for yl in feats.yard_lines:
        u = [_row_param(feats.rows[r], yl, feats.vp) for r in rows]
        if any(v is None for v in u):
            continue
        rel_all.append(np.array(u))
    if not rel_all:
        return None
    U = np.array(rel_all)
    best: tuple[list[int], list[float], float] | None = None
    # Larger subsets first: a spurious row (numbers, a painted logo edge) is dropped only
    # when no labelling explains all rows.
    for k in range(len(rows), 2, -1):
        for subset in itertools.combinations(range(len(rows)), k):
            u = U[:, list(subset)]
            span = u[:, -1] - u[:, 0]
            ok = np.abs(span) > 1e-12
            if not ok.any():
                continue
            rel = np.median((u[ok] - u[ok, :1]) / span[ok, None], axis=0)
            for combo in itertools.combinations(range(len(levels)), k):
                y = levels[list(combo)]
                err = float(np.max(np.abs(rel - (y - y[0]) / (y[-1] - y[0]))))
                if err <= cfg.fit.label_tol and (best is None or err < best[2]):
                    best = ([rows[i] for i in subset], list(y), err)
        if best is not None:
            return best
    return None


def _marks_on_levels(H: np.ndarray, hashes: np.ndarray, levels: list[float], cfg: FieldCfg) -> int:
    """How many detected marks land near one of ``levels`` (field y) at a whole yard that isn't a 5-yard line."""
    if len(hashes) == 0 or not levels:
        return 0
    p = H @ np.column_stack([hashes, np.ones(len(hashes))]).T
    ok = np.abs(p[2]) > 1e-9
    x, y = p[0][ok] / p[2][ok], p[1][ok] / p[2][ok]
    near_y = np.min(np.abs(y[:, None] - np.array(levels)[None]), axis=1) <= cfg.fit.extra_row_tol_yd
    whole = np.abs(x - np.round(x)) <= cfg.fit.snap_tol_yd
    not5 = np.round(x) % cfg.yard_line_spacing != 0
    return int((near_y & whole & not5).sum())


def _missing_rows(H: np.ndarray, feats: FieldFeatures, levels: list[float], cfg: FieldCfg) -> int:
    """How many of ``levels`` the fit predicts across open, visible grass with (almost) no marks on them.

    A wrong two-row labelling usually predicts a row of 1-yard marks where the grass is plainly
    empty; the right one predicts the missing rows off-frame or under the players.
    """
    if feats.allowed is None or not levels:
        return 0
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return 0
    xs = np.arange(-60.0, 60.0, 0.5)
    n = 0
    for y in levels:
        p = Hi @ np.vstack([xs, np.full_like(xs, y), np.ones_like(xs)])
        ok = p[2] > 1e-9
        u, v = p[0][ok] / p[2][ok], p[1][ok] / p[2][ok]
        inside = (u >= 0) & (u < feats.width) & (v >= 0) & (v < feats.height)
        u, v = u[inside].astype(int), v[inside].astype(int)
        visible_yd = 0.5 * float((feats.allowed[v, u] > 0).sum())
        expected = visible_yd * (1 - 1 / cfg.yard_line_spacing)
        if expected < cfg.fit.missing_row_min_marks:
            continue
        found = _marks_on_levels(H, feats.hashes, [y], cfg)
        if found < cfg.fit.missing_row_frac * expected:
            n += 1
    return n


def _feet_on_field(H: np.ndarray, feet: np.ndarray | None, cfg: FieldCfg) -> float:
    """Share of people's feet that the fit puts inside the sidelines (players are on the field)."""
    if feet is None or len(feet) == 0:
        return 0.0
    p = H @ np.column_stack([feet, np.ones(len(feet))]).T
    ok = np.abs(p[2]) > 1e-9
    y = p[1][ok] / p[2][ok]
    m = cfg.off_field.margin_yd
    return float(np.mean((y >= -m) & (y <= cfg.width + m))) if len(y) else 0.0


def fit_frame(feats: FieldFeatures, cfg: FieldCfg, feet: np.ndarray | None = None) -> FrameFit | None:
    """Best homography for one frame's features, or None when the markings don't determine one.

    ``feet``: people's foot points (same pixels as the features), used to break ties between
    two-row labellings: a reading that puts the players out of bounds is unlikely.
    """
    if feats.vp is None or len(feats.yard_lines) < cfg.fit.min_yard_lines or len(feats.rows) < 2:
        return None
    main = int(np.argmax([len(m) for m in feats.row_members]))
    x_dir = _x_direction(feats.rows[main])
    t, yard_idx = _ordered_yard_lines(feats, feats.rows[main], x_dir, cfg)
    if len(t) < cfg.fit.min_yard_lines:
        return None

    # Keep rows whose marks form a 1-yard lattice between the yard lines.
    valid = []
    for r, mem in enumerate(feats.row_members):
        tr, _ = _ordered_yard_lines(feats, feats.rows[r], x_dir, cfg)
        score, n = lattice_score(tr, feats.hashes[mem] @ x_dir, cfg)
        if score >= cfg.fit.min_lattice_score and n >= cfg.fit.min_lattice_marks:
            valid.append(r)
    if len(valid) < 2:
        return None
    anchor = _intersect(feats.yard_lines[yard_idx[0]], feats.rows[main])
    order = _near_to_far([feats.rows[r] for r in valid], anchor, x_dir)
    valid = [valid[i] for i in order]

    xs = _yard_x(t, feats.hashes[feats.row_members[main]] @ x_dir, cfg)
    if len(valid) >= 3:
        labelled = label_rows(feats, valid, cfg)
        if labelled is not None:
            return _fit_rows(feats, labelled[0], labelled[1], xs, yard_idx, cfg, max_quality=1.0)
        # No consistent labelling of three rows: fall back to the two best-populated ones.
        valid = sorted(sorted(valid, key=lambda r: -len(feats.row_members[r]))[:2], key=valid.index)

    # Two rows: their field y comes from the camera model alone, so try each labelling,
    # keep the most camera-like one, and cap the quality.
    levels = row_levels(cfg)
    best, best_p = None, -1.0
    for la, lb in itertools.combinations(range(len(levels)), 2):
        fit = _fit_rows(feats, valid, [levels[la], levels[lb]], xs, yard_idx, cfg,
                        max_quality=cfg.quality.two_row_cap)
        if fit is None:
            continue
        # Hash rows are where the play usually is, so the hash-hash reading wins ties.
        p = fit.plausibility + (cfg.fit.hash_pair_prior if (la, lb) == (1, 2) else 0.0)
        # Loose marks of a third row (mostly hidden by players lined up on it) confirm a labelling.
        others = [levels[i] for i in range(len(levels)) if i not in (la, lb)]
        p += cfg.fit.extra_row_mark_bonus * min(_marks_on_levels(fit.H, feats.hashes, others, cfg),
                                                 cfg.fit.extra_row_max_marks)
        p += cfg.fit.feet_on_field_bonus * _feet_on_field(fit.H, feet, cfg)
        p -= cfg.fit.missing_row_penalty * _missing_rows(fit.H, feats, others, cfg)
        if p > best_p:
            best, best_p = fit, p
    if best is None or best.plausibility < cfg.fit.min_plausibility:
        return None
    return best


def _fit_rows(feats: FieldFeatures, rows: list[int], ys: list[float], xs: np.ndarray, yard_idx: list[int],
              cfg: FieldCfg, max_quality: float) -> FrameFit | None:
    img_pts, fld_pts = [], []
    for x, i in zip(xs, yard_idx, strict=True):
        for r, y in zip(rows, ys, strict=True):
            p = _intersect(feats.yard_lines[i], feats.rows[r])
            if p is not None:
                img_pts.append(p)
                fld_pts.append((x, y))
    if len(img_pts) < 4:
        return None
    img_pts, fld_pts = np.array(img_pts), np.array(fld_pts)
    H, _ = cv2.findHomography(img_pts, fld_pts, 0)
    if H is None:
        return None

    # Add marks that land on real mark positions and refit (least squares, twice). No
    # RANSAC here: marks repeat every yard, so a consensus of marks alone can prefer a
    # model sheared by one yard between rows and throw out the yard lines.
    for _ in range(2):
        hp, hf = _snap_hashes(H, feats.hashes, cfg)
        all_img = np.vstack([img_pts, hp])
        all_fld = np.vstack([fld_pts, hf])
        H2, _ = cv2.findHomography(all_img, all_fld, 0)
        if H2 is None:
            break
        H = H2
    resid = np.linalg.norm(cv2.perspectiveTransform(all_img.reshape(-1, 1, 2), H).reshape(-1, 2) - all_fld, axis=1)
    if float(np.max(resid[: len(img_pts)])) > cfg.fit.max_line_resid_yd:
        return None  # the yard-line crossings themselves don't fit: wrong labelling or gaps
    mark_ratio = len(hp) / max(1, len(feats.hashes))
    if len(all_img) < cfg.quality.min_points:
        return None
    rms = _rms(H, all_img, all_fld)
    plaus = camera_plausibility(H, feats.width, feats.height)
    q = min(max_quality, _quality(rms, len(all_img), cfg))
    return FrameFit(H=H, rms_yd=round(rms, 3), n_points=len(all_img), n_yard_lines=len(yard_idx), n_rows=len(rows),
                    mark_ratio=round(mark_ratio, 3), quality=round(q, 3), plausibility=round(plaus, 3))
