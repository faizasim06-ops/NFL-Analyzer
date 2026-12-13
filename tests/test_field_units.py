"""Field registration, scrimmage helpers, helmet splitting and overlay layout (Milestone 3).

The registration tests draw a synthetic field (green, white yard lines, hash marks
and sideline ticks) through a known camera and check that the fitted homography
reproduces it, up to the two things a single frame can't know: which 5-yard line
is which (x is relative) and which sideline is near.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pytest

from nflclip.config import load_pipeline_config, load_theme_config
from nflclip.detect.helmets import split_by_helmets
from nflclip.field import mark_off_field
from nflclip.field.lines import extract_features
from nflclip.field.register import fit_frame, lattice_score
from nflclip.field.temporal import align_to, project
from nflclip.models import Rect, SegmentTracking, TrackingResult, TrackRole, TrackSummary
from nflclip.render.compose import Layout
from nflclip.render.draw import project_field_polyline
from nflclip.render.style import Style

CFG = load_pipeline_config()
FC = CFG.field
W, H = 960, 540


def camera(pan_x: float = 40.0, height: float = 22.0, back: float = 32.0, f: float = 1100.0,
           yaw_deg: float = 0.0) -> np.ndarray:
    """Field-to-image homography of a broadcast-style camera on the near side, looking across."""
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    c = np.array([pan_x, -back, height])  # camera centre (field yards, z up)
    target = np.array([pan_x + np.tan(np.radians(yaw_deg)) * 30, 26.0, 0.0])
    z = target - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    t = -R @ c
    G = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return G / G[2, 2]


def draw_field(G: np.ndarray) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (40, 110, 45)
    white = (235, 235, 235)

    def seg(p, q, thick):
        a = project(G, np.array([p], float))[0]
        b = project(G, np.array([q], float))[0]
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), white, thick, cv2.LINE_AA)

    for x in range(0, 101):
        if x % 5 == 0:
            ys = np.linspace(0, FC.width, 40)
            pts = project(G, np.stack([np.full_like(ys, x), ys], 1)).astype(np.int32)
            cv2.polylines(img, [pts], False, white, 2, cv2.LINE_AA)
        else:
            for y0 in (*FC.hash_y, FC.sideline_mark_y, FC.width - FC.sideline_mark_y):
                seg((x, y0 - 0.33), (x, y0 + 0.33), 2)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _fit(G: np.ndarray):
    img = draw_field(G)
    allowed = np.full((H, W), 255, np.uint8)
    feats = extract_features(img, allowed, FC)
    return fit_frame(feats, FC)


@pytest.mark.parametrize("yaw", [0.0, 12.0])
def test_registration_recovers_synthetic_camera(yaw):
    G = camera(yaw_deg=yaw)
    fit = _fit(G)
    assert fit is not None, "no fit on a clean synthetic field"
    assert fit.rms_yd < 0.3 and fit.quality >= CFG.field.quality.threshold
    # Compare image->field maps on the lower part of the frame, after aligning the relative x.
    probe = np.array([[x, y] for x in np.linspace(80, 880, 9) for y in np.linspace(250, 520, 6)], float)
    truth = np.linalg.inv(G)
    aligned, err = align_to(fit.H, truth, probe, FC)
    assert err < 0.5, f"median disagreement {err:.2f} yd"


def test_align_to_undoes_shift_and_mirror():
    truth = np.linalg.inv(camera())
    T = np.array([[1.0, 0, -15.0], [0, -1.0, FC.width], [0, 0, 1.0]])  # shifted 15 yd and mirrored
    probe = np.array([[x, y] for x in (100, 480, 860) for y in (300, 420, 520)], float)
    aligned, err = align_to(T @ truth, truth, probe, FC)
    assert err < 1e-6
    np.testing.assert_allclose(project(aligned, probe), project(truth, probe), atol=1e-6)


def test_lattice_score_prefers_one_yard_marks():
    marks = np.array([1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14], float)
    good, n_good = lattice_score(np.array([0.0, 5.0, 10.0, 15.0]), marks, FC)
    bad, _ = lattice_score(np.array([0.0, 5.0, 10.0, 15.0]), marks + 0.5, FC)
    assert n_good >= 10 and good > bad


def test_project_field_polyline_drops_points_behind_camera():
    G = camera()
    ys = np.linspace(-200, 53.3, 50)  # runs far behind the near-side camera
    pts = project_field_polyline(G, np.stack([np.full_like(ys, 40.0), ys], 1), W, H)
    assert pts is not None
    assert np.all(np.isfinite(pts))
    assert pts[:, 1].max() < 1.5 * H


def test_split_by_helmets_splits_piles_only():
    hc = CFG.detect.helmets
    person = np.array([[100, 100, 300, 400, 0.8], [500, 100, 560, 300, 0.9]], float)
    # Two helmets in the top of the wide box, one in the narrow box.
    helmets = np.array([[130, 110, 150, 130, 0.9], [240, 105, 260, 125, 0.9], [520, 105, 540, 125, 0.9]], float)
    boxes, src = split_by_helmets(person, helmets, hc)
    assert (src == 1).sum() == 2 and (src == 0).sum() == 1
    split = boxes[src == 1]
    assert np.all(split[:, 2] - split[:, 0] < 200)  # narrower than the pile box


def _tracking(ids):
    tracks = [TrackSummary(track_id=i, segment=0, start_frame=0, end_frame=9, n_detected=10) for i in ids]
    return TrackingResult(detector="x", detect_stride=1, tracks=tracks, segments=[SegmentTracking(segment=0)])


def test_mark_off_field():
    rows = []
    for f in range(10):
        rows.append({"frame": f, "track_id": 1, "field_y": 20.0})  # on the field
        rows.append({"frame": f, "track_id": 2, "field_y": -4.0})  # sideline photographer
        rows.append({"frame": f, "track_id": 3, "field_y": 54.0 if f < 5 else np.nan})  # stepped out, few samples
    tr = _tracking([1, 2, 3])
    assert mark_off_field(pd.DataFrame(rows), tr, FC) == 1
    roles = {t.track_id: t.role for t in tr.tracks}
    assert roles == {1: TrackRole.PLAYER, 2: TrackRole.OFF_FIELD, 3: TrackRole.PLAYER}


def test_layout_never_overlaps_graphics_or_other_panels():
    style = Style(load_theme_config(), 1920, 1080)
    # Score bug bottom centre plus banners blocking both bottom corners.
    blocked = [Rect(x=500, y=950, w=900, h=100), Rect(x=0, y=900, w=700, h=180), Rect(x=1300, y=900, w=620, h=180)]
    lay = Layout(style, blocked)
    lay.reserve("status", (380, 50), ("br", "bl", "tr", "tl"))
    lay.reserve("debug", (420, 160), ("tl", "tr", "bl", "br"))
    lay.reserve("minimap", (320, 360), ("tr", "tl", "br", "bl"))
    rects = lay.reserved
    for i, a in enumerate(rects):
        box = (a.x, a.y, a.x + a.w, a.y + a.h)
        assert a.x >= 0 and a.x + a.w <= 1920 and a.y >= 0 and a.y + a.h <= 1080
        for b in [*blocked, *rects[i + 1:]]:
            assert box[2] <= b.x or b.x + b.w <= box[0] or box[3] <= b.y or b.y + b.h <= box[1], (a, b)
    # A smaller panel stays anchored to its slot's corner.
    x, y = lay.place("debug", (300, 100))
    assert (x, y) == (rects[1].x, rects[1].y)
