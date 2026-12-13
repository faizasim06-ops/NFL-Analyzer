"""Unit tests for Milestone 2 maths: appearance cues, team colours, camera motion and track post-processing."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pytest

from nflclip.config import load_pipeline_config
from nflclip.detect import in_graphics
from nflclip.detect.appearance import HIST_LEN, jersey_pixels, lab_median, referee_score
from nflclip.teams import display_colours, lab_to_rgb, rgb_to_lab
from nflclip.track.camera_motion import apply_h, cumulative_to_reference, estimate_motion
from nflclip.track.postprocess import densify_and_smooth, drop_short, stitch_tracks

CFG = load_pipeline_config()
GRASS = (40, 120, 40)  # BGR


def _shirt(kind: str, h: int = 60, w: int = 40) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    if kind == "referee":  # black and white vertical stripes
        for x in range(w):
            img[:, x] = 240 if (x // 5) % 2 == 0 else 15
    elif kind == "black_with_number":  # black jersey, white horizontal-ish number block
        img[:] = 15
        img[20:40, 10:30] = 240
    elif kind == "white":
        img[:] = 235
    elif kind == "blue":
        img[:] = (170, 70, 50)  # BGR royal blue
    return img


# ------------------------------------------------------------ appearance ----

def test_referee_score_separates_stripes_from_jerseys():
    ref = referee_score(_shirt("referee"), CFG.referee, CFG.ingest.classify)
    assert ref >= CFG.referee.threshold
    for kind in ("black_with_number", "white", "blue"):
        assert referee_score(_shirt(kind), CFG.referee, CFG.ingest.classify) < CFG.referee.threshold, kind


def test_jersey_pixels_ignore_grass_and_median_keeps_hue():
    crop = np.full((40, 40, 3), GRASS, np.uint8)
    crop[10:30, 10:30] = (170, 70, 50)  # blue torso on grass
    hsv, lab, bgr = jersey_pixels(crop, CFG.ingest.classify)
    assert len(hsv) == len(lab) == len(bgr) == 400
    L, a, b = lab_median(bgr, CFG.teams.min_pixels)
    r, g, b2 = lab_to_rgb((L, a, b))
    assert b2 > r and b2 > g  # still blue
    assert lab_median(bgr[:5], CFG.teams.min_pixels) is None


# --------------------------------------------------------------- graphics ----

def test_in_graphics_drops_feet_in_score_bug():
    gfx = np.array([[0, 900, 1920, 1080]], float)
    boxes = np.array([
        [100, 700, 140, 850],   # standing above the bug: kept
        [200, 820, 240, 950],   # feet hidden by the bug: dropped
        [300, 910, 600, 1070],  # the bug itself detected as a person: dropped
    ], float)
    assert in_graphics(boxes, gfx, CFG.detect.graphics_overlap_max).tolist() == [False, True, True]


# ----------------------------------------------------------- team colours ----

@pytest.mark.parametrize("rgb, channel", [((69, 73, 126), 2), ((150, 30, 40), 0)])
def test_display_colour_keeps_hue_and_is_visible(rgb, channel):
    (lab,) = display_colours(np.array([rgb_to_lab(rgb)]), [None], CFG)
    out = lab_to_rgb(lab)
    assert int(np.argmax(out)) == channel
    assert max(out) >= 0.8 * 255 - 2  # bright enough to read on grass


def test_display_colours_neutral_jerseys():
    white, black = display_colours(np.array([rgb_to_lab((235, 235, 235)), rgb_to_lab((25, 25, 30))]),
                                   [None, None], CFG)
    assert lab_to_rgb(white) == pytest.approx(CFG.teams.light_display_rgb, abs=3)
    assert lab_to_rgb(black) == pytest.approx(CFG.teams.dark_display_rgb, abs=3)


def test_display_colours_are_kept_apart():
    a, b = display_colours(np.array([rgb_to_lab((70, 75, 130)), rgb_to_lab((72, 78, 135))]), [None, None], CFG)
    assert np.linalg.norm(np.subtract(a, b)) >= CFG.teams.min_display_delta_e - 1e-6


# ---------------------------------------------------------- camera motion ----

def test_estimate_motion_recovers_pan():
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (5, 5), 0)
    shifted = np.roll(base, 6, axis=1)  # content moves 6 px right
    m, n_in = estimate_motion(base, shifted, 0.5, None, CFG.track.camera_motion)
    assert n_in >= CFG.track.camera_motion.min_inliers
    assert m[0, 2] == pytest.approx(12.0, abs=1.0)  # 6 px at half scale = 12 px full resolution
    assert m[1, 2] == pytest.approx(0.0, abs=1.0)


def test_cumulative_to_reference_undoes_pan():
    step = np.array([[1.0, 0, 5.0], [0, 1.0, 0]])
    cum = cumulative_to_reference([step, step, step])
    # A point at x=110 in frame 2 was at x=100 in frame 0.
    assert apply_h(cum[2], np.array([[110.0, 50.0]]))[0] == pytest.approx([100.0, 50.0])


# ------------------------------------------------------- post-processing ----

def _track_rows(tid: int, frames, x0: float, vx: float, hist_bin: int) -> list[dict]:
    rows = []
    for f in frames:
        x = x0 + vx * f
        r = dict(track_id=tid, frame=f, x1=x - 10, y1=200.0, x2=x + 10, y2=260.0, conf=0.8)
        for k in range(HIST_LEN):
            r[f"h{k}"] = 1.0 if k == hist_bin else 0.0
        rows.append(r)
    return rows


def test_stitch_joins_fragment_with_same_appearance_only():
    times = [i / 30 for i in range(120)]
    tr = pd.DataFrame(
        _track_rows(1, range(0, 30), 100, 2, 3)
        + _track_rows(2, range(40, 70), 100, 2, 3)   # same player after an occlusion
        + _track_rows(3, range(40, 70), 100, 2, 20)  # different shirt at the same spot
    )
    out = stitch_tracks(tr, {}, times, CFG.track)
    ids = out.groupby("frame").track_id.apply(set)
    assert ids[50] == {1, 3}


def test_densify_interpolates_short_gaps_and_marks_them():
    fps = 30.0
    times = [i / fps for i in range(200)]
    frames = list(range(0, 40, 2)) + list(range(60, 100, 2))  # 2-frame stride, 20-frame (0.67 s) hole
    tr = pd.DataFrame(_track_rows(7, frames, 100, 1, 0))
    pts = densify_and_smooth(tr, {}, times, fps, CFG.track)
    got = set(pts.frame)
    assert set(range(0, 39)) <= got  # stride gaps filled
    hole = set(range(39, 60))
    if CFG.track.interpolate_max_gap_s < 20 / fps:
        assert not (hole & got)  # too long to invent positions
    assert pts.loc[pts.frame == 0, "detected"].item()
    assert not pts.loc[pts.frame == 1, "detected"].item()
    # Smoothing must not bend a straight constant-speed path.
    seg = pts[pts.frame < 39].sort_values("frame")
    assert np.allclose(np.diff(seg.foot_x), 1.0, atol=0.05)


def test_drop_short_removes_flickers():
    times = [i / 30 for i in range(100)]
    pts = pd.DataFrame({"track_id": [1] * 3 + [2] * 30, "frame": list(range(3)) + list(range(30))})
    assert set(drop_short(pts, times, 0.5).track_id) == {2}


def test_tinted_white_jersey_still_reads_as_white():
    # White jerseys in front of a blue end zone measured about L 66, chroma 13 in a real broadcast.
    white, blue = display_colours(np.array([[66.4, 7.8, -10.8], [34.8, 18.1, -39.3]]), [None, None], CFG)
    assert lab_to_rgb(white) == pytest.approx(CFG.teams.light_display_rgb, abs=3)
    r, g, b = lab_to_rgb(blue)
    assert b > r and b > g


def test_only_one_team_is_white():
    # Bengals black (white numbers, orange trim) averaged to mid grey next to Ravens white.
    white, black = display_colours(np.array([[83.6, 2.6, 1.6], [50.5, 6.6, 4.6]]), [None, (40.0, 50.0)], CFG)
    assert lab_to_rgb(white) == pytest.approx(CFG.teams.light_display_rgb, abs=3)
    r, g, b = lab_to_rgb(black)
    assert r > b  # orange trim, not a second white
