"""Unit tests for Stage 0 maths: probing helpers, cut detection, classification rules."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from nflclip.config import load_pipeline_config
from nflclip.ingest.classify import duplicate_ratio, pick_type, ramp, slowmo_score
from nflclip.ingest.probe import detect_vfr, parse_streams, rotation_from_stream
from nflclip.ingest.shots import detect_boundaries
from nflclip.models import SegmentFeatures, SegmentType

CFG = load_pipeline_config()


# ----------------------------------------------------------------- probe ----

@pytest.mark.parametrize(
    "stream, expected",
    [
        ({"side_data_list": [{"rotation": -90}]}, 90),
        ({"side_data_list": [{"rotation": 90}]}, 270),
        ({"side_data_list": [{"rotation": 180}]}, 180),
        ({"tags": {"rotate": "90"}}, 90),
        ({}, 0),
    ],
)
def test_rotation_from_stream(stream, expected):
    assert rotation_from_stream(stream) == expected


def test_parse_streams_swaps_display_size_when_rotated():
    info = {"streams": [
        {"index": 0, "codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080,
         "time_base": "1/600", "avg_frame_rate": "30/1", "r_frame_rate": "30/1",
         "side_data_list": [{"rotation": -90}]},
        {"index": 1, "codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2},
    ]}
    v, a = parse_streams(info)
    assert (v.display_width, v.display_height) == (1080, 1920)
    assert v.time_base == Fraction(1, 600)
    assert len(a) == 1 and a[0].codec == "aac"


def test_detect_vfr():
    assert not detect_vfr(list(range(0, 3000, 100)))
    assert detect_vfr([0, 100, 160, 260, 320, 420])


# ----------------------------------------------------------------- shots ----

def _hists(n: int, change_at: list[int]) -> np.ndarray:
    """Coarse histograms that switch to a different colour at each change frame."""
    h = np.zeros((n, 128), np.float32)
    colour = 0
    for i in range(n):
        if i in change_at:
            colour = (colour + 37) % 128
        h[i, colour] = 1.0
    return h


def test_hard_cut_found_and_pan_ignored():
    n = 150
    rng = np.random.default_rng(0)
    s = 0.03 + 0.01 * rng.random(n)
    s[60:90] += 0.12  # a fast pan: elevated but steady scores, not a cut
    s[100] = 0.8  # a hard cut
    times = [i / 30 for i in range(n)]
    b = detect_boundaries(s, _hists(n, [100]), times, CFG.ingest.shots)
    assert [x.frame for x in b] == [100]
    assert b[0].kind == "hard_cut"


def test_gradual_transition_found():
    n = 120
    s = np.full(n, 0.02)
    s[50:62] = 0.2  # dissolve spread over 12 frames, no single frame passes the hard test
    times = [i / 30 for i in range(n)]
    b = detect_boundaries(s, _hists(n, [56]), times, CFG.ingest.shots)
    assert len(b) == 1 and b[0].kind == "gradual" and 50 <= b[0].frame < 62


def test_flash_shorter_than_min_segment_is_merged():
    n = 120
    s = np.full(n, 0.02)
    s[60] = s[63] = 0.9  # two cuts 0.1 s apart (a flash): only one boundary survives
    times = [i / 30 for i in range(n)]
    b = detect_boundaries(s, _hists(n, [60, 63]), times, CFG.ingest.shots)
    assert len(b) == 1


# -------------------------------------------------------------- classify ----

def test_ramp():
    assert ramp(0.0, 0.0, 1.0) == 0.0
    assert ramp(0.5, 0.0, 1.0) == 0.5
    assert ramp(2.0, 0.0, 1.0) == 1.0


def test_pick_type_low_confidence_is_unknown():
    t, c = pick_type({"wide_game": 0.3, "crowd": 0.29, "graphic": 0.0}, 0.35)
    assert t is SegmentType.UNKNOWN
    t, c = pick_type({"wide_game": 0.9, "crowd": 0.1, "graphic": 0.0}, 0.35)
    assert t is SegmentType.WIDE_GAME and c > 0.8


def test_duplicate_ratio_patterns():
    c = CFG.ingest.classify
    pan = np.full(60, 3.0)  # constant slow pan: never a duplicate
    doubled = np.tile([0.05, 6.0], 30)  # every other frame repeated
    still = np.full(60, 0.05)  # static shot: no evidence either way
    assert duplicate_ratio(pan, c) == 0.0
    assert duplicate_ratio(doubled, c) == pytest.approx(0.5, abs=0.05)
    assert duplicate_ratio(still, c) == 0.0


def test_slowmo_ignores_frame_rate_conversion_duplicates():
    base = dict(field_ratio=0.8, line_count=10, edge_density=0.1, texture_energy=0.5, flat_ratio=0.1,
                motion=0.08)
    conv = SegmentFeatures(**base, dup_ratio=0.167)  # 25 -> 30 fps conversion
    slow = SegmentFeatures(**base, dup_ratio=0.6)  # frame-doubling slow motion
    s = CFG.ingest.slowmo
    assert slowmo_score(conv, SegmentType.WIDE_GAME, s) == 0.0
    assert slowmo_score(slow, SegmentType.WIDE_GAME, s) == 1.0
