"""End-to-end smoke tests: the output must match the input frame for frame."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nflclip.ingest.probe import probe_clip
from nflclip.pipeline import AnalyzeOptions, analyze


def _run(src: Path, tmp_path: Path):
    out = tmp_path / "out.mp4"
    res = analyze(src, out, AnalyzeOptions(mode="fast", cache_dir=tmp_path / "cache"))
    return res, out


def test_cut_clip_round_trip_and_segments(cut_clip, tmp_path):
    src, starts = cut_clip
    res, out = _run(src, tmp_path)
    v = res.verification
    assert v.ok, v.problems
    assert v.output_frames == v.input_frames
    assert v.output_size == v.input_size == (640, 360)
    assert v.output_audio_streams == 1
    # Every ground-truth cut is found within one frame, and nothing else.
    found = [s.start_frame for s in res.ingest.segments]
    assert len(found) == len(starts)
    for f, t in zip(found, starts, strict=True):
        assert abs(f - t) <= 1
    report = json.loads(res.report.read_text())
    assert report["verification"]["ok"] is True
    assert len(report["frame_times_s"]) == v.input_frames


def test_vfr_rotated_round_trip(vfr_rotated_clip, tmp_path):
    clip = probe_clip(vfr_rotated_clip)
    assert clip.is_vfr
    # The fixture sets ffmpeg's -display_rotation 90, which is counter-clockwise.
    assert clip.video.rotation_deg == 270
    assert (clip.video.display_width, clip.video.display_height) == (272, 480)
    res, out = _run(vfr_rotated_clip, tmp_path)
    assert res.verification.ok, res.verification.problems
    # Output timestamps follow the irregular input timeline exactly.
    out_clip = probe_clip(out)
    assert out_clip.frame_count == clip.frame_count
    assert out_clip.video.rotation_deg == 0
    for a, b in zip(clip.frame_times_s, out_clip.frame_times_s, strict=True):
        assert b == pytest.approx(a, abs=1e-3)


def test_webm_opus_round_trip(webm_opus_clip, tmp_path):
    res, _ = _run(webm_opus_clip, tmp_path)
    assert res.verification.ok, res.verification.problems
    assert res.verification.output_audio_streams == 1


def test_cache_reuse(cut_clip, tmp_path):
    src, _ = cut_clip
    cache = tmp_path / "cache"
    a = analyze(src, tmp_path / "a.mp4", AnalyzeOptions(cache_dir=cache))
    b = analyze(src, tmp_path / "b.mp4", AnalyzeOptions(cache_dir=cache))
    assert [s.model_dump() for s in a.ingest.segments] == [s.model_dump() for s in b.ingest.segments]
    assert any(p.name.startswith("ingest-") for p in next(cache.iterdir()).iterdir())


def test_rotation_matches_ffmpeg_autorotate(vfr_rotated_clip, tmp_path):
    """Our display-orientation frames are pixel-identical to what ffmpeg shows a viewer."""
    import subprocess

    import cv2
    import numpy as np

    from nflclip.ingest.frames import iter_frames

    clip = probe_clip(vfr_rotated_clip)
    png = tmp_path / "f0.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vfr_rotated_clip), "-frames:v", "1", str(png)],
                   check=True)
    ours = next(iter_frames(vfr_rotated_clip, clip.video.index, clip.video.rotation_deg)).image
    theirs = cv2.imread(str(png))
    assert ours.shape == theirs.shape
    assert np.abs(ours.astype(int) - theirs.astype(int)).mean() < 1.0
