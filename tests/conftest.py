"""Shared fixtures: tiny synthetic clips generated on the fly (no footage needed)."""

from __future__ import annotations

import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from scripts.make_synthetic_clips import (
    Shot,
    add_audio,
    crowd_scene,
    field_scene,
    graphic_scene,
    write_video,
)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture(scope="session")
def clip_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("clips")


@pytest.fixture(scope="session")
def cut_clip(clip_dir: Path) -> tuple[Path, list[int]]:
    """640x360 @ 29.97 fps, AAC audio, cuts at known frames: wide -> crowd -> graphic -> wide."""
    tmp = clip_dir / "cut_video.mp4"
    truth = write_video(
        tmp,
        [Shot(field_scene(80, seed=1), 1.5), Shot(crowd_scene(), 1.0), Shot(graphic_scene(), 0.6),
         Shot(field_scene(120, seed=5), 1.2)],
        640, 360, Fraction(30000, 1001), bug=True,
    )
    out = clip_dir / "cut.mp4"
    add_audio(tmp, out, "aac")
    return out, [t["start_frame"] for t in truth]


@pytest.fixture(scope="session")
def vfr_rotated_clip(clip_dir: Path) -> Path:
    """Variable frame rate, rotation flag 90 degrees, AAC audio, in a .mov container."""
    tmp = clip_dir / "vfr_video.mp4"
    write_video(tmp, [Shot(field_scene(150, seed=7), 1.5)], 480, 272, Fraction(30), bug=False, vfr=True)
    out = clip_dir / "vfr_rot.mov"
    add_audio(tmp, out, "aac", rotation=90)
    return out


@pytest.fixture(scope="session")
def webm_opus_clip(clip_dir: Path) -> Path:
    tmp = clip_dir / "w.webm"
    write_video(tmp, [Shot(field_scene(80, seed=9), 1.0)], 320, 180, Fraction(24), bug=False,
                codec="libvpx-vp9", fmt="webm")
    out = clip_dir / "opus.webm"
    add_audio(tmp, out, "libopus")
    return out
