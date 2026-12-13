"""Clip metadata via ffprobe, plus the exact decoded frame timeline via PyAV.

Why both: ffprobe gives authoritative container and stream metadata (rotation
flags, audio streams, durations), while counting frames and collecting their
timestamps must be done by actually decoding, because container frame counts
are often missing or wrong (especially for variable-frame-rate phone video).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from nflclip.ingest.frames import iter_frame_pts
from nflclip.models import AudioStreamInfo, ClipInfo, VideoStreamInfo
from nflclip.utils.hashing import file_sha256

log = logging.getLogger(__name__)


class ProbeError(RuntimeError):
    """The input cannot be read as a video."""


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise ProbeError(f"{tool} not found on PATH. Install ffmpeg (see README, Installation).")


def ffprobe_json(path: str | Path, extra: list[str] | None = None) -> dict:
    """Run ffprobe and return its JSON output."""
    require_ffmpeg()
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", *(extra or []), str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise ProbeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _fraction(s: str | None, default: Fraction = Fraction(0)) -> Fraction:
    if not s or s in ("0/0", "N/A"):
        return default
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return default


def _float(v: object) -> float | None:
    try:
        return float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def rotation_from_stream(stream: dict) -> int:
    """Clockwise display rotation in degrees (0, 90, 180, 270).

    Newer ffmpeg reports a display matrix in ``side_data_list`` whose
    ``rotation`` is counter-clockwise; older files use a ``rotate`` tag that is
    clockwise. Both are normalised to clockwise here.
    """
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            r = _float(sd["rotation"])
            if r is not None:
                return int(round(-r)) % 360
    tag = (stream.get("tags") or {}).get("rotate")
    if tag is not None:
        r = _float(tag)
        if r is not None:
            return int(round(r)) % 360
    return 0


def parse_streams(info: dict) -> tuple[VideoStreamInfo, list[AudioStreamInfo]]:
    """Pick the primary video stream and list audio streams from ffprobe output."""
    streams = info.get("streams", [])
    videos = [
        s for s in streams
        if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
    ]
    if not videos:
        raise ProbeError("No video stream found")
    v = max(videos, key=lambda s: int(s.get("width", 0)) * int(s.get("height", 0)))

    rot = rotation_from_stream(v)
    w, h = int(v["width"]), int(v["height"])
    dw, dh = (h, w) if rot in (90, 270) else (w, h)
    video = VideoStreamInfo(
        index=int(v["index"]),
        codec=v.get("codec_name", "unknown"),
        coded_width=w,
        coded_height=h,
        rotation_deg=rot,
        display_width=dw,
        display_height=dh,
        time_base=_fraction(v.get("time_base"), Fraction(1, 90000)),
        avg_frame_rate=_fraction(v.get("avg_frame_rate")),
        r_frame_rate=_fraction(v.get("r_frame_rate")),
        pix_fmt=v.get("pix_fmt"),
        duration_s=_float(v.get("duration")),
        start_time_s=_float(v.get("start_time")) or 0.0,
        nb_frames_reported=int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None,
    )
    audio = [
        AudioStreamInfo(
            index=int(s["index"]),
            codec=s.get("codec_name", "unknown"),
            sample_rate=int(s["sample_rate"]) if s.get("sample_rate") else None,
            channels=s.get("channels"),
            duration_s=_float(s.get("duration")),
        )
        for s in streams
        if s.get("codec_type") == "audio"
    ]
    return video, audio


def detect_vfr(pts: list[int], tolerance: float = 0.10) -> bool:
    """True when frame intervals vary by more than ``tolerance`` around their median."""
    if len(pts) < 3:
        return False
    d = np.diff(np.asarray(pts, dtype=np.int64))
    med = float(np.median(d))
    if med <= 0:
        return True
    return bool(np.any(np.abs(d - med) > tolerance * med))


def probe_clip(path: str | Path) -> ClipInfo:
    """Read metadata and decode the full frame timeline of ``path``."""
    path = Path(path)
    if not path.exists():
        raise ProbeError(f"File not found: {path}")
    info = ffprobe_json(path)
    video, audio = parse_streams(info)
    fmt = info.get("format", {})

    pts = list(iter_frame_pts(path, video.index))
    if not pts:
        raise ProbeError("The video stream decodes to zero frames")

    vfr = detect_vfr(pts)
    if not video.avg_frame_rate and len(pts) > 1:
        span = (pts[-1] - pts[0]) * video.time_base
        video.avg_frame_rate = Fraction(len(pts) - 1) / span if span else Fraction(30)

    duration = _float(fmt.get("duration")) or video.duration_s or 0.0
    clip = ClipInfo(
        path=str(path.resolve()),
        sha256=file_sha256(path),
        container=fmt.get("format_name", "unknown"),
        size_bytes=int(fmt.get("size", path.stat().st_size)),
        duration_s=duration,
        video=video,
        audio=audio,
        frame_count=len(pts),
        frame_pts=pts,
        is_vfr=vfr,
    )
    log.info(
        "Clip %s: %dx%d (display), %d frames, %.3f fps avg%s, rotation %d, %d audio stream(s)",
        path.name, video.display_width, video.display_height, clip.frame_count,
        float(video.avg_frame_rate), ", VFR" if vfr else "", video.rotation_deg, len(audio),
    )
    return clip
