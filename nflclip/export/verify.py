"""Independent verification of the output file with ffprobe.

Checks, against the decoded input timeline:

* same number of video frames,
* same display resolution (and no rotation flag left over),
* every frame's timestamp within ``max_pts_diff_frames`` frame intervals of the
  input frame it came from (so no drift, drops or duplicates),
* same number of audio streams, same audio duration, same audio/video offset.

``verify_output`` returns a report; ``assert_verified`` raises if it failed,
which is how the pipeline "fails loudly".
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from nflclip.config import ExportCfg
from nflclip.ingest.probe import ffprobe_json, parse_streams
from nflclip.models import ClipInfo, VerificationReport


class VerificationError(RuntimeError):
    def __init__(self, report: VerificationReport) -> None:
        super().__init__("Output verification failed: " + "; ".join(report.problems))
        self.report = report


def _packet_times(path: Path, stream: str) -> np.ndarray:
    """Presentation times (s) of every packet of ``stream`` (e.g. ``v:0``), sorted."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries",
         "packet=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    vals = [float(x) for x in proc.stdout.split() if x.strip() not in ("", "N/A")]
    return np.sort(np.asarray(vals, dtype=np.float64))


def _audio_span(path: Path, stream_index: int) -> tuple[float, float] | None:
    """(start, end) time in seconds of an audio stream, from its packets."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", str(stream_index), "-show_entries",
         "packet=pts_time,duration_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    rows = [r.split(",") for r in proc.stdout.split() if r]
    vals = [(float(a), float(b)) for a, b, *_ in rows if a != "N/A" and b != "N/A"]
    if not vals:
        return None
    start = min(v[0] for v in vals)
    end = max(v[0] + v[1] for v in vals)
    return start, end


def verify_output(clip: ClipInfo, out_path: str | Path, cfg: ExportCfg) -> VerificationReport:
    out_path = Path(out_path)
    problems: list[str] = []
    info = ffprobe_json(out_path)
    v_out, a_out = parse_streams(info)

    in_t = np.asarray(clip.frame_times_s, dtype=np.float64)
    out_abs = _packet_times(out_path, "v:0")
    out_t = out_abs - out_abs[0] if len(out_abs) else out_abs

    if len(out_t) != clip.frame_count:
        problems.append(f"frame count {len(out_t)} != input {clip.frame_count}")
    in_size = (clip.video.display_width, clip.video.display_height)
    out_size = (v_out.display_width, v_out.display_height)
    if out_size != in_size:
        problems.append(f"resolution {out_size} != input {in_size}")
    if v_out.rotation_deg != 0:
        problems.append(f"output carries rotation flag {v_out.rotation_deg}")

    frame_dt = float(np.median(np.diff(in_t))) if len(in_t) > 1 else 1 / clip.nominal_fps
    m = min(len(in_t), len(out_t))
    pts_diff = float(np.max(np.abs(in_t[:m] - out_t[:m]))) if m else float("inf")
    if pts_diff > cfg.max_pts_diff_frames * frame_dt:
        problems.append(f"frame timestamps drift by up to {pts_diff * 1000:.1f} ms")

    in_dur = float(in_t[-1] + frame_dt) if len(in_t) else 0.0
    out_dur = float(out_t[-1] + frame_dt) if len(out_t) else 0.0

    if len(a_out) != len(clip.audio):
        problems.append(f"{len(a_out)} audio stream(s), input has {len(clip.audio)}")
    audio_diff = None
    if clip.audio and a_out:
        in_span = _audio_span(Path(clip.path), clip.audio[0].index)
        out_span = _audio_span(out_path, a_out[0].index)
        in_v0 = clip.frame_pts[0] * float(clip.video.time_base)
        if in_span and out_span and len(out_abs):
            audio_diff = abs((in_span[1] - in_span[0]) - (out_span[1] - out_span[0]))
            if audio_diff > cfg.max_audio_duration_diff_s:
                problems.append(f"audio duration differs by {audio_diff * 1000:.0f} ms")
            in_off = in_span[0] - in_v0
            out_off = out_span[0] - out_abs[0]
            if abs(in_off - out_off) > max(cfg.max_audio_duration_diff_s, frame_dt):
                problems.append(
                    f"audio/video offset changed from {in_off * 1000:.0f} ms to {out_off * 1000:.0f} ms"
                )

    return VerificationReport(
        ok=not problems,
        input_frames=clip.frame_count,
        output_frames=len(out_t),
        input_size=in_size,
        output_size=out_size,
        input_duration_s=round(in_dur, 4),
        output_duration_s=round(out_dur, 4),
        pts_max_abs_diff_s=round(pts_diff, 6),
        input_audio_streams=len(clip.audio),
        output_audio_streams=len(a_out),
        audio_duration_diff_s=None if audio_diff is None else round(audio_diff, 4),
        problems=problems,
    )


def assert_verified(report: VerificationReport) -> None:
    if not report.ok:
        raise VerificationError(report)
