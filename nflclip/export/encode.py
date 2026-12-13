"""Video encoding with exact timestamps, and audio remuxing with ffmpeg.

Encoding happens in two steps:

1. ``VideoEncoder`` writes the rendered frames to a temporary, video-only MP4
   with PyAV (libx264). Every output frame gets **the same PTS, in the same
   time base,** as the input frame it was rendered from. That is what keeps
   the frame count, frame timing and duration identical, including for
   variable-frame-rate input. Nothing is ever resampled to a new frame rate.
2. ``mux_audio`` uses the ffmpeg command line to copy every original audio
   stream into the final file next to the new video, with ``-copyts`` so the
   original audio/video offset is kept. Audio is stream-copied (bit-exact)
   whenever the codec is allowed in MP4, and re-encoded to AAC otherwise.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from nflclip.config import ExportCfg, Mode
from nflclip.models import ClipInfo

log = logging.getLogger(__name__)


class EncodeError(RuntimeError):
    pass


class VideoEncoder:
    """Write BGR frames with explicit PTS to a video-only H.264 MP4."""

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        time_base: Fraction,
        avg_rate: Fraction,
        cfg: ExportCfg,
        mode: Mode = "quality",
    ) -> None:
        self.path = Path(path)
        self.width, self.height = width, height
        self.time_base = time_base
        pix_fmt = cfg.pix_fmt
        if pix_fmt == "yuv420p" and (width % 2 or height % 2):
            # 4:2:0 needs even dimensions. Padding or cropping would change the
            # resolution, which is not allowed, so use 4:4:4 instead.
            log.warning("Odd frame size %dx%d: encoding yuv444p to keep exact resolution", width, height)
            pix_fmt = "yuv444p"
        self.container = av.open(str(self.path), mode="w", format="mp4")
        rate = avg_rate if avg_rate and avg_rate > 0 else Fraction(30)
        # Ample time-base precision for the muxer; PTS are rescaled exactly from the input's.
        self.stream = self.container.add_stream(cfg.video_codec, rate=rate.limit_denominator(100000))
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = pix_fmt
        self.stream.time_base = time_base
        self.stream.codec_context.time_base = time_base
        crf = cfg.crf_fast if mode == "fast" else cfg.crf_quality
        preset = cfg.preset_fast if mode == "fast" else cfg.preset_quality
        self.stream.options = {"crf": str(crf), "preset": preset}
        self.frames_written = 0
        self._last_pts: int | None = None

    def write(self, image_bgr: np.ndarray, pts: int) -> None:
        if image_bgr.shape[:2] != (self.height, self.width):
            raise EncodeError(
                f"Frame size {image_bgr.shape[1]}x{image_bgr.shape[0]} != output {self.width}x{self.height}"
            )
        if self._last_pts is not None and pts <= self._last_pts:
            raise EncodeError(f"Non-increasing PTS {pts} after {self._last_pts}")
        frame = av.VideoFrame.from_ndarray(image_bgr, format="bgr24")
        frame.pts = pts
        frame.time_base = self.time_base
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self._last_pts = pts
        self.frames_written += 1

    def close(self) -> None:
        for packet in self.stream.encode(None):
            self.container.mux(packet)
        self.container.close()

    def __enter__(self) -> VideoEncoder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def mux_audio(video_only: Path, clip: ClipInfo, out_path: Path, cfg: ExportCfg) -> None:
    """Combine the new video with every original audio stream into ``out_path``."""
    if not clip.audio:
        shutil.move(str(video_only), out_path)
        return
    cmd = ["ffmpeg", "-y", "-v", "error", "-copyts", "-i", str(video_only), "-i", clip.path, "-map", "0:v:0"]
    for i, a in enumerate(clip.audio):
        cmd += ["-map", f"1:{a.index}"]
        if a.codec in cfg.mp4_copy_audio_codecs:
            cmd += [f"-c:a:{i}", "copy"]
        else:
            log.info("Audio stream %d (%s) is not MP4-compatible; re-encoding to %s",
                     a.index, a.codec, cfg.fallback_audio_codec)
            cmd += [f"-c:a:{i}", cfg.fallback_audio_codec, f"-b:a:{i}", cfg.fallback_audio_bitrate]
    cmd += ["-c:v", "copy", "-map_metadata", "1", "-movflags", "+faststart", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise EncodeError(f"ffmpeg audio mux failed: {proc.stderr.strip()}")
