"""Frame decoding with PyAV.

We decode with PyAV rather than ``cv2.VideoCapture`` because PyAV exposes each
frame's presentation timestamp (PTS). Keeping the original PTS all the way to
the encoder is what guarantees the output has the same frame count, the same
timing and the same duration as the input, including variable-frame-rate clips.

All frames are returned in *display orientation*: if the container carries a
rotation flag (common on phone video), the pixels are rotated here so every
later stage sees the picture the way a viewer does.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


@dataclass(slots=True)
class DecodedFrame:
    index: int  # 0-based display order
    pts: int  # in the stream's time_base
    image: np.ndarray  # HxWx3 uint8, BGR, display orientation


def _open(path: str | Path, stream_index: int) -> tuple[av.container.InputContainer, av.video.stream.VideoStream]:
    container = av.open(str(path))
    stream = next(s for s in container.streams if s.index == stream_index)
    stream.thread_type = "AUTO"
    return container, stream


def _fix_pts(frame: av.VideoFrame, last: int | None, step: int) -> int:
    """Return a usable PTS: the frame's own, else its DTS, else last + typical step."""
    if frame.pts is not None:
        return int(frame.pts)
    if frame.dts is not None:
        return int(frame.dts)
    return (last or 0) + step


def iter_frame_pts(path: str | Path, stream_index: int) -> Iterator[int]:
    """Yield the PTS of every decodable frame, without converting pixels (fast)."""
    container, stream = _open(path, stream_index)
    last: int | None = None
    step = 1
    try:
        for frame in container.decode(stream):
            p = _fix_pts(frame, last, step)
            if last is not None and p > last:
                step = p - last
            last = p
            yield p
    finally:
        container.close()


def rotate_to_display(img: np.ndarray, rotation_cw: int) -> np.ndarray:
    """Rotate a coded frame clockwise by ``rotation_cw`` degrees."""
    k = {0: 0, 90: -1, 180: 2, 270: 1}.get(rotation_cw % 360, 0)
    return np.ascontiguousarray(np.rot90(img, k)) if k else img


def iter_frames(
    path: str | Path,
    stream_index: int,
    rotation_cw: int = 0,
    width: int | None = None,
) -> Iterator[DecodedFrame]:
    """Yield decoded frames in display order.

    Parameters
    ----------
    width:
        If given, frames are scaled (by libswscale, which is fast) so the
        *display* width equals ``width`` with aspect ratio preserved. Used for
        analysis passes; rendering always uses full resolution.
    """
    container, stream = _open(path, stream_index)
    cw, ch = stream.codec_context.width, stream.codec_context.height
    sw = sh = None
    if width:
        dw, dh = (ch, cw) if rotation_cw in (90, 270) else (cw, ch)
        scale = width / dw
        tw, th = max(2, round(dw * scale)), max(2, round(dh * scale))
        sw, sh = (th, tw) if rotation_cw in (90, 270) else (tw, th)  # back to coded orientation
    last: int | None = None
    step = 1
    try:
        for i, frame in enumerate(container.decode(stream)):
            p = _fix_pts(frame, last, step)
            if last is not None and p > last:
                step = p - last
            last = p
            if sw is not None:
                img = frame.to_ndarray(format="bgr24", width=sw, height=sh)
            else:
                img = frame.to_ndarray(format="bgr24")
            yield DecodedFrame(i, p, rotate_to_display(img, rotation_cw))
    finally:
        container.close()
