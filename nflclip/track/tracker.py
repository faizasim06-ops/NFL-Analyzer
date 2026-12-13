"""Multi-object tracking with BoT-SORT and pre-computed camera motion.

We use the BoT-SORT implementation that ships with Ultralytics (Kalman filter,
two-stage high/low confidence association, camera-motion compensation) but
feed it *our* camera-motion estimate, which ignores player boxes and is shared
with the smoothing step. The tracker runs once per segment, so IDs never
survive a camera cut.

The tracker reports which input detection each track matched (``idx``), so the
stored boxes are the detector's measurements, not Kalman predictions.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from nflclip.config import TrackCfg
from nflclip.track.camera_motion import to3x3


class _Boxes:
    """Minimal stand-in for Ultralytics ``Boxes`` (numpy, boolean-indexable)."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = np.zeros(len(conf), np.float32)

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> _Boxes:
        return _Boxes(self.xyxy[mask], self.conf[mask])


class _PrecomputedGMC:
    """Replaces BoT-SORT's own motion estimator with transforms we already computed."""

    method = "precomputed"

    def __init__(self) -> None:
        self.warp = np.eye(2, 3)

    def apply(self, *_args: object, **_kw: object) -> np.ndarray:
        return self.warp

    def reset_params(self) -> None:
        self.warp = np.eye(2, 3)


def _compose(motion_by_frame: dict[int, np.ndarray], a: int, b: int) -> np.ndarray:
    """2x3 transform from frame ``a`` to frame ``b`` (b > a) by chaining per-frame motions."""
    h = np.eye(3)
    for f in range(a + 1, b + 1):
        m = motion_by_frame.get(f)
        if m is not None:
            h = to3x3(m) @ h
    return h[:2]


def track_segment(
    dets: pd.DataFrame, motion: pd.DataFrame, fps: float, stride: int, cfg: TrackCfg, id_offset: int,
) -> pd.DataFrame:
    """Track one segment's on-field detections.

    Returns the detections table with an added ``track_id`` column (unique in
    the clip, starting at ``id_offset``); unmatched detections are dropped.
    """
    from ultralytics.trackers.bot_sort import BOTSORT  # noqa: PLC0415

    eff_fps = max(1.0, fps / stride)
    args = SimpleNamespace(
        tracker_type="botsort", track_high_thresh=cfg.track_high_thresh, track_low_thresh=cfg.track_low_thresh,
        new_track_thresh=cfg.new_track_thresh, track_buffer=max(1, int(round(cfg.lost_buffer_s * eff_fps))),
        match_thresh=cfg.match_thresh, fuse_score=True, gmc_method="none", proximity_thresh=0.5,
        appearance_thresh=0.8, with_reid=False, model="auto",
    )
    tracker = BOTSORT(args)  # track_buffer is already in (detected) frames
    gmc = _PrecomputedGMC()
    tracker.gmc = gmc

    mot = {int(r.frame): np.array([[r.m00, r.m01, r.m02], [r.m10, r.m11, r.m12]]) for r in motion.itertuples()}
    dummy = np.zeros((1, 1, 3), np.uint8)
    out = []
    prev_frame = None
    for frame, g in dets.groupby("frame", sort=True):
        frame = int(frame)
        gmc.warp = _compose(mot, prev_frame, frame) if prev_frame is not None else np.eye(2, 3)
        boxes = _Boxes(g[["x1", "y1", "x2", "y2"]].to_numpy(), g["conf"].to_numpy())
        res = tracker.update(boxes, dummy)
        prev_frame = frame
        if len(res) == 0:
            continue
        idx = res[:, 7].astype(int)
        tid = res[:, 4].astype(int)
        matched = g.iloc[idx].copy()
        matched["track_id"] = tid + id_offset
        out.append(matched)
    return pd.concat(out, ignore_index=True) if out else dets.iloc[0:0].assign(track_id=pd.Series(dtype=int))
