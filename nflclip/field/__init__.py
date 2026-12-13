"""Stage 4: field registration (pixels to yards).

For every game-view segment that supports field mapping:

1. **Keyframes** (every ``temporal.keyframe_every_s``): find yard lines, hash
   marks and rows of 1-yard marks with players and broadcast graphics masked
   out (``lines.py``), and fit a homography with a quality score (``register.py``).
2. **Every frame**: carry the keyframe fits through the segment with the camera
   motion from Stage 2, put them in one consistent field frame, smooth them and
   drop outliers (``temporal.py``).
3. Frames whose quality is below ``quality.threshold`` stay in screen space;
   the overlay says so and distance-based metrics are disabled there.

The line of scrimmage and direction of play are derived afterwards from the
mapped player positions (``scrimmage.py``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from nflclip.config import FieldCfg, PipelineConfig
from nflclip.detect.field_region import field_hull
from nflclip.field.lines import extract_features
from nflclip.field.register import fit_frame
from nflclip.field.temporal import H_COLS, project, smooth_segment
from nflclip.ingest.frames import iter_frames
from nflclip.models import (
    Capability,
    FieldResult,
    FieldSegment,
    FieldStatus,
    IngestResult,
    TrackingResult,
    TrackRole,
)
from nflclip.track.postprocess import reference_transforms

log = logging.getLogger(__name__)

KEY_COLUMNS = ["frame", "segment", "quality", "rms_yd", "n_points", "n_rows", "n_yard_lines", *H_COLS]
# Bump when the registration algorithm changes, so cached homographies are recomputed.
ALGO_VERSION = "8"

FRAME_COLUMNS = ["frame", "segment", "quality", "fresh", "estimated", *H_COLS]


@dataclass
class FieldOutput:
    # per frame: segment, quality, fresh, estimated, h00..h22 (full-res pixels -> yards). Rows with
    # estimated=True are carried by camera motion past the hold limit: only the mini-map uses them.
    frames: pd.DataFrame
    keys: pd.DataFrame     # per keyframe: raw fit diagnostics
    result: FieldResult


def _estimate_gaps(sm: pd.DataFrame, ref: dict[int, np.ndarray], fs: np.ndarray) -> pd.DataFrame:
    """Rough homographies for a segment's unmapped frames: the nearest mapped frame's field
    transform carried by camera motion. Good enough to keep the mini-map on screen (shown as
    estimated); never used for markers, distances or metrics."""
    mapped = sm.frame.to_numpy(int)
    missing = np.setdiff1d(fs, mapped)
    if len(missing) == 0:
        return pd.DataFrame(columns=FRAME_COLUMNS)
    mats = sm[H_COLS].to_numpy(float).reshape(-1, 3, 3)
    eye = np.eye(3)
    rows = []
    for f in missing:
        k = int(np.argmin(np.abs(mapped - f)))
        G = mats[k] @ np.linalg.inv(ref.get(int(mapped[k]), eye))
        Hf = G @ ref.get(int(f), eye)
        Hf = Hf / Hf[2, 2]
        rows.append([int(f), int(sm.segment.iloc[0]), 0.0, False, True, *Hf.reshape(-1).tolist()])
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def mapped_only(frames: pd.DataFrame) -> pd.DataFrame:
    """Frames with a real registration (drops mini-map-only estimates)."""
    if frames.empty or "estimated" not in frames:
        return frames
    return frames[~frames.estimated.astype(bool)].reset_index(drop=True)


def mapping_segments(ingest: IngestResult) -> list:
    return [s for s in ingest.segments if Capability.FIELD_MAPPING in s.capabilities]


def _allowed_mask(img_small: np.ndarray, boxes: np.ndarray, gfx: np.ndarray, scale: float,
                  cfg: PipelineConfig) -> np.ndarray:
    """Where painted lines may be looked for: the grass hull, minus players and graphics."""
    fc = cfg.field
    h, w = img_small.shape[:2]
    hull_w = cfg.ingest.analysis_width
    tiny = cv2.resize(img_small, (hull_w, max(2, round(h * hull_w / w))), interpolation=cv2.INTER_AREA)
    hull = field_hull(tiny, cfg.ingest.classify, cfg.detect.field_close_frac)
    m = np.zeros((h, w), np.uint8)
    if hull is None:
        return m
    cv2.fillPoly(m, [(hull * (w / hull_w)).astype(np.int32)], 255)
    for x1, y1, x2, y2 in boxes:
        pad = fc.person_pad_frac * (y2 - y1)
        cv2.rectangle(m, (int((x1 - pad) * scale), int((y1 - pad) * scale)),
                      (int((x2 + pad) * scale), int((y2 + pad) * scale)), 0, -1)
    for x1, y1, x2, y2 in gfx:
        cv2.rectangle(m, (int(x1 * scale), int(y1 * scale)), (int(x2 * scale), int(y2 * scale)), 0, -1)
    return m


def run_registration(
    ingest: IngestResult, detections: pd.DataFrame, motion: pd.DataFrame, cfg: PipelineConfig,
    progress: Callable[[int, int], None] | None = None,
) -> FieldOutput:
    clip = ingest.clip
    fc = cfg.field
    result = FieldResult(length_yd=fc.length, width_yd=fc.width)
    segs = mapping_segments(ingest)
    if not segs:
        return FieldOutput(pd.DataFrame(columns=FRAME_COLUMNS), pd.DataFrame(columns=KEY_COLUMNS), result)

    W, H = clip.video.display_width, clip.video.display_height
    scale = fc.analysis_width / W
    aw, ah = fc.analysis_width, max(2, round(H * scale))
    S = np.diag([scale, scale, 1.0])
    gfx = np.array([[b.x, b.y, b.x + b.w, b.y + b.h] for b in ingest.graphics.boxes], float).reshape(-1, 4)
    step = max(1, round(fc.temporal.keyframe_every_s * clip.nominal_fps))
    key_frames: dict[int, int] = {}
    for s in segs:
        for f in range(s.start_frame, s.end_frame, step):
            key_frames[f] = s.index
    det_frames = np.sort(detections.frame.unique()) if not detections.empty else np.array([], int)
    by_frame = {int(f): g for f, g in detections.groupby("frame")} if not detections.empty else {}

    keys = []
    done, total = 0, len(key_frames)
    for fr in iter_frames(clip.path, clip.video.index, clip.video.rotation_deg):
        seg = key_frames.get(fr.index)
        if seg is None:
            continue
        boxes = np.zeros((0, 4))
        if len(det_frames):
            near = int(det_frames[np.argmin(np.abs(det_frames - fr.index))])
            g = by_frame.get(near)
            if g is not None and abs(near - fr.index) <= 3:
                boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        small = cv2.resize(fr.image, (aw, ah), interpolation=cv2.INTER_AREA)
        allowed = _allowed_mask(small, boxes, gfx, scale, cfg)
        feats = extract_features(small, allowed, fc, seed=fr.index)
        feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]) * scale
        fit = fit_frame(feats, fc, feet)
        if fit is not None:
            Hf = fit.H @ S  # full-resolution pixels -> yards
            keys.append([fr.index, seg, fit.quality, fit.rms_yd, fit.n_points, fit.n_rows, fit.n_yard_lines,
                         *(Hf / Hf[2, 2]).reshape(-1).tolist()])
        else:
            keys.append([fr.index, seg, 0.0, np.nan, 0, len(feats.rows), len(feats.yard_lines), *[np.nan] * 9])
        done += 1
        if progress:
            progress(done, total)
    keys_df = pd.DataFrame(keys, columns=KEY_COLUMNS)

    times = clip.frame_times_s
    probe = np.array([[x * W, y * H] for x in np.linspace(0.15, 0.85, 5) for y in np.linspace(0.4, 0.9, 4)])
    frames_out = []
    for s in segs:
        k = keys_df[keys_df.segment == s.index]
        ref = reference_transforms(motion, s.start_frame, s.end_frame)
        fs = np.arange(s.start_frame, s.end_frame)
        sm = smooth_segment(k, ref, fs, times, probe, fc)
        info = FieldSegment(segment=s.index, keyframes=len(k),
                            good_keyframes=int((k.quality >= fc.quality.threshold).sum()))
        good_rms = k.rms_yd[k.quality >= fc.quality.threshold]
        info.median_rms_yd = round(float(good_rms.median()), 3) if len(good_rms) else None
        if not sm.empty:
            sm = sm[sm.quality >= fc.quality.threshold]
        if not sm.empty:
            sm.insert(1, "segment", s.index)
            sm["estimated"] = False
            frames_out.append(sm)
            est = _estimate_gaps(sm, ref, fs)
            if not est.empty:
                frames_out.append(est)
            info.mapped_fraction = round(len(sm) / len(fs), 3)
            info.mean_quality = round(float(sm.quality.mean()), 3)
            info.status = FieldStatus.MAPPED if info.mapped_fraction >= fc.mapped_fraction else FieldStatus.PARTIAL
        else:
            info.note = "field markings not found or inconsistent"
        result.segments.append(info)
        log.info("Field segment %d: %s, %.0f%% of frames, quality %.2f, %d/%d keyframes", s.index, info.status,
                 100 * info.mapped_fraction, info.mean_quality, info.good_keyframes, info.keyframes)
    frames_df = pd.concat(frames_out, ignore_index=True) if frames_out else pd.DataFrame(columns=FRAME_COLUMNS)
    frames_df = frames_df.sort_values("frame", ignore_index=True)
    return FieldOutput(frames_df[FRAME_COLUMNS], keys_df, result)


def homography_at(frames: pd.DataFrame) -> dict[int, np.ndarray]:
    """frame -> 3x3 pixels-to-yards homography, for mapped frames."""
    if frames.empty:
        return {}
    mats = frames[H_COLS].to_numpy(float).reshape(-1, 3, 3)
    return {int(f): m for f, m in zip(frames.frame, mats, strict=True)}


def to_field(points: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Add field_x / field_y (yards) to track points on mapped frames (NaN elsewhere)."""
    pts = points.copy()
    pts["field_x"] = np.nan
    pts["field_y"] = np.nan
    if pts.empty or frames.empty:
        return pts
    hs = homography_at(frames)
    for f, idx in pts.groupby("frame").groups.items():
        h = hs.get(int(f))
        if h is None:
            continue
        xy = project(h, pts.loc[idx, ["foot_x", "foot_y"]].to_numpy(float))
        pts.loc[idx, "field_x"] = xy[:, 0]
        pts.loc[idx, "field_y"] = xy[:, 1]
    return pts


def mark_off_field(pts: pd.DataFrame, tracking: TrackingResult, cfg: FieldCfg) -> int:
    """Give tracks whose mapped feet are mostly outside the sidelines the off_field role.

    Returns how many tracks were changed. Tracks without enough mapped samples keep
    their role, because screen space can't tell the sideline from the field.
    """
    oc = cfg.off_field
    if pts.empty or "field_y" not in pts:
        return 0
    m = pts.dropna(subset=["field_y"])
    if m.empty:
        return 0
    out = (m.field_y < -oc.margin_yd) | (m.field_y > cfg.width + oc.margin_yd)
    g = out.groupby(m.track_id).agg(["size", "mean"])
    off = set(g.index[(g["size"] >= oc.min_points) & (g["mean"] >= oc.min_fraction)].astype(int))
    n = 0
    for t in tracking.tracks:
        if t.track_id in off and t.role != TrackRole.OFF_FIELD:
            t.role = TrackRole.OFF_FIELD
            n += 1
    return n
