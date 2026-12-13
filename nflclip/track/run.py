"""Stage 2 (tracking) and the Stage 3 hand-off (teams), per segment."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nflclip.config import PipelineConfig
from nflclip.detect import DetectionOutput, tracking_segments
from nflclip.models import IngestResult, TrackingResult
from nflclip.teams import assign_teams
from nflclip.track.postprocess import (
    POINT_COLUMNS,
    densify_and_smooth,
    drop_short,
    reference_transforms,
    stitch_tracks,
)
from nflclip.track.tracker import track_segment

log = logging.getLogger(__name__)


def run_tracking(
    ingest: IngestResult, det: DetectionOutput, cfg: PipelineConfig,
) -> tuple[pd.DataFrame, TrackingResult]:
    clip = ingest.clip
    times = clip.frame_times_s
    fps = clip.nominal_fps
    result = TrackingResult(detector=det.detector, detect_stride=det.stride)
    all_points = []
    next_id = 1
    for seg in tracking_segments(ingest):
        d = det.detections
        sd = d[(d.segment == seg.index) & d.on_field.astype(bool)]
        sm = det.motion[(det.motion.frame >= seg.start_frame) & (det.motion.frame < seg.end_frame)]
        if sd.empty:
            continue
        tracked = track_segment(sd, sm, fps, det.stride, cfg.track, next_id)
        if tracked.empty:
            continue
        ref = reference_transforms(det.motion, seg.start_frame, seg.end_frame)
        tracked = stitch_tracks(tracked, ref, times, cfg.track)
        pts = densify_and_smooth(tracked, ref, times, fps, cfg.track)
        pts = drop_short(pts, times, cfg.track.min_track_s)
        pts["segment"] = seg.index
        summaries, seg_info = assign_teams(seg.index, tracked[tracked.track_id.isin(pts.track_id)], pts, cfg,
                                           det.stride)
        inl = sm.inliers[sm.inliers >= 0]
        seg_info.camera_motion_confidence = round(
            float((inl >= cfg.track.camera_motion.min_inliers).mean()) if len(inl) else 1.0, 3)
        result.segments.append(seg_info)
        result.tracks.extend(summaries)
        all_points.append(pts)
        next_id = int(tracked.track_id.max()) + 1
        log.info("Segment %d: %d tracks kept (%d raw detections tracked)", seg.index, pts.track_id.nunique(),
                 len(tracked))
    points = pd.concat(all_points, ignore_index=True) if all_points else pd.DataFrame(columns=POINT_COLUMNS)
    points["detected"] = points["detected"].astype(bool)
    for c in ("segment", "track_id", "frame"):
        points[c] = points[c].astype(np.int64)
    return points, result
