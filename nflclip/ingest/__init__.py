"""Stage 0: ingest and clip analysis.

``run_ingest`` probes the clip, decodes it once at low resolution, finds camera
cuts, classifies each segment, scores slow motion and replays, and builds the
static broadcast-graphics mask.
"""

from __future__ import annotations

import logging

import numpy as np

from nflclip.config import PipelineConfig
from nflclip.ingest.classify import classify_segments
from nflclip.ingest.features import ProgressFn, compute_frame_features
from nflclip.ingest.graphics import build_graphics_mask
from nflclip.ingest.probe import probe_clip
from nflclip.ingest.shots import detect_boundaries
from nflclip.models import ClipInfo, IngestResult, Segment

log = logging.getLogger(__name__)

__all__ = ["run_ingest", "probe_clip", "segments_from_boundaries"]


def segments_from_boundaries(clip: ClipInfo, starts: list[tuple[int, str]]) -> list[Segment]:
    """Build contiguous segments covering every frame from ``(start_frame, kind)`` pairs."""
    times = clip.frame_times_s
    n = clip.frame_count
    last_dt = (times[-1] - times[-2]) if n > 1 else 1.0 / clip.nominal_fps
    edges = [(0, "start"), *starts]
    segs: list[Segment] = []
    for i, (s, kind) in enumerate(edges):
        e = edges[i + 1][0] if i + 1 < len(edges) else n
        segs.append(
            Segment(
                index=i, start_frame=s, end_frame=e, start_s=times[s],
                end_s=times[e] if e < n else times[-1] + last_dt, cut_in=kind,
            )
        )
    return segs


def run_ingest(path: str, cfg: PipelineConfig, progress: ProgressFn | None = None) -> IngestResult:
    clip = probe_clip(path)
    df, hists, samples = compute_frame_features(
        clip, cfg.ingest.analysis_width, cfg.ingest.shots, cfg.ingest.classify,
        cfg.ingest.graphics_mask, progress,
    )
    bounds = detect_boundaries(df["cut_score"].to_numpy(), hists, clip.frame_times_s[: len(df)], cfg.ingest.shots)
    segments = segments_from_boundaries(clip, [(b.frame, b.kind) for b in bounds])
    classify_segments(segments, df, cfg.ingest.classify, cfg.ingest.slowmo, cfg.ingest.replay)
    graphics = build_graphics_mask(
        samples, segments, clip.video.display_width, clip.video.display_height, cfg.ingest.graphics_mask
    )
    for s in segments:
        log.info(
            "Segment %d: frames %d-%d (%.2f-%.2fs) %s conf %.2f%s slowmo %.2f",
            s.index, s.start_frame, s.end_frame - 1, s.start_s, s.end_s, s.seg_type.value,
            s.type_confidence, " REPLAY" if s.is_replay else "", s.slowmo_score,
        )
    return IngestResult(
        clip=clip, segments=segments, graphics=graphics,
        shot_scores=[round(float(x), 4) for x in np.nan_to_num(df["cut_score"].to_numpy())],
    )
