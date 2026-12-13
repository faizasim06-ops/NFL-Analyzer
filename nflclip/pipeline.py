"""Pipeline orchestrator: runs the stages in order, with caching and progress.

Milestone 1 stages: ingest (Stage 0), render (debug overlay), export (encode,
audio remux, verification, report). Later milestones slot their stages in
between ingest and render without changing this structure.

Failure policy
--------------
* An *analysis* stage that fails degrades gracefully: it logs the error, the
  affected feature is switched off, and the video is still produced.
* *Export* never degrades: if the output's frames, timing, resolution or audio
  don't match the input, the run fails loudly (``VerificationError``).
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nflclip import __version__
from nflclip.config import Mode, PipelineConfig, ThemeConfig, load_pipeline_config, load_theme_config
from nflclip.detect import DetectionOutput, run_detection
from nflclip.export.encode import EncodeError, VideoEncoder, mux_audio
from nflclip.export.verify import assert_verified, verify_output
from nflclip.field import (
    ALGO_VERSION,
    FRAME_COLUMNS,
    homography_at,
    mapped_only,
    mark_off_field,
    run_registration,
    to_field,
)
from nflclip.field.scrimmage import find_scrimmage
from nflclip.field.temporal import H_COLS
from nflclip.ingest import probe_clip, run_ingest, segments_from_boundaries
from nflclip.ingest.frames import iter_frames
from nflclip.models import (
    FieldResult,
    GraphicsMask,
    IngestResult,
    ScoreboardResult,
    SegmentType,
    TrackingResult,
    VerificationReport,
)
from nflclip.render.compose import Layout
from nflclip.render.debug import DebugOverlay
from nflclip.render.field import FieldOverlay
from nflclip.render.markers import MarkerOverlay
from nflclip.render.style import Style
from nflclip.scoreboard import read_scoreboard
from nflclip.track.postprocess import POINT_COLUMNS
from nflclip.track.run import run_tracking
from nflclip.utils.cache import StageCache
from nflclip.utils.device import detect_device
from nflclip.utils.hashing import file_sha256

log = logging.getLogger(__name__)

#: progress(stage, done, total)
StageProgress = Callable[[str, int, int], None]

STAGES = ("ingest", "detect", "field", "render")


@dataclass
class AnalyzeOptions:
    mode: Mode = "fast"
    device: str | None = None
    cache_dir: Path = Path(".cache")
    use_cache: bool = True
    elements: dict[str, bool] = field(default_factory=dict)  # overrides theme.yaml toggles
    pipeline_config: Path | None = None
    theme_config: Path | None = None


@dataclass
class AnalyzeResult:
    video: Path
    report: Path
    verification: VerificationReport
    ingest: IngestResult
    tracking: TrackingResult
    field: FieldResult
    seconds: float
    scoreboard: ScoreboardResult | None = None


def report_path_for(output: Path) -> Path:
    return output.with_name(output.stem + "_report.json")


def _ingest_with_fallback(
    path: Path, cfg: PipelineConfig, cache: StageCache, progress: StageProgress | None
) -> IngestResult:
    key = cfg.fingerprint("ingest")
    cached = cache.load_model("ingest", key, IngestResult)
    if cached is not None:
        log.info("Ingest: using cache")
        if progress:
            progress("ingest", 1, 1)
        return cached
    try:
        result = run_ingest(str(path), cfg, (lambda d, t: progress("ingest", d, t)) if progress else None)
    except EncodeError:
        raise
    except Exception:
        # Analysis failed: keep going with one unclassified segment so the
        # user still gets the full video back, with an honest status tag.
        log.exception("Ingest analysis failed; continuing with a single unclassified segment")
        clip = probe_clip(path)
        result = IngestResult(
            clip=clip,
            segments=segments_from_boundaries(clip, []),
            graphics=GraphicsMask(width=clip.video.display_width, height=clip.video.display_height),
        )
    cache.save_model("ingest", key, result)
    return result


def _detect_and_track(
    ingest: IngestResult, cfg: PipelineConfig, mode: Mode, device: str, cache: StageCache,
    progress: StageProgress | None,
) -> tuple[pd.DataFrame, TrackingResult, DetectionOutput | None, str]:
    """Stages 1-3 with caching. On failure, returns no tracks (the video is still produced).

    Also returns the detection output (for field registration) and the cache key.
    """
    from nflclip import __version__ as v  # noqa: PLC0415

    dkey = f"{mode}-{cfg.fingerprint('ingest', 'detect', 'referee', 'teams', 'track')}-{v}"
    dets, motion = cache.load_frame("detections", dkey), cache.load_frame("motion", dkey)
    meta = cache.load_model("detect_meta", dkey, TrackingResult)
    try:
        if dets is None or motion is None or meta is None:
            det_progress = (lambda d, t: progress("detect", d, t)) if progress else None
            out = run_detection(ingest, cfg, mode, device, det_progress)
            cache.save_frame("detections", dkey, out.detections)
            cache.save_frame("motion", dkey, out.motion)
            cache.save_model("detect_meta", dkey, TrackingResult(detector=out.detector, detect_stride=out.stride))
        else:
            log.info("Detection: using cache")
            out = DetectionOutput(dets, motion, meta.detector, meta.detect_stride)
            if progress:
                progress("detect", 1, 1)
        points = cache.load_frame("track_points", dkey)
        tracking = cache.load_model("tracking", dkey, TrackingResult)
        if points is None or tracking is None:
            points, tracking = run_tracking(ingest, out, cfg)
            cache.save_frame("track_points", dkey, points)
            cache.save_model("tracking", dkey, tracking)
        return points, tracking, out, dkey
    except ImportError as exc:
        log.error("Detection unavailable (%s). Install the ML extras: make setup-ml", exc)
    except Exception:
        log.exception("Detection/tracking failed; continuing without tracks")
    return pd.DataFrame(columns=POINT_COLUMNS), TrackingResult(detector="unavailable", detect_stride=1), None, dkey


def _register_field(
    ingest: IngestResult, det: DetectionOutput | None, points: pd.DataFrame, tracking: TrackingResult,
    cfg: PipelineConfig, dkey: str, cache: StageCache, progress: StageProgress | None,
) -> tuple[pd.DataFrame, FieldResult, pd.DataFrame]:
    """Stage 4 with caching: per-frame homographies, segment summaries (incl. line of scrimmage),
    and the track points with field coordinates. On failure: everything stays in screen space."""
    empty = (pd.DataFrame(columns=FRAME_COLUMNS), FieldResult(length_yd=cfg.field.length, width_yd=cfg.field.width))
    if det is None:
        return *empty, to_field(points, empty[0])
    fkey = f"{dkey}-{cfg.fingerprint('field')}-v{ALGO_VERSION}"
    try:
        frames = cache.load_frame("field_frames", fkey)
        result = cache.load_model("field", fkey, FieldResult)
        if frames is None or result is None:
            out = run_registration(ingest, det.detections, det.motion, cfg,
                                   (lambda d, t: progress("field", d, t)) if progress else None)
            frames, result = out.frames, out.result
            cache.save_frame("field_frames", fkey, frames)
            cache.save_model("field", fkey, result)
        elif progress:
            progress("field", 1, 1)
        pts = to_field(points, mapped_only(frames))
        n_off = mark_off_field(pts, tracking, cfg.field)
        if n_off:
            log.info("%d tracks are outside the sidelines (off_field)", n_off)
        find_scrimmage(result, pts, tracking, ingest, cfg)
        return frames, result, pts
    except Exception:
        log.exception("Field registration failed; continuing in screen space")
        return *empty, to_field(points, empty[0])


def _read_scoreboard(ingest: IngestResult, cfg: PipelineConfig, cache: StageCache) -> ScoreboardResult:
    """Score bug OCR per game segment, cached. Failure only loses the scoreboard."""
    key = cfg.fingerprint("ingest", "scoreboard")
    try:
        res = cache.load_model("scoreboard", key, ScoreboardResult)
        if res is None:
            res = ScoreboardResult(reads=read_scoreboard(ingest, cfg.scoreboard))
            cache.save_model("scoreboard", key, res)
        return res
    except Exception:
        log.exception("Scoreboard reading failed; continuing without it")
        return ScoreboardResult()


def analyze(
    input_path: str | Path,
    output_path: str | Path,
    options: AnalyzeOptions | None = None,
    progress: StageProgress | None = None,
) -> AnalyzeResult:
    """Run the full pipeline on one clip. See module docstring for the failure policy."""
    t0 = time.perf_counter()
    opts = options or AnalyzeOptions()
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_pipeline_config(opts.pipeline_config)
    theme: ThemeConfig = load_theme_config(opts.theme_config)
    elements = {**theme.elements, **opts.elements}
    device = detect_device(opts.device)
    log.info("nflclip %s, mode=%s, device=%s", __version__, opts.mode, device)

    cache = StageCache(opts.cache_dir, file_sha256(input_path), enabled=opts.use_cache)

    # ---- Stage 0: ingest --------------------------------------------------
    ingest = _ingest_with_fallback(input_path, cfg, cache, progress)
    clip = ingest.clip

    # ---- Stages 1-3: detection, tracking, teams ------------------------------
    points, tracking, det, dkey = _detect_and_track(ingest, cfg, opts.mode, device, cache, progress)

    # ---- Stage 4: field registration, line of scrimmage ------------------------
    field_frames, field, points = _register_field(ingest, det, points, tracking, cfg, dkey, cache, progress)
    scoreboard = _read_scoreboard(ingest, cfg, cache)

    # ---- Render + encode ----------------------------------------------------
    W, H = clip.video.display_width, clip.video.display_height
    style = Style(theme, W, H)
    homs = homography_at(mapped_only(field_frames))
    layout = Layout(style, ingest.graphics.boxes)
    overlay = DebugOverlay(style, ingest, elements, layout, set(homs))
    markers = MarkerOverlay(style, points, tracking, elements, homs)
    field_overlay = FieldOverlay(style, field_frames, field, points, tracking, elements, layout,
                                 [s.index for s in ingest.segments for _ in range(s.n_frames)],
                                 {s.index for s in ingest.segments if s.seg_type == SegmentType.WIDE_GAME})
    with tempfile.TemporaryDirectory(prefix="nflclip_") as tmp:
        video_only = Path(tmp) / "video.mp4"
        n_written = 0
        with VideoEncoder(video_only, W, H, clip.video.time_base, clip.video.avg_frame_rate, cfg.export,
                          opts.mode) as enc:
            for f in iter_frames(clip.path, clip.video.index, clip.video.rotation_deg):
                if f.index >= clip.frame_count or f.pts != clip.frame_pts[f.index]:
                    raise EncodeError(
                        f"Decode mismatch at frame {f.index}: the clip decodes differently on a second pass"
                    )
                img = f.image.copy() if not f.image.flags.writeable else f.image
                field_overlay.render(img, f.index)
                markers.render(img, f.index)
                overlay.render(img, f.index)
                enc.write(img, f.pts)
                n_written += 1
                if progress:
                    progress("render", n_written, clip.frame_count)
        if n_written != clip.frame_count:
            raise EncodeError(f"Rendered {n_written} frames, expected {clip.frame_count}")
        mux_audio(video_only, clip, output_path, cfg.export)

    # ---- Verify + report ------------------------------------------------------
    verification = verify_output(clip, output_path, cfg.export)
    report_path = report_path_for(output_path)
    report = {
        "tool": "nflclip",
        "version": __version__,
        "mode": opts.mode,
        "device": device,
        "input": json.loads(clip.model_dump_json(exclude={"frame_pts"})),
        "frame_times_s": [round(t, 6) for t in clip.frame_times_s],
        "segments": [json.loads(s.model_dump_json()) for s in ingest.segments],
        "graphics_mask": json.loads(ingest.graphics.model_dump_json()),
        "tracking": json.loads(tracking.model_dump_json()),
        "field": json.loads(field.model_dump_json()),
        "scoreboard": json.loads(scoreboard.model_dump_json())["reads"],
        "field_frames": _field_frames_for_report(mapped_only(field_frames)),
        "track_points": _points_for_report(points),
        "verification": json.loads(verification.model_dump_json()),
    }
    report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    assert_verified(verification)  # fail loudly, after writing the report for debugging

    return AnalyzeResult(output_path, report_path, verification, ingest, tracking, field,
                         time.perf_counter() - t0, scoreboard)


def _field_frames_for_report(frames: pd.DataFrame) -> dict:
    """Per registered frame: quality and the 3x3 homography (pixels -> yards, row-major)."""
    cols = ["frame", "quality", "fresh_fit", "h_pixels_to_yards"]
    mats = frames[H_COLS].to_numpy(float) if not frames.empty else np.zeros((0, 9))
    rows = [[int(f), round(float(q), 3), bool(fr), [round(float(v), 9) for v in m]]
            for f, q, fr, m in zip(frames.frame, frames.quality, frames.fresh, mats, strict=True)]
    return {"columns": cols, "rows": rows}


def _points_for_report(points: pd.DataFrame) -> dict[str, dict]:
    """Per track: per-frame pixel positions, and field yards on registered frames (else null)."""
    out: dict[str, dict] = {}
    if points.empty:
        return out
    has_field = "field_x" in points
    for tid, g in points.groupby("track_id"):
        g = g.sort_values("frame")
        rows = []
        for r in g.itertuples():
            fx = getattr(r, "field_x", np.nan) if has_field else np.nan
            fy = getattr(r, "field_y", np.nan) if has_field else np.nan
            rows.append([int(r.frame), round(r.x1, 1), round(r.y1, 1), round(r.x2, 1), round(r.y2, 1),
                         round(r.foot_x, 1), round(r.foot_y, 1), round(r.conf, 3), bool(r.detected),
                         None if not np.isfinite(fx) else round(float(fx), 2),
                         None if not np.isfinite(fy) else round(float(fy), 2)])
        out[str(int(tid))] = {
            "columns": ["frame", "x1", "y1", "x2", "y2", "foot_x", "foot_y", "conf", "detected",
                        "field_x_yd", "field_y_yd"],
            "space": "pixels; field_x/y in yards (x relative per segment, see field.segments) or null",
            "rows": rows,
        }
    return out
