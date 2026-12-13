"""Stage 1: detection (people on the field), appearance features, camera motion.

One full-resolution decode pass over the segments that support tracking:

* every frame: camera motion relative to the previous frame;
* every ``stride``-th frame: person detection (batched), size and on-field
  filtering, and per-detection appearance features (torso colour histogram,
  jersey colour in Lab, striped-shirt referee score).

Segments without the TRACKING capability (crowd, graphics, replays...) are
skipped entirely, which is also where most of the time savings come from.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from nflclip.config import Mode, PipelineConfig
from nflclip.detect.appearance import (
    HIST_LEN,
    accent_colour,
    colour_hist,
    jersey_pixels,
    lab_median,
    referee_score,
    torso_crop,
)
from nflclip.detect.detector import PersonDetector, helmet_weights
from nflclip.detect.field_region import field_hull, on_field
from nflclip.detect.helmets import split_by_helmets
from nflclip.ingest.features import ProgressFn
from nflclip.ingest.frames import iter_frames
from nflclip.models import Capability, IngestResult, Segment
from nflclip.track.camera_motion import IDENTITY, estimate_motion

log = logging.getLogger(__name__)

DET_COLUMNS = [
    "frame", "segment", "x1", "y1", "x2", "y2", "conf", "on_field", "ref_score",
    "lab_l", "lab_a", "lab_b", "lab_ok", "acc_frac", "acc_a", "acc_b", *[f"h{i}" for i in range(HIST_LEN)],
]
MOTION_COLUMNS = ["frame", "m00", "m01", "m02", "m10", "m11", "m12", "inliers"]


@dataclass
class DetectionOutput:
    detections: pd.DataFrame
    motion: pd.DataFrame
    detector: str
    stride: int


def tracking_segments(ingest: IngestResult) -> list[Segment]:
    return [s for s in ingest.segments if Capability.TRACKING in s.capabilities]


def _features_for(img: np.ndarray, boxes: np.ndarray, cfg: PipelineConfig) -> list[list[float]]:
    cls, ref = cfg.ingest.classify, cfg.referee
    rows = []
    for x1, y1, x2, y2 in boxes[:, :4]:
        crop_team = torso_crop(img, (x1, y1, x2, y2), cfg.teams.torso_x, cfg.teams.torso_y)
        crop_ref = torso_crop(img, (x1, y1, x2, y2), ref.torso_x, ref.torso_y)
        r = referee_score(crop_ref, ref, cls) if crop_ref is not None else 0.0
        acc = (0.0, np.nan, np.nan)
        if crop_team is not None:
            hsv_px, lab_px, bgr_px = jersey_pixels(crop_team, cls)
            hist = colour_hist(hsv_px)
            lab = lab_median(bgr_px, cfg.teams.min_pixels)
            acc = accent_colour(lab_px, cfg.teams.accent_chroma_min)
        else:
            hist, lab = np.zeros(HIST_LEN, np.float32), None
        rows.append([r, *(lab or (np.nan, np.nan, np.nan)), lab is not None, *acc, *hist.tolist()])
    return rows


def in_graphics(boxes: np.ndarray, gfx: np.ndarray, overlap_max: float) -> np.ndarray:
    """True for boxes whose foot point lies in a graphics rectangle, or that a graphic mostly covers.

    The score bug and logos hide whatever is behind them; detections there are either the
    graphic itself or a player we cannot see, so they are dropped (spec: ignored).
    """
    fx = ((boxes[:, 0] + boxes[:, 2]) / 2)[:, None]
    fy = boxes[:, 3][:, None]
    foot_in = (fx >= gfx[:, 0]) & (fx <= gfx[:, 2]) & (fy >= gfx[:, 1]) & (fy <= gfx[:, 3])
    iw = np.clip(np.minimum(boxes[:, None, 2], gfx[:, 2]) - np.maximum(boxes[:, None, 0], gfx[:, 0]), 0, None)
    ih = np.clip(np.minimum(boxes[:, None, 3], gfx[:, 3]) - np.maximum(boxes[:, None, 1], gfx[:, 1]), 0, None)
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-6)
    covered = (iw * ih).sum(axis=1) / area
    return foot_in.any(axis=1) | (covered > overlap_max)


def run_detection(
    ingest: IngestResult, cfg: PipelineConfig, mode: Mode, device: str, progress: ProgressFn | None = None,
) -> DetectionOutput:
    clip = ingest.clip
    dcfg = cfg.detect
    mcfg = dcfg.mode(mode)
    segs = tracking_segments(ingest)
    seg_of = np.full(clip.frame_count, -1, int)
    for s in segs:
        seg_of[s.start_frame : s.end_frame] = s.index
    todo = int((seg_of >= 0).sum())
    if not segs:
        log.info("No segment supports tracking; detection skipped")
        return DetectionOutput(pd.DataFrame(columns=DET_COLUMNS), pd.DataFrame(columns=MOTION_COLUMNS), "", 1)

    detector = PersonDetector(mcfg.model, dcfg.weights_dir, mcfg.imgsz, dcfg.conf, dcfg.iou, dcfg.max_det, device)
    hcfg = dcfg.helmets
    helmet_model = None
    if hcfg.enabled:
        hw = helmet_weights(dcfg.weights_dir, hcfg.model)
        if hw is None:
            log.info("Helmet model %s not found in %s; piles are not split", hcfg.model, dcfg.weights_dir)
        else:
            helmet_model = PersonDetector(hcfg.model, dcfg.weights_dir, hcfg.imgsz, hcfg.conf, dcfg.iou,
                                          dcfg.max_det, device, classes=None)
    W, H = clip.video.display_width, clip.video.display_height
    mscale = min(1.0, cfg.track.camera_motion.width / W)
    hull_scale = cfg.ingest.analysis_width / W  # hull computed at the analysis width
    gfx = np.array([[b.x, b.y, b.x + b.w, b.y + b.h] for b in ingest.graphics.boxes], float).reshape(-1, 4)

    det_rows: list[list] = []
    motion_rows: list[list] = []
    batch: list[tuple[int, int, np.ndarray]] = []  # (frame, segment, image)
    last_boxes: np.ndarray | None = None
    prev_gray = None
    prev_seg = -1
    done = 0

    def flush() -> None:
        nonlocal last_boxes
        if not batch:
            return
        preds = detector.predict([b[2] for b in batch])
        helms = helmet_model.predict([b[2] for b in batch]) if helmet_model else [None] * len(batch)
        for (frame, seg, img), boxes, hel in zip(batch, preds, helms, strict=True):
            if hel is not None and len(boxes):
                boxes, _ = split_by_helmets(boxes, hel, hcfg)
            if len(boxes):
                h = boxes[:, 3] - boxes[:, 1]
                keep = (h >= dcfg.min_box_h_frac * H) & (h <= dcfg.max_box_h_frac * H)
                boxes = boxes[keep]
            if len(boxes) and len(gfx):
                boxes = boxes[~in_graphics(boxes, gfx, dcfg.graphics_overlap_max)]
            if len(boxes):
                small = cv2.resize(img, (cfg.ingest.analysis_width, max(2, round(H * hull_scale))),
                                   interpolation=cv2.INTER_AREA)
                hull = field_hull(small, cfg.ingest.classify, dcfg.field_close_frac)
                feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
                inside = on_field(feet, hull, 1.0 / hull_scale, dcfg.field_margin_frac * H)
                feats = _features_for(img, boxes, cfg)
                for b, ok, f in zip(boxes, inside, feats, strict=True):
                    det_rows.append([frame, seg, *b[:4].tolist(), float(b[4]), bool(ok), *f])
                last_boxes = boxes[inside]
        batch.clear()

    for f in iter_frames(clip.path, clip.video.index, clip.video.rotation_deg):
        seg = seg_of[f.index] if f.index < len(seg_of) else -1
        if seg < 0:
            prev_gray, prev_seg = None, -1
            continue
        img = f.image
        gray = cv2.cvtColor(cv2.resize(img, (round(W * mscale), round(H * mscale)), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        if prev_gray is not None and seg == prev_seg:
            m, n_in = estimate_motion(prev_gray, gray, mscale, last_boxes, cfg.track.camera_motion)
        else:
            m, n_in = IDENTITY.copy(), -1  # first frame of a segment: reference
            flush()
            last_boxes = None
        motion_rows.append([f.index, *m.reshape(-1).tolist(), n_in])
        prev_gray, prev_seg = gray, seg

        start = ingest.segments[seg].start_frame
        if (f.index - start) % mcfg.stride == 0 or f.index == ingest.segments[seg].end_frame - 1:
            batch.append((f.index, seg, img))
            if len(batch) >= dcfg.batch:
                flush()
        done += 1
        if progress:
            progress(done, todo)
    flush()

    dets = pd.DataFrame(det_rows, columns=DET_COLUMNS)
    motion = pd.DataFrame(motion_rows, columns=MOTION_COLUMNS)
    log.info("Detection: %d boxes (%d on field) in %d segments", len(dets), int(dets["on_field"].sum()), len(segs))
    name = detector.name + (f" + {helmet_model.name}" if helmet_model else "")
    return DetectionOutput(dets, motion, name, mcfg.stride)
