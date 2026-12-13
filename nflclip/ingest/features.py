"""Single analysis pass over the clip: cheap per-frame statistics.

One decode at low resolution computes everything Stage 0 needs, so long clips
never have to be held in memory:

* cut scores between consecutive frames (for shot boundary detection),
* view statistics (field colour ratio, yard-line count, texture, flatness),
* motion and duplicate-frame cues (for slow-motion detection),
* running pixel statistics (for the static broadcast-graphics mask).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from nflclip.config import ClassifyCfg, GraphicsMaskCfg, ShotsCfg
from nflclip.ingest.frames import iter_frames
from nflclip.models import ClipInfo

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]

# Column order of the per-frame feature table.
FEATURE_COLUMNS = [
    "frame", "t", "hist_dist", "pix_diff", "cut_score", "field_ratio", "line_count",
    "edge_density", "texture", "flat_ratio", "motion", "phase_resp", "frame_diff",
]


def field_mask(hsv: np.ndarray, cfg: ClassifyCfg) -> np.ndarray:
    """Binary mask (uint8 0/255) of contiguous field-coloured surface."""
    m = cv2.inRange(hsv, np.array(cfg.field_hsv_low), np.array(cfg.field_hsv_high))
    k = max(3, int(round(cfg.field_open_frac * hsv.shape[1])) | 1)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def count_field_lines(hsv: np.ndarray, fmask: np.ndarray, cfg: ClassifyCfg) -> int:
    """Count long, bright, low-saturation line segments lying on the field.

    Yard lines and sidelines are the strongest cue that we are looking at a wide
    view of the field (as opposed to a close-up where grass fills the frame but
    no lines are visible).
    """
    h, w = hsv.shape[:2]
    s, v = hsv[..., 1], hsv[..., 2]
    bright = ((s <= cfg.line_max_saturation) & (v >= cfg.line_min_value)).astype(np.uint8) * 255
    # Lines are thin and surrounded by grass: keep bright pixels near the field.
    near_field = cv2.dilate(fmask, np.ones((7, 7), np.uint8))
    lines_px = cv2.bitwise_and(bright, near_field)
    segs = cv2.HoughLinesP(
        lines_px, rho=1, theta=np.pi / 180, threshold=cfg.hough_threshold,
        minLineLength=max(8, int(cfg.hough_min_length_frac * w)),
        maxLineGap=max(2, int(cfg.hough_max_gap_frac * w)),
    )
    return 0 if segs is None else int(len(segs))


def flat_ratio(gray: np.ndarray, block: int, std_max: float, min_mean: float = 0.0) -> float:
    """Fraction of ``block``-sized tiles that are uniform (std < ``std_max``) and not dark.

    Full-screen graphics are large, evenly coloured areas. Dark tiles are
    excluded so an under-exposed shot (phone video at night) isn't a "graphic".
    """
    h, w = gray.shape
    hb, wb = h // block, w // block
    if hb == 0 or wb == 0:
        return 0.0
    tiles = gray[: hb * block, : wb * block].reshape(hb, block, wb, block).astype(np.float32)
    std = tiles.std(axis=(1, 3))
    mean = tiles.mean(axis=(1, 3))
    return float(((std < std_max) & (mean >= min_mean)).mean())


@dataclass
class GraphicsAccumulator:
    """Running mean / variance of grayscale and edge frequency on sampled frames."""

    n: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    edge_hits: np.ndarray | None = None
    scene_diffs: list[float] = field(default_factory=list)
    _prev: np.ndarray | None = None

    def update(self, gray: np.ndarray) -> None:
        g = gray.astype(np.float32)
        edges = (cv2.Canny(gray, 60, 160) > 0).astype(np.float32)
        if self.mean is None:
            self.mean = np.zeros_like(g)
            self.m2 = np.zeros_like(g)
            self.edge_hits = np.zeros_like(g)
        self.n += 1
        delta = g - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (g - self.mean)
        self.edge_hits += edges
        if self._prev is not None:
            self.scene_diffs.append(float(np.abs(g - self._prev).mean()))
        self._prev = g

    @property
    def std(self) -> np.ndarray | None:
        if self.mean is None or self.n < 2:
            return None
        return np.sqrt(self.m2 / (self.n - 1))


def compute_frame_features(
    clip: ClipInfo,
    analysis_width: int,
    shots_cfg: ShotsCfg,
    cls_cfg: ClassifyCfg,
    gm_cfg: GraphicsMaskCfg,
    progress: ProgressFn | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[tuple[int, np.ndarray]]]:
    """Decode the clip once at ``analysis_width`` and compute per-frame features.

    Returns the per-frame feature table, an ``(n_frames, n_bins)`` array of coarse
    normalised colour histograms, and evenly spaced grayscale samples (frame, image)
    used to build the graphics mask once segments are known.
    """
    times = clip.frame_times_s
    n = clip.frame_count
    sample_stride = max(1, n // max(1, gm_cfg.sample_frames))
    samples: list[tuple[int, np.ndarray]] = []
    rows: list[list[float]] = []
    prev_hist = prev_thumb = prev_flow_gray = None
    hann: np.ndarray | None = None
    prev_t = 0.0
    bins = list(shots_cfg.hist_bins)
    cbins = list(shots_cfg.coarse_hist_bins)
    coarse: list[np.ndarray] = []

    for f in iter_frames(clip.path, clip.video.index, clip.video.rotation_deg, width=analysis_width):
        if f.index >= n:  # defensive: decoding must match the probe pass
            break
        img = f.image
        t = times[f.index]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # --- cut score -----------------------------------------------------
        hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        ch = cv2.calcHist([hsv], [0, 1, 2], None, cbins, [0, 180, 0, 256, 0, 256])
        cv2.normalize(ch, ch, alpha=1.0, norm_type=cv2.NORM_L1)
        coarse.append(ch.ravel().astype(np.float32))
        thumb = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        # --- view statistics ----------------------------------------------
        fmask = field_mask(hsv, cls_cfg)
        fr = float((fmask > 0).mean())
        lines = count_field_lines(hsv, fmask, cls_cfg) if fr > 0.05 else 0
        edges = float((cv2.Canny(gray, 60, 160) > 0).mean())
        lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        texture = lap / (lap + cls_cfg.texture_norm)
        flat = flat_ratio(gray, cls_cfg.flat_block_px, cls_cfg.flat_std_max, cls_cfg.flat_min_mean)

        # --- motion, alignment and cut score --------------------------------
        fw = cls_cfg.flow_width
        fh = max(2, round(gray.shape[0] * fw / gray.shape[1]))
        flow_gray = cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA)
        motion, resp, fdiff = 0.0, 1.0, 0.0
        hist_d = pix_d = 0.0
        if prev_flow_gray is not None:
            hist_d = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            pix_d = float(np.abs(thumb - prev_thumb).mean() / 255.0)
            a, b = prev_flow_gray.astype(np.float32), flow_gray.astype(np.float32)
            if hann is None:
                hann = cv2.createHanningWindow((fw, fh), cv2.CV_32F)
            _, resp = cv2.phaseCorrelate(a, b, hann)
            resp = float(np.clip(resp, 0.0, 1.0))
            fdiff = float(np.abs(b - a).mean())
        cut = (
            shots_cfg.hist_weight * hist_d
            + shots_cfg.pixel_weight * min(1.0, pix_d * shots_cfg.pixel_gain)
            + shots_cfg.phase_weight * (1.0 - resp)
        )
        if prev_flow_gray is not None:
            dt = max(1e-3, t - prev_t)
            flow = cv2.calcOpticalFlowFarneback(
                prev_flow_gray, flow_gray, None, 0.5, 2, 9, 2, 5, 1.1, 0
            )
            motion = float(np.median(np.linalg.norm(flow, axis=2))) / fw / dt
            # A hard cut produces meaningless flow; don't let it pollute motion stats.
            if cut > shots_cfg.abs_threshold:
                motion = np.nan
        prev_flow_gray, prev_t = flow_gray, t

        if f.index % sample_stride == 0:
            samples.append((f.index, gray))

        rows.append([f.index, t, hist_d, pix_d, cut, fr, lines, edges, texture, flat, motion, resp, fdiff])
        prev_hist, prev_thumb = hist, thumb
        if progress:
            progress(f.index + 1, n)

    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    df["frame"] = df["frame"].astype(int)
    if len(df) != n:
        log.warning("Analysis pass decoded %d frames, probe found %d", len(df), n)
    hists = np.stack(coarse) if coarse else np.zeros((0, int(np.prod(cbins))), np.float32)
    return df, hists, samples
