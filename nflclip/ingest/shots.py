"""Shot boundary detection: split a clip into continuous camera segments.

Hard cuts are found with an adaptive threshold on the per-frame cut score (a
mix of colour-histogram distance and thumbnail pixel difference): a frame is a
cut when its score is far above the local median *and* above an absolute floor.
The adaptive part keeps fast camera pans from being mistaken for cuts; the
absolute floor keeps tiny flickers in a static shot from being cuts.

Gradual transitions (dissolves, broadcast replay wipes) spread the change over
several frames, so no single frame passes the hard-cut test. They are found as
windows whose summed score is high while the frames at both ends of the window
look different (which rules out a long pan over the same grass).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from nflclip.config import ShotsCfg


@dataclass(frozen=True, slots=True)
class Boundary:
    frame: int  # first frame of the new segment
    kind: str  # "hard_cut" or "gradual"
    score: float


def _rolling_median_mad(x: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Median and median absolute deviation over a centred window, excluding the centre."""
    n = len(x)
    half = window // 2
    med = np.zeros(n)
    mad = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        w = np.concatenate([x[lo:i], x[i + 1 : hi]])
        if len(w) == 0:
            continue
        m = np.median(w)
        med[i] = m
        mad[i] = np.median(np.abs(w - m))
    return med, mad


def _bhatta(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def detect_boundaries(
    cut_score: np.ndarray, coarse_hists: np.ndarray, times: list[float], cfg: ShotsCfg
) -> list[Boundary]:
    """Return segment boundaries (not including frame 0), sorted by frame."""
    s = np.nan_to_num(np.asarray(cut_score, dtype=np.float64))
    n = len(s)
    if n < 3:
        return []

    med, mad = _rolling_median_mad(s, cfg.window_frames)
    # MAD of a near-constant signal is ~0; floor it so noise can't make a cut.
    adaptive = med + cfg.adaptive_k * np.maximum(mad, 0.01)
    hard = np.where((s > cfg.abs_threshold) & (s > adaptive))[0]
    hard = hard[hard > 0]

    boundaries = [Boundary(int(i), "hard_cut", float(s[i])) for i in hard]

    # Gradual transitions.
    w = max(2, cfg.gradual_window)
    hard_set = set(int(i) for i in hard)
    i = 1
    while i + w <= n:
        win = s[i : i + w]
        in_hard = any(j in hard_set for j in range(i - 1, i + w + 1))
        if (
            not in_hard
            and win.sum() > cfg.gradual_threshold
            and (win >= cfg.gradual_min_frame_score).mean() > 0.6
            and _bhatta(coarse_hists[i - 1], coarse_hists[min(n - 1, i + w)]) > cfg.gradual_min_span_dist
        ):
            peak = i + int(np.argmax(win))
            boundaries.append(Boundary(peak, "gradual", float(win.sum())))
            i += w  # skip past this transition
        else:
            i += 1

    boundaries.sort(key=lambda b: b.frame)
    return _merge_short(boundaries, times, n, cfg.min_segment_s)


def _merge_short(bounds: list[Boundary], times: list[float], n: int, min_s: float) -> list[Boundary]:
    """Drop boundaries that would create segments shorter than ``min_s`` seconds.

    A short "segment" is usually a flash, a single-frame glitch, or the middle
    of a transition. When two boundaries are too close we keep the stronger one.
    """
    if not bounds:
        return []
    end_t = times[-1] + (times[-1] - times[-2] if n > 1 else 0.0)

    def t(frame: int) -> float:
        return times[frame] if frame < n else end_t

    kept: list[Boundary] = []
    for b in bounds:
        if t(b.frame) - t(kept[-1].frame if kept else 0) < min_s:
            if kept and b.score > kept[-1].score and kept[-1].kind == b.kind:
                kept[-1] = b
            elif not kept:
                continue  # too close to the clip start: not a real segment
            continue
        kept.append(b)
    # Last segment too short: drop the final boundary.
    if kept and end_t - t(kept[-1].frame) < min_s:
        kept.pop()
    return kept
