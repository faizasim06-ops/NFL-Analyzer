"""Per-detection appearance features computed from the torso crop.

* A colour histogram (hue x saturation) of non-grass torso pixels, used to
  re-link tracks after occlusion (a light-weight appearance embedding).
* The median jersey colour in CIE Lab, used to cluster players into teams.
* A striped-shirt score that separates referees from players.
"""

from __future__ import annotations

import cv2
import numpy as np

from nflclip.config import ClassifyCfg, RefereeCfg

HIST_H_BINS = 8
HIST_S_BINS = 4
HIST_LEN = HIST_H_BINS * HIST_S_BINS + 2  # + "dark" and "bright" achromatic bins


def torso_crop(img: np.ndarray, box: tuple[float, float, float, float],
               fx: tuple[float, float], fy: tuple[float, float]) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    X1, X2 = int(x1 + fx[0] * w), int(x1 + fx[1] * w)
    Y1, Y2 = int(y1 + fy[0] * h), int(y1 + fy[1] * h)
    H, W = img.shape[:2]
    X1, X2, Y1, Y2 = max(0, X1), min(W, X2), max(0, Y1), min(H, Y2)
    if X2 - X1 < 3 or Y2 - Y1 < 3:
        return None
    return img[Y1:Y2, X1:X2]


def jersey_pixels(crop_bgr: np.ndarray, cls: ClassifyCfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (HSV, Lab, BGR) arrays of the crop's non-grass pixels, each shaped (N, 3)."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, np.array(cls.field_hsv_low), np.array(cls.field_hsv_high)) > 0
    keep = ~grass
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    return hsv[keep], lab[keep], crop_bgr[keep]


def colour_hist(hsv_px: np.ndarray, sat_min: int = 50, dark_v: int = 60, bright_v: int = 190) -> np.ndarray:
    """L1-normalised hue/saturation histogram with two extra bins for black and white."""
    out = np.zeros(HIST_LEN, np.float32)
    if len(hsv_px) == 0:
        return out
    h, s, v = hsv_px[:, 0].astype(int), hsv_px[:, 1].astype(int), hsv_px[:, 2].astype(int)
    chroma = (s >= sat_min) & (v > dark_v)
    hb = np.minimum(h[chroma] * HIST_H_BINS // 180, HIST_H_BINS - 1)
    sb = np.minimum(s[chroma] * HIST_S_BINS // 256, HIST_S_BINS - 1)
    np.add.at(out, hb * HIST_S_BINS + sb, 1.0)
    out[-2] = float(((~chroma) & (v <= dark_v)).sum())
    out[-1] = float(((~chroma) & (v >= bright_v)).sum())
    total = out.sum()
    return out / total if total else out


def lab_median(bgr_px: np.ndarray, min_pixels: int) -> tuple[float, float, float] | None:
    """Lab colour (L 0..100, a/b centred on 0) of the per-channel median in RGB, or None if too few pixels.

    The median is taken in RGB rather than Lab: per-channel Lab medians of saturated blues drift
    towards purple, which made royal-blue jerseys render violet.
    """
    if len(bgr_px) < min_pixels:
        return None
    m = np.median(bgr_px.astype(np.float32), axis=0)
    px = np.clip(np.round(m), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    L, a, b = cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return float(L * 100.0 / 255.0), float(a - 128.0), float(b - 128.0)


def _ramp(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0)) if hi > lo else float(x >= hi)


def referee_score(crop_bgr: np.ndarray, cfg: RefereeCfg, cls: ClassifyCfg) -> float:
    """0..1 score for a black-and-white vertically striped shirt.

    Three conditions, each a soft ramp, multiplied:

    * the shirt is achromatic (no team colour): share of non-grass pixels with
      low saturation;
    * it has both black and white parts: the smaller of the dark and bright shares;
    * the pattern runs vertically: variance of the column means relative to the
      total variance (vertical stripes keep it high; numbers and logos don't).

    Black jerseys with white numbers fail the third test; white jerseys fail the second.
    """
    if crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 6:
        return 0.0
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, np.array(cls.field_hsv_low), np.array(cls.field_hsv_high)) > 0
    keep = ~grass
    if keep.sum() < 20:
        return 0.0
    s, v = hsv[..., 1][keep].astype(int), hsv[..., 2][keep].astype(int)
    grey = s <= cfg.max_saturation
    achromatic = float(grey.mean())
    dark = float((grey & (v <= cfg.dark_max_value)).mean())
    bright = float((grey & (v >= cfg.bright_min_value)).mean())
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    colvar = float(gray.mean(axis=0).var() / (gray.var() + 1e-6))
    return (
        _ramp(achromatic, cfg.achromatic_lo, cfg.achromatic_hi)
        * _ramp(min(dark, bright), cfg.min_dark_frac, cfg.min_bright_frac)
        * _ramp(colvar, cfg.column_var_lo, cfg.column_var_hi)
    )


def accent_colour(lab_px: np.ndarray, chroma_min: float) -> tuple[float, float, float]:
    """(fraction, a, b) of clearly coloured pixels (Lab chroma >= ``chroma_min``) and their median a/b.

    Used when a jersey is mostly black or white: its coloured trim (orange,
    purple...) is the most recognisable team colour.
    """
    if len(lab_px) == 0:
        return 0.0, np.nan, np.nan
    a = lab_px[:, 1].astype(np.float32) - 128.0
    b = lab_px[:, 2].astype(np.float32) - 128.0
    ch = np.hypot(a, b) >= chroma_min
    if not ch.any():
        return 0.0, np.nan, np.nan
    return float(ch.mean()), float(np.median(a[ch])), float(np.median(b[ch]))
