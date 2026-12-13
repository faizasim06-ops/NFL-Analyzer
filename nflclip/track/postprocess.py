"""Track post-processing: re-linking, gap filling and smoothing.

All three steps work in a *stabilised* coordinate frame (pixels of the
segment's first frame, with camera motion removed), so a camera pan doesn't
look like player movement.

1. Re-linking ("stitching"): when a track ends and another starts shortly
   after, close by (within a plausible running distance) and with a similar
   torso colour histogram, they are the same person, typically emerging from a
   pile. The later track is relabelled with the earlier ID.
2. Gap filling: short gaps (missed detections, and the frames skipped in fast
   mode) are linearly interpolated in time. Long gaps stay empty rather than
   inventing positions.
3. Smoothing: a Savitzky-Golay filter on the foot position and box size, so
   markers glide instead of jittering. It preserves peaks better than a moving
   average, which matters for cuts and accelerations later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from nflclip.config import TrackCfg
from nflclip.detect.appearance import HIST_LEN
from nflclip.track.camera_motion import apply_h, cumulative_to_reference

HIST_COLS = [f"h{i}" for i in range(HIST_LEN)]
_EYE = np.eye(3)
POINT_COLUMNS = ["segment", "track_id", "frame", "x1", "y1", "x2", "y2", "foot_x", "foot_y", "conf", "detected"]


def reference_transforms(motion: pd.DataFrame, start: int, end: int) -> dict[int, np.ndarray]:
    """3x3 maps from each frame in [start, end) to the segment's first frame."""
    m = motion[(motion.frame >= start) & (motion.frame < end)].sort_values("frame")
    mats = [np.array([[r.m00, r.m01, r.m02], [r.m10, r.m11, r.m12]]) for r in m.itertuples()]
    cum = cumulative_to_reference(mats) if mats else []
    return {int(f): h for f, h in zip(m.frame, cum, strict=True)}


def _scale_of(h: np.ndarray) -> float:
    return float(np.sqrt(abs(np.linalg.det(h[:2, :2]))))


def stitch_tracks(tr: pd.DataFrame, ref: dict[int, np.ndarray], times: list[float], cfg: TrackCfg) -> pd.DataFrame:
    """Relabel tracks that are continuations of an earlier track (see module docstring)."""
    if tr.empty:
        return tr
    info = {}
    for tid, g in tr.groupby("track_id"):
        g = g.sort_values("frame")
        feet = np.stack([((g.x1 + g.x2) / 2).to_numpy(), g.y2.to_numpy()], axis=1)
        f0, f1 = int(g.frame.iloc[0]), int(g.frame.iloc[-1])
        hist = g[HIST_COLS].to_numpy().mean(axis=0)
        info[tid] = dict(
            f0=f0, f1=f1,
            p0=apply_h(ref.get(f0, np.eye(3)), feet[:1])[0], p1=apply_h(ref.get(f1, np.eye(3)), feet[-1:])[0],
            h=float((g.y2 - g.y1).median()), hist=hist / (np.linalg.norm(hist) + 1e-9),
        )
    cands = []
    for a, A in info.items():
        for b, B in info.items():
            if a == b or B["f0"] <= A["f1"]:
                continue
            gap = times[B["f0"]] - times[A["f1"]]
            if gap > cfg.stitch.max_gap_s:
                continue
            reach = cfg.stitch.max_speed_h_per_s * A["h"] * gap + 0.5 * A["h"]
            dist = float(np.linalg.norm(B["p0"] - A["p1"]))
            sim = float(A["hist"] @ B["hist"])
            if dist <= reach and sim >= cfg.stitch.min_appearance_sim:
                cands.append((sim - dist / (reach + 1e-9) * 0.2, a, b))
    parent: dict[int, int] = {}
    used_end, used_start = set(), set()
    for _, a, b in sorted(cands, reverse=True):
        if a in used_end or b in used_start:
            continue
        used_end.add(a)
        used_start.add(b)
        parent[b] = a

    def root(t: int) -> int:
        while t in parent:
            t = parent[t]
        return t

    tr = tr.copy()
    tr["track_id"] = tr["track_id"].map(root)
    return tr


def densify_and_smooth(
    tr: pd.DataFrame, ref: dict[int, np.ndarray], times: list[float], fps: float, cfg: TrackCfg,
) -> pd.DataFrame:
    """Per track: interpolate short gaps, smooth in stabilised coordinates, map back to pixels."""
    out = []
    inv_ref = {f: np.linalg.inv(h) for f, h in ref.items()}
    max_gap = cfg.interpolate_max_gap_s
    win = int(round(cfg.smooth_window_s * fps)) | 1
    win = max(win, cfg.smooth_polyorder + 2 + (cfg.smooth_polyorder % 2 == 0))
    for tid, g in tr.groupby("track_id"):
        g = g.sort_values("frame").drop_duplicates("frame")
        frames = g.frame.to_numpy().astype(int)
        H = [ref.get(int(f), np.eye(3)) for f in frames]
        feet = np.stack([((g.x1 + g.x2) / 2).to_numpy(), g.y2.to_numpy()], axis=1)
        feet_ref = np.array([apply_h(h, p[None])[0] for h, p in zip(H, feet, strict=True)])
        sc = np.array([_scale_of(h) for h in H])
        w_ref = (g.x2 - g.x1).to_numpy() * sc
        h_ref = (g.y2 - g.y1).to_numpy() * sc
        conf = g.conf.to_numpy()

        # Split into pieces at gaps too long to interpolate honestly.
        t = np.array([times[f] for f in frames])
        breaks = np.where(np.diff(t) > max_gap)[0]
        for piece in np.split(np.arange(len(frames)), breaks + 1):
            pf = frames[piece]
            full = np.arange(pf[0], pf[-1] + 1)
            ft = np.array([times[f] for f in full])
            pt = t[piece]
            cols = {
                "fx": np.interp(ft, pt, feet_ref[piece, 0]), "fy": np.interp(ft, pt, feet_ref[piece, 1]),
                "w": np.interp(ft, pt, w_ref[piece]), "h": np.interp(ft, pt, h_ref[piece]),
                "conf": np.interp(ft, pt, conf[piece]),
            }
            if len(full) >= win:
                for k in ("fx", "fy", "w", "h"):
                    cols[k] = savgol_filter(cols[k], win, cfg.smooth_polyorder, mode="interp")
            detected = np.isin(full, pf)
            for i, f in enumerate(full):
                inv = inv_ref.get(int(f), _EYE)
                fx, fy = apply_h(inv, np.array([[cols["fx"][i], cols["fy"][i]]]))[0]
                s = _scale_of(inv)
                w, h = cols["w"][i] * s, cols["h"][i] * s
                out.append([0, int(tid), int(f), fx - w / 2, fy - h, fx + w / 2, fy, fx, fy,
                            float(cols["conf"][i]), bool(detected[i])])
    return pd.DataFrame(out, columns=POINT_COLUMNS)


def drop_short(points: pd.DataFrame, times: list[float], min_s: float) -> pd.DataFrame:
    if points.empty:
        return points
    span = points.groupby("track_id").frame.agg(["min", "max"])
    dur = span.apply(lambda r: times[int(r["max"])] - times[int(r["min"])], axis=1)
    keep = dur[dur >= min_s].index
    return points[points.track_id.isin(keep)].reset_index(drop=True)
