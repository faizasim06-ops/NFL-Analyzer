"""Stage 3: team assignment by jersey colour, and referee separation.

For each segment independently:

1. Each track's jersey colour is the median, over its detections, of the
   median non-grass torso colour, taken in RGB and expressed in CIE Lab (a
   perceptual colour space, so distances match how different colours look).
   Using medians and ignoring grass makes it robust to shadows, turf and
   partial occlusion.
2. Tracks whose average striped-shirt score is high are referees.
3. The remaining tracks are split into two teams with k-means (k = 2).
   A track's team confidence is ``1 - d_own / d_other``: 0 when it sits halfway
   between the two team colours, near 1 when it is clearly one of them.

Team 0 / team 1 are per segment; linking teams across camera cuts comes with
offense/defense detection in a later milestone.
"""

from __future__ import annotations

import colorsys
import logging

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from nflclip.config import PipelineConfig, TeamsCfg
from nflclip.models import SegmentTracking, TeamColor, TrackRole, TrackSummary

log = logging.getLogger(__name__)


def lab_to_rgb(lab: tuple[float, float, float]) -> tuple[int, int, int]:
    L, a, b = lab
    px = np.array([[[np.clip(L * 255 / 100, 0, 255), np.clip(a + 128, 0, 255), np.clip(b + 128, 0, 255)]]],
                  np.uint8)
    r, g, b2 = cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0]
    return int(r), int(g), int(b2)


def rgb_to_lab(rgb: tuple[int, int, int]) -> list[float]:
    px = np.array([[rgb]], np.uint8)
    L, a, b = cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    return [L * 100 / 255, a - 128, b - 128]


def _calm(lab: tuple[float, float, float], t: TeamsCfg) -> list[float]:
    """Same hue, bounded saturation and brightness. Adjusted in HSV so the hue stays put
    (lightening a navy in Lab drifts it towards violet)."""
    r, g, b = lab_to_rgb(lab)
    h, sat, val = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    sat = float(np.clip(sat, t.display_sat_min, t.display_sat_max))
    val = float(np.clip(val, t.display_val_min, t.display_val_max))
    return rgb_to_lab(tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb(h, sat, val)))


def display_colours(
    centres: np.ndarray, accents: list[tuple[float, float] | None], cfg: PipelineConfig,
) -> list[tuple[float, float, float]]:
    """Calm, distinguishable display colours (Lab) for the two team centres.

    * White jersey (light, nearly neutral): soft white. Checked first, because a white
      jersey in shade or in front of a painted end zone picks up a tint.
    * Coloured jersey: its own hue, saturation and brightness bounded.
    * Black jersey with visible coloured trim: the trim's hue.
    * Otherwise: slate.

    Only one team can be "the white team": if both centres look light, the darker
    one (a black jersey with white numbers averages to mid grey) is treated as dark.
    """
    t = cfg.teams
    out = []
    light = [bool(t.light_jersey_l <= L and np.hypot(a, b) < t.light_jersey_chroma_max) for L, a, b in centres]
    if len(light) == 2 and all(light):
        light[int(np.argmin([c[0] for c in centres]))] = False
    for (L, a, b), acc, is_light in zip(centres, accents, light, strict=True):
        chroma = float(np.hypot(a, b))
        if is_light:
            out.append(rgb_to_lab(t.light_display_rgb))
        elif chroma >= t.jersey_chroma_min:
            out.append(_calm((L, a, b), t))
        elif acc is not None:
            out.append(_calm((50.0, acc[0], acc[1]), t))  # trim hue
        else:
            out.append(rgb_to_lab(t.dark_display_rgb))
    if len(out) == 2:
        d = float(np.linalg.norm(np.subtract(out[0], out[1])))
        if d < t.min_display_delta_e:
            hi, lo = (0, 1) if out[0][0] >= out[1][0] else (1, 0)
            # Separate along lightness only, by exactly enough to reach the minimum Delta E.
            dab = float(np.hypot(out[0][1] - out[1][1], out[0][2] - out[1][2]))
            need_l = float(np.sqrt(max(t.min_display_delta_e**2 - dab**2, 0.0)))
            push = (need_l - abs(out[0][0] - out[1][0])) / 2
            out[hi][0] = min(100.0, out[hi][0] + push)
            out[lo][0] = max(0.0, out[lo][0] - push)
    return [tuple(o) for o in out]


def assign_teams(
    seg_index: int, tracked_dets: pd.DataFrame, points: pd.DataFrame, cfg: PipelineConfig, stride: int,
) -> tuple[list[TrackSummary], SegmentTracking]:
    """Summaries (role, team, confidences) for one segment's tracks."""
    summaries: list[TrackSummary] = []
    seg_info = SegmentTracking(segment=seg_index)
    if points.empty:
        seg_info.note = "no tracks"
        return summaries, seg_info

    feats = {}
    for tid, g in tracked_dets.groupby("track_id"):
        ok = g[g.lab_ok.astype(bool)]
        lab = ok[["lab_l", "lab_a", "lab_b"]].median().to_numpy() if len(ok) else None
        acc = g[g.acc_frac >= cfg.teams.accent_min_frac]
        feats[int(tid)] = dict(lab=lab, ref=float(g.ref_score.mean()), conf=float(g.conf.mean()),
                               acc=acc[["acc_a", "acc_b"]].median().to_numpy() if len(acc) else None,
                               acc_frac=float(g.acc_frac.mean()))

    for tid, g in points.groupby("track_id"):
        tid = int(tid)
        f = feats.get(tid, dict(lab=None, ref=0.0, conf=float(g.conf.mean())))
        n_det = int(g.detected.sum())
        span = int(g.frame.max() - g.frame.min() + 1)
        coverage = min(1.0, n_det * stride / span)
        summaries.append(TrackSummary(
            track_id=tid, segment=seg_index, start_frame=int(g.frame.min()), end_frame=int(g.frame.max()),
            n_detected=n_det, referee_score=round(f["ref"], 3),
            role=TrackRole.REFEREE if f["ref"] >= cfg.referee.threshold else TrackRole.PLAYER,
            confidence=round(f["conf"] * coverage, 3),
        ))

    players = [s for s in summaries if s.role == TrackRole.PLAYER and feats.get(s.track_id, {}).get("lab") is not None]
    seg_info.n_tracks = len(summaries)
    if len(players) < cfg.teams.min_tracks:
        seg_info.note = f"only {len(players)} player tracks with usable jersey colour; teams not assigned"
        return summaries, seg_info

    X = np.array([feats[s.track_id]["lab"] for s in players])
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
    d = km.transform(X)  # distance to each centre
    for s, lab_d, lbl in zip(players, d, km.labels_, strict=True):
        own, other = lab_d[lbl], lab_d[1 - lbl]
        conf = 1.0 - own / max(other, 1e-6)
        s.team_confidence = round(float(conf), 3)
        s.team = int(lbl) if conf >= cfg.teams.min_confidence else None

    # Segment-level confidence: separation of the two colours relative to their spread.
    spread = float(np.mean(np.min(d, axis=1))) + 1e-6
    sep = float(np.linalg.norm(km.cluster_centers_[0] - km.cluster_centers_[1]))
    seg_info.teams_confidence = round(float(np.clip((sep / spread - 1.0) / 3.0, 0.0, 1.0)), 3)
    accents: list[tuple[float, float] | None] = []
    for i in range(2):
        members = [feats[s.track_id] for s, lbl in zip(players, km.labels_, strict=True) if lbl == i]
        acc = [m["acc"] for m in members if m["acc"] is not None]
        frac = float(np.mean([m["acc_frac"] for m in members])) if members else 0.0
        accents.append(tuple(np.median(acc, axis=0)) if acc and frac >= cfg.teams.accent_min_frac else None)
    disp = display_colours(km.cluster_centers_, accents, cfg)
    seg_info.teams = [
        TeamColor(team=i, lab=tuple(round(float(v), 2) for v in km.cluster_centers_[i]),
                  display_rgb=lab_to_rgb(disp[i]), n_tracks=int((km.labels_ == i).sum()))
        for i in range(2)
    ]
    log.info("Segment %d teams: %s (confidence %.2f)", seg_index,
             [(t.lab, t.n_tracks) for t in seg_info.teams], seg_info.teams_confidence)
    return summaries, seg_info
