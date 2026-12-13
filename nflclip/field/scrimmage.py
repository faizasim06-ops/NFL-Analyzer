"""Line of scrimmage, offense and direction of play, from mapped player positions.

1. **Pre-snap window**: the snap is preceded by a set formation, where nearly
   every player is still. We look for the first stretch of at least
   ``presnap_min_s`` in which the median player speed (field yards per second)
   stays below ``still_speed``, followed by the burst of motion of the snap.
2. **Line of scrimmage**: in that window the two teams stand on opposite
   sides of one line across the field. We find the x that separates the teams
   best; the line is midway between the front players of each side.
3. **Offense**: the offense must have at least seven players on the line, the
   defense usually fewer, so the team with more players within
   ``on_line_yd`` of the line is the offense (confidence from the margin).
   The direction of play points from the offense's side to the defense's.

All of this is reported with a confidence and left empty when the clip doesn't
show a set formation (for example a segment that starts after the snap).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nflclip.config import PipelineConfig
from nflclip.models import FieldResult, FieldStatus, IngestResult, TrackingResult, TrackRole

log = logging.getLogger(__name__)


def player_speeds(pts: pd.DataFrame, times: list[float], window: int) -> pd.Series:
    """Per-point speed in yards per second (central differences, median-smoothed per track)."""
    out = pd.Series(np.nan, index=pts.index)
    for _, g in pts.dropna(subset=["field_x"]).groupby("track_id"):
        g = g.sort_values("frame")
        if len(g) < 3:
            continue
        t = np.array([times[int(f)] for f in g.frame])
        xy = g[["field_x", "field_y"]].to_numpy(float)
        v = np.linalg.norm(np.gradient(xy, t, axis=0), axis=1)
        out.loc[g.index] = pd.Series(v, index=g.index).rolling(window, center=True, min_periods=1).median()
    return out


def presnap_window(pts: pd.DataFrame, speed: pd.Series, times: list[float], cfg: PipelineConfig,
                   ) -> tuple[int, int] | None:
    """(first, last) frame of the set formation before the snap, or None."""
    sc = cfg.scrimmage
    df = pts.assign(speed=speed).dropna(subset=["speed"])
    per = df.groupby("frame").agg(med=("speed", "median"), n=("speed", "size"))
    per = per[per.n >= sc.min_players]
    if per.empty:
        return None
    frames = per.index.to_numpy()
    still = per.med.to_numpy() <= sc.still_speed
    start = None
    for i in range(len(frames)):
        if still[i] and start is None:
            start = i
        if start is not None and (not still[i] or i == len(frames) - 1):
            end = i - 1 if not still[i] else i
            dur = times[int(frames[end])] - times[int(frames[start])]
            if dur >= sc.presnap_min_s:
                # The snap: motion picks up within snap_within_s after the still stretch.
                after = per[(per.index > frames[end]) &
                            (per.index <= frames[end] + round(sc.snap_within_s / max(1e-6, times[1] - times[0])))]
                if len(after) and after.med.max() >= sc.snap_speed:
                    return int(frames[start]), int(frames[end])
            start = None
    return None


def find_scrimmage(result: FieldResult, pts: pd.DataFrame, tracking: TrackingResult, ingest: IngestResult,
                   cfg: PipelineConfig) -> None:
    """Fill los_x, offense_team, play_direction (with confidences) in ``result.segments`` in place."""
    if pts.empty or "field_x" not in pts:
        return
    sc = cfg.scrimmage
    times = ingest.clip.frame_times_s
    win = max(3, round(sc.speed_window_s * ingest.clip.nominal_fps) | 1)
    team_of = {t.track_id: t.team for t in tracking.tracks if t.role == TrackRole.PLAYER and t.team is not None}
    for seg in result.segments:
        if seg.status == FieldStatus.UNAVAILABLE:
            continue
        sp = pts[(pts.segment == seg.segment)].dropna(subset=["field_x"])
        if sp.empty:
            continue
        speed = player_speeds(sp, times, win)
        w = presnap_window(sp, speed, times, cfg)
        if w is None:
            seg.note = (seg.note + "; " if seg.note else "") + "no set formation before a snap"
            continue
        f0, f1 = w
        form = sp[(sp.frame >= f0) & (sp.frame <= f1)]
        pos = form.groupby("track_id")[["field_x", "field_y"]].median()
        pos["team"] = [team_of.get(int(t)) for t in pos.index]
        pos = pos.dropna(subset=["team"])
        if pos.team.nunique() < 2:
            continue
        a_team, b_team = sorted(pos.team.unique())[:2]
        xa = pos[pos.team == a_team].field_x.to_numpy()
        xb = pos[pos.team == b_team].field_x.to_numpy()
        # Which side is each team on? Choose the orientation that separates them best.
        best = None
        for left, right, xl, xr in ((a_team, b_team, xa, xb), (b_team, a_team, xb, xa)):
            front_l = float(np.quantile(xl, sc.front_quantile))
            front_r = float(np.quantile(xr, 1 - sc.front_quantile))
            los = (front_l + front_r) / 2
            sep = ((xl <= los).sum() + (xr >= los).sum()) / (len(xl) + len(xr))
            if best is None or sep > best[0]:
                best = (sep, los, left, right, front_r - front_l)
        sep, los, left, right, gap = best
        closeness = float(np.clip(1 - (abs(gap) - sc.max_neutral_yd) / sc.max_neutral_yd, 0, 1)) \
            if abs(gap) > sc.max_neutral_yd else 1.0
        conf = round(float(np.clip((sep - 0.5) * 2, 0, 1) * closeness), 3)
        if conf < sc.min_confidence:
            seg.note = (seg.note + "; " if seg.note else "") + "teams not separated by one line"
            continue
        seg.los_x, seg.los_frame, seg.los_confidence = round(los, 2), f1, conf

        near = (pos.field_x - los).abs() <= sc.on_line_yd
        n_left = int((near & (pos.team == left)).sum())
        n_right = int((near & (pos.team == right)).sum())
        if n_left != n_right:
            offense = left if n_left > n_right else right
            seg.offense_team = int(offense)
            seg.play_direction = 1 if offense == left else -1
            seg.direction_confidence = round(conf * float(np.clip(abs(n_left - n_right) / sc.on_line_margin, 0, 1)), 3)
        log.info("Segment %d: LOS x=%.1f (conf %.2f), on line %d vs %d, direction %+d", seg.segment, los, conf,
                 n_left, n_right, seg.play_direction)
