"""Measure nflclip's field positions and speeds against official NFL player tracking.

Usage:
    python scripts/validate_tracking.py REPORT.json TRACKING.csv --game 57583 --play 82 -o out_dir

REPORT.json is nflclip's report for a clip of that play; TRACKING.csv is the NFL's
10 Hz tracking (e.g. ``train_player_tracking.csv`` from the Kaggle "NFL Health & Safety -
Helmet Assignment" competition). Nothing here is tuned on the ground truth: we only
search for what a single clip can't know, then measure.

Unknowns solved by search (grid + Hungarian matching of players in each sampled frame):
  * time offset between the video and the tracking clock,
  * field direction: x may run either way and y may be mirrored (two-row fits and the
    relative x reference leave these open), and the x origin (our x is relative).

Then each of our tracks is linked to the official player it matches most often, and we
report position error (yards) and speed error (yards/s and mph) per matched sample.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

FIELD_W = 53.3
YD_S_TO_MPH = 3600 / 1760
MAX_HUMAN_YD_S = 11.0


def load_ours(report: dict) -> pd.DataFrame:
    times = np.asarray(report["frame_times_s"])
    roles = {t["track_id"]: t["role"] for t in report["tracking"]["tracks"]}
    rows = []
    for tid, tab in report["track_points"].items():
        if roles.get(int(tid)) != "player":
            continue
        cols = tab["columns"]
        df = pd.DataFrame(tab["rows"], columns=cols)
        df["track_id"] = int(tid)
        rows.append(df)
    df = pd.concat(rows, ignore_index=True).dropna(subset=["field_x_yd", "field_y_yd"])
    df[["field_x_yd", "field_y_yd"]] = df[["field_x_yd", "field_y_yd"]].astype(float)
    df["t"] = times[df.frame.to_numpy(int)]
    return df[["track_id", "frame", "t", "detected", "field_x_yd", "field_y_yd"]]


def load_truth(path: Path, game: int, play: int) -> tuple[pd.DataFrame, dict[str, float]]:
    tr = pd.read_csv(path)
    tr = tr[(tr.gameKey == game) & (tr.playID == play)].copy()
    tr["time"] = pd.to_datetime(tr["time"])
    t0 = tr.time.min()
    tr["t"] = (tr.time - t0).dt.total_seconds()
    events = tr.dropna(subset=["event"]).groupby("event").t.min().to_dict()
    return tr[["player", "t", "x", "y", "s"]], events


def truth_at(truth: pd.DataFrame, t: float) -> pd.DataFrame:
    """Official positions and speeds at time t (linear interpolation between 10 Hz samples)."""
    out = []
    for p, g in truth.groupby("player"):
        if t < g.t.iloc[0] or t > g.t.iloc[-1]:
            continue
        out.append((p, np.interp(t, g.t, g.x), np.interp(t, g.t, g.y), np.interp(t, g.t, g.s)))
    return pd.DataFrame(out, columns=["player", "x", "y", "s"])


def transform(x: np.ndarray, y: np.ndarray, flip_x: bool, flip_y: bool, x0: float) -> tuple[np.ndarray, np.ndarray]:
    return (-x if flip_x else x) + x0, (FIELD_W - y if flip_y else y)


def match_cost(ours: pd.DataFrame, tru: pd.DataFrame, flip_x: bool, flip_y: bool) -> tuple[float, float]:
    """Best x origin and the median matched distance for one frame."""
    ox, oy = transform(ours.field_x_yd.to_numpy(), ours.field_y_yd.to_numpy(), flip_x, flip_y, 0.0)
    best = (np.inf, 0.0)
    # x origin: around the median offset (coarse, 1 yd steps), then refined on the matches.
    cands = float(np.median(tru.x) - np.median(ox)) + np.arange(-8.0, 8.5, 1.0)
    for x0 in cands:
        d = np.hypot(ox[:, None] + x0 - tru.x.to_numpy()[None], oy[:, None] - tru.y.to_numpy()[None])
        r, c = linear_sum_assignment(d)
        x0r = x0 + float(np.median(tru.x.to_numpy()[c] - (ox[r] + x0)))
        d2 = np.hypot(ox[r] + x0r - tru.x.to_numpy()[c], oy[r] - tru.y.to_numpy()[c])
        med = float(np.median(d2))
        if med < best[0]:
            best = (med, x0r)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("tracking", type=Path)
    ap.add_argument("--game", type=int, required=True)
    ap.add_argument("--play", type=int, required=True)
    ap.add_argument("-o", "--out", type=Path, default=Path("validation"))
    ap.add_argument("--max-match-yd", type=float, default=3.0,
                    help="matches further apart than this are counted as misses, not errors")
    ap.add_argument("--time-offset", type=float, default=None,
                    help="skip the time search: official time (s from its first sample) at video t=0")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    report = json.loads(a.report.read_text())
    ours = load_ours(report)
    truth, events = load_truth(a.tracking, a.game, a.play)
    clip_len = float(report["frame_times_s"][-1])
    t_end = truth.t.max()

    # 1. Coarse search: time offset (video t=0 is official t=dt), field direction, x origin.
    sample_frames = np.unique(ours.frame)[:: max(1, len(np.unique(ours.frame)) // 12)]
    best = None
    dts = [a.time_offset] if a.time_offset is not None else np.arange(0.0, max(0.1, t_end - clip_len) + 0.01, 0.1)
    for dt in dts:
        for fx in (False, True):
            for fy in (False, True):
                costs, x0s = [], []
                for f in sample_frames:
                    o = ours[ours.frame == f]
                    tru = truth_at(truth, float(o.t.iloc[0]) + dt)
                    if len(o) < 5 or len(tru) < 5:
                        continue
                    c, x0 = match_cost(o, tru, fx, fy)
                    costs.append(c)
                    x0s.append(x0)
                if costs and (best is None or np.median(costs) < best[0]):
                    best = (float(np.median(costs)), dt, fx, fy, float(np.median(x0s)))
    assert best is not None, "no overlap between clip and tracking"
    # 2. Fine time search around the coarse optimum, x origin fixed per frame.
    _, dt0, fx, fy, x0 = best
    fine = []
    for dt in np.arange(dt0 - 0.1, dt0 + 0.1001, 0.01):
        cs = []
        for f in sample_frames:
            o = ours[ours.frame == f]
            tru = truth_at(truth, float(o.t.iloc[0]) + dt)
            if len(o) >= 5 and len(tru) >= 5:
                cs.append(match_cost(o, tru, fx, fy)[0])
        fine.append((float(np.median(cs)), dt))
    _, dt = min(fine)

    # 3. Match every mapped frame (one x origin for the whole clip: the registration is one
    #    relative frame per segment), then link tracks to players by majority.
    ox, oy = transform(ours.field_x_yd.to_numpy(), ours.field_y_yd.to_numpy(), fx, fy, x0)
    ours = ours.assign(X=ox, Y=oy)
    pairs = []
    for f, o in ours.groupby("frame"):
        tru = truth_at(truth, float(o.t.iloc[0]) + dt)
        if tru.empty:
            continue
        d = np.hypot(o.X.to_numpy()[:, None] - tru.x.to_numpy()[None], o.Y.to_numpy()[:, None] - tru.y.to_numpy()[None])
        r, c = linear_sum_assignment(d)
        for i, j in zip(r, c, strict=True):
            pairs.append((int(f), int(o.track_id.iloc[i]), tru.player.iloc[j], float(d[i, j])))
    pf = pd.DataFrame(pairs, columns=["frame", "track_id", "player", "d"])
    link = pf[pf.d <= a.max_match_yd].groupby("track_id").player.agg(lambda s: s.value_counts().index[0])
    # Re-fit the x origin on linked pairs (median), so the reported error isn't inflated by the coarse search.
    m = ours.merge(link.rename("player"), left_on="track_id", right_index=True)
    rows = []
    for _f, o in m.groupby("frame"):
        tru = truth_at(truth, float(o.t.iloc[0]) + dt).set_index("player")
        o = o[o.player.isin(tru.index)]
        rows.append(o.assign(tx=tru.loc[o.player, "x"].to_numpy(), ty=tru.loc[o.player, "y"].to_numpy(),
                             ts=tru.loc[o.player, "s"].to_numpy()))
    m = pd.concat(rows, ignore_index=True)
    shift = float(np.median(m.tx - m.X))
    m["X"] += shift
    m["err"] = np.hypot(m.X - m.tx, m.Y - m.ty)

    # Speeds the way the official data is sampled: our positions as 10 Hz medians, smoothed,
    # then differentiated. Samples implying more than a human top speed (11 yd/s,
    # about 22.5 mph) are identity switches or registration jumps: counted, then dropped.
    sp = []
    for tid, g in m.sort_values("t").groupby("track_id"):
        g = g.assign(bin=np.round(g.t * 10) / 10)
        b = g.groupby("bin").agg(X=("X", "median"), Y=("Y", "median"), ts=("ts", "median"),
                                 tx=("tx", "median"), ty=("ty", "median"), err=("err", "median"))
        if len(b) < 5:
            continue
        tt = b.index.to_numpy()
        # 0.5 s centred mean: position noise (~0.3 yd) over 0.2 s alone is ~3 mph of speed noise.
        bx = b.X.rolling(5, center=True, min_periods=1).mean().to_numpy()
        by = b.Y.rolling(5, center=True, min_periods=1).mean().to_numpy()
        v = np.hypot(np.gradient(bx, tt), np.gradient(by, tt))
        sp.append(b.assign(v=v, track_id=tid).reset_index().rename(columns={"bin": "t"}))
    s10 = pd.concat(sp, ignore_index=True)
    s10["jump"] = s10.v > MAX_HUMAN_YD_S
    jump_rate = float(s10.jump.mean())
    s10 = s10[~s10.jump]
    s10["v_err"] = s10.v - s10.ts

    good = m[m.err <= a.max_match_yd]
    sgood = s10[s10.err <= a.max_match_yd]
    snap = events.get("ball_snap")
    summary = {
        "game": a.game, "play": a.play,
        "time_offset_s": round(float(dt), 3),
        "video_t_at_snap_s": None if snap is None else round(float(snap - dt), 3),
        "flip_x": fx, "flip_y": fy,
        "players_official": int(truth.player.nunique()),
        "tracks_linked": int(link.size),
        "players_covered": int(link.nunique()),
        "samples": int(len(m)),
        "match_rate": round(float(len(good) / len(m)), 3),
        "position_error_yd": {"median": round(float(good.err.median()), 2), 
                              "p90": round(float(good.err.quantile(0.9)), 2),
                              "mean": round(float(good.err.mean()), 2)},
        "speed_samples_10hz": int(len(sgood)),
        "speed_jump_rate": round(jump_rate, 3),
        "speed_error_mph": {"median_abs": round(float(sgood.v_err.abs().median() * YD_S_TO_MPH), 2),
                            "p90_abs": round(float(sgood.v_err.abs().quantile(0.9) * YD_S_TO_MPH), 2),
                            "bias": round(float(sgood.v_err.median() * YD_S_TO_MPH), 2)},
        "top_speed_mph": {"ours": round(float(sgood.v.max() * YD_S_TO_MPH), 1),
                          "official": round(float(truth[(truth.t >= dt) & (truth.t <= dt + clip_len)].s.max()
                                                  * YD_S_TO_MPH), 1)},
    }
    (a.out / "validation.json").write_text(json.dumps(summary, indent=2))
    m.to_csv(a.out / "matched_samples.csv", index=False)
    print(json.dumps(summary, indent=2))
    _plot(m, good, sgood, truth, dt, clip_len, a.out)


def _plot(m: pd.DataFrame, good: pd.DataFrame, sgood: pd.DataFrame, truth: pd.DataFrame,
          dt: float, clip_len: float, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), dpi=150)
    # Paths: official (grey) vs ours (colour), over the clip window.
    tw = truth[(truth.t >= dt) & (truth.t <= dt + clip_len)]
    for _, g in tw.groupby("player"):
        ax[0].plot(g.x, g.y, color="#9aa0a6", lw=1.6)
    for _, g in m.groupby("track_id"):
        ax[0].plot(g.X, g.Y, color="#1a73e8", lw=0.9, alpha=0.85)
    ax[0].set_title("Paths: official (grey) vs nflclip (blue)")
    ax[0].set_xlabel("x (yd)")
    ax[0].set_ylabel("y (yd)")
    ax[0].set_aspect("equal")
    ax[1].hist(good.err, bins=40, color="#1a73e8")
    ax[1].axvline(good.err.median(), color="#202124", ls="--", lw=1)
    ax[1].set_title(f"Position error, median {good.err.median():.2f} yd")
    ax[1].set_xlabel("yards")
    ax[2].scatter(sgood.ts * YD_S_TO_MPH, sgood.v * YD_S_TO_MPH, s=4, alpha=0.35, color="#1a73e8")
    lim = max(sgood.ts.max(), sgood.v.max()) * YD_S_TO_MPH * 1.05
    ax[2].plot([0, lim], [0, lim], color="#202124", lw=1)
    ax[2].set_title(f"Speed at 10 Hz, median abs error {sgood.v_err.abs().median() * YD_S_TO_MPH:.1f} mph")
    ax[2].set_xlabel("official (mph)")
    ax[2].set_ylabel("nflclip (mph)")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "validation.png")


if __name__ == "__main__":
    main()
