"""Build one modelling table per model: rows, label, group (game) and season.

Labels come only from what happened on or after the play; features come only
from the whitelists in config (checked by ``config.check_features``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nflclip.pubmodels.config import PubModelsConfig

SCRIMMAGE_TYPES = {"pass", "run", "punt", "field_goal", "qb_kneel", "qb_spike", "no_play"}


@dataclass
class Table:
    name: str
    df: pd.DataFrame          # features + label + game_id + season
    label: str
    kind: str                 # "binary" | "multiclass" | "regression"
    train_seasons: tuple[int, int]
    # Optional label-shift correction: a column holding the expected label rate
    # for the row's season-to-date (see ``train.prior_shift``).
    prior_shift_col: str | None = None


def _in(df: pd.DataFrame, rng: tuple[int, int]) -> pd.Series:
    return df["season"].between(rng[0], rng[1])


# ------------------------------ expected points ------------------------------ #


def next_score_labels(df: pd.DataFrame, classes: tuple[str, ...]) -> pd.Series:
    """Class index of the next score in the same game half, from each play's offense.

    A scoring play is labelled with its own score. Plays after the last score of
    the half get ``no_score``. Overtime counts as its own half.
    """
    df = df.sort_values(["game_id", "play_id"])
    scorer = pd.Series(pd.NA, index=df.index, dtype="string")
    kind = pd.Series(pd.NA, index=df.index, dtype="string")
    td = (df["touchdown"] == 1) & df["td_team"].notna()
    fg = df["field_goal_result"] == "made"
    sf = df["safety"] == 1
    scorer[td] = df.loc[td, "td_team"]
    kind[td] = "td"
    scorer[fg] = df.loc[fg, "posteam"]
    kind[fg] = "fg"
    scorer[sf] = df.loc[sf, "defteam"]      # a safety scores for the defense
    kind[sf] = "safety"
    keys = [df["game_id"], df["game_half"]]
    nxt_scorer = scorer.groupby(keys).bfill()
    nxt_kind = kind.groupby(keys).bfill()
    lab = pd.Series("no_score", index=df.index, dtype="string")
    has = nxt_kind.notna() & df["posteam"].notna()
    own = has & (nxt_scorer == df["posteam"])
    lab[own] = nxt_kind[own]
    lab[has & ~own] = "opp_" + nxt_kind[has & ~own]
    idx = {c: i for i, c in enumerate(classes)}
    return lab.map(idx).astype(int).reindex(df.index)


def ep_table(plays: pd.DataFrame, cfg: PubModelsConfig) -> Table:
    df = plays.copy()
    df["ep_class"] = next_score_labels(df, cfg.ep.classes)
    keep = df["down"].between(1, 4) & df["play_type"].isin(SCRIMMAGE_TYPES) & df["posteam"].notna()
    keep &= df["yardline_100"].notna() & df["half_seconds_remaining"].notna()
    df = df[keep]
    return Table("ep", df, "ep_class", "multiclass", cfg.splits.train)


def epa_from_ep(plays: pd.DataFrame, ep: pd.Series, cfg: PubModelsConfig) -> pd.Series:
    """EPA = EP after the play minus EP before, from the offense's point of view.

    ``ep`` holds our model's EP for scrimmage states (index-aligned to ``plays``;
    NaN elsewhere). After a scoring play the score's points are used (TD 7,
    FG 3, safety -2 for the offense); otherwise the next scrimmage state in the
    same half, negated if possession changed; at the end of a half, 0.
    """
    pts = dict(zip(cfg.ep.classes, cfg.ep.points, strict=True))
    df = plays.sort_values(["game_id", "play_id"]).copy()
    df["ep_model"] = ep.reindex(df.index)
    state = df["ep_model"].notna()
    keys = [df["game_id"], df["game_half"]]
    nxt_ep = df["ep_model"].where(state).groupby(keys).shift(-1)
    nxt_team = df["posteam"].where(state).groupby(keys).shift(-1)
    # Look ahead to the next *state*, skipping rows with no state.
    nxt_ep = nxt_ep.groupby(keys).bfill()
    nxt_team = nxt_team.groupby(keys).bfill()
    after = np.where(nxt_team == df["posteam"], nxt_ep, -nxt_ep)
    after = pd.Series(after, index=df.index).fillna(0.0)
    td = (df["touchdown"] == 1) & df["td_team"].notna()
    after[td] = np.where(df.loc[td, "td_team"] == df.loc[td, "posteam"], pts["td"], pts["opp_td"])
    after[df["field_goal_result"] == "made"] = pts["fg"]
    after[df["safety"] == 1] = -pts["safety"]
    return (after - df["ep_model"]).where(state).reindex(plays.index)


# ------------------------------ pass outcomes -------------------------------- #


def _aimed_passes(plays: pd.DataFrame) -> pd.DataFrame:
    m = (plays["pass_attempt"] == 1) & (plays["sack"] != 1) & (plays["qb_spike"] != 1)
    m &= plays["air_yards"].notna() & plays["pass_location"].notna() & plays["down"].between(1, 4)
    return plays[m]


def completion_table(plays: pd.DataFrame, cfg: PubModelsConfig, ftn: bool) -> Table:
    df = _aimed_passes(plays)
    if ftn:
        df = df[df["has_ftn"]]
    df = df.assign(y=df["complete_pass"].astype(int))
    rng = cfg.splits.ftn_train if ftn else cfg.splits.train
    return Table("completion_ftn" if ftn else "completion", df, "y", "binary", rng)


def xyac_table(plays: pd.DataFrame, cfg: PubModelsConfig, ftn: bool) -> Table:
    df = _aimed_passes(plays)
    df = df[(df["complete_pass"] == 1) & df["yards_after_catch"].notna()]
    if ftn:
        df = df[df["has_ftn"]]
    df = df.assign(y=df["yards_after_catch"].astype(float))
    rng = cfg.splits.ftn_train if ftn else cfg.splits.train
    return Table("xyac_ftn" if ftn else "xyac", df, "y", "regression", rng)


def int_worthy_table(plays: pd.DataFrame, cfg: PubModelsConfig) -> Table:
    df = _aimed_passes(plays)
    df = df[df["has_ftn"] & df["is_interception_worthy"].notna()]
    df = df.assign(y=df["is_interception_worthy"].astype(int))
    return Table("int_worthy", df, "y", "binary", cfg.splits.ftn_train)


# ------------------------------- pre-snap ------------------------------------ #


def _scrimmage_run_pass(plays: pd.DataFrame) -> pd.DataFrame:
    m = plays["play_type"].isin(["pass", "run"]) & plays["down"].between(1, 4)
    m &= (plays["qb_kneel"] != 1) & (plays["qb_spike"] != 1) & (plays["two_point_attempt"] != 1)
    return plays[m]


def run_pass_table(plays: pd.DataFrame, cfg: PubModelsConfig) -> Table:
    df = _scrimmage_run_pass(plays)
    df = df.assign(y=(df["qb_dropback"] == 1).astype(int))
    return Table("run_pass", df, "y", "binary", cfg.splits.train)


def league_prior(df: pd.DataFrame, label: str, fallback: float) -> pd.Series:
    """League-wide rate of ``label`` over all EARLIER weeks of the same season.

    Week 1 uses the previous season's full rate (or ``fallback`` for the first
    season). Charting labels such as man/zone drift between seasons because of
    how they are recorded, so a model needs this to stay calibrated.
    """
    wk = df.groupby(["season", "week"])[label].agg(["sum", "count"]).reset_index().sort_values(["season", "week"])
    season_rate = df.groupby("season")[label].mean()
    grp = wk.groupby("season")
    wk["cs"] = grp["sum"].cumsum() - wk["sum"]
    wk["cn"] = grp["count"].cumsum() - wk["count"]
    prev = wk["season"].map(lambda s: season_rate.get(s - 1, fallback))
    wk["rate"] = np.where(wk["cn"] > 0, wk["cs"] / wk["cn"].clip(lower=1), prev)
    out = df[["season", "week"]].merge(wk[["season", "week", "rate"]], how="left")
    return pd.Series(out["rate"].to_numpy(), index=df.index)


def team_prior(df: pd.DataFrame, label: str, team_col: str, shrink: float, league: pd.Series) -> pd.Series:
    """A team's rate of ``label`` over its EARLIER weeks of the same season.

    Shrunk toward ``league`` (the league-to-date rate, see ``league_prior``) with
    ``shrink`` pseudo-plays. Uses no information from the current week or later.
    """
    tmp = df[["season", team_col, "week"]].assign(_y=df[label], _l=league)
    g = tmp.groupby(["season", team_col, "week"]).agg(s=("_y", "sum"), n=("_y", "count"), l=("_l", "first"))
    g = g.reset_index().sort_values(["season", team_col, "week"])
    grp = g.groupby(["season", team_col])
    g["prior_sum"] = grp["s"].cumsum() - g["s"]
    g["prior_n"] = grp["n"].cumsum() - g["n"]
    g["rate"] = (g["prior_sum"] + shrink * g["l"]) / (g["prior_n"] + shrink)
    out = tmp[["season", team_col, "week"]].merge(g[["season", team_col, "week", "rate"]], how="left")
    return pd.Series(out["rate"].to_numpy(), index=df.index)


def blitz_table(plays: pd.DataFrame, cfg: PubModelsConfig) -> Table:
    df = _scrimmage_run_pass(plays)
    df = df[df["has_ftn"] & df["n_blitzers"].notna()]
    df = df.assign(y=(df["n_blitzers"] > 0).astype(int))
    df["league_blitz_rate_prior"] = league_prior(df, "y", df.loc[_in(df, cfg.splits.ftn_train), "y"].mean())
    df["def_blitz_rate_prior"] = team_prior(df, "y", "defteam", cfg.team_prior.shrink_plays,
                                            df["league_blitz_rate_prior"])
    return Table("blitz", df, "y", "binary", cfg.splits.ftn_train)


def man_zone_table(plays: pd.DataFrame, cfg: PubModelsConfig) -> Table:
    df = _scrimmage_run_pass(plays)
    mz = df["defense_man_zone_type"].astype("string")
    df = df[mz.isin(["MAN_COVERAGE", "ZONE_COVERAGE"])]
    df = df.assign(y=(df["defense_man_zone_type"].astype("string") == "MAN_COVERAGE").astype(int))
    df["league_man_rate_prior"] = league_prior(df, "y", df.loc[_in(df, cfg.splits.coverage_train), "y"].mean())
    df["def_man_rate_prior"] = team_prior(df, "y", "defteam", cfg.team_prior.shrink_plays,
                                          df["league_man_rate_prior"])
    return Table("man_zone", df, "y", "binary", cfg.splits.coverage_train, prior_shift_col="league_man_rate_prior")
