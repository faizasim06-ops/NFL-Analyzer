"""Download and load nflverse tables (play-by-play, participation, FTN charting).

Files are fetched once into ``data.dir`` from the public nflverse release
assets and recorded with their SHA-256 in ``MANIFEST.json`` so every reported
number can be tied to the exact bytes it came from.
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from nflclip.pubmodels.config import PubModelsConfig

log = logging.getLogger(__name__)

# release tag -> (asset name pattern, local name pattern)
_ASSETS = {
    "pbp": ("pbp/play_by_play_{y}.parquet", "pbp_{y}.parquet"),
    "part": ("pbp_participation/pbp_participation_{y}.parquet", "part_{y}.parquet"),
    "ftn": ("ftn_charting/ftn_charting_{y}.parquet", "ftn_{y}.parquet"),
}

# Play-by-play columns we keep (the full table has ~370).
PBP_COLS = [
    "game_id", "play_id", "season", "season_type", "week", "game_half", "qtr", "posteam", "defteam",
    "home_team", "down", "ydstogo", "yardline_100", "goal_to_go", "half_seconds_remaining",
    "game_seconds_remaining", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "score_differential", "play_type", "shotgun", "no_huddle", "qb_dropback", "qb_kneel", "qb_spike",
    "qb_scramble", "sack", "pass_attempt", "rush_attempt", "complete_pass", "interception",
    "air_yards", "yards_after_catch", "pass_location", "touchdown", "td_team", "field_goal_result",
    "safety", "two_point_attempt", "extra_point_attempt", "roof", "wind", "spread_line", "total_line",
    "yards_gained", "epa", "ep", "cp", "xpass", "xyac_mean_yardage",
    "no_score_prob", "opp_fg_prob", "opp_safety_prob", "opp_td_prob", "fg_prob", "safety_prob", "td_prob",
]
PART_COLS = [
    "nflverse_game_id", "play_id", "offense_formation", "offense_personnel", "defenders_in_box",
    "defense_personnel", "was_pressure", "defense_man_zone_type",
]
FTN_COLS = [
    "nflverse_game_id", "nflverse_play_id", "qb_location", "n_offense_backfield", "n_defense_box",
    "is_no_huddle", "is_motion", "is_play_action", "is_screen_pass", "is_qb_out_of_pocket",
    "is_interception_worthy", "is_throw_away", "n_blitzers", "n_pass_rushers",
]


def _seasons(rng: tuple[int, int]) -> range:
    return range(rng[0], rng[1] + 1)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def planned_files(cfg: PubModelsConfig) -> list[tuple[str, str]]:
    """(url, local name) for every file the models need."""
    out = []
    for kind, rng in (("pbp", cfg.data.pbp_seasons), ("part", cfg.data.pbp_seasons), ("ftn", cfg.data.ftn_seasons)):
        remote, local = _ASSETS[kind]
        for y in _seasons(rng):
            out.append((f"{cfg.data.release_url}/{remote.format(y=y)}", local.format(y=y)))
    return out


def fetch(cfg: PubModelsConfig, force: bool = False) -> dict[str, str]:
    """Download missing files and (re)write the SHA-256 manifest."""
    d = cfg.data.path
    d.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}
    for url, name in planned_files(cfg):
        dest = d / name
        if force or not dest.exists():
            log.info("downloading %s", url)
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https host from config
            tmp.rename(dest)
        manifest[name] = _sha256(dest)
    (d / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def manifest(cfg: PubModelsConfig) -> dict[str, str]:
    p = cfg.data.path / "MANIFEST.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _read(cfg: PubModelsConfig, name: str, cols: list[str]) -> pd.DataFrame:
    p = cfg.data.path / name
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m nflclip.pubmodels fetch` first")
    have = pd.read_parquet(p, columns=None).columns
    return pd.read_parquet(p, columns=[c for c in cols if c in have])


def _parse_personnel(s: pd.Series, keys: tuple[str, ...]) -> pd.DataFrame:
    """'1 RB, 1 TE, 3 WR' -> counts per position key (NaN when missing)."""
    out = {}
    s = s.astype("string")
    for k in keys:
        out[k] = pd.to_numeric(s.str.extract(rf"(\d+)\s*{k}\b", expand=False), errors="coerce")
        # A listed personnel string without this group means zero of it.
        out[k] = out[k].where(s.isna() | (s == "") | out[k].notna(), 0)
    return pd.DataFrame(out, index=s.index)


def load_plays(cfg: PubModelsConfig) -> pd.DataFrame:
    """All seasons of play-by-play joined with participation and FTN charting.

    Join keys are (game id, play id); every pbp row is kept (left joins).
    """
    frames = []
    ftn_years = set(_seasons(cfg.data.ftn_seasons))
    for y in _seasons(cfg.data.pbp_seasons):
        pbp = _read(cfg, f"pbp_{y}.parquet", PBP_COLS)
        part = _read(cfg, f"part_{y}.parquet", PART_COLS).rename(columns={"nflverse_game_id": "game_id"})
        part["play_id"] = pd.to_numeric(part["play_id"], errors="coerce")
        part = part.dropna(subset=["play_id"]).drop_duplicates(["game_id", "play_id"])
        df = pbp.merge(part, on=["game_id", "play_id"], how="left", validate="one_to_one")
        if y in ftn_years:
            ftn = _read(cfg, f"ftn_{y}.parquet", FTN_COLS).rename(
                columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}
            )
            ftn["play_id"] = pd.to_numeric(ftn["play_id"], errors="coerce")
            ftn = ftn.dropna(subset=["play_id"]).drop_duplicates(["game_id", "play_id"])
            df = df.merge(ftn, on=["game_id", "play_id"], how="left", validate="one_to_one")
            df["has_ftn"] = df["qb_location"].notna()
        else:
            df["has_ftn"] = False
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return add_common_features(df)


def add_common_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["roof_closed"] = df["roof"].isin(["dome", "closed"]).astype(float)
    df["air_minus_togo"] = df["air_yards"] - df["ydstogo"]
    df["goal_to_go"] = df["goal_to_go"].astype(float)
    # Participation formation changed meaning in 2023 (from formation names to QB
    # alignment). Harmonise both to QB alignment.
    form = df["offense_formation"].astype("string").str.upper()
    align = pd.Series(pd.NA, index=df.index, dtype="string")
    align[form.isin(["SHOTGUN", "EMPTY"])] = "shotgun"
    align[form == "PISTOL"] = "pistol"
    align[form.isin(["UNDER CENTER", "SINGLEBACK", "I_FORM", "JUMBO", "WILDCAT", "ACE"])] = "under_center"
    df["qb_align"] = align
    off = _parse_personnel(df["offense_personnel"], ("RB", "TE", "WR"))
    dfn = _parse_personnel(df["defense_personnel"], ("DL", "LB", "DB"))
    df[["n_rb", "n_te", "n_wr"]] = off.to_numpy()
    df[["n_dl", "n_lb", "n_db"]] = dfn.to_numpy()
    df["was_pressure"] = df["was_pressure"].astype("float")
    home = df["posteam"] == df["home_team"]
    # nflverse spread_line is home-team margin; express it for the offense.
    df["spread_line_pos"] = np.where(home, df["spread_line"], -df["spread_line"])
    for c in ("is_no_huddle", "is_motion", "is_play_action", "is_screen_pass", "is_qb_out_of_pocket",
              "is_interception_worthy", "is_throw_away"):
        if c in df:
            df[c] = df[c].astype("float")
    if "n_blitzers" in df:
        for c in ("n_blitzers", "n_pass_rushers", "n_offense_backfield", "n_defense_box"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["qb_location"] = df["qb_location"].astype("string").replace({"0": pd.NA})
    return df
