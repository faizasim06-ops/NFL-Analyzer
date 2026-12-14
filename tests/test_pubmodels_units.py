"""Milestone 7 unit tests: leakage audit, labels, EPA bookkeeping, metrics.

These use tiny hand-built frames, so they need no downloaded data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nflclip.pubmodels import metrics as M
from nflclip.pubmodels.config import PRESNAP_MODELS, check_features, load_config
from nflclip.pubmodels.datasets import epa_from_ep, league_prior, next_score_labels, team_prior
from nflclip.pubmodels.train import prior_shift

CFG = load_config()
MODELS = ("ep", "completion", "completion_ftn", "xyac", "xyac_ftn", "int_worthy", "run_pass", "blitz", "man_zone")


@pytest.mark.parametrize("model", MODELS)
def test_no_blocked_feature_in_any_model(model):
    feats = check_features(CFG, model)
    assert feats, "empty feature list"
    assert not set(feats) & set(CFG.blocked.all)
    if model in PRESNAP_MODELS:
        assert not set(feats) & set(CFG.blocked.presnap)


def test_leakage_check_raises():
    bad = CFG.model_copy(update={"features": CFG.features.model_copy(
        update={"run_pass": (*CFG.features.run_pass, "n_pass_rushers")})})
    with pytest.raises(ValueError, match="leakage"):
        check_features(bad, "run_pass")


def test_splits_are_ordered_and_disjoint():
    s = CFG.splits
    assert s.train[1] < s.valid[0] <= s.valid[1] < s.test[0]
    assert s.ftn_train[1] < s.valid[0] and s.coverage_train[1] < s.valid[0]


def _game(rows):
    cols = ["play_id", "posteam", "defteam", "touchdown", "td_team", "field_goal_result", "safety"]
    df = pd.DataFrame(rows, columns=cols)
    df["game_id"] = "G"
    df["game_half"] = "Half1"
    return df


def test_next_score_labels_follow_offense():
    classes = CFG.ep.classes
    df = _game([
        (1, "A", "B", 0, None, None, 0),
        (2, "B", "A", 0, None, None, 0),
        (3, "B", "A", 1, "B", None, 0),   # B touchdown
        (4, "A", "B", 0, None, "made", 0),  # A field goal
        (5, "B", "A", 0, None, None, 0),  # nothing after: no score
    ])
    lab = [classes[i] for i in next_score_labels(df, classes)]
    assert lab == ["opp_td", "td", "td", "fg", "no_score"]


def test_safety_scores_for_defense():
    classes = CFG.ep.classes
    df = _game([(1, "A", "B", 0, None, None, 0), (2, "A", "B", 0, None, None, 1)])
    lab = [classes[i] for i in next_score_labels(df, classes)]
    assert lab == ["opp_safety", "opp_safety"]


def test_epa_bookkeeping():
    df = _game([
        (1, "A", "B", 0, None, None, 0),
        (2, "A", "B", 0, None, None, 0),
        (3, "B", "A", 0, None, None, 0),  # turnover before this play
        (4, "B", "A", 1, "B", None, 0),
    ])
    ep = pd.Series([1.0, 2.0, 0.5, 4.0], index=df.index)
    epa = epa_from_ep(df, ep, CFG).to_numpy()
    assert epa[0] == pytest.approx(1.0)          # 2.0 - 1.0
    assert epa[1] == pytest.approx(-0.5 - 2.0)   # possession change: -0.5 - 2.0
    assert epa[2] == pytest.approx(3.5)
    assert epa[3] == pytest.approx(7.0 - 4.0)    # touchdown worth 7


def test_team_and_league_priors_use_only_earlier_weeks():
    df = pd.DataFrame({"season": [2024] * 6, "week": [1, 1, 2, 2, 3, 3],
                       "defteam": ["X", "Y", "X", "Y", "X", "Y"], "y": [1, 0, 1, 0, 0, 0]})
    lg = league_prior(df, "y", fallback=0.25)
    assert lg.iloc[0] == 0.25                       # week 1: no earlier weeks this season
    assert lg.iloc[2] == pytest.approx(0.5)         # week 2 sees week 1 only
    tp = team_prior(df, "y", "defteam", shrink=0.0, league=lg)
    assert tp.iloc[4] == pytest.approx(1.0)         # X before week 3: 2 of 2
    assert tp.iloc[5] == pytest.approx(0.0)


def test_prior_shift_identity_and_direction():
    p = np.array([0.2, 0.5, 0.8])
    assert np.allclose(prior_shift(p, 0.4, np.full(3, 0.4)), p)
    assert (prior_shift(p, 0.4, np.full(3, 0.5)) > p).all()


def test_metrics_basics():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.9, 0.8, 0.3])
    assert M.brier(y, p) == pytest.approx(np.mean((p - y) ** 2))
    assert M.auc(y, p) == 1.0
    rel = M.reliability(y, p, bins=2)
    assert sum(rel["count"]) == 4 and rel["ece"] >= 0
    b = M.bootstrap_diff(np.array(["a", "a", "b", "b"]), p * 0, p, reps=50, seed=0)
    assert b["lo95"] <= b["diff"] <= b["hi95"]
