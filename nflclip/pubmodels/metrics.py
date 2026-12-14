"""Scoring rules, calibration summaries and game-level bootstrap intervals."""

from __future__ import annotations

import numpy as np

_EPS = 1e-6


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, _EPS, 1 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def row_losses(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row Brier and log loss (binary), for bootstrapping."""
    pc = np.clip(p, _EPS, 1 - _EPS)
    return (p - y) ** 2, -(y * np.log(pc) + (1 - y) * np.log(1 - pc))


def multiclass_log_loss_rows(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], _EPS, 1.0))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank AUC (Mann-Whitney), ties averaged."""
    from scipy.stats import rankdata

    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def reliability(y: np.ndarray, p: np.ndarray, bins: int) -> dict:
    """Equal-count bins: mean prediction, observed rate, count, and ECE."""
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, bins)
    mp, obs, n = [], [], []
    for c in chunks:
        if len(c) == 0:
            continue
        mp.append(float(p[c].mean()))
        obs.append(float(y[c].mean()))
        n.append(int(len(c)))
    mp_a, obs_a, n_a = np.array(mp), np.array(obs), np.array(n)
    ece = float(np.sum(n_a * np.abs(mp_a - obs_a)) / n_a.sum())
    return {"mean_pred": mp, "observed": obs, "count": n, "ece": ece}


def bootstrap_diff(groups: np.ndarray, a: np.ndarray, b: np.ndarray, reps: int, seed: int) -> dict:
    """95% interval for mean(a) - mean(b), resampling whole games.

    ``a`` and ``b`` are per-row losses on the same rows; ``groups`` the game ids.
    """
    _, gi = np.unique(groups, return_inverse=True)
    G = gi.max() + 1
    sa = np.bincount(gi, weights=a, minlength=G)
    sb = np.bincount(gi, weights=b, minlength=G)
    cnt = np.bincount(gi, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(reps, G))
    w = np.stack([np.bincount(d, minlength=G) for d in draws])
    diff = (w @ sa - w @ sb) / (w @ cnt)
    point = float((sa.sum() - sb.sum()) / cnt.sum())
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"diff": point, "lo95": float(lo), "hi95": float(hi), "games": int(G)}


def bootstrap_ratio_skill(groups: np.ndarray, a: np.ndarray, b: np.ndarray, reps: int, seed: int) -> dict:
    """Skill score 1 - mean(a)/mean(b) with a game-level 95% interval."""
    _, gi = np.unique(groups, return_inverse=True)
    G = gi.max() + 1
    sa = np.bincount(gi, weights=a, minlength=G)
    sb = np.bincount(gi, weights=b, minlength=G)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(reps, G))
    w = np.stack([np.bincount(d, minlength=G) for d in draws])
    ss = 1 - (w @ sa) / (w @ sb)
    lo, hi = np.percentile(ss, [2.5, 97.5])
    return {"skill": float(1 - sa.sum() / sb.sum()), "lo95": float(lo), "hi95": float(hi)}
