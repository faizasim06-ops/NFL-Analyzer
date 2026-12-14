"""Fit, calibrate and evaluate every Milestone 7 model.

Protocol, identical for every model:
1. Fit on the training seasons (early stopping on a slice of those seasons).
2. Fit an isotonic calibrator on the validation season; keep it only if it
   lowers validation log loss.
3. Score the test season once: model, baseline, and nflfastR's published model
   where one exists, with game-level bootstrap intervals for the differences.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from nflclip.pubmodels import metrics as M
from nflclip.pubmodels.config import PubModelsConfig, check_features
from nflclip.pubmodels.datasets import Table

log = logging.getLogger(__name__)

CATEGORICAL = ("pass_location", "qb_align", "qb_location")
NFLFASTR_XCHECK = {"completion": "cp", "completion_ftn": "cp", "run_pass": "xpass",
                   "xyac": "xyac_mean_yardage", "xyac_ftn": "xyac_mean_yardage"}


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def split(table: Table, cfg: PubModelsConfig) -> Split:
    s = table.df["season"]
    tr = table.df[s.between(*table.train_seasons)]
    va = table.df[s.between(*cfg.splits.valid)]
    te = table.df[s.between(*cfg.splits.test)]
    # Whole seasons, so no game can be in two splits; assert it anyway.
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not set(a["game_id"]) & set(b["game_id"]), "a game appears in two splits"
    return Split(tr, va, te)


class Featurizer:
    """Column selection plus fixed category levels learned from training rows."""

    def __init__(self, feats: tuple[str, ...]):
        self.feats = list(feats)
        self.levels: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame) -> Featurizer:
        for c in self.feats:
            if c in CATEGORICAL:
                self.levels[c] = sorted(df[c].dropna().astype(str).unique().tolist())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for c in self.feats:
            if c in CATEGORICAL:
                X[c] = pd.Categorical(df[c].astype("object").where(df[c].notna(), None), categories=self.levels[c])
            else:
                X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        return X


def _gbm_kwargs(cfg: PubModelsConfig) -> dict:
    g = cfg.gbm
    return dict(
        learning_rate=g.learning_rate, max_iter=g.max_iter, max_leaf_nodes=g.max_leaf_nodes,
        min_samples_leaf=g.min_samples_leaf, l2_regularization=g.l2_regularization,
        early_stopping=True, validation_fraction=g.validation_fraction,
        n_iter_no_change=g.n_iter_no_change, categorical_features="from_dtype", random_state=cfg.seed,
    )


def fit_grouped(est, X: pd.DataFrame, y: np.ndarray, games: pd.Series, cfg: PubModelsConfig):
    """Fit with early stopping on a held-out slice of whole TRAINING games.

    Plays in one drive share their next-score label, so a random row split
    would leak and early stopping would never stop. Holding out whole games
    keeps the stopping signal honest.
    """
    ug = np.sort(games.unique())
    rng = np.random.default_rng(cfg.seed)
    val_games = set(rng.choice(ug, size=max(1, int(len(ug) * cfg.gbm.validation_fraction)), replace=False))
    v = games.isin(val_games).to_numpy()
    return est.fit(X[~v], y[~v], X_val=X[v], y_val=y[v])


# --------------------------------- baselines --------------------------------- #


class BucketRate:
    """Mean label per bucket of one or two columns, Laplace-smoothed toward the overall mean."""

    def __init__(self, cols: dict[str, tuple[float, ...]], prior_n: float = 20.0):
        self.cols, self.prior_n = cols, prior_n

    def _key(self, df: pd.DataFrame) -> pd.Series:
        parts = [pd.cut(df[c], bins=list(b), include_lowest=True).astype(str) for c, b in self.cols.items()]
        k = parts[0]
        for p in parts[1:]:
            k = k + "|" + p
        return k

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> BucketRate:
        k = self._key(df)
        self.mean = float(np.mean(y))
        g = pd.DataFrame({"k": k.to_numpy(), "y": y}).groupby("k")["y"].agg(["sum", "count"])
        self.table = ((g["sum"] + self.prior_n * self.mean) / (g["count"] + self.prior_n)).to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._key(df).map(self.table).fillna(self.mean).to_numpy(dtype=float)


class DownDistanceLogit:
    """Run/pass baseline: logistic regression on down and distance only."""

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        d = df["down"].to_numpy()
        t = np.clip(df["ydstogo"].to_numpy(dtype=float), 1, 40)
        cols = [d == k for k in (2, 3, 4)] + [np.log(t)] + [(d == k) * np.log(t) for k in (2, 3, 4)]
        return np.column_stack(cols).astype(float)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> DownDistanceLogit:
        self.m = LogisticRegression(max_iter=1000).fit(self._X(df), y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba(self._X(df))[:, 1]


class Column:
    """Use an existing pre-snap column as the probability (team-tendency baseline)."""

    def __init__(self, col: str):
        self.col = col

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> Column:
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.col].to_numpy(dtype=float)


def baseline_for(name: str, cfg: PubModelsConfig):
    ay = cfg.air_yards_bins
    if name in ("completion", "completion_ftn", "int_worthy", "xyac", "xyac_ftn"):
        return BucketRate({"air_yards": ay}), "Mean by air-yards bucket (training seasons)"
    if name == "run_pass":
        return DownDistanceLogit(), "Down-and-distance logistic regression"
    if name == "blitz":
        return (BucketRate({"down": (0, 1, 2, 3, 4), "ydstogo": cfg.ydstogo_bins}),
                "Blitz rate by down and distance bucket")
    if name == "man_zone":
        return (Column("def_man_rate_prior"),
                "Defense's man rate in its earlier games this season (shrunk to league)")
    raise KeyError(name)


# ------------------------------ binary models -------------------------------- #


def prior_shift(p: np.ndarray, pi_train: float, pi_new: np.ndarray) -> np.ndarray:
    """Re-weight probabilities for a changed base rate (Saerens et al., 2002).

    p' = p*a / (p*a + (1-p)*b), with a = pi_new/pi_train, b = (1-pi_new)/(1-pi_train).
    Used when a label's base rate moves between seasons for reasons outside the
    features (for example a change in how coverage is charted).
    """
    a = pi_new / pi_train
    b = (1 - pi_new) / (1 - pi_train)
    return p * a / (p * a + (1 - p) * b)


@dataclass
class Result:
    name: str
    kind: str
    summary: dict = field(default_factory=dict)


def fit_binary(table: Table, cfg: PubModelsConfig, out_dir: Path) -> Result:
    feats = check_features(cfg, table.name)
    sp = split(table, cfg)
    fz = Featurizer(feats).fit(sp.train)
    ytr, yva, yte = (d[table.label].to_numpy() for d in (sp.train, sp.valid, sp.test))
    model = fit_grouped(HistGradientBoostingClassifier(**_gbm_kwargs(cfg)), fz.transform(sp.train), ytr,
                        sp.train["game_id"], cfg)
    pva_raw = model.predict_proba(fz.transform(sp.valid))[:, 1]
    pte_raw = model.predict_proba(fz.transform(sp.test))[:, 1]
    if table.prior_shift_col:
        pi_train = float(ytr.mean())
        pva_raw = prior_shift(pva_raw, pi_train, sp.valid[table.prior_shift_col].to_numpy(dtype=float))
        pte_raw = prior_shift(pte_raw, pi_train, sp.test[table.prior_shift_col].to_numpy(dtype=float))

    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(pva_raw, yva)
    # Validation gain is measured on the validation season itself; the test
    # season stays untouched. (Isotonic in-sample gain is optimistic, so require
    # a margin from config.)
    gain = M.log_loss(yva, pva_raw) - M.log_loss(yva, iso.predict(pva_raw))
    use_iso = gain > cfg.calibration.min_gain_logloss
    pte = iso.predict(pte_raw) if use_iso else pte_raw
    pva = iso.predict(pva_raw) if use_iso else pva_raw

    base, base_desc = baseline_for(table.name, cfg)
    base.fit(sp.train, ytr)
    bte = np.clip(base.predict(sp.test), 1e-4, 1 - 1e-4)
    clim = np.full_like(pte, ytr.mean())

    reps, seed, nb = cfg.metrics.bootstrap_reps, cfg.seed, cfg.metrics.reliability_bins
    g = sp.test["game_id"].to_numpy()
    b_m, l_m = M.row_losses(yte, pte)
    b_b, l_b = M.row_losses(yte, bte)
    b_c, _ = M.row_losses(yte, clim)
    s = {
        "label_rate": {"train": float(ytr.mean()), "valid": float(yva.mean()), "test": float(yte.mean())},
        "n": {"train": len(ytr), "valid": len(yva), "test": len(yte),
              "test_games": int(sp.test["game_id"].nunique())},
        "train_seasons": list(table.train_seasons),
        "features": list(feats),
        "iterations": int(model.n_iter_),
        "isotonic_used": bool(use_iso),
        "prior_shift_col": table.prior_shift_col,
        "isotonic_valid_logloss_gain": float(gain),
        "baseline": base_desc,
        "valid": {"model_brier": M.brier(yva, pva), "model_logloss": M.log_loss(yva, pva),
                  "ece": M.reliability(yva, pva, nb)["ece"]},
        "test": {
            "model": {"brier": M.brier(yte, pte), "logloss": M.log_loss(yte, pte), "auc": M.auc(yte, pte),
                      "reliability": M.reliability(yte, pte, nb)},
            "baseline": {"brier": M.brier(yte, bte), "logloss": M.log_loss(yte, bte), "auc": M.auc(yte, bte),
                         "reliability": M.reliability(yte, bte, nb)},
            "climatology": {"brier": M.brier(yte, clim), "logloss": M.log_loss(yte, clim)},
            "brier_skill_vs_baseline": M.bootstrap_ratio_skill(g, b_m, b_b, reps, seed),
            "brier_skill_vs_climatology": M.bootstrap_ratio_skill(g, b_m, b_c, reps, seed),
            "logloss_diff_model_minus_baseline": M.bootstrap_diff(g, l_m, l_b, reps, seed),
        },
    }
    xc = NFLFASTR_XCHECK.get(table.name)
    if xc and xc in sp.test:
        m = sp.test[xc].notna().to_numpy()
        pf = np.clip(sp.test[xc].to_numpy(dtype=float)[m], 1e-4, 1 - 1e-4)
        bm, lm = M.row_losses(yte[m], pte[m])
        bf, lf = M.row_losses(yte[m], pf)
        s["test"]["nflfastr"] = {
            "column": xc, "n": int(m.sum()), "brier": M.brier(yte[m], pf), "logloss": M.log_loss(yte[m], pf),
            "model_brier_same_rows": float(bm.mean()), "model_logloss_same_rows": float(lm.mean()),
            "reliability": M.reliability(yte[m], pf, nb),
            "logloss_diff_model_minus_nflfastr": M.bootstrap_diff(g[m], lm, lf, reps, seed),
            "note": "nflfastR's published model; its training data may overlap our training seasons",
        }
    joblib.dump({"featurizer": fz, "model": model, "isotonic": iso if use_iso else None, "baseline": base},
                out_dir / f"{table.name}.joblib")
    return Result(table.name, "binary", s)


def predict_binary(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    p = bundle["model"].predict_proba(bundle["featurizer"].transform(df))[:, 1]
    return bundle["isotonic"].predict(p) if bundle["isotonic"] is not None else p


# ------------------------------ regression (xYAC) ---------------------------- #


def fit_regression(table: Table, cfg: PubModelsConfig, out_dir: Path) -> Result:
    feats = check_features(cfg, table.name)
    sp = split(table, cfg)
    fz = Featurizer(feats).fit(sp.train)
    ytr, yva, yte = (d[table.label].to_numpy(dtype=float) for d in (sp.train, sp.valid, sp.test))
    kw = _gbm_kwargs(cfg)
    Xtr = fz.transform(sp.train)
    mean_m = fit_grouped(HistGradientBoostingRegressor(loss="squared_error", **kw), Xtr, ytr, sp.train["game_id"], cfg)
    med_m = fit_grouped(HistGradientBoostingRegressor(loss="absolute_error", **kw), Xtr, ytr, sp.train["game_id"], cfg)
    Xte = fz.transform(sp.test)
    pm, pmed = mean_m.predict(Xte), med_m.predict(Xte)
    base_mean = BucketRate({"air_yards": cfg.air_yards_bins}, prior_n=0).fit(sp.train, ytr)
    bm = base_mean.predict(sp.test)
    # Median-by-bucket baseline: the fair MAE comparison for the median model.
    k_tr = base_mean._key(sp.train)
    med_tab = pd.Series(ytr, index=k_tr.index).groupby(k_tr).median()
    bmed = base_mean._key(sp.test).map(med_tab).fillna(float(np.median(ytr))).to_numpy(dtype=float)
    reps, seed = cfg.metrics.bootstrap_reps, cfg.seed
    g = sp.test["game_id"].to_numpy()

    def errs(p):
        return {"mae": float(np.mean(np.abs(yte - p))), "rmse": float(np.sqrt(np.mean((yte - p) ** 2))),
                "bias": float(np.mean(p - yte))}

    # Calibration by decile of the mean prediction.
    order = np.argsort(pm)
    cal = [{"mean_pred": float(pm[c].mean()), "observed": float(yte[c].mean()), "count": int(len(c))}
           for c in np.array_split(order, cfg.metrics.reliability_bins)]
    s = {
        "n": {"train": len(ytr), "valid": len(yva), "test": len(yte), "test_games": int(sp.test["game_id"].nunique())},
        "train_seasons": list(table.train_seasons),
        "features": list(feats),
        "baseline": "Mean (and median) YAC by air-yards bucket (training seasons)",
        "test": {
            "mean_model": errs(pm), "median_model": errs(pmed),
            "baseline_mean": errs(bm), "baseline_median": errs(bmed),
            "mse_diff_mean_model_minus_baseline": M.bootstrap_diff(g, (yte - pm) ** 2, (yte - bm) ** 2, reps, seed),
            "mae_diff_median_model_minus_baseline": M.bootstrap_diff(
                g, np.abs(yte - pmed), np.abs(yte - bmed), reps, seed),
            "calibration_mean_model": cal,
        },
    }
    xc = NFLFASTR_XCHECK.get(table.name)
    if xc and xc in sp.test:
        m = sp.test[xc].notna().to_numpy()
        pf = sp.test[xc].to_numpy(dtype=float)[m]
        s["test"]["nflfastr"] = {"column": xc, "n": int(m.sum()),
                                 "mae": float(np.mean(np.abs(yte[m] - pf))),
                                 "rmse": float(np.sqrt(np.mean((yte[m] - pf) ** 2))),
                                 "model_rmse_same_rows": float(np.sqrt(np.mean((yte[m] - pm[m]) ** 2)))}
    joblib.dump({"featurizer": fz, "mean_model": mean_m, "median_model": med_m}, out_dir / f"{table.name}.joblib")
    return Result(table.name, "regression", s)


# ------------------------------- expected points ----------------------------- #


def _ep_calibration(pred: np.ndarray, realized: np.ndarray, bins: int) -> list[dict]:
    order = np.argsort(pred)
    return [{"mean_pred": float(pred[c].mean()), "observed": float(realized[c].mean()), "count": int(len(c))}
            for c in np.array_split(order, bins)]


def fit_ep(table: Table, cfg: PubModelsConfig, out_dir: Path) -> tuple[Result, dict]:
    feats = check_features(cfg, "ep")
    sp = split(table, cfg)
    fz = Featurizer(feats).fit(sp.train)
    K = len(cfg.ep.classes)
    pts = np.array(cfg.ep.points)
    ytr, yte = sp.train[table.label].to_numpy(), sp.test[table.label].to_numpy()
    model = fit_grouped(HistGradientBoostingClassifier(**_gbm_kwargs(cfg)), fz.transform(sp.train), ytr,
                        sp.train["game_id"], cfg)
    Pte = model.predict_proba(fz.transform(sp.test))

    # Baseline: class frequencies per (down, distance, field position) bucket.
    cols = {"down": (0, 1, 2, 3, 4), "ydstogo": cfg.ep.baseline_ydstogo_bins,
            "yardline_100": cfg.ep.baseline_yardline_bins}
    br = BucketRate(cols)
    k_tr, k_te = br._key(sp.train), br._key(sp.test)
    onehot = np.eye(K)[ytr]
    prior = onehot.mean(0)
    sums = pd.DataFrame(onehot, index=k_tr.index).groupby(k_tr).sum()
    cnt = sums.sum(1)
    tab = (sums.add(20 * prior, axis=1)).div(cnt + 20, axis=0)
    Bte = tab.reindex(k_te).to_numpy(dtype=float, copy=True)
    Bte[np.isnan(Bte).any(1)] = prior

    g = sp.test["game_id"].to_numpy()
    reps, seed = cfg.metrics.bootstrap_reps, cfg.seed
    lm, lb = M.multiclass_log_loss_rows(yte, Pte), M.multiclass_log_loss_rows(yte, Bte)
    realized = pts[yte]
    ep_m, ep_b = Pte @ pts, Bte @ pts
    cal = _ep_calibration(ep_m, realized, cfg.metrics.reliability_bins)
    s = {
        "n": {"train": len(ytr), "test": len(yte), "test_games": int(sp.test["game_id"].nunique())},
        "train_seasons": list(table.train_seasons), "features": list(feats), "classes": list(cfg.ep.classes),
        "iterations": int(model.n_iter_),
        "baseline": "Next-score class frequencies by down x distance x field-position bucket",
        "test": {
            "model": {"logloss": float(lm.mean()), "ep_mse": float(np.mean((realized - ep_m) ** 2)),
                      "ep_calibration_ece_points": float(sum(abs(c["mean_pred"] - c["observed"]) * c["count"]
                                                             for c in cal) / len(yte))},
            "baseline": {"logloss": float(lb.mean()), "ep_mse": float(np.mean((realized - ep_b) ** 2))},
            "logloss_diff_model_minus_baseline": M.bootstrap_diff(g, lm, lb, reps, seed),
            "ep_mse_diff_model_minus_baseline": M.bootstrap_diff(
                g, (realized - ep_m) ** 2, (realized - ep_b) ** 2, reps, seed),
            "calibration": cal,
        },
    }
    fcols = ["opp_td_prob", "opp_fg_prob", "opp_safety_prob", "no_score_prob", "safety_prob", "fg_prob", "td_prob"]
    F = sp.test[fcols].to_numpy(dtype=float)
    ok = ~np.isnan(F).any(1)
    if ok.any():
        F = F[ok] / F[ok].sum(1, keepdims=True)
        lf = M.multiclass_log_loss_rows(yte[ok], F)
        s["test"]["nflfastr"] = {
            "n": int(ok.sum()), "logloss": float(lf.mean()), "model_logloss_same_rows": float(lm[ok].mean()),
            "logloss_diff_model_minus_nflfastr": M.bootstrap_diff(g[ok], lm[ok], lf, reps, seed),
            "ep_corr": float(np.corrcoef(ep_m[ok], sp.test["ep"].to_numpy(dtype=float)[ok])[0, 1]),
            "calibration": _ep_calibration(F @ pts, realized[ok], cfg.metrics.reliability_bins),
            "note": "nflfastR's published EP model, a cross-check rather than a baseline",
        }
    bundle = {"featurizer": fz, "model": model, "points": pts}
    joblib.dump(bundle, out_dir / "ep.joblib")
    return Result("ep", "multiclass", s), bundle


def predict_ep(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    return bundle["model"].predict_proba(bundle["featurizer"].transform(df)) @ bundle["points"]
