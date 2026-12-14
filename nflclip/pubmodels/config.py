"""Load and validate config/pubmodels.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from nflclip.config import CONFIG_DIR, REPO_ROOT


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataCfg(_Cfg):
    dir: str
    release_url: str
    pbp_seasons: tuple[int, int]
    ftn_seasons: tuple[int, int]

    @property
    def path(self) -> Path:
        p = Path(self.dir)
        return p if p.is_absolute() else REPO_ROOT / p


class SplitsCfg(_Cfg):
    train: tuple[int, int]
    valid: tuple[int, int]
    test: tuple[int, int]
    ftn_train: tuple[int, int]
    coverage_train: tuple[int, int]

    @model_validator(mode="after")
    def _disjoint(self) -> SplitsCfg:
        for tr in (self.train, self.ftn_train, self.coverage_train):
            if tr[1] >= self.valid[0]:
                raise ValueError("training seasons must end before the validation season")
        if self.valid[1] >= self.test[0]:
            raise ValueError("validation seasons must end before the test season")
        return self


class GbmCfg(_Cfg):
    learning_rate: float
    max_iter: int
    max_leaf_nodes: int
    min_samples_leaf: int
    l2_regularization: float
    validation_fraction: float
    n_iter_no_change: int


class CalibrationCfg(_Cfg):
    method: str
    min_gain_logloss: float


class MetricsCfg(_Cfg):
    reliability_bins: int
    bootstrap_reps: int
    ece_max: float


class EpCfg(_Cfg):
    classes: tuple[str, ...]
    points: tuple[float, ...]
    baseline_yardline_bins: tuple[float, ...]
    baseline_ydstogo_bins: tuple[float, ...]


class FeaturesCfg(_Cfg):
    ep: tuple[str, ...]
    completion: tuple[str, ...]
    completion_ftn: tuple[str, ...]
    xyac: tuple[str, ...]
    xyac_ftn: tuple[str, ...]
    int_worthy: tuple[str, ...]
    run_pass: tuple[str, ...]
    blitz: tuple[str, ...]
    man_zone: tuple[str, ...]


class BlockedCfg(_Cfg):
    all: tuple[str, ...]
    presnap: tuple[str, ...]


class TeamPriorCfg(_Cfg):
    shrink_plays: float


class PubModelsConfig(_Cfg):
    data: DataCfg
    splits: SplitsCfg
    seed: int
    gbm: GbmCfg
    calibration: CalibrationCfg
    metrics: MetricsCfg
    ep: EpCfg
    air_yards_bins: tuple[float, ...]
    ydstogo_bins: tuple[float, ...]
    features: FeaturesCfg
    blocked: BlockedCfg
    team_prior: TeamPriorCfg


PRESNAP_MODELS = ("run_pass", "blitz", "man_zone")


def load_config(path: Path | None = None) -> PubModelsConfig:
    path = path or CONFIG_DIR / "pubmodels.yaml"
    with open(path) as f:
        return PubModelsConfig.model_validate(yaml.safe_load(f))


def check_features(cfg: PubModelsConfig, model: str) -> tuple[str, ...]:
    """Return the whitelisted features for ``model``; raise if any is blocked.

    Called by the unit test and again at training time, so a leaky column cannot
    reach a model by accident.
    """
    feats = tuple(getattr(cfg.features, model))
    blocked = set(cfg.blocked.all)
    if model in PRESNAP_MODELS:
        blocked |= set(cfg.blocked.presnap)
    bad = sorted(set(feats) & blocked)
    if bad:
        raise ValueError(f"leakage: model {model!r} uses blocked columns {bad}")
    return feats
