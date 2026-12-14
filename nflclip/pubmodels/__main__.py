"""Command line: ``python -m nflclip.pubmodels {fetch,train} [--only NAME ...]``.

``train`` writes fitted models to ``out/m7/models`` (git-ignored) and the
held-out results to ``reports/m7`` (metrics.json, REPORT.md, reliability plots).
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time

import numpy as np
import pandas as pd
import sklearn

from nflclip.config import REPO_ROOT
from nflclip.pubmodels import datasets as D
from nflclip.pubmodels import report
from nflclip.pubmodels import train as T
from nflclip.pubmodels.config import load_config
from nflclip.pubmodels.data import fetch, load_plays, manifest

ALL = ("ep", "completion", "completion_ftn", "xyac", "xyac_ftn", "int_worthy", "run_pass", "blitz", "man_zone")


def _train(only: list[str] | None) -> None:
    cfg = load_config()
    out_models = REPO_ROOT / "out" / "m7" / "models"
    out_models.mkdir(parents=True, exist_ok=True)
    rep_dir = REPO_ROOT / "reports" / "m7"
    rep_dir.mkdir(parents=True, exist_ok=True)
    names = only or list(ALL)
    t0 = time.time()
    plays = load_plays(cfg)
    results: dict[str, dict] = {}
    mpath = rep_dir / "metrics.json"
    if only and mpath.exists():
        results = json.loads(mpath.read_text()).get("models", {})

    for name in names:
        t = time.time()
        if name == "ep":
            tab = D.ep_table(plays, cfg)
            res, bundle = T.fit_ep(tab, cfg, out_models)
            # EPA from our EP, cross-checked against nflfastR's EPA on test-season run/pass plays.
            ep_all = np.full(len(plays), np.nan)
            idx = tab.df.index
            ep_all[plays.index.get_indexer(idx)] = T.predict_ep(bundle, tab.df)
            epa = D.epa_from_ep(plays, pd.Series(ep_all, index=plays.index), cfg)
            te = plays["season"].between(*cfg.splits.test) & plays["play_type"].isin(["pass", "run"])
            te &= epa.notna() & plays["epa"].notna()
            a, b = epa[te].to_numpy(), plays.loc[te, "epa"].to_numpy(dtype=float)
            res.summary["test"]["epa_vs_nflfastr"] = {
                "n": int(te.sum()), "corr": float(np.corrcoef(a, b)[0, 1]),
                "mean_abs_diff": float(np.mean(np.abs(a - b))),
                "mean_ours": float(a.mean()), "mean_nflfastr": float(b.mean()),
            }
        elif name in ("completion", "completion_ftn"):
            res = T.fit_binary(D.completion_table(plays, cfg, ftn=name.endswith("ftn")), cfg, out_models)
        elif name in ("xyac", "xyac_ftn"):
            res = T.fit_regression(D.xyac_table(plays, cfg, ftn=name.endswith("ftn")), cfg, out_models)
        elif name == "int_worthy":
            res = T.fit_binary(D.int_worthy_table(plays, cfg), cfg, out_models)
        elif name == "run_pass":
            res = T.fit_binary(D.run_pass_table(plays, cfg), cfg, out_models)
        elif name == "blitz":
            res = T.fit_binary(D.blitz_table(plays, cfg), cfg, out_models)
        elif name == "man_zone":
            res = T.fit_binary(D.man_zone_table(plays, cfg), cfg, out_models)
        else:
            raise SystemExit(f"unknown model {name}")
        res.summary["seconds"] = round(time.time() - t, 1)
        results[name] = {"kind": res.kind, **res.summary}
        logging.info("%s done in %.0fs", name, time.time() - t)

    payload = {
        "generated_by": "python -m nflclip.pubmodels train",
        "seed": cfg.seed,
        "splits": cfg.splits.model_dump(),
        "data_sha256": manifest(cfg),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "models": results,
    }
    mpath.write_text(json.dumps(payload, indent=1, default=float))
    report.write(payload, cfg, rep_dir)
    logging.info("all done in %.0fs", time.time() - t0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(prog="python -m nflclip.pubmodels")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download nflverse tables and write the SHA-256 manifest")
    tr = sub.add_parser("train", help="fit, calibrate and evaluate the models")
    tr.add_argument("--only", nargs="*", choices=ALL)
    sub.add_parser("report", help="rebuild REPORT.md and plots from reports/m7/metrics.json")
    a = ap.parse_args()
    if a.cmd == "fetch":
        m = fetch(load_config())
        print(f"{len(m)} files ready")
    elif a.cmd == "train":
        _train(a.only)
    else:
        cfg = load_config()
        rep_dir = REPO_ROOT / "reports" / "m7"
        report.write(json.loads((rep_dir / "metrics.json").read_text()), cfg, rep_dir)


if __name__ == "__main__":
    main()
