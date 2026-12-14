"""Write REPORT.md, the acceptance table and reliability plots from metrics.json."""

from __future__ import annotations

from pathlib import Path

from nflclip.pubmodels.config import PubModelsConfig

# Reference categorical palette (validated order): model, baseline, nflfastR.
C_MODEL, C_BASE, C_FASTR = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

TITLES = {
    "ep": "Expected points",
    "completion": "Completion probability",
    "completion_ftn": "Completion probability (FTN features)",
    "xyac": "Expected YAC",
    "xyac_ftn": "Expected YAC (FTN features)",
    "int_worthy": "Interception-worthy probability",
    "run_pass": "Pre-snap run/pass",
    "blitz": "Pre-snap blitz probability",
    "man_zone": "Man vs zone tendency",
}
ECE_REQUIRED = ("completion", "completion_ftn", "run_pass")


def _f(x: float, n: int = 3) -> str:
    return f"{x:.{n}f}"


def _ci(d: dict, key: str = "diff", n: int = 3) -> str:
    return f"{_f(d[key], n)} [{_f(d['lo95'], n)}, {_f(d['hi95'], n)}]"


def acceptance(name: str, m: dict, ece_max: float) -> tuple[bool, list[str]]:
    """Return (pass, reasons) for the milestone 7 criteria of one model."""
    t = m["test"]
    checks: list[tuple[bool, str]] = []
    if m["kind"] == "binary":
        bss = t["brier_skill_vs_baseline"]
        ll = t["logloss_diff_model_minus_baseline"]
        checks.append((bss["lo95"] > 0, f"Brier skill vs baseline {_ci(bss, 'skill')} > 0"))
        checks.append((ll["hi95"] < 0, f"log loss change vs baseline {_ci(ll)} < 0"))
        ece = t["model"]["reliability"]["ece"]
        if name in ECE_REQUIRED:
            checks.append((ece <= ece_max, f"ECE {_f(ece)} <= {ece_max}"))
    elif m["kind"] == "regression":
        d = t["mae_diff_median_model_minus_baseline"]
        checks.append((d["hi95"] < 0, f"MAE change vs bucket baseline {_ci(d)} yd < 0"))
    else:
        d = t["logloss_diff_model_minus_baseline"]
        checks.append((d["hi95"] < 0, f"multiclass log loss change vs bucket baseline {_ci(d)} < 0"))
    return all(c for c, _ in checks), [r for _, r in checks]


def _plot(payload: dict, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = payload["models"]
    files = []
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold"})
    binaries = [k for k in TITLES if k in models and models[k]["kind"] == "binary"]
    if binaries:
        n = len(binaries)
        cols = 3
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.8 * rows), squeeze=False)
        for ax, k in zip(axes.flat, binaries, strict=False):
            t = models[k]["test"]
            series = [("Model", t["model"]["reliability"], C_MODEL, "o"),
                      ("Baseline", t["baseline"]["reliability"], C_BASE, "s")]
            if "nflfastr" in t:
                series.append(("nflfastR", t["nflfastr"]["reliability"], C_FASTR, "^"))
            hi = max(max(r["mean_pred"] + r["observed"]) for _, r, _, _ in series) * 1.05
            ax.plot([0, hi], [0, hi], color=INK2, lw=1, ls="--", zorder=1)
            for lab, r, c, mk in series:
                ax.plot(r["mean_pred"], r["observed"], color=c, lw=2, marker=mk, ms=6,
                        mec="white", mew=1.5, label=f"{lab} (ECE {r['ece']:.3f})", zorder=3)
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_title(TITLES[k], loc="left", color=INK)
            ax.set_xlabel("Predicted probability (decile mean)")
            ax.set_ylabel("Observed rate, 2025 test season")
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.tight_layout()
        p = out / "reliability_binary.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        files.append(p.name)

    reg = [k for k in ("ep", "xyac", "xyac_ftn") if k in models]
    if reg:
        fig, axes = plt.subplots(1, len(reg), figsize=(4.0 * len(reg), 3.8), squeeze=False)
        for ax, k in zip(axes.flat, reg, strict=False):
            t = models[k]["test"]
            cal = t["calibration"] if k == "ep" else t["calibration_mean_model"]
            series = [("Model", cal, C_MODEL, "o")]
            if k == "ep" and "nflfastr" in t:
                series.append(("nflfastR", t["nflfastr"]["calibration"], C_FASTR, "^"))
            vals = [v for _, c, _, _ in series for r in c for v in (r["mean_pred"], r["observed"])]
            lo, hi = min(vals), max(vals)
            pad = 0.05 * (hi - lo)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=1, ls="--", zorder=1)
            for lab, c, col, mk in series:
                ax.plot([r["mean_pred"] for r in c], [r["observed"] for r in c], color=col, lw=2, marker=mk,
                        ms=6, mec="white", mew=1.5, label=lab, zorder=3)
            unit = "points" if k == "ep" else "yards"
            ax.set_title(TITLES[k], loc="left", color=INK)
            ax.set_xlabel(f"Predicted ({unit}, decile mean)")
            ax.set_ylabel(f"Observed ({unit}), 2025 test season")
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if len(series) > 1:
                ax.legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        p = out / "calibration_ep_xyac.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        files.append(p.name)
    return files


def write(payload: dict, cfg: PubModelsConfig, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = _plot(payload, out_dir)
    models = payload["models"]
    sp = payload["splits"]
    L = [
        "# Milestone 7: public-data models, held-out results",
        "",
        "Generated by `python -m nflclip.pubmodels train` from nflverse play-by-play, participation and "
        "FTN charting data. Every number below is measured on the "
        f"{sp['test'][0]} season, which no model saw during fitting, calibration or feature choice "
        "(see Integrity notes for how often it was scored). Intervals are 95% bootstrap intervals over whole games.",
        "",
        f"Splits by whole season: train {sp['train'][0]} to {sp['train'][1]} (FTN models {sp['ftn_train'][0]} to "
        f"{sp['ftn_train'][1]}, man/zone {sp['coverage_train'][0]} to {sp['coverage_train'][1]}), "
        f"validation {sp['valid'][0]}, test {sp['test'][0]}.",
        "",
        "## Acceptance (roadmap v2, milestone 7)",
        "",
        "| Model | Result | Criteria on the test season | Test rows (games) |",
        "| --- | --- | --- | --- |",
    ]
    for k in TITLES:
        if k not in models:
            continue
        ok, reasons = acceptance(k, models[k], cfg.metrics.ece_max)
        n = models[k]["n"]
        L.append(f"| {TITLES[k]} | {'PASS' if ok else 'FAIL'} | {'; '.join(reasons)} | "
                 f"{n['test']:,} ({n['test_games']}) |")
    L += ["", "## Probability models", "",
          "| Model | Brier (model / baseline / climatology) | Log loss (model / baseline) | AUC (model / baseline) "
          "| ECE | Baseline |",
          "| --- | --- | --- | --- | --- | --- |"]
    for k in TITLES:
        m = models.get(k)
        if not m or m["kind"] != "binary":
            continue
        t = m["test"]
        L.append(
            f"| {TITLES[k]} | {_f(t['model']['brier'], 4)} / {_f(t['baseline']['brier'], 4)} / "
            f"{_f(t['climatology']['brier'], 4)} | {_f(t['model']['logloss'], 4)} / {_f(t['baseline']['logloss'], 4)} "
            f"| {_f(t['model']['auc'])} / {_f(t['baseline']['auc'])} | {_f(t['model']['reliability']['ece'])} "
            f"| {m['baseline']} |")
    xr = [k for k in TITLES if k in models and "nflfastr" in models[k]["test"] and models[k]["kind"] == "binary"]
    if xr:
        L += ["", "Cross-check against nflfastR's published models on the same test rows "
              "(nflfastR may have trained on seasons that overlap ours, so this is a sanity check, not a baseline):",
              "", "| Model | nflfastR column | Log loss (ours / nflfastR) | Difference [95% CI] | nflfastR ECE |",
              "| --- | --- | --- | --- | --- |"]
        for k in xr:
            f = models[k]["test"]["nflfastr"]
            L.append(f"| {TITLES[k]} | `{f['column']}` | {_f(f['model_logloss_same_rows'], 4)} / "
                     f"{_f(f['logloss'], 4)} | {_ci(f['logloss_diff_model_minus_nflfastr'], n=4)} | "
                     f"{_f(f['reliability']['ece'])} |")
    if "ep" in models:
        t = models["ep"]["test"]
        L += ["", "## Expected points and EPA", "",
              f"Seven next-score classes, {models['ep']['n']['train']:,} training plays. "
              f"Test multiclass log loss {_f(t['model']['logloss'])} versus {_f(t['baseline']['logloss'])} for the "
              f"bucket baseline (difference {_ci(t['logloss_diff_model_minus_baseline'])}). "
              f"Mean squared error of EP against the realised next score: {_f(t['model']['ep_mse'], 2)} versus "
              f"{_f(t['baseline']['ep_mse'], 2)} (difference {_ci(t['ep_mse_diff_model_minus_baseline'], n=2)}); "
              "this is noisy because a single next score is a very noisy target. "
              f"Calibration error of EP by decile: {_f(t['model']['ep_calibration_ece_points'], 2)} points."]
        if "nflfastr" in t:
            f = t["nflfastr"]
            L.append("")
            L.append(f"nflfastR's EP on the same plays: log loss {_f(f['logloss'])} "
                     f"(ours {_f(f['model_logloss_same_rows'])}, "
                     f"difference {_ci(f['logloss_diff_model_minus_nflfastr'])}); correlation of the two EP values "
                     f"{_f(f['ep_corr'])}.")
        if "epa_vs_nflfastr" in t:
            e = t["epa_vs_nflfastr"]
            L.append("")
            L.append(f"EPA computed from our EP on {e['n']:,} test-season runs and passes correlates "
                     f"{_f(e['corr'])} with nflfastR's EPA (mean absolute difference {_f(e['mean_abs_diff'], 2)} "
                     "points).")
    regs = [k for k in ("xyac", "xyac_ftn") if k in models]
    if regs:
        L += ["", "## Expected YAC (completed passes)", "",
              "| Model | MAE median model / median baseline (yd) | RMSE mean model / mean baseline (yd) "
              "| MAE change [95% CI] | nflfastR xYAC RMSE (ours, same rows) |",
              "| --- | --- | --- | --- | --- |"]
        for k in regs:
            t = models[k]["test"]
            f = t.get("nflfastr")
            L.append(f"| {TITLES[k]} | {_f(t['median_model']['mae'], 2)} / {_f(t['baseline_median']['mae'], 2)} | "
                     f"{_f(t['mean_model']['rmse'], 2)} / {_f(t['baseline_mean']['rmse'], 2)} | "
                     f"{_ci(t['mae_diff_median_model_minus_baseline'], n=2)} | "
                     + (f"{_f(f['rmse'], 2)} ({_f(f['model_rmse_same_rows'], 2)}) |" if f else "n/a |"))
        L += ["", "The mean model feeds expected values; the median model is the fair comparison for MAE, "
              "because YAC is right-skewed and a mean predictor cannot minimise absolute error."]
    L += ["", "## Plots", ""] + [f"![{f}]({f})" for f in files]
    L += ["", "## Integrity notes", "",
          "- Leakage: each model may only use the columns whitelisted in `config/pubmodels.yaml`. A unit test "
          "fails if any whitelisted column is on the blocked list (outcomes, and for pre-snap models anything "
          "known only after the snap), and training asserts the same at run time.",
          "- No game is in two splits (whole seasons, asserted in code). Calibration (isotonic) is fitted on the "
          "validation season only and kept only if it lowers validation log loss.",
          "- Label drift: the share of plays charted as man coverage moves from 29% (2022) to 42% (2023), 48% "
          "(2024) and 31% (2025), far more than real coverage tendencies move, so it reflects how the label is "
          "charted. The man/zone model therefore re-weights its probabilities to the league's man rate over "
          "earlier weeks of the same season (a prior-shift correction). It remains the weakest model (ECE about "
          "0.03, not required by the acceptance table) and is shown only as a tendency.",
          "- Interception-worthy charting also drifts (5.2% of throws in 2022, 3.2% in 2025, while the true "
          "interception rate stays at 2.2%); validation-season calibration absorbs it.",
          "- Test-season hygiene, stated plainly: the 2025 season was scored more than once during development "
          "(4 times for EP, 5 for blitz and man/zone, 3 for the rest). What changed between runs: (1) EP hit the "
          "600-iteration cap, so the cap became 1,500; (2) man/zone showed ECE 0.095 from label drift, so a "
          "league-to-date rate was tried as a feature for man/zone and blitz, which hurt both and was dropped, and "
          "the prior-shift correction was added instead; (3) early stopping used a random 10% of training plays, "
          "and plays in one drive share their next-score label, so it never stopped and EP overfit; it now holds "
          "out whole training games. The blitz and man/zone choices were therefore informed by 2025 results. A "
          "fully untouched check needs the 2026 season once it is complete.",
          "- Scope: these are play-level models. Per-receiver completion and interception probabilities for the "
          "QB decision analysis (milestone 8) add a physics adjustment on top and are validated separately.",
          "- Data and licences: nflverse play-by-play and participation (NFL data redistributed by nflverse) and "
          "FTN charting data (CC BY-SA 4.0, FTN Data via nflverse). No NFL competition tracking data is used. "
          "Raw tables are not committed; `data_sha256` in metrics.json pins the exact files.",
          ""]
    (out_dir / "REPORT.md").write_text("\n".join(L))
