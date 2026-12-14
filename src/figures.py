"""Figures (§12) → results/figures/*.png at 150 dpi. Each figure reads saved tables, so figures can be
regenerated without re-running experiments. Missing inputs are skipped with a message."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

# validated categorical palette, assigned in fixed order; one colour per model in every figure
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_ORDER = ["logreg", "nb", "rf", "xgb", "svm"]
MODEL_COLOR = dict(zip(MODEL_ORDER, SERIES))
MODEL_SHORT = {"logreg": "LR", "nb": "NB", "rf": "RF", "xgb": "XGB", "svm": "SVM"}
MODEL_LABEL = {"logreg": "Logistic reg.", "nb": "Naive Bayes", "rf": "Random forest", "xgb": "XGBoost",
               "svm": "SVM (Nyström)"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9c9c9c"
METRIC_LABEL = {"precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 2, "font.size": 9, "text.color": INK,
})


def _save(fig, out: Path, name: str):
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] {name}")


def _need(*paths: Path) -> bool:
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"[figures] skip (missing {', '.join(p.name for p in missing)})")
    return not missing


def _models(df):
    return [m for m in MODEL_ORDER if m in set(df["model"])]


# 1 ---------------------------------------------------------------------------------------------
def fig_class_balance(t: Path, out: Path):
    if not _need(t / "population.csv"):
        return
    p = pd.read_csv(t / "population.csv")
    lab = {"all_registrations": "All\nregistrations", "day0": "Day 0", "early": "Early\n(1st deadline)",
           "frac:0.25": "25% of\ncourse", "midterm": "Midterm", "frac:0.75": "75% of\ncourse"}
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(p))
    ax.bar(x, p["at_risk_rate"], width=0.6, color=SERIES[0], edgecolor="white", linewidth=2)
    for i, (_, r) in enumerate(p.iterrows()):
        ax.text(i, r["at_risk_rate"] + 0.01, f"{r['at_risk_rate']:.1%}\nn={r['n']:,}", ha="center", va="bottom",
                fontsize=8, color=INK)
    ax.set_xticks(x, [lab.get(c, c) for c in p["cutoff"]])
    ax.set_ylim(0, max(p["at_risk_rate"]) * 1.25)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_ylabel("At-risk share (Fail + Withdrawn)")
    ax.set_title("Class balance: overall vs. the population still enrolled at each cutoff")
    ax.grid(axis="x", visible=False)
    _save(fig, out, "01_class_balance.png")


# 2 ---------------------------------------------------------------------------------------------
def fig_weekly_by_result(t: Path, out: Path):
    if not _need(t / "weekly_by_result.csv"):
        return
    w = pd.read_csv(t / "weekly_by_result.csv")
    w = w[w["week"] <= 38]
    order = ["Distinction", "Pass", "Fail", "Withdrawn"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, r in enumerate(order):
        g = w[w["final_result"] == r]
        ax.plot(g["week"], g["mean"], color=SERIES[i], label=r)
    ax.axvline(0, color=AXIS, lw=1, ls="--")
    ax.text(0.2, ax.get_ylim()[1] * 0.95, "course start", color=INK2, fontsize=8)
    ax.set_xlabel("Week of presentation (week 0 = start)")
    ax.set_ylabel("Mean clicks per student")
    ax.set_title("Weekly VLE clicks by final result (full course, all presentations)")
    ax.legend(loc="upper right", ncol=4)
    ax.set_xlim(-2, 39)
    _save(fig, out, "02_weekly_clicks_by_result.png")


# 3 ---------------------------------------------------------------------------------------------
def fig_archetypes(t: Path, out: Path):
    if not _need(t / "archetypes.csv"):
        return
    a = pd.read_csv(t / "archetypes.csv").sort_values("n", ascending=False)
    cc = sorted(c for c in a.columns if c.startswith("clicks_"))
    n = len(a)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.4), sharey=True)
    for i, (ax, (_, r)) in enumerate(zip(np.atleast_1d(axes), a.iterrows())):
        ax.plot(np.arange(len(cc)), r[cc].to_numpy(float), color=SERIES[0], marker="o", ms=3)
        ax.fill_between(np.arange(len(cc)), r[cc].to_numpy(float), color=SERIES[0], alpha=0.12)
        ax.set_title(f"{r['name']}", fontsize=10)
        ax.text(0.03, 0.96, f"n = {int(r['n']):,} ({r['share']:.1%})\nat-risk rate {r['at_risk_rate']:.1%}",
                transform=ax.transAxes, va="top", fontsize=8, color=INK)
        ax.set_xticks([0, len(cc) - 1], ["day −14", "midterm"])
        if i == 0:
            ax.set_ylabel("Mean clicks per time bin")
    ymax = float(a[cc].to_numpy(float).max())
    for ax in np.atleast_1d(axes):
        ax.set_ylim(-5, ymax * 1.35)
    fig.suptitle("Engagement archetypes (k-means on curve shape, k chosen by silhouette; "
                 "never-started kept separate)", fontsize=11, fontweight="bold", y=1.03)
    _save(fig, out, "03_archetypes.png")


# 4 ---------------------------------------------------------------------------------------------
def fig_main_results(t: Path, out: Path):
    if not _need(t / "main_summary.csv"):
        return
    s = pd.read_csv(t / "main_summary.csv")
    dummy = s[s["model"] == "dummy"]
    s = s.set_index("model").loc[_models(s.reset_index())]
    metrics = ["precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.16
    x = np.arange(len(metrics))
    for i, m in enumerate(s.index):
        means = [s.loc[m, f"{k}_mean"] for k in metrics]
        sds = [s.loc[m, f"{k}_sd_trials"] for k in metrics]
        sdf = [s.loc[m, f"{k}_sd_folds"] for k in metrics]
        pos = x + (i - 2) * w
        ax.bar(pos, means, width=w - 0.02, color=MODEL_COLOR[m], label=MODEL_LABEL[m], edgecolor="white", lw=1)
        ax.errorbar(pos, means, yerr=sdf, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    if len(dummy):
        ax.axhline(dummy["roc_auc_mean"].iloc[0], xmin=0.76, xmax=0.99, color=INK2, ls=":", lw=1.2)
        ax.text(x[-1] + 0.42, dummy["roc_auc_mean"].iloc[0] + 0.01, "dummy", fontsize=7, color=INK2, ha="right")
    ax.set_xticks(x, [METRIC_LABEL[k] for k in metrics])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score (positive class = at-risk)")
    ax.set_title("Main results at the midterm cutoff: 25 trials × 10-fold grouped CV, SMOTE in pipeline")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.text(1.0, -0.22, "Error bars: SD across all 250 folds (SD across trial means is ~10× smaller; see table)",
            transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "04_main_results.png")


# 5 ---------------------------------------------------------------------------------------------
def fig_roc(raw: Path, t: Path, out: Path):
    if not _need(raw / "oof_trial0.parquet"):
        return
    o = pd.read_parquet(raw / "oof_trial0.parquet")
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for m in _models(o):
        g = o[o["model"] == m]
        fpr, tpr, _ = roc_curve(g["label"], g["score"])
        from sklearn.metrics import roc_auc_score
        ax.plot(fpr, tpr, color=MODEL_COLOR[m], label=f"{MODEL_LABEL[m]} (AUC {roc_auc_score(g['label'], g['score']):.3f})")
    ax.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves (trial 0, out-of-fold)")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    _save(fig, out, "05_roc_curves.png")


# 6 ---------------------------------------------------------------------------------------------
def fig_waiting(t: Path, out: Path):
    if not _need(t / "ablation_waiting.csv"):
        return
    s = pd.read_csv(t / "ablation_waiting.csv").sort_values("cutoff_mean_day")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for m in _models(s):
        g = s[s["model"] == m]
        ax.errorbar(g["cutoff_mean_day"], g["roc_auc_mean"], yerr=g["roc_auc_sd_folds"], color=MODEL_COLOR[m],
                    marker="o", ms=6, capsize=2, label=MODEL_LABEL[m])
    g = s.drop_duplicates("setting")
    lab = {"day0": "day 0", "early": "1st deadline", "frac:0.25": "25%", "midterm": "midterm", "frac:0.75": "75%"}
    for _, r in g.iterrows():
        ax.annotate(f"{lab.get(r['setting'], r['setting'])}\n{r['at_risk_rate']:.0%} at-risk",
                    (r["cutoff_mean_day"], s["roc_auc_mean"].min() - 0.03), ha="center", va="top", fontsize=7,
                    color=INK2)
    ax.set_ylim(s["roc_auc_mean"].min() - 0.09, 1.0)
    ax.set_xlabel("Cutoff (mean day across presentations)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Cost of waiting: earlier warning vs. accuracy (5 trials × 10-fold)")
    ax.legend(loc="upper left")
    _save(fig, out, "06_cost_of_waiting.png")


# 7 ---------------------------------------------------------------------------------------------
def fig_smote(t: Path, out: Path):
    if not _need(t / "ablation_smote.csv"):
        return
    s = pd.read_csv(t / "ablation_smote.csv")
    if (t / "ablation_class_weight.csv").exists():
        cw = pd.read_csv(t / "ablation_class_weight.csv")
        s = pd.concat([s, cw[cw["setting"] == "class_weight"]])
    settings = [x for x in ["no_smote", "smote", "class_weight"] if x in set(s["setting"])]
    slab = {"no_smote": "No rebalancing", "smote": "SMOTE", "class_weight": "Class weights"}
    metrics = ["recall", "precision", "f1", "roc_auc"]
    models = _models(s)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=False)
    w = 0.26
    for ax, met in zip(axes, metrics):
        x = np.arange(len(models))
        for i, st in enumerate(settings):
            g = s[s["setting"] == st].set_index("model")
            vals = [g.loc[m, f"{met}_mean"] if m in g.index else np.nan for m in models]
            err = [g.loc[m, f"{met}_sd_folds"] if m in g.index else np.nan for m in models]
            ax.bar(x + (i - 1) * w, vals, width=w - 0.03, color=SERIES[i], label=slab[st], edgecolor="white")
            ax.errorbar(x + (i - 1) * w, vals, yerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)
        ax.set_xticks(x, [MODEL_SHORT[m] for m in models])
        ax.set_title(METRIC_LABEL[met])
        lo = np.nanmin(s[f"{met}_mean"])
        ax.set_ylim(max(0, lo - 0.15), 1.0)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", ncol=1)
    fig.suptitle("Class-imbalance handling (5 trials × 10-fold; NB has no class-weight option)", fontsize=11,
                 fontweight="bold", y=1.03)
    _save(fig, out, "07_smote_ablation.png")


# 8 ---------------------------------------------------------------------------------------------
def fig_importance(t: Path, out: Path):
    if not _need(t / "importance_permutation.csv"):
        return
    imp = pd.read_csv(t / "importance_permutation.csv")
    lr = pd.read_csv(t / "importance_logreg.csv") if (t / "importance_logreg.csv").exists() else None
    panels = [m for m in ["xgb", "rf"] if m in set(imp["model"])]
    n = len(panels) + (lr is not None)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.6))
    for ax, m in zip(np.atleast_1d(axes), panels):
        g = imp[imp["model"] == m].nsmallest(15, "rank").iloc[::-1]
        ax.barh(g["feature"], g["auc_drop_mean"], xerr=g["auc_drop_sd_folds"], color=MODEL_COLOR[m],
                ecolor=INK2, capsize=1.5, height=0.7)
        ax.set_title(f"{MODEL_LABEL[m]}: permutation importance")
        ax.set_xlabel("Drop in ROC-AUC when permuted (held-out folds)")
        ax.grid(axis="y", visible=False)
    if lr is not None:
        ax = np.atleast_1d(axes)[-1]
        g = lr.head(15).iloc[::-1]
        cols = [SERIES[7] if c > 0 else SERIES[0] for c in g["coef"]]
        ax.barh(g["feature"], g["coef"], color=cols, height=0.7)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title("Logistic regression: standardized coefficients")
        ax.set_xlabel("Coefficient (→ higher risk; red = raises, blue = lowers)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Top 15 features", fontsize=11, fontweight="bold", y=1.0)
    fig.tight_layout()
    _save(fig, out, "08_feature_importance.png")


# 9 ---------------------------------------------------------------------------------------------
def fig_calibration(t: Path, out: Path):
    if not _need(t / "reliability.csv"):
        return
    r = pd.read_csv(t / "reliability.csv")
    cal = pd.read_csv(t / "calibration.csv").set_index("model") if (t / "calibration.csv").exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, kind, title in [(axes[0], "raw", "Before calibration (raw probabilities)"),
                            (axes[1], "calibrated", "After isotonic calibration")]:
        g = r[r["kind"] == kind]
        for m in _models(g):
            h = g[g["model"] == m]
            lab = MODEL_LABEL[m]
            if cal is not None:
                b = cal.loc[m, "brier_raw" if kind == "raw" else "brier_calibrated"]
                if pd.notna(b):
                    lab += f" (Brier {b:.3f})"
            ax.plot(h["mean_pred"], h["frac_pos"], color=MODEL_COLOR[m], marker="o", ms=4, label=lab)
        ax.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Mean predicted probability")
        ax.legend(loc="upper left", fontsize=7)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Observed at-risk frequency")
    axes[0].text(0.98, 0.02, "SVM has no probabilities\nbefore calibration", ha="right", fontsize=7,
                 color=INK2, transform=axes[0].transAxes)
    fig.suptitle("Reliability (trial 0, out-of-fold)", fontsize=11, fontweight="bold")
    _save(fig, out, "09_calibration.png")


# 10 --------------------------------------------------------------------------------------------
def fig_eu(t: Path, out: Path, cfg: dict):
    if not _need(t / "eu_curves.csv"):
        return
    c = pd.read_csv(t / "eu_curves.csv")
    d = cfg["decision"]
    th = d["C"] / (d["e"] * d["V"])
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for m in _models(c):
        g = c[c["model"] == m]
        ax.plot(g["threshold"], 100 * g["net_utility"], color=MODEL_COLOR[m], label=MODEL_LABEL[m])
        i = g["net_utility"].idxmax()
        ax.plot(g.loc[i, "threshold"], 100 * g.loc[i, "net_utility"], "o", color=MODEL_COLOR[m], ms=8,
                mec="white", mew=2)
    for x, lab in [(th, f"C/(eV) = {th:.2f}"), (0.5, "0.5")]:
        ax.axvline(x, color=INK2, ls="--", lw=1)
        ax.text(x + 0.01, ax.get_ylim()[0] + 1, lab, fontsize=8, color=INK2)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlabel("Contact threshold on calibrated risk")
    ax.set_ylabel("Net utility per 100 students")
    ax.set_title(f"Expected net utility vs. threshold (C={d['C']:g}, V={d['V']:g}, e={d['e']:g}); dots = optimum")
    ax.legend(loc="upper right")
    _save(fig, out, "10_eu_vs_threshold.png")


# 11 --------------------------------------------------------------------------------------------
def fig_fairness(t: Path, out: Path):
    if not _need(t / "fairness.csv"):
        return
    f = pd.read_csv(t / "fairness.csv")
    g = f[(f["attribute"] == "imd_band") & (f["rule"] == "0.5")].copy()
    order = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%",
             "missing"]
    g["o"] = g["group"].map({k: i for i, k in enumerate(order)})
    g = g.sort_values("o")
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.26
    for i, (col, lab) in enumerate([("base_rate", "Actual at-risk rate"), ("positive_rate", "Flagged rate"),
                                    ("recall", "Recall")]):
        ax.bar(x + (i - 1) * w, g[col], width=w - 0.03, color=SERIES[i], label=lab, edgecolor="white")
    ax.set_xticks(x, g["group"])
    ax.set_xlabel("IMD band (0-10% = most deprived)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title(f"Fairness by deprivation band ({MODEL_LABEL.get(g['model'].iloc[0], g['model'].iloc[0])}, "
                 "threshold 0.5, trial-0 out-of-fold)")
    ax.legend(ncol=3, loc="upper right")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "11_fairness_imd.png")


# 12 --------------------------------------------------------------------------------------------
def fig_leakage(t: Path, out: Path):
    if not _need(t / "ablation_leakage_trap.csv"):
        return
    s = pd.read_csv(t / "ablation_leakage_trap.csv")
    models = _models(s)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    x = np.arange(len(models))
    w = 0.36
    for i, (st, lab, col) in enumerate([("honest_midterm", "Honest: data up to midterm", SERIES[0]),
                                        ("LEAKED_full_course", "LEAKED: whole-course clicks + assessments",
                                         SERIES[7])]):
        g = s[s["setting"] == st].set_index("model").loc[models]
        ax.bar(x + (i - 0.5) * w, g["roc_auc_mean"], width=w - 0.03, color=col, label=lab, edgecolor="white",
               hatch="//" if i else None)
        for xi, v in zip(x + (i - 0.5) * w, g["roc_auc_mean"]):
            ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [MODEL_LABEL[m] for m in models])
    ax.set_ylim(0.5, 1.03)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("The leakage trap: same students, features that peek past the cutoff")
    ax.legend(loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    ax.text(0.5, 0.42, "DEMONSTRATION — NOT A RESULT", transform=ax.transAxes, ha="center", va="center",
            fontsize=17, color=INK, alpha=0.55, rotation=12, fontweight="bold", zorder=10,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=SERIES[7], lw=1.5, alpha=0.85))
    ax.grid(axis="x", visible=False)
    _save(fig, out, "12_leakage_trap_DEMO.png")


def make_figures(cfg: dict, out: Path):
    out = Path(out)
    t, raw, f = out / "tables", out / "raw", out / "figures"
    f.mkdir(parents=True, exist_ok=True)
    fig_class_balance(t, f)
    fig_weekly_by_result(t, f)
    fig_archetypes(t, f)
    fig_main_results(t, f)
    fig_roc(raw, t, f)
    fig_waiting(t, f)
    fig_smote(t, f)
    fig_importance(t, f)
    fig_calibration(t, f)
    fig_eu(t, f, cfg)
    fig_fairness(t, f)
    fig_leakage(t, f)
