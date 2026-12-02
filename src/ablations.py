"""Ablations (§10) on 5 trials × 10-fold (same splits/seeds as trials 0–4 of the main run), plus the
exact-vs-Nystroem SVM check (§7) and the leakage-trap demonstration (figure 12)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

from .cutoffs import build_population, compute_cutoffs
from .experiment import cv_splits, cv_tasks, fold_seed, pretty_table, run_tasks, summarize
from .features import build_feature_matrix
from .models import make_pipeline, predict_scores


def _cv(fs, cfg, models, label, setting, cols=None, **kw):
    r = cfg["_run"]
    tasks = cv_tasks(fs.X, fs.y, fs.student, models, cfg, r["abl_trials"], r["abl_folds"],
                     tags={"setting": setting}, cols=cols, **kw)
    df, _ = run_tasks(tasks, cfg.get("n_jobs", 1), label=f"{label}:{setting}", log_every=25)
    return df


def best_models(out: Path, cfg, n=2) -> list[str]:
    p = out / "tables" / "main_summary.csv"
    if p.exists():
        s = pd.read_csv(p)
        s = s[s["model"].isin(cfg["models"])].sort_values("roc_auc_mean", ascending=False)
        return list(s["model"].head(n))
    return ["xgb", "rf"][:n]


def _save(df, out, name, by=("setting", "model")):
    df.to_csv(out / "raw" / f"ablation_{name}_folds.csv", index=False)
    s = summarize(df, list(by))
    s.to_csv(out / "tables" / f"ablation_{name}.csv", index=False)
    print(f"[ablation:{name}] (SD across trial means)\n" + pretty_table(s, list(by)).to_string(index=False),
          flush=True)
    return s


# ---------------------------------------------------------------- 5. tuning
PARAM_SPACE = {
    "rf": {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [None, 10, 20, 30],
           "clf__min_samples_leaf": [1, 2, 5, 10], "clf__max_features": ["sqrt", 0.3, 0.5]},
    "xgb": {"clf__n_estimators": [200, 300, 500, 800], "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__learning_rate": [0.02, 0.05, 0.1, 0.2], "clf__subsample": [0.7, 0.8, 1.0],
            "clf__colsample_bytree": [0.5, 0.7, 0.8, 1.0], "clf__min_child_weight": [1, 3, 5, 10]},
}


def tuning(fs, cfg, out: Path):
    r = cfg["_run"]
    nj = cfg.get("n_jobs", 1)
    rows = []
    cols = list(fs.X.columns)
    splits = cv_splits(fs.y, fs.student, r["abl_folds"], 0)[: r.get("tuning_outer_folds") or None]
    for m in ["rf", "xgb"]:
        t0 = time.time()
        for f, (tr, te) in enumerate(splits):
            seed = fold_seed(cfg, 0, f)
            Xtr, ytr, gtr = fs.X.iloc[tr], fs.y[tr], fs.student[tr]
            inner = list(StratifiedGroupKFold(cfg["ablations"]["tuning_inner_folds"], shuffle=True,
                                              random_state=seed).split(Xtr, ytr, gtr))
            base = make_pipeline(m, cols, cfg, seed, y_train=ytr)
            search = RandomizedSearchCV(base, PARAM_SPACE[m], n_iter=r["tuning_iter"], scoring="roc_auc",
                                        cv=inner, n_jobs=nj, random_state=seed, refit=True)
            search.fit(Xtr, ytr)
            default = make_pipeline(m, cols, cfg, seed, y_train=ytr).fit(Xtr, ytr)
            rows.append({"model": m, "fold": f,
                         "auc_default": roc_auc_score(fs.y[te], predict_scores(default, fs.X.iloc[te])),
                         "auc_tuned": roc_auc_score(fs.y[te], predict_scores(search.best_estimator_,
                                                                             fs.X.iloc[te])),
                         "inner_best_auc": search.best_score_,
                         "best_params": str({k.replace("clf__", ""): v for k, v in search.best_params_.items()})})
            print(f"[ablation:tuning] {m} fold {f}: default {rows[-1]['auc_default']:.4f} "
                  f"tuned {rows[-1]['auc_tuned']:.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "raw" / "ablation_tuning_folds.csv", index=False)
    s = df.groupby("model").agg(auc_default_mean=("auc_default", "mean"), auc_default_sd=("auc_default", "std"),
                                auc_tuned_mean=("auc_tuned", "mean"), auc_tuned_sd=("auc_tuned", "std"),
                                n_folds=("fold", "size")).reset_index()
    s["gain"] = s["auc_tuned_mean"] - s["auc_default_mean"]
    gain = df.assign(g=df["auc_tuned"] - df["auc_default"]).groupby("model")["g"]
    s["gain_sd_folds"] = gain.std().values
    s["most_common_best_params"] = df.groupby("model")["best_params"].agg(lambda x: x.value_counts().index[0]).values
    s.to_csv(out / "tables" / "ablation_tuning.csv", index=False)
    print("[ablation:tuning]\n" + s.drop(columns="most_common_best_params").round(4).to_string(index=False))


# ---------------------------------------------------------------- exact SVM check
def _svm_fold(fs, tr, te, cfg, seed, models):
    rows = []
    cols = list(fs.X.columns)
    for m in models:
        pipe = make_pipeline(m, cols, cfg, seed, y_train=fs.y[tr])
        t0 = time.time()
        pipe.fit(fs.X.iloc[tr], fs.y[tr])
        rows.append({"model": m, "seed": seed, "fit_seconds": time.time() - t0,
                     "roc_auc": roc_auc_score(fs.y[te], predict_scores(pipe, fs.X.iloc[te]))})
    return rows


def exact_svm(fs, cfg, out: Path):
    r = cfg["_run"]
    n = min(r["exact_svm_rows"], len(fs.y))
    rng = np.random.default_rng(cfg.get("seed", 0))
    # stratified row subsample
    idx = np.concatenate([rng.choice(np.where(fs.y == c)[0], size=int(round(n * (fs.y == c).mean())),
                                     replace=False) for c in (0, 1)])
    sub = fs.subset(np.isin(np.arange(len(fs.y)), idx))
    jobs = []
    for t in range(r["exact_svm_trials"]):
        for f, (tr, te) in enumerate(cv_splits(sub.y, sub.student, r["abl_folds"], t)):
            jobs.append(delayed(_svm_fold)(sub, tr, te, cfg, fold_seed(cfg, t, f), ["svm", "svm_exact"]))
    rows = [x for res in Parallel(n_jobs=cfg.get("n_jobs", 1))(jobs) for x in res]
    df = pd.DataFrame(rows)
    df.to_csv(out / "raw" / "exact_svm_folds.csv", index=False)
    s = df.groupby("model").agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
                                fit_seconds_mean=("fit_seconds", "mean"), n_folds=("roc_auc", "size")).reset_index()
    s.insert(1, "n_rows", len(sub.y))
    s.to_csv(out / "tables" / "exact_svm_check.csv", index=False)
    print("[ablation:exact_svm]\n" + s.round(4).to_string(index=False), flush=True)


# ---------------------------------------------------------------- leakage trap (demonstration only)
def leakage_trap(tables, fs, cfg, out: Path):
    """Same midterm population, but features computed over the FULL course (clicks + assessments after
    the cutoff). This is a demonstration of what leakage does to the numbers, never a result."""
    r = cfg["_run"]
    cut = compute_cutoffs(tables, cfg["cutoff"])
    pop = build_population(tables, cut)
    leaky = build_feature_matrix(tables, cut, cfg, pop=pop, feature_cutoffs=compute_cutoffs(tables, "full"),
                                 spec="LEAKY_full_course")
    if len(leaky.y) != len(fs.y):                      # quick mode: same subsample as the honest set
        keep = pd.MultiIndex.from_frame(fs.meta[["code_module", "code_presentation", "id_student"]])
        mi = pd.MultiIndex.from_frame(leaky.meta[["code_module", "code_presentation", "id_student"]])
        leaky = leaky.subset(mi.isin(keep))
    models = ["logreg", "xgb"]
    honest = _cv(fs, cfg, models, "leakage_trap", "honest_midterm")
    leak = _cv(leaky, cfg, models, "leakage_trap", "LEAKED_full_course")
    _save(pd.concat([honest, leak]), out, "leakage_trap")


# ---------------------------------------------------------------- driver
def run_ablations(tables, fs, cfg, out: Path, which: list[str] | None = None):
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    models = cfg["models"]
    which = which or ["smote", "class_weight", "demographics", "waiting", "groups", "tuning", "exact_svm",
                      "leakage_trap"]
    all_cols = list(fs.X.columns)
    smote_df = None

    def smote_base():
        nonlocal smote_df
        if smote_df is None:
            smote_df = _cv(fs, cfg, models, "ablation", "smote")
        return smote_df

    if "smote" in which:
        none = _cv(fs, cfg, models, "ablation", "no_smote", balance="none")
        _save(pd.concat([smote_base(), none]), out, "smote")
    if "class_weight" in which:
        cw = _cv(fs, cfg, [m for m in models if m != "nb"], "ablation", "class_weight", balance="class_weight")
        _save(pd.concat([smote_base(), cw]), out, "class_weight")
    if "demographics" in which:
        no_a = _cv(fs, cfg, models, "ablation", "no_demographics", cols=fs.columns(("B", "C", "D", "E")))
        _save(pd.concat([smote_base().assign(setting="all_features"), no_a]), out, "demographics")
    if "groups" in which:
        dfs = [smote_base().assign(setting="all (A+B+C+D+E)")]
        for name, use in [("B", ("B",)), ("B+C", ("B", "C")), ("B+C+D", ("B", "C", "D"))]:
            dfs.append(_cv(fs, cfg, models, "ablation", name, cols=fs.columns(use)))
        _save(pd.concat(dfs), out, "feature_groups")
    if "waiting" in which:
        wm = list(dict.fromkeys(best_models(out, cfg, 2) + ["logreg"]))
        dfs = []
        for spec in cfg["_run"].get("waiting_cutoffs") or cfg["ablations"]["waiting_cutoffs"]:
            from .run import get_features
            f2 = fs if spec == cfg["cutoff"] else get_features(tables, cfg, spec)
            d = _cv(f2, cfg, wm, "waiting", spec)
            d["cutoff_mean_day"] = f2.meta["cutoff"].mean()
            d["n_population"] = len(f2.y)
            d["at_risk_rate"] = f2.y.mean()
            dfs.append(d)
        df = pd.concat(dfs)
        s = _save(df, out, "waiting")
        info = df.groupby("setting")[["cutoff_mean_day", "n_population", "at_risk_rate"]].first().reset_index()
        s.merge(info, on="setting").to_csv(out / "tables" / "ablation_waiting.csv", index=False)
    if "tuning" in which:
        tuning(fs, cfg, out)
    if "exact_svm" in which:
        exact_svm(fs, cfg, out)
    if "leakage_trap" in which:
        leakage_trap(tables, fs, cfg, out)
