"""Main experiment (§8): 25 trials × StratifiedGroupKFold(10) × 5 models, SMOTE inside the pipeline.

`fit_eval` / `run_tasks` are the shared engine used by splits.py, ablations.py and interpret.py too.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .models import make_pipeline, predict_scores

METRICS = ["precision", "recall", "f1", "roc_auc"]


def compute_metrics(y_true, y_pred, score) -> dict:
    y_true = np.asarray(y_true)
    return {"precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else np.nan}


def cv_splits(y, groups, n_folds: int, trial: int) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=trial)
    return list(skf.split(np.zeros(len(y)), y, groups))


def fold_seed(cfg: dict, trial: int, fold: int) -> int:
    return int(cfg.get("seed", 0) + 1000 * trial + fold)


def fit_eval(X: pd.DataFrame, y: np.ndarray, train, test, models: list[str], cfg: dict, seed: int,
             cols: list[str] | None = None, balance: str = "smote", use_cluster: bool = True,
             keep_scores: bool = False, tags: dict | None = None):
    """Fit every model on `train`, evaluate on `test`. Returns (metric rows, score frames)."""
    cols = list(X.columns) if cols is None else cols
    Xtr, Xte = X.iloc[train][cols], X.iloc[test][cols]
    ytr, yte = y[train], y[test]
    rows, scores = [], []
    for m in models:
        pipe = make_pipeline(m, cols, cfg, seed, balance=balance, y_train=ytr, use_cluster=use_cluster)
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        fit_s = time.time() - t0
        s = predict_scores(pipe, Xte)
        pred = pipe.predict(Xte)
        rows.append({**(tags or {}), "model": m, **compute_metrics(yte, pred, s), "fit_seconds": fit_s,
                     "n_train": len(train), "n_test": len(test)})
        if keep_scores:
            scores.append(pd.DataFrame({**(tags or {}), "row": np.asarray(test), "model": m,
                                        "score": s, "pred": pred, "label": yte}))
    return rows, scores


def run_tasks(tasks: list[dict], n_jobs: int, label: str = "", log_every: int = 10):
    """Run fit_eval kwargs in parallel (process-level), log progress, collect results."""
    t0 = time.time()
    rows, scores = [], []
    if n_jobs == 1:
        it = (fit_eval(**t) for t in tasks)
    else:
        it = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(delayed(fit_eval)(**t) for t in tasks)
    for i, (r, s) in enumerate(it, 1):
        rows += r
        scores += s
        if i % log_every == 0 or i == len(tasks):
            el = time.time() - t0
            print(f"[{label}] {i}/{len(tasks)} tasks  {el / 60:.1f} min elapsed, "
                  f"~{el / i * (len(tasks) - i) / 60:.1f} min left", flush=True)
    df = pd.DataFrame(rows)
    sort = [c for c in ["setting", "test_size", "repeat", "trial", "fold", "model"] if c in df.columns]
    df = df.sort_values(sort).reset_index(drop=True) if sort else df
    sc = pd.concat(scores, ignore_index=True) if scores else None
    return df, sc


def cv_tasks(X, y, groups, models, cfg, trials, folds, oof_trials=(), tags=None, **kw) -> list[dict]:
    tasks = []
    for t in range(trials):
        for f, (tr, te) in enumerate(cv_splits(y, groups, folds, t)):
            tasks.append(dict(X=X, y=y, train=tr, test=te, models=models, cfg=cfg,
                              seed=fold_seed(cfg, t, f), keep_scores=t in oof_trials,
                              tags={**(tags or {}), "trial": t, "fold": f}, **kw))
    return tasks


def summarize(folds: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Mean ± SD per model/metric.

    mean         = mean over all folds (= mean of trial means, folds per trial are equal)
    sd_trials    = SD across the trial-level means  (the headline SD)
    sd_folds     = SD across all individual folds
    """
    by = by or ["model"]
    out = []
    for keys, g in folds.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        tm = g.groupby("trial")[METRICS].mean() if "trial" in g.columns else g[METRICS]
        row = dict(zip(by, keys))
        row["n_trials"] = g["trial"].nunique() if "trial" in g.columns else 1
        row["n_folds"] = len(g)
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_sd_trials"] = tm[m].std(ddof=1) if len(tm) > 1 else np.nan
            row[f"{m}_sd_folds"] = g[m].std(ddof=1) if len(g) > 1 else np.nan
        if "fit_seconds" in g:
            row["fit_seconds_mean"] = g["fit_seconds"].mean()
        out.append(row)
    return pd.DataFrame(out)


def pretty_table(summary: pd.DataFrame, by: list[str] | None = None, sd: str = "sd_trials",
                 digits: int = 4) -> pd.DataFrame:
    by = by or ["model"]
    t = summary[by].copy()
    for m in METRICS:
        t[m] = [f"{a:.{digits}f} ± {b:.{digits}f}" for a, b in zip(summary[f"{m}_mean"], summary[f"{m}_{sd}"])]
    return t


def dummy_baseline(fs, cfg, trials: int, folds: int) -> pd.DataFrame:
    """Stratified dummy classifier on the same splits (acceptance criterion: all models beat it on AUC)."""
    from sklearn.dummy import DummyClassifier
    rows = []
    for t in range(trials):
        for f, (tr, te) in enumerate(cv_splits(fs.y, fs.student, folds, t)):
            d = DummyClassifier(strategy="stratified", random_state=fold_seed(cfg, t, f)).fit(
                np.zeros((len(tr), 1)), fs.y[tr])
            p = d.predict_proba(np.zeros((len(te), 1)))[:, 1]
            rows.append({"trial": t, "fold": f, "model": "dummy",
                         **compute_metrics(fs.y[te], (p >= 0.5).astype(int), p)})
    return pd.DataFrame(rows)


def run_main(fs, cfg: dict, out_dir: str | Path, trials: int, folds: int) -> pd.DataFrame:
    out_dir = Path(out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    models = cfg["models"]
    print(f"[main] {len(fs.y):,} rows × {fs.X.shape[1]} cols, at-risk rate {fs.y.mean():.4f}; "
          f"{trials} trials × {folds} folds × {len(models)} models", flush=True)
    t0 = time.time()
    tasks = cv_tasks(fs.X, fs.y, fs.student, models, cfg, trials, folds, oof_trials=(0,))
    folds_df, oof = run_tasks(tasks, cfg.get("n_jobs", 1), label="main")
    folds_df.to_csv(out_dir / "raw" / "main_folds.csv", index=False)
    oof = oof.merge(fs.meta[["code_module", "code_presentation"]].reset_index(names="row"), on="row")
    oof.to_parquet(out_dir / "raw" / "oof_trial0.parquet", index=False)

    summ = summarize(folds_df)
    dummy = summarize(dummy_baseline(fs, cfg, trials, folds))
    summ = pd.concat([summ, dummy], ignore_index=True)
    summ.to_csv(out_dir / "tables" / "main_summary.csv", index=False)
    pretty_table(summ).to_csv(out_dir / "tables" / "main_summary_pretty.csv", index=False)
    print(f"[main] done in {(time.time() - t0) / 60:.1f} min  (SD = across trial means)\n"
          + pretty_table(summ).to_string(index=False), flush=True)
    return summ
