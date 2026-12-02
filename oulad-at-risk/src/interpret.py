"""Interpretation and decision analysis (§11).

Outputs (results/tables unless noted):
  calibration.csv, reliability.csv, raw/oof_calibrated_trial0.parquet
  eu_curves.csv, eu_thresholds.csv, capacity.csv, fairness.csv
  importance_permutation.csv, importance_logreg.csv
  results/dashboard/data.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .clusters import fit_archetypes
from .decision import capacity_table, eu_threshold, utility_curve
from .experiment import cv_splits, fold_seed
from .models import feature_names_out, make_pipeline, predict_scores

KEY_FEATURES = ["clicks_total", "active_days", "days_since_last_active", "submit_ratio", "weighted_score",
                "forum_clicks"]


def best_model(out: Path, cfg) -> str:
    s = pd.read_csv(out / "tables" / "main_summary.csv")
    s = s[s["model"].isin(cfg["models"])]
    return str(s.sort_values("roc_auc_mean", ascending=False)["model"].iloc[0])


# ---------------------------------------------------------------- calibration
def ece(y, p, bins=10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(np.abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def reliability(y, p, bins=10) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return pd.DataFrame([{"bin": b, "mean_pred": p[idx == b].mean(), "frac_pos": y[idx == b].mean(),
                          "n": int((idx == b).sum())} for b in range(bins) if (idx == b).any()])


def _calibrated_fold(fs, tr, te, f, cfg, models):
    seed = fold_seed(cfg, 0, f)
    Xtr, ytr, gtr = fs.X.iloc[tr], fs.y[tr], fs.student[tr]
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr, gtr))
    out = []
    for m in models:
        base = make_pipeline(m, list(fs.X.columns), cfg, seed, y_train=ytr)
        cal = CalibratedClassifierCV(base, method="isotonic", cv=inner, ensemble=False).fit(Xtr, ytr)
        out.append(pd.DataFrame({"row": te, "model": m, "prob_cal": cal.predict_proba(fs.X.iloc[te])[:, 1],
                                 "label": fs.y[te]}))
    return pd.concat(out)


def calibration(fs, cfg, out: Path, oof: pd.DataFrame) -> pd.DataFrame:
    """Isotonic CalibratedClassifierCV (ensemble=False, grouped inner 3-fold) inside each trial-0 outer fold."""
    r = cfg["_run"]
    splits = cv_splits(fs.y, fs.student, r["folds"], 0)
    t0 = time.time()
    parts = Parallel(n_jobs=cfg.get("n_jobs", 1))(
        delayed(_calibrated_fold)(fs, tr, te, f, cfg, cfg["models"]) for f, (tr, te) in enumerate(splits))
    cal = pd.concat(parts, ignore_index=True)
    cal = cal.merge(oof[["row", "model", "score", "code_module", "code_presentation"]], on=["row", "model"])
    cal.to_parquet(out / "raw" / "oof_calibrated_trial0.parquet", index=False)
    print(f"[interpret] calibration fits done in {(time.time() - t0) / 60:.1f} min", flush=True)
    rows, rel = [], []
    for m, g in cal.groupby("model"):
        raw_is_prob = m != "svm"
        r_ = {"model": m, "auc_raw": roc_auc_score(g["label"], g["score"]),
              "auc_calibrated": roc_auc_score(g["label"], g["prob_cal"]),
              "brier_calibrated": brier_score_loss(g["label"], g["prob_cal"]),
              "ece_calibrated": ece(g["label"], g["prob_cal"])}
        if raw_is_prob:
            r_["brier_raw"] = brier_score_loss(g["label"], g["score"])
            r_["ece_raw"] = ece(g["label"], g["score"])
            rel.append(reliability(g["label"], g["score"]).assign(model=m, kind="raw"))
        rel.append(reliability(g["label"], g["prob_cal"]).assign(model=m, kind="calibrated"))
        rows.append(r_)
    t = pd.DataFrame(rows)
    t.to_csv(out / "tables" / "calibration.csv", index=False)
    pd.concat(rel).to_csv(out / "tables" / "reliability.csv", index=False)
    print("[interpret] calibration\n" + t.round(4).to_string(index=False), flush=True)
    return cal


# ---------------------------------------------------------------- expected utility + capacity
def decision_analysis(cal: pd.DataFrame, oof: pd.DataFrame, cfg, out: Path):
    d = cfg["decision"]
    C, V, e = d["C"], d["V"], d["e"]
    t_theory = eu_threshold(C, V, e)
    curves, summ = [], []
    for m, g in cal.groupby("model"):
        cur = utility_curve(g["label"], g["prob_cal"], C, V, e).assign(model=m)
        curves.append(cur)
        i_eu = cur["net_utility"].idxmax()
        i_f1 = cur["f1"].idxmax()
        for kind, t in [("eu_optimal", cur.loc[i_eu, "threshold"]), ("theory_C/(eV)", round(t_theory, 2)),
                        ("default_0.5", 0.5), ("f1_optimal", cur.loc[i_f1, "threshold"])]:
            row = cur.loc[(cur["threshold"] - t).abs().idxmin()]
            summ.append({"model": m, "rule": kind, "threshold": t, "net_utility_per_student": row["net_utility"],
                         "net_utility_per_100": 100 * row["net_utility"], "contacted_share": row["contacted_share"],
                         "precision": row["precision"], "recall": row["recall"], "f1": row["f1"]})
    pd.concat(curves).to_csv(out / "tables" / "eu_curves.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(out / "tables" / "eu_thresholds.csv", index=False)
    print(f"[interpret] EU thresholds (C={C}, V={V}, e={e}; theory {t_theory:.3f})\n"
          + s.round(4).to_string(index=False), flush=True)
    cap = capacity_table(oof, d["capacities"])
    cap.to_csv(out / "tables" / "capacity.csv", index=False)
    print("[interpret] capacity (raw trial-0 OOF scores)\n" + cap.round(4).to_string(index=False), flush=True)
    return s


# ---------------------------------------------------------------- fairness
def fairness(fs, cal: pd.DataFrame, oof: pd.DataFrame, model: str, cfg, out: Path) -> pd.DataFrame:
    d = cfg["decision"]
    t_eu = eu_threshold(d["C"], d["V"], d["e"])
    o = oof[oof["model"] == model].set_index("row")
    c = cal[cal["model"] == model].set_index("row")
    df = fs.meta.loc[o.index, ["gender", "age_band", "imd_band", "disability"]].copy()
    df["imd_band"] = df["imd_band"].fillna("missing").replace({"10-20": "10-20%"})
    df["label"] = o["label"]
    df["pred_0.5"] = o["pred"]
    df["pred_eu"] = (c.loc[o.index, "prob_cal"] >= t_eu).astype(int)
    rows = []
    for attr in ["imd_band", "age_band", "disability", "gender"]:
        for val, g in df.groupby(attr):
            for rule in ["pred_0.5", "pred_eu"]:
                tp = int(((g[rule] == 1) & (g["label"] == 1)).sum())
                rows.append({"attribute": attr, "group": val, "rule": rule.replace("pred_", ""), "n": len(g),
                             "base_rate": g["label"].mean(), "positive_rate": g[rule].mean(),
                             "precision": tp / g[rule].sum() if g[rule].sum() else np.nan,
                             "recall": tp / g["label"].sum() if g["label"].sum() else np.nan})
    t = pd.DataFrame(rows)
    t.insert(0, "model", model)
    t.to_csv(out / "tables" / "fairness.csv", index=False)
    print(f"[interpret] fairness ({model}, threshold 0.5)\n"
          + t[t["rule"] == "0.5"].round(3).to_string(index=False), flush=True)
    return t


# ---------------------------------------------------------------- importance
def _blocks(cols: list[str]) -> dict[str, list[str]]:
    b: dict[str, list[str]] = {}
    for c in cols:
        key = "region (one-hot)" if c.startswith("region_") else \
            "trajectory cluster (bins)" if c.startswith("traj_") else c
        b.setdefault(key, []).append(c)
    return b


def _perm_fold(fs, tr, te, f, cfg, models, repeats):
    seed = fold_seed(cfg, 0, f)
    cols = list(fs.X.columns)
    blocks = _blocks(cols)
    rng = np.random.default_rng(seed)
    rows = []
    for m in models:
        pipe = make_pipeline(m, cols, cfg, seed, y_train=fs.y[tr]).fit(fs.X.iloc[tr], fs.y[tr])
        Xte, yte = fs.X.iloc[te].reset_index(drop=True), fs.y[te]
        base = roc_auc_score(yte, predict_scores(pipe, Xte))
        for name, bc in blocks.items():
            drops = []
            for _ in range(repeats):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[bc] = Xp[bc].to_numpy()[perm]
                drops.append(base - roc_auc_score(yte, predict_scores(pipe, Xp)))
            rows.append({"model": m, "fold": f, "feature": name, "auc_drop": float(np.mean(drops))})
    return rows


def importance(fs, cfg, out: Path, n_folds: int = 5, repeats: int = 5):
    r = cfg["_run"]
    splits = cv_splits(fs.y, fs.student, r["folds"], 0)[:n_folds]
    models = [m for m in ["rf", "xgb"] if m in cfg["models"]]
    t0 = time.time()
    res = Parallel(n_jobs=cfg.get("n_jobs", 1))(
        delayed(_perm_fold)(fs, tr, te, f, cfg, models, repeats) for f, (tr, te) in enumerate(splits))
    df = pd.DataFrame([x for r_ in res for x in r_])
    imp = df.groupby(["model", "feature"])["auc_drop"].agg(["mean", "std"]).reset_index()
    imp = imp.rename(columns={"mean": "auc_drop_mean", "std": "auc_drop_sd_folds"})
    imp["rank"] = imp.groupby("model")["auc_drop_mean"].rank(ascending=False, method="first").astype(int)
    imp = imp.sort_values(["model", "rank"])
    imp.to_csv(out / "tables" / "importance_permutation.csv", index=False)
    print(f"[interpret] permutation importance ({len(splits)} held-out folds × {repeats} repeats, "
          f"{(time.time() - t0) / 60:.1f} min)\n" + imp[imp["rank"] <= 15].round(4).to_string(index=False))

    # logreg standardized coefficients (all rows; numeric inputs are standardized by the pipeline)
    cols = list(fs.X.columns)
    pipe = make_pipeline("logreg", cols, cfg, cfg.get("seed", 0), y_train=fs.y).fit(fs.X, fs.y)
    names = feature_names_out(pipe, cols)
    coef = pipe.named_steps["clf"].coef_.ravel()
    lr = pd.DataFrame({"feature": names, "coef": coef, "abs_coef": np.abs(coef)})
    lr["input_scale"] = ["0/1 (unscaled)" if n.startswith(("traj_", "gender_", "disability_", "region_", "imd_missing",
                                                          "date_registration_missing", "never_active", "missed_any",
                                                          "any_banked", "no_")) else "standardized" for n in names]
    lr = lr.sort_values("abs_coef", ascending=False).reset_index(drop=True)
    lr.to_csv(out / "tables" / "importance_logreg.csv", index=False)
    print("[interpret] logreg coefficients (top 15)\n" + lr.head(15).round(4).to_string(index=False), flush=True)


# ---------------------------------------------------------------- dashboard
def dashboard(fs, cal: pd.DataFrame, model: str, cfg, out: Path, eu_summary: pd.DataFrame):
    k_path = out / "tables" / "cluster_selection.csv"
    k = int(pd.read_csv(k_path).sort_values("silhouette").iloc[-1]["k"]) if k_path.exists() \
        else cfg["features"]["cluster_k"]
    bins = fs.X[fs.groups["E"]].to_numpy()
    _, labels, prof, names = fit_archetypes(bins, fs.y, k, cfg.get("seed", 0))
    c = cal[cal["model"] == model].set_index("row")
    rows = []
    for mod, pres in cfg["dashboard"]["presentations"]:
        sel = np.where((fs.meta["code_module"] == mod) & (fs.meta["code_presentation"] == pres))[0]
        sel = [i for i in sel if i in c.index]
        rows += sel
    rng = np.random.default_rng(cfg.get("seed", 0))
    anon = rng.permutation(len(rows))
    students = []
    for a, i in zip(anon, rows):
        rec = {"row": int(a), "module": fs.meta.at[i, "code_module"], "presentation": fs.meta.at[i, "code_presentation"],
               "cutoff_day": int(fs.meta.at[i, "cutoff"]), "risk": round(float(c.at[i, "prob_cal"]), 4),
               "label": int(fs.y[i]), "archetype": names[int(labels[i])]}
        for f in KEY_FEATURES:
            rec[f] = round(float(fs.X.at[i, f]), 3)
        students.append(rec)
    students.sort(key=lambda r: r["row"])
    shape_cols = [col for col in prof.columns if col.startswith("shape_")]
    click_cols = [col for col in prof.columns if col.startswith("clicks_")]
    clusters = [{"name": r["name"], "n": int(r["n"]), "share": round(float(r["share"]), 4),
                 "at_risk_rate": round(float(r["at_risk_rate"]), 4),
                 "mean_clicks_curve": [round(float(r[x]), 2) for x in click_cols],
                 "mean_shape_curve": [round(float(r[x]), 4) for x in shape_cols]} for _, r in prof.iterrows()]
    summ = pd.read_csv(out / "tables" / "main_summary.csv")
    d = cfg["decision"]
    payload = {
        "meta": {"description": "OULAD at-risk (Fail/Withdrawn) predictions at the midterm cutoff. Risk = "
                                "isotonic-calibrated out-of-fold probability (trial 0) from the best model. "
                                "Row ids are anonymised (no id_student).",
                 "model": model, "cutoff": cfg["cutoff"], "n_students": len(students),
                 "presentations": cfg["dashboard"]["presentations"],
                 "curve_bins": f"{len(shape_cols)} equal-width bins from day {cfg['features']['traj_start_day']} "
                               f"to the cutoff",
                 "key_features": KEY_FEATURES},
        "decision": {"C": d["C"], "V": d["V"], "e": d["e"], "eu_threshold": round(eu_threshold(d["C"], d["V"], d["e"]), 4),
                     "thresholds": eu_summary[eu_summary["model"] == model].round(4).to_dict(orient="records")},
        "model_summary": summ.round(4).to_dict(orient="records"),
        "clusters": clusters,
        "students": students,
    }
    p = out / "dashboard" / "data.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"[interpret] dashboard: {len(students)} students, {p.stat().st_size / 1e6:.2f} MB -> {p}", flush=True)


def run_interpret(tables, fs, cfg, out: Path):
    (out / "raw").mkdir(parents=True, exist_ok=True)
    oof = pd.read_parquet(out / "raw" / "oof_trial0.parquet")
    model = best_model(out, cfg)
    print(f"[interpret] best model by ROC-AUC: {model}", flush=True)
    cal = calibration(fs, cfg, out, oof)
    eu = decision_analysis(cal, oof, cfg, out)
    fairness(fs, cal, oof, model, cfg, out)
    importance(fs, cfg, out, repeats=2 if cfg["_run"]["quick"] else 5)
    dashboard(fs, cal, model, cfg, out, eu)
