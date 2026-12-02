"""The advisor's call list (§12b) — demo command.

    python -m src.predict --module BBB --presentation 2014J --cutoff midterm --capacity 0.10 [--model xgb]

Trains on all OTHER presentations (same features + pipeline incl. SMOTE, isotonic-calibrated with grouped
inner CV), scores the chosen presentation at the cutoff, and prints the top `capacity` share of students by
risk with three readable reasons each. Labels are only used for the "how did we do" block at the end.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

from .clusters import assign_archetypes, fit_archetypes
from .cutoffs import compute_cutoffs
from .decision import eu_threshold, precision_at_k, recall_at_k, top_k_mask
from .features import assessment_table, build_feature_matrix
from .load import KEY, load_tables
from .models import feature_names_out, make_pipeline

DEMO_NAMES = {"gender_m": "gender", "disability_y": "disability"}


# ---------------------------------------------------------------- reasons
def _reason_key(feat: str) -> str:
    if feat.startswith(("missed_any", "n_submitted", "submit_ratio", "no_submissions")):
        return "missed"
    if feat in ("days_since_last_active",):
        return "inactive"
    if feat == "never_active":
        return "never_active"
    if feat in ("weekly_slope", "recent_ratio"):
        return "falling"
    if feat.startswith("forum_"):
        return "forum"
    if feat in ("weighted_score", "mean_score", "tma_mean", "cma_mean"):
        return "score"
    if feat in ("mean_days_late", "n_late"):
        return "late"
    if feat.startswith("traj_"):
        return "pattern"
    if feat == "clicks_precourse":
        return "precourse"
    if feat.startswith(("clicks_", "share_", "active_days")):
        return "clicks"
    if feat == "num_of_prev_attempts":
        return "repeat"
    if feat == "studied_credits":
        return "credits"
    if feat.startswith("date_registration"):
        return "late_registration"
    return "other:" + feat


def _text(key: str, i: int, X: pd.DataFrame, med: pd.Series, missed: dict, arche: str) -> str | None:
    x = X.iloc[i]
    if key == "missed":
        names = missed.get(i, [])
        if not names:
            return None
        return "missed " + ", ".join(names[:2]) + (f" (+{len(names) - 2})" if len(names) > 2 else "")
    if key == "inactive":
        d = int(x["days_since_last_active"])
        return None if d < 7 else (f"no clicks in {d} days" if x["never_active"] == 0 else "never logged in")
    if key == "never_active":
        return "never logged in" if x["never_active"] == 1 else None
    if key == "falling":
        r = x["recent_ratio"]
        return f"activity down {100 * (1 - r):.0f}% in last 2 weeks" if r < 0.8 else None
    if key == "forum":
        m = med["forum_clicks"]
        return f"few forum clicks ({x['forum_clicks']:.0f} vs. cohort {m:.0f})" if x["forum_clicks"] < 0.5 * m else None
    if key == "score":
        if x["no_submissions"] == 1 and x["n_due"] > 0:
            return f"nothing submitted ({int(x['n_due'])} due)"
        m = med["weighted_score"]
        if x["weighted_score"] >= m - 5:
            return None
        names = missed.get(i, [])
        extra = f", missed {names[0]}" + (f" +{len(names) - 1}" if len(names) > 1 else "") if names else ""
        return f"avg score {x['weighted_score']:.0f} vs. cohort {m:.0f}{extra}"
    if key == "late":
        return f"{int(x['n_late'])} late submission(s)" if x["n_late"] >= 1 else None
    if key == "pattern":
        return None                      # already shown in the archetype column
    if key == "precourse":
        return "no pre-course activity" if x["clicks_precourse"] == 0 and med["clicks_precourse"] > 0 else None
    if key == "clicks":
        m = med["clicks_total"]
        if x["never_active"] == 1:
            return None
        if m > 0 and x["clicks_total"] < 0.8 * m:
            return f"clicks down {100 * (1 - x['clicks_total'] / m):.0f}% vs. cohort"
        return None
    if key == "repeat":
        n = int(x["num_of_prev_attempts"])
        return f"repeat attempt ({n} previous)" if n > 0 else None
    if key == "credits":
        return f"heavy load ({x['studied_credits']:.0f} credits)" if x["studied_credits"] > med["studied_credits"] else None
    if key == "late_registration":
        if x["date_registration"] <= med["date_registration"] + 7:
            return None
        return f"registered later than most (day {x['date_registration']:.0f} vs. {med['date_registration']:.0f})"
    return None


def _contributions(model, pipe, cols: list[str], Xte: pd.DataFrame) -> pd.DataFrame | None:
    """Per-student contribution to the risk score in the pipeline's transformed space."""
    Z = pipe.named_steps["cluster"].transform(pipe.named_steps["prep"].transform(Xte))
    names = feature_names_out(pipe, cols)
    clf = pipe.named_steps["clf"]
    if model == "xgb":
        import xgboost as xgb
        contrib = clf.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]   # TreeSHAP, drop bias
    elif model == "logreg":
        contrib = Z * clf.coef_.ravel()
    else:
        return None
    return pd.DataFrame(contrib, columns=names)


def _heuristic_contrib(X: pd.DataFrame, med: pd.Series) -> pd.DataFrame:
    """Model-agnostic fallback: how far below/above the cohort median in the risky direction."""
    sc = X.std().replace(0, 1)
    risky_low = ["clicks_total", "active_days", "submit_ratio", "weighted_score", "forum_clicks", "recent_ratio"]
    risky_high = ["days_since_last_active", "n_late", "never_active", "missed_any"]
    out = pd.DataFrame(0.0, index=X.index, columns=risky_low + risky_high)
    for c in risky_low:
        out[c] = (med[c] - X[c]) / sc[c]
    for c in risky_high:
        out[c] = (X[c] - med[c]) / sc[c]
    return out.reset_index(drop=True)


def reasons_for(contrib: pd.DataFrame, X: pd.DataFrame, med: pd.Series, missed: dict, arche: list[str],
                n: int = 3) -> list[list[str]]:
    out = []
    keys = [_reason_key(c) for c in contrib.columns]
    for i in range(len(X)):
        agg: dict[str, float] = {}
        for k, v in zip(keys, contrib.iloc[i].to_numpy()):
            agg[k] = agg.get(k, 0.0) + v
        txt = []
        for k, v in sorted(agg.items(), key=lambda kv: -kv[1]):
            if v <= 0 or len(txt) >= n:
                break
            t = _text(k, i, X, med, missed, arche[i])
            if t and t not in txt:
                txt.append(t)
        out.append(txt + [""] * (n - len(txt)))
    return out


# ---------------------------------------------------------------- scoring
def resolve_model(cfg, res: Path, model: str | None) -> str:
    if model is not None:
        return model
    p = res / "tables" / "main_summary.csv"
    if p.exists():
        s = pd.read_csv(p)
        return s[s["model"].isin(cfg["models"])].sort_values("roc_auc_mean").iloc[-1]["model"]
    return "xgb"


def score_presentation(module: str, presentation: str, cfg: dict, tables: dict, cuts: pd.Series, fs,
                       cutoff: str = "midterm", model: str = "xgb", n_jobs: int = -1,
                       seed: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Train on every OTHER presentation and score ALL students of this one.

    Returns one row per enrolled student (anonymised `student` number, calibrated risk, archetype, three
    reasons, true outcome) plus a private `id_student` column for joins, and a dict of run facts."""
    seed = cfg.get("seed", 0) if seed is None else seed
    if (module, presentation) not in cuts.index:
        raise SystemExit(f"unknown presentation {module} {presentation}; choose from "
                         f"{', '.join(f'{a} {b}' for a, b in cuts.index)}")
    is_te = ((fs.meta["code_module"] == module) & (fs.meta["code_presentation"] == presentation)).to_numpy()
    tr, te = np.where(~is_te)[0], np.where(is_te)[0]
    cols = list(fs.X.columns)
    Xtr, ytr, gtr = fs.X.iloc[tr], fs.y[tr], fs.student[tr]
    Xte, yte = fs.X.iloc[te].reset_index(drop=True), fs.y[te]

    # model: same pipeline (SMOTE etc.), isotonic calibration with grouped inner 3-fold
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr, gtr))
    base = make_pipeline(model, cols, cfg, seed, y_train=ytr, n_jobs=n_jobs)
    cal = CalibratedClassifierCV(base, method="isotonic", cv=inner, ensemble=False).fit(Xtr, ytr)
    risk = cal.predict_proba(Xte)[:, 1]
    pipe = cal.calibrated_classifiers_[0].estimator

    # archetypes: k-means fitted on the training presentations, applied to this cohort
    E = fs.groups["E"]
    km, _, _, names = fit_archetypes(Xtr[E].to_numpy(), ytr, cfg["features"]["cluster_k"], seed)
    arche = [names[c] for c in assign_archetypes(km, Xte[E].to_numpy())]

    # reasons
    med = Xte.median()
    at = assessment_table(tables, cuts)
    at = at[(at["code_module"] == module) & (at["code_presentation"] == presentation) & at["due"] & ~at["submitted"]]
    pos = {sid: i for i, sid in enumerate(fs.meta.loc[te, "id_student"])}
    missed: dict[int, list[str]] = {}
    for sid, g in at.sort_values("deadline").groupby("id_student"):
        if sid in pos:
            missed[pos[sid]] = list(g["name"])
    contrib = _contributions(model, pipe, cols, Xte)
    if contrib is None:
        contrib = _heuristic_contrib(Xte, med)
    reasons = reasons_for(contrib, Xte, med, missed, arche)

    rng = np.random.default_rng(seed)
    anon = rng.permutation(len(te)) + 1
    df = pd.DataFrame({"student": anon, "risk": risk, "archetype": arche,
                       "reason_1": [r[0] for r in reasons], "reason_2": [r[1] for r in reasons],
                       "reason_3": [r[2] for r in reasons], "outcome": fs.meta.loc[te, "final_result"].to_numpy(),
                       "at_risk": yte, "id_student": fs.meta.loc[te, "id_student"].to_numpy()})
    info = {"module": module, "presentation": presentation, "cutoff": cutoff,
            "cutoff_day": int(cuts.loc[(module, presentation)]), "model": model,
            "n_students": int(len(te)), "n_train": int(len(tr)), "n_presentations": int(cuts.size),
            "at_risk_rate": float(yte.mean())}
    return df, info


# ---------------------------------------------------------------- main
def predict(module: str, presentation: str, cutoff: str = "midterm", capacity: float = 0.10,
            model: str | None = None, config: str = "configs/main.yaml", raw_dir: str | None = None,
            out_dir: str | None = None, n_jobs: int = -1, seed: int | None = None) -> pd.DataFrame:
    t0 = time.time()
    cfg = yaml.safe_load(Path(config).read_text())
    cache = cfg["paths"]["cache_dir"]
    if raw_dir:
        cfg["paths"]["raw_dir"], cache = raw_dir, None
    res = Path(out_dir or cfg["paths"]["results_dir"])
    model = resolve_model(cfg, res, model)

    tables = load_tables(cfg["paths"]["raw_dir"], cache)
    cuts = compute_cutoffs(tables, cutoff)
    fs = build_feature_matrix(tables, cuts, cfg, spec=cutoff)
    df, info = score_presentation(module, presentation, cfg, tables, cuts, fs, cutoff, model, n_jobs, seed)
    df = df.drop(columns="id_student")
    risk, yte = df["risk"].to_numpy(), df["at_risk"].to_numpy()
    sel = top_k_mask(risk, capacity)
    calls = df[sel].sort_values("risk", ascending=False, kind="stable").reset_index(drop=True)
    calls.index = calls.index + 1
    te, tr = np.arange(info["n_students"]), np.arange(info["n_train"])

    # ---- print
    cut_day = info["cutoff_day"]
    d = cfg["decision"]
    th = eu_threshold(d["C"], d["V"], d["e"])
    line = "=" * 96
    print(line)
    print(f" THE ADVISOR'S MONDAY — {module} {presentation}   cutoff: {cutoff} (day {cut_day})   model: {model} "
          f"(calibrated)")
    print(f" Students still enrolled at the cutoff: {len(te):,}    actual at-risk rate: {yte.mean():.1%} "
          f"(shown for evaluation only)")
    print(f" Trained on {len(tr):,} registrations from the other {cuts.size - 1} presentations")
    print(line)
    print(f" CALL LIST — top {capacity:.0%} by risk ({len(calls)} students)\n")
    print(f" {'#':>3}  {'student':>7}  {'risk':>5}  {'archetype':<15} reasons")
    print(f" {'-' * 3}  {'-' * 7}  {'-' * 5}  {'-' * 15} {'-' * 58}")
    for i, r in calls.iterrows():
        rs = "; ".join(x for x in [r["reason_1"], r["reason_2"], r["reason_3"]] if x) or "(overall profile)"
        rk = ">99%" if r["risk"] >= 0.995 else f"{r['risk']:.0%}"
        print(f" {i:>3}  #{r['student']:>6}  {rk:>5}  {r['archetype']:<15} {rs}")
    print(line)
    p_k, r_k = precision_at_k(yte, risk, capacity), recall_at_k(yte, risk, capacity)
    above = risk >= th
    print(" HOW DID WE DO (true outcomes revealed)")
    print(f"   precision@{capacity:.0%}: {p_k:.1%} of the {len(calls)} students called did fail/withdraw "
          f"(base rate {yte.mean():.1%})")
    print(f"   recall@{capacity:.0%}:    the list contains {r_k:.1%} of all {int(yte.sum())} at-risk students")
    print(f"   expected-utility threshold C/(eV) = {d['C']:g}/({d['e']:g}×{d['V']:g}) = {th:.2f}: "
          f"{int(above.sum())} students ({above.mean():.1%}) exceed it; "
          f"{yte[above].mean():.1%} of them were truly at risk" if above.any() else
          f"   expected-utility threshold {th:.2f}: no student exceeds it")
    print(f"   (runtime {time.time() - t0:.0f} s)")
    print(line)

    od = res / "demo"
    od.mkdir(parents=True, exist_ok=True)
    calls.rename_axis("rank").to_csv(od / f"{module}_{presentation}.csv")
    return calls


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", required=True)
    ap.add_argument("--presentation", required=True)
    ap.add_argument("--cutoff", default="midterm")
    ap.add_argument("--capacity", type=float, default=0.10)
    ap.add_argument("--model", default=None, choices=["logreg", "nb", "rf", "xgb", "svm"])
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)
    predict(a.module, a.presentation, a.cutoff, a.capacity, a.model, a.config, a.raw_dir, a.results_dir)


if __name__ == "__main__":
    main()
