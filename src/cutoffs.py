"""Per-presentation cutoffs, the population at a cutoff, and the at-risk label (§3, §4)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .load import KEY, PRES

AT_RISK = {"Fail": 1, "Withdrawn": 1, "Pass": 0, "Distinction": 0}


def label_from_result(final_result: pd.Series) -> pd.Series:
    """at_risk = 1 for Fail/Withdrawn, 0 for Pass/Distinction. Unknown values raise."""
    y = final_result.map(AT_RISK)
    if y.isna().any():
        raise ValueError(f"unknown final_result values: {sorted(final_result[y.isna()].unique())}")
    return y.astype(int)


def compute_cutoffs(tables: dict, spec: str) -> pd.Series:
    """Cutoff day for every presentation, as a Series indexed by (code_module, code_presentation).

    spec: 'midterm' | 'early' | 'day0' | 'full' | 'frac:<x>'
    ('full' = module length; used only for the leakage-trap demonstration.)
    """
    courses = tables["courses"].set_index(PRES)["module_presentation_length"]
    a = tables["assess"]
    a = a[(a["assessment_type"] != "Exam") & a["date"].notna()].copy()

    if spec == "day0":
        out = pd.Series(0, index=courses.index)
    elif spec == "full":
        out = courses.copy()
    elif spec.startswith("frac:"):
        x = float(spec.split(":", 1)[1])
        out = np.round(x * courses).astype(int)
    elif spec == "early":
        out = a.groupby(PRES)["date"].min().reindex(courses.index)
    elif spec == "midterm":
        a = a.merge(courses.rename("length").reset_index(), on=PRES)
        a["dist"] = (a["date"] - a["length"] / 2).abs()
        # closest deadline to half-way; ties broken by the earlier deadline
        a = a.sort_values(PRES + ["dist", "date"])
        out = a.groupby(PRES)["date"].first().reindex(courses.index)
    else:
        raise ValueError(f"unknown cutoff spec: {spec!r}")

    if out.isna().any():  # presentation without dated non-Exam assessments: fall back to half-way
        out = out.fillna(np.round(courses / 2))
    return out.astype(int).rename("cutoff")


def build_population(tables: dict, cutoffs: pd.Series) -> pd.DataFrame:
    """Registrations still enrolled at the cutoff, with label.

    Drops registrations with date_unregistration <= cutoff (outcome already known).
    Keeps rows whose unregistration is null or after the cutoff.
    Returns one row per (code_module, code_presentation, id_student), sorted by key.
    """
    info = tables["info"]
    reg = tables["reg"][KEY + ["date_registration", "date_unregistration"]]
    df = info.merge(reg, on=KEY, how="left", validate="one_to_one")
    df = df.merge(cutoffs.reset_index(), on=PRES, how="inner")
    unreg = df["date_unregistration"]
    keep = unreg.isna() | (unreg > df["cutoff"])
    df = df.loc[keep].copy()
    df["at_risk"] = label_from_result(df["final_result"])
    return df.sort_values(KEY).reset_index(drop=True)


def population_summary(tables: dict, specs: list[str]) -> pd.DataFrame:
    """Population size and class balance overall (no cutoff filter) and at each cutoff."""
    rows = []
    info = tables["info"]
    y = label_from_result(info["final_result"])
    rows.append({"cutoff": "all_registrations", "n": len(info), "n_at_risk": int(y.sum()),
                 "at_risk_rate": y.mean(), "mean_cutoff_day": np.nan,
                 "n_withdrawn": int((info["final_result"] == "Withdrawn").sum()),
                 "n_fail": int((info["final_result"] == "Fail").sum())})
    for spec in specs:
        cut = compute_cutoffs(tables, spec)
        pop = build_population(tables, cut)
        rows.append({"cutoff": spec, "n": len(pop), "n_at_risk": int(pop["at_risk"].sum()),
                     "at_risk_rate": pop["at_risk"].mean(), "mean_cutoff_day": cut.mean(),
                     "n_withdrawn": int((pop["final_result"] == "Withdrawn").sum()),
                     "n_fail": int((pop["final_result"] == "Fail").sum())})
    return pd.DataFrame(rows)


def save_population_tables(tables: dict, specs: list[str], out_dir: str | Path) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = population_summary(tables, specs)
    summary.to_csv(out_dir / "population.csv", index=False)
    per_pres = []
    for spec in specs:
        cut = compute_cutoffs(tables, spec)
        pop = build_population(tables, cut)
        g = pop.groupby(PRES).agg(n=("at_risk", "size"), at_risk_rate=("at_risk", "mean")).reset_index()
        g = g.merge(cut.reset_index(), on=PRES)
        g.insert(0, "spec", spec)
        per_pres.append(g)
    pd.concat(per_pres).to_csv(out_dir / "cutoffs_by_presentation.csv", index=False)
    print("[population]\n" + summary.to_string(index=False))
    return summary
