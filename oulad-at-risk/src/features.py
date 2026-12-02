"""Feature groups A–E (§6). Every group function takes (tables, cutoffs) and returns a
DataFrame indexed by (code_module, code_presentation, id_student), one row per registration
in the population at that cutoff. Leakage rules (§5) are enforced here:
  * only VLE rows with date <= cutoff
  * only submissions with date_submitted <= cutoff; "due" means deadline <= cutoff
  * no Exam rows, no date_unregistration, no final_result.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .cutoffs import build_population
from .load import KEY, PRES

# ---------------------------------------------------------------- constants
REGIONS = ["East Anglian Region", "East Midlands Region", "Ireland", "London Region",
           "North Region", "North Western Region", "Scotland", "South East Region",
           "South Region", "South West Region", "Wales", "West Midlands Region",
           "Yorkshire Region"]
AGE_ORD = {"0-35": 0, "35-55": 1, "55<=": 2}
EDU_ORD = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2,
           "HE Qualification": 3, "Post Graduate Qualification": 4}
IMD_ORD = {"0-10%": 0, "10-20": 1, "10-20%": 1, "20-30%": 2, "30-40%": 3, "40-50%": 4,
           "50-60%": 5, "60-70%": 6, "70-80%": 7, "80-90%": 8, "90-100%": 9}

# Group B activity types; forum/collaboration types live in group C so that the
# feature-group ablation (B vs B+C) is clean. Everything else is "other".
B_TYPES = ["oucontent", "resource", "quiz", "homepage", "subpage", "url", "page"]
FORUM_TYPES = ["forumng"]
COLLAB_TYPES = ["oucollaborate", "ouwiki"]
NEVER_ACTIVE_GAP = 30          # days_since_last_active = cutoff + 30 when never active
WEEK_START = -14               # weekly features start at week -2 (day -14)


def _slug(s: str) -> str:
    return s.lower().replace(" region", "").replace(" ", "_")


def _pop(tables, cutoffs, pop=None) -> pd.DataFrame:
    return build_population(tables, cutoffs) if pop is None else pop


def _index(pop: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(pop[KEY])


def _clicks_upto(tables: dict, cutoffs: pd.Series, pop: pd.DataFrame) -> pd.DataFrame:
    """VLE click rows with date <= cutoff, restricted to the population."""
    c = tables["clicks"].merge(cutoffs.reset_index(), on=PRES, how="inner")
    c = c[c["date"] <= c["cutoff"]]
    return c.merge(pop[KEY], on=KEY, how="inner")


# ---------------------------------------------------------------- A. demographics
def demographic_features(tables: dict, cutoffs: pd.Series, pop=None) -> pd.DataFrame:
    pop = _pop(tables, cutoffs, pop)
    out = pd.DataFrame(index=_index(pop))
    v = lambda c: pop[c].to_numpy()  # noqa: E731
    out["gender_m"] = (v("gender") == "M").astype(float)
    out["disability_y"] = (v("disability") == "Y").astype(float)
    for r in REGIONS:
        out[f"region_{_slug(r)}"] = (v("region") == r).astype(float)
    out["age_band_ord"] = pop["age_band"].map(AGE_ORD).fillna(0).to_numpy(float)
    out["highest_education_ord"] = pop["highest_education"].map(EDU_ORD).fillna(1).to_numpy(float)
    imd = pop["imd_band"].map(IMD_ORD)
    out["imd_missing"] = imd.isna().to_numpy(float)
    out["imd_band_ord"] = imd.fillna(4.5).to_numpy(float)          # mid-scale constant, label-free
    out["num_of_prev_attempts"] = v("num_of_prev_attempts").astype(float)
    out["studied_credits"] = v("studied_credits").astype(float)
    reg = pop["date_registration"]
    out["date_registration_missing"] = reg.isna().to_numpy(float)
    out["date_registration"] = reg.fillna(reg.median() if reg.notna().any() else 0).to_numpy(float)
    return out


# ---------------------------------------------------------------- B. engagement
def _type_group(t: pd.Series) -> pd.Series:
    keep = set(B_TYPES + FORUM_TYPES + COLLAB_TYPES)
    return t.where(t.isin(keep), "other")


def _weekly_dense(c: pd.DataFrame, pop: pd.DataFrame) -> dict:
    """Per presentation: (keys, dense weekly-click matrix for weeks -2..cutoff week)."""
    out = {}
    c = c[c["date"] >= WEEK_START]
    wk = ((c["date"] - WEEK_START) // 7).astype(int)
    c = c.assign(week=wk)
    by_pres = dict(tuple(c.groupby(PRES)))
    for pres, p in pop.groupby(PRES):
        cutoff = int(p["cutoff"].iloc[0])
        n_weeks = (cutoff - WEEK_START) // 7 + 1
        keys = p["id_student"].to_numpy()
        mat = np.zeros((len(keys), n_weeks))
        cc = by_pres.get(pres)
        if cc is not None and len(cc):
            agg = cc.groupby(["id_student", "week"])["sum_click"].sum().reset_index()
            pos = pd.Index(keys).get_indexer(agg["id_student"])
            ok = pos >= 0
            mat[pos[ok], agg["week"].to_numpy()[ok]] = agg["sum_click"].to_numpy()[ok]
        out[pres] = (keys, mat, cutoff)
    return out


def engagement_features(tables: dict, cutoffs: pd.Series, pop=None) -> pd.DataFrame:
    pop = _pop(tables, cutoffs, pop)
    idx = _index(pop)
    c = _clicks_upto(tables, cutoffs, pop)
    g = c.groupby(KEY)
    out = pd.DataFrame(index=idx)
    out["clicks_total"] = g["sum_click"].sum().reindex(idx).fillna(0)
    out["active_days"] = g["date"].nunique().reindex(idx).fillna(0)
    out["clicks_per_active_day"] = np.where(out["active_days"] > 0,
                                            out["clicks_total"] / out["active_days"].clip(lower=1), 0.0)
    out["clicks_precourse"] = (c[c["date"] < 0].groupby(KEY)["sum_click"].sum()
                               .reindex(idx).fillna(0))
    last = g["date"].max().reindex(idx)
    cut = pop["cutoff"].to_numpy(float)
    out["never_active"] = last.isna().to_numpy(float)
    out["days_since_last_active"] = np.where(last.isna(), cut + NEVER_ACTIVE_GAP, cut - last.to_numpy())

    c = c.assign(tgroup=_type_group(c["activity_type"]))
    piv = c.pivot_table(index=KEY, columns="tgroup", values="sum_click", aggfunc="sum",
                        fill_value=0).reindex(idx).fillna(0)
    total = out["clicks_total"].to_numpy()
    for t in B_TYPES + ["other"]:
        col = piv[t].to_numpy(float) if t in piv.columns else np.zeros(len(idx))
        out[f"clicks_{t}"] = col
        out[f"share_{t}"] = np.divide(col, total, out=np.zeros(len(idx)), where=total > 0)

    # weekly slope and recent ratio (weeks -2 .. cutoff week)
    slope = pd.Series(0.0, index=idx)
    recent = pd.Series(0.0, index=idx)
    dense = _weekly_dense(c, pop)
    for (mod, pres), (keys, mat, cutoff) in dense.items():
        n_w = mat.shape[1]
        if n_w >= 2:
            t = np.arange(n_w) - (n_w - 1) / 2
            s = mat @ t / (t ** 2).sum()
        else:
            s = np.zeros(len(keys))
        mi = pd.MultiIndex.from_arrays([[mod] * len(keys), [pres] * len(keys), keys], names=KEY)
        slope.loc[mi] = s
    # recent_ratio on exact days: last 14 days vs mean weekly clicks from day -14 to before that
    cc = c.merge(pop[KEY + ["cutoff"]].rename(columns={"cutoff": "cut"}), on=KEY)
    rec = cc[cc["date"] > cc["cut"] - 14].groupby(KEY)["sum_click"].sum().reindex(idx).fillna(0)
    bef = cc[(cc["date"] >= WEEK_START) & (cc["date"] <= cc["cut"] - 14)].groupby(KEY)["sum_click"] \
        .sum().reindex(idx).fillna(0)
    weeks_before = np.clip((cut - 14 - WEEK_START + 1) / 7.0, 0, None)
    mean_before = np.divide(bef.to_numpy(), weeks_before, out=np.zeros(len(idx)), where=weeks_before > 0)
    recent = (rec.to_numpy() / 2.0 + 1.0) / (mean_before + 1.0)
    out["weekly_slope"] = slope.to_numpy()
    out["recent_ratio"] = recent

    # cohort z-scores within presentation (label-free; §5 rule 5)
    for col in ["clicks_total", "active_days"]:
        grp = out[col].groupby(level=["code_module", "code_presentation"])
        mu, sd = grp.transform("mean"), grp.transform("std").fillna(0)
        out[f"{col}_z"] = np.where(sd > 0, (out[col] - mu) / sd.where(sd > 0, 1), 0.0)
    return out.astype(float)


# ---------------------------------------------------------------- C. forum
def forum_features(tables: dict, cutoffs: pd.Series, pop=None) -> pd.DataFrame:
    pop = _pop(tables, cutoffs, pop)
    idx = _index(pop)
    c = _clicks_upto(tables, cutoffs, pop)
    f = c[c["activity_type"].isin(FORUM_TYPES)]
    out = pd.DataFrame(index=idx)
    out["forum_clicks"] = f.groupby(KEY)["sum_click"].sum().reindex(idx).fillna(0)
    out["forum_active_days"] = f.groupby(KEY)["date"].nunique().reindex(idx).fillna(0)
    total = c.groupby(KEY)["sum_click"].sum().reindex(idx).fillna(0).to_numpy()
    fc = out["forum_clicks"].to_numpy()
    out["forum_share"] = np.divide(fc, total, out=np.zeros(len(idx)), where=total > 0)
    out["collab_clicks"] = (c[c["activity_type"].isin(COLLAB_TYPES)].groupby(KEY)["sum_click"].sum()
                            .reindex(idx).fillna(0))
    return out.astype(float)


# ---------------------------------------------------------------- D. assessment
def assessment_table(tables: dict, cutoffs: pd.Series, pop=None) -> pd.DataFrame:
    """Long table of (registration, non-Exam assessment) pairs in the cutoff-visible set:
    every assessment due by the cutoff, plus anything submitted by the cutoff."""
    pop = _pop(tables, cutoffs, pop)
    a = tables["assess"]
    a = a[a["assessment_type"] != "Exam"].merge(cutoffs.reset_index(), on=PRES)
    a = a.rename(columns={"date": "deadline"})
    a["due"] = a["deadline"].notna() & (a["deadline"] <= a["cutoff"])
    # ordinal names like "TMA 2" for readable reasons
    a = a.sort_values(PRES + ["assessment_type", "deadline", "id_assessment"])
    a["name"] = a["assessment_type"] + " " + (a.groupby(PRES + ["assessment_type"]).cumcount() + 1).astype(str)

    s = tables["sassess"].merge(a[["id_assessment"] + PRES + ["cutoff"]], on="id_assessment", how="inner")
    s = s[s["date_submitted"] <= s["cutoff"]].drop(columns="cutoff")      # Exam rows dropped by the inner join
    s = s.merge(pop[KEY], on=KEY, how="inner")

    due = pop[KEY].merge(a[a["due"]][PRES + ["id_assessment"]], on=PRES)
    pairs = pd.concat([due[KEY + ["id_assessment"]], s[KEY + ["id_assessment"]]]).drop_duplicates()
    pairs = pairs.merge(a[["id_assessment", "assessment_type", "deadline", "weight", "due", "name"]],
                        on="id_assessment", how="left")
    pairs = pairs.merge(s[KEY + ["id_assessment", "date_submitted", "is_banked", "score"]],
                        on=KEY + ["id_assessment"], how="left")
    pairs["submitted"] = pairs["date_submitted"].notna()
    pairs["score_eff"] = pairs["score"].where(pairs["submitted"]).fillna(0.0)
    pairs["days_late"] = pairs["date_submitted"] - pairs["deadline"]
    return pairs


def assessment_features(tables: dict, cutoffs: pd.Series, pop=None) -> pd.DataFrame:
    pop = _pop(tables, cutoffs, pop)
    idx = _index(pop)
    p = assessment_table(tables, cutoffs, pop)
    g = p.groupby(KEY)
    out = pd.DataFrame(index=idx)
    out["n_due"] = p[p["due"]].groupby(KEY).size().reindex(idx).fillna(0)
    out["n_submitted"] = p[p["due"] & p["submitted"]].groupby(KEY).size().reindex(idx).fillna(0)
    out["submit_ratio"] = np.where(out["n_due"] > 0, out["n_submitted"] / out["n_due"].clip(lower=1), 1.0)
    out["missed_any"] = (out["n_submitted"] < out["n_due"]).astype(float)
    out["mean_score"] = g["score_eff"].mean().reindex(idx)
    wsum = p.assign(ws=p["weight"] * p["score_eff"]).groupby(KEY)[["ws", "weight"]].sum().reindex(idx)
    weighted = np.where(wsum["weight"] > 0, wsum["ws"] / wsum["weight"].where(wsum["weight"] > 0, 1),
                        out["mean_score"])
    out["weighted_score"] = weighted
    sub = p[p["submitted"]]
    out["mean_days_late"] = sub.groupby(KEY)["days_late"].mean().reindex(idx)
    out["n_late"] = sub[sub["days_late"] > 0].groupby(KEY).size().reindex(idx).fillna(0)
    out["any_banked"] = (sub.groupby(KEY)["is_banked"].max().reindex(idx).fillna(0) > 0).astype(float)
    out["tma_mean"] = p[p["assessment_type"] == "TMA"].groupby(KEY)["score_eff"].mean().reindex(idx)
    out["cma_mean"] = p[p["assessment_type"] == "CMA"].groupby(KEY)["score_eff"].mean().reindex(idx)
    out["no_assessment_info"] = out["mean_score"].isna().astype(float)
    out["no_submissions"] = (sub.groupby(KEY).size().reindex(idx).fillna(0) == 0).astype(float)
    return out.fillna(0.0).astype(float)


# ---------------------------------------------------------------- E. trajectory bins
def trajectory_bins(tables: dict, cutoffs: pd.Series, pop=None, n_bins: int = 12,
                    start: int = WEEK_START) -> pd.DataFrame:
    """Raw clicks in `n_bins` equal-width time bins spanning [start, cutoff].
    These columns feed TrajectoryCluster inside the pipeline (they are not model inputs)."""
    pop = _pop(tables, cutoffs, pop)
    idx = _index(pop)
    c = _clicks_upto(tables, cutoffs, pop)
    c = c[c["date"] >= start]
    span = (c["cutoff"] + 1 - start).clip(lower=1)
    b = np.floor((c["date"] - start) / span * n_bins).clip(0, n_bins - 1).astype(int)
    piv = (c.assign(bin=b).pivot_table(index=KEY, columns="bin", values="sum_click", aggfunc="sum",
                                       fill_value=0).reindex(idx).fillna(0))
    out = pd.DataFrame(index=idx)
    for i in range(n_bins):
        out[f"traj_{i:02d}"] = piv[i].to_numpy(float) if i in piv.columns else 0.0
    return out


def weekly_clicks(tables: dict, cutoffs: pd.Series, pop=None) -> pd.DataFrame:
    """Long table of weekly clicks (weeks -2..cutoff week) for every registration (incl. zeros)."""
    pop = _pop(tables, cutoffs, pop)
    c = _clicks_upto(tables, cutoffs, pop)
    rows = []
    for (mod, pres), (keys, mat, cutoff) in _weekly_dense(c, pop).items():
        n_w = mat.shape[1]
        df = pd.DataFrame(mat, columns=np.arange(n_w) - 2)
        df.insert(0, "id_student", keys)
        df = df.melt(id_vars="id_student", var_name="week", value_name="clicks")
        df.insert(0, "code_presentation", pres)
        df.insert(0, "code_module", mod)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- matrix
GROUP_FUNCS = {"A": demographic_features, "B": engagement_features, "C": forum_features,
               "D": assessment_features}
META_COLS = KEY + ["cutoff", "final_result", "at_risk", "gender", "region", "highest_education",
                   "imd_band", "age_band", "disability"]


@dataclass
class FeatureSet:
    X: pd.DataFrame                     # all feature columns + traj bins, RangeIndex
    y: np.ndarray
    meta: pd.DataFrame                  # keys, cutoff, label, raw demographics (never model inputs)
    groups: dict[str, list[str]] = field(default_factory=dict)
    spec: str = ""

    @property
    def student(self) -> np.ndarray:
        return self.meta["id_student"].to_numpy()

    def columns(self, use: tuple[str, ...] = ("A", "B", "C", "D", "E")) -> list[str]:
        return [c for g in use for c in self.groups.get(g, [])]

    def subset(self, mask) -> "FeatureSet":
        m = np.asarray(mask)
        return FeatureSet(self.X.loc[m].reset_index(drop=True), self.y[m],
                          self.meta.loc[m].reset_index(drop=True), self.groups, self.spec)

    def subsample(self, n_rows: int, seed: int) -> "FeatureSet":
        """Approximately n_rows registrations, sampled by whole students."""
        if n_rows >= len(self.y):
            return self
        rng = np.random.default_rng(seed)
        studs = np.unique(self.student)
        rng.shuffle(studs)
        frac = n_rows / len(self.y)
        keep = set(studs[: max(1, int(round(frac * len(studs))))])
        return self.subset(np.isin(self.student, list(keep)))


FLAG_PREFIXES = ("gender_", "disability_", "region_", "imd_missing", "date_registration_missing",
                 "never_active", "missed_any", "any_banked", "no_assessment_info", "no_submissions")


def column_kinds(cols: list[str]) -> tuple[list[str], list[str], list[str]]:
    """(numeric -> scaled, flags -> passthrough, traj bins -> cluster)."""
    traj = [c for c in cols if c.startswith("traj_")]
    flags = [c for c in cols if c.startswith(FLAG_PREFIXES)]
    num = [c for c in cols if c not in traj and c not in flags]
    return num, flags, traj


def build_feature_matrix(tables: dict, cutoffs: pd.Series, cfg: dict | None = None,
                         pop: pd.DataFrame | None = None, feature_cutoffs: pd.Series | None = None,
                         spec: str = "") -> FeatureSet:
    """Population is defined by `cutoffs`. Features use `feature_cutoffs` if given (only the
    leakage-trap demonstration does that), otherwise the same cutoffs."""
    cfg = cfg or {}
    fcfg = cfg.get("features", {})
    pop = build_population(tables, cutoffs) if pop is None else pop
    fcut = cutoffs if feature_cutoffs is None else feature_cutoffs
    fpop = pop if feature_cutoffs is None else pop.drop(columns="cutoff").merge(
        fcut.reset_index(), on=PRES)
    parts, groups = [], {}
    for gname, fn in GROUP_FUNCS.items():
        df = fn(tables, fcut, pop=fpop)
        groups[gname] = list(df.columns)
        parts.append(df)
    traj = trajectory_bins(tables, fcut, pop=fpop, n_bins=fcfg.get("traj_bins", 12),
                           start=fcfg.get("traj_start_day", WEEK_START))
    groups["E"] = list(traj.columns)
    parts.append(traj)
    X = pd.concat(parts, axis=1).reindex(_index(pop))
    X = X.reset_index(drop=True).astype(float)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("feature matrix contains NaN/inf")
    meta = pop[[c for c in META_COLS if c in pop.columns]].reset_index(drop=True)
    return FeatureSet(X, pop["at_risk"].to_numpy(int), meta, groups, spec)
