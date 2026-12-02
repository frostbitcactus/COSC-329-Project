"""Group E: trajectory clusters.

* `TrajectoryCluster` — pipeline transformer. Takes the last `n_traj` columns (raw click bins), turns them
  into shape vectors (log1p, divided by the student's own total), fits k-means on the TRAINING fold only,
  and replaces the bins with a one-hot cluster id.
* `archetype_analysis` — descriptive k-means on the full population (k ∈ 3..6 by silhouette + elbow),
  with per-cluster mean curves, size, at-risk rate and rule-based names.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def shape_vectors(bins: np.ndarray) -> np.ndarray:
    """log1p clicks per bin divided by the row total; all-zero rows stay zero ("never started")."""
    v = np.log1p(np.clip(np.asarray(bins, float), 0, None))
    s = v.sum(axis=1, keepdims=True)
    return np.divide(v, s, out=np.zeros_like(v), where=s > 0)


class TrajectoryCluster(BaseEstimator, TransformerMixin):
    """Replace the trailing `n_traj` columns of X with a one-hot k-means cluster id.

    enabled=False just drops the trajectory columns (feature-group ablations without E).
    """

    def __init__(self, n_traj: int = 12, k: int = 4, random_state=None, enabled: bool = True):
        self.n_traj = n_traj
        self.k = k
        self.random_state = random_state
        self.enabled = enabled

    def _split(self, X):
        X = np.asarray(X, float)
        if self.n_traj == 0:
            return X, None
        return X[:, : X.shape[1] - self.n_traj], X[:, X.shape[1] - self.n_traj:]

    def fit(self, X, y=None):
        _, traj = self._split(X)
        if self.enabled and traj is not None:
            k = min(self.k, len(traj))
            self.km_ = KMeans(n_clusters=k, n_init=4, random_state=self.random_state).fit(shape_vectors(traj))
        return self

    def transform(self, X):
        rest, traj = self._split(X)
        if not self.enabled or traj is None:
            return rest
        lab = self.km_.predict(shape_vectors(traj))
        onehot = np.eye(self.km_.n_clusters)[lab]
        return np.hstack([rest, onehot])

    def feature_names(self, prefix_names: list[str]) -> list[str]:
        if not self.enabled or self.n_traj == 0:
            return list(prefix_names)
        return list(prefix_names) + [f"traj_cluster_{i}" for i in range(self.km_.n_clusters)]


# ---------------------------------------------------------------- descriptive archetypes
def _profile(bins: np.ndarray, labels: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    shp = shape_vectors(bins)
    rows = []
    for c in np.unique(labels):
        m = labels == c
        s = shp[m].mean(0)
        n_b = len(s)
        third = max(1, n_b // 3)
        rows.append({"cluster": int(c), "n": int(m.sum()), "share": m.mean(), "at_risk_rate": y[m].mean(),
                     "mean_total_clicks": bins[m].sum(1).mean(),
                     "zero_share": (bins[m].sum(1) == 0).mean(),
                     "early_mass": s[:third].sum(), "late_mass": s[-third:].sum(),
                     **{f"shape_{i:02d}": s[i] for i in range(n_b)},
                     **{f"clicks_{i:02d}": bins[m, i].mean() for i in range(n_b)}})
    return pd.DataFrame(rows)


def name_clusters(prof: pd.DataFrame) -> dict[int, str]:
    """Rule-based names from the mean shape: never started / faders / late surgers / steady.

    * never started: the cluster with the most all-zero students (if they are the majority of it)
    * faders: most front-loaded (early_mass − late_mass highest)
    * late surgers: most back-loaded
    * the rest: steady (ordered by mean volume if there are several)
    """
    names: dict[int, str] = {}
    p = prof.copy()
    zero = p.sort_values("zero_share", ascending=False).iloc[0]
    if zero["zero_share"] > 0.5:
        names[int(zero["cluster"])] = "never started"
    rest = p[~p["cluster"].isin(names)].copy()
    rest["tilt"] = rest["early_mass"] - rest["late_mass"]
    if len(rest) >= 3:
        names[int(rest.sort_values("tilt").iloc[-1]["cluster"])] = "faders"
        names[int(rest.sort_values("tilt").iloc[0]["cluster"])] = "late surgers"
    remaining = rest[~rest["cluster"].isin(names)].sort_values("mean_total_clicks", ascending=False)
    if len(remaining) == 1:
        names[int(remaining.iloc[0]["cluster"])] = "steady"
    else:
        labels = ["steady (high volume)", "steady (low volume)"] + [f"steady ({i})" for i in range(3, 10)]
        for lab, (_, r) in zip(labels, remaining.iterrows()):
            names[int(r["cluster"])] = lab
    return names


def fit_archetypes(bins: np.ndarray, y: np.ndarray, k: int, seed: int = 0):
    """Fit k-means on shape vectors; return (model, labels, profile, names)."""
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(shape_vectors(bins))
    prof = _profile(bins, km.labels_, y)
    names = name_clusters(prof)
    prof.insert(1, "name", prof["cluster"].map(names))
    return km, km.labels_, prof, names


def archetype_analysis(fs, out_dir: str | Path, seed: int = 0, ks=(3, 4, 5, 6),
                       sil_sample: int = 10000) -> dict:
    """Choose k by silhouette (elbow reported), fit on the full population, save tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = fs.X[fs.groups["E"]].to_numpy()
    S = shape_vectors(bins)
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(S), size=min(sil_sample, len(S)), replace=False)
    sel = []
    for k in ks:
        if k >= len(S):
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(S)
        sil = silhouette_score(S[sample], km.labels_[sample]) if len(np.unique(km.labels_[sample])) > 1 else np.nan
        sel.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    sel = pd.DataFrame(sel)
    sel.to_csv(out_dir / "cluster_selection.csv", index=False)
    best_k = int(sel.loc[sel["silhouette"].idxmax(), "k"])
    km, labels, prof, names = fit_archetypes(bins, fs.y, best_k, seed)
    prof.to_csv(out_dir / "archetypes.csv", index=False)
    assign = fs.meta[["code_module", "code_presentation", "id_student"]].copy()
    assign["cluster"] = labels
    assign["archetype"] = [names[c] for c in labels]
    print("[clusters] selection\n" + sel.to_string(index=False))
    print(f"[clusters] chosen k={best_k}\n" +
          prof[["cluster", "name", "n", "share", "at_risk_rate", "mean_total_clicks", "zero_share",
                "early_mass", "late_mass"]].round(3).to_string(index=False))
    return {"k": best_k, "selection": sel, "profile": prof, "assign": assign, "names": names, "model": km}
