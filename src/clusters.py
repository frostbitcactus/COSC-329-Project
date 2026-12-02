"""Group E: trajectory clusters.

* `TrajectoryCluster` — pipeline transformer. Takes the last `n_traj` columns (raw click bins), turns them
  into shape vectors (log1p, divided by the student's own total), fits k-means on the TRAINING fold only,
  and replaces the bins with a one-hot cluster id. Students with no clicks in the window (all-zero vector,
  no shape) get their own extra "never started" column instead of a k-means cluster.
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
            S = shape_vectors(traj)
            active = S.sum(1) > 0
            k = max(1, min(self.k, int(active.sum())))
            self.km_ = KMeans(n_clusters=k, n_init=4, random_state=self.random_state).fit(S[active])
        return self

    def transform(self, X):
        rest, traj = self._split(X)
        if not self.enabled or traj is None:
            return rest
        S = shape_vectors(traj)
        k = self.km_.n_clusters
        lab = np.where(S.sum(1) > 0, self.km_.predict(S), k)       # k = "never started"
        onehot = np.eye(k + 1)[lab]
        return np.hstack([rest, onehot])

    def feature_names(self, prefix_names: list[str]) -> list[str]:
        if not self.enabled or self.n_traj == 0:
            return list(prefix_names)
        return list(prefix_names) + [f"traj_cluster_{i}" for i in range(self.km_.n_clusters)] + \
            ["traj_never_started"]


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


NEVER = "never started"


def name_clusters(prof: pd.DataFrame) -> dict[int, str]:
    """Rule-based names from each cluster's mean shape (bins = equal slices of day -14 .. cutoff).

    b80 = first bin by which 80% of the cluster's click mass has happened.
      never started   : no clicks in the window (explicit cluster, not k-means)
      late surgers    : last-third mass exceeds first-third mass by > 0.10
      steady          : b80 in the last quarter of the window (activity spread throughout)
      pre-course only : > 50% of mass in bin 0 (the two weeks before the start)
      early quitters  : b80 within the first quarter of the window
      faders          : everything else (active early, then declining)
    Duplicate names get a volume suffix.
    """
    names: dict[int, str] = {}
    shape_cols = sorted(c for c in prof.columns if c.startswith("shape_"))
    n_b = len(shape_cols)
    for _, r in prof.iterrows():
        c = int(r["cluster"])
        if r.get("is_never", False):
            names[c] = NEVER
            continue
        s = r[shape_cols].to_numpy(float)
        cum = np.cumsum(s) / max(s.sum(), 1e-12)
        b80 = int(np.argmax(cum >= 0.8))
        third = max(1, n_b // 3)
        if s[-third:].sum() - s[:third].sum() > 0.10:
            names[c] = "late surgers"
        elif b80 >= int(np.ceil(0.75 * n_b)) - 1:
            names[c] = "steady"
        elif s[0] > 0.5:
            names[c] = "pre-course only"
        elif b80 < n_b // 4:
            names[c] = "early quitters"
        else:
            names[c] = "faders"
    # disambiguate duplicates by volume
    vol = prof.set_index("cluster")["mean_total_clicks"]
    for nm in set(names.values()):
        cs = [c for c, n in names.items() if n == nm]
        if len(cs) > 1:
            for i, c in enumerate(sorted(cs, key=lambda c: -vol[c])):
                names[c] = f"{nm} ({'higher' if i == 0 else 'lower' if i == len(cs) - 1 else 'mid'} volume)"
    return names


def assign_archetypes(km: KMeans, bins: np.ndarray) -> np.ndarray:
    """k-means label for active students, km.n_clusters for never-started (all-zero) students."""
    S = shape_vectors(bins)
    return np.where(S.sum(1) > 0, km.predict(S), km.n_clusters)


def fit_archetypes(bins: np.ndarray, y: np.ndarray, k: int, seed: int = 0):
    """Fit k-means on active students' shape vectors; return (model, labels, profile, names)."""
    S = shape_vectors(bins)
    active = S.sum(1) > 0
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(S[active])
    labels = assign_archetypes(km, bins)
    prof = _profile(bins, labels, y)
    prof["is_never"] = prof["cluster"] == k
    names = name_clusters(prof)
    prof.insert(1, "name", prof["cluster"].map(names))
    return km, labels, prof, names


def archetype_analysis(fs, out_dir: str | Path, seed: int = 0, ks=(3, 4, 5, 6),
                       sil_sample: int = 10000) -> dict:
    """Choose k by silhouette (elbow reported) on active students, fit, save tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = fs.X[fs.groups["E"]].to_numpy()
    S = shape_vectors(bins)
    act = S[S.sum(1) > 0]
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(act), size=min(sil_sample, len(act)), replace=False)
    sel = []
    for k in ks:
        if k >= len(act):
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(act)
        lab = km.labels_[sample]
        sil = silhouette_score(act[sample], lab) if len(np.unique(lab)) > 1 else np.nan
        sel.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    sel = pd.DataFrame(sel)
    sel.to_csv(out_dir / "cluster_selection.csv", index=False)
    best_k = int(sel.loc[sel["silhouette"].idxmax(), "k"])
    km, labels, prof, names = fit_archetypes(bins, fs.y, best_k, seed)
    prof.to_csv(out_dir / "archetypes.csv", index=False)
    assign = fs.meta[["code_module", "code_presentation", "id_student"]].copy()
    assign["cluster"] = labels
    assign["archetype"] = [names[c] for c in labels]
    print("[clusters] selection (active students)\n" + sel.to_string(index=False))
    print(f"[clusters] chosen k={best_k} (+ never started)\n" +
          prof[["cluster", "name", "n", "share", "at_risk_rate", "mean_total_clicks",
                "early_mass", "late_mass"]].round(3).to_string(index=False))
    return {"k": best_k, "selection": sel, "profile": prof, "assign": assign, "names": names, "model": km}
##Comment test