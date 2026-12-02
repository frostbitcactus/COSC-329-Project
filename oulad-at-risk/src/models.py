"""The 5 classifiers (§7) and the leakage-safe pipeline:

    prep (log1p+scale counts, scale numeric, passthrough flags, passthrough traj bins)
    → TrajectoryCluster (k-means on training fold) → SMOTE (training fold only) → classifier
"""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC
from xgboost import XGBClassifier

from .clusters import TrajectoryCluster
from .features import column_kinds

MODEL_NAMES = ["logreg", "nb", "rf", "xgb", "svm"]
COUNT_PREFIXES = ("clicks_", "active_days", "forum_clicks", "forum_active_days", "collab_clicks",
                  "days_since_last_active", "recent_ratio")


def is_count(col: str) -> bool:
    return col.startswith(COUNT_PREFIXES) and not col.endswith("_z") and not col.startswith("clicks_per")


def make_classifier(name: str, params: dict, seed: int, n_jobs: int = 1, class_weight: bool = False,
                    pos_weight: float = 1.0):
    p = dict(params or {})
    cw = "balanced" if class_weight else None
    if name == "logreg":
        return LogisticRegression(max_iter=p.get("max_iter", 2000), C=p.get("C", 1.0), class_weight=cw,
                                  random_state=seed)
    if name == "nb":
        return GaussianNB()                                   # no class_weight option
    if name == "rf":
        return RandomForestClassifier(n_estimators=p.get("n_estimators", 300),
                                      min_samples_leaf=p.get("min_samples_leaf", 2),
                                      class_weight=cw, n_jobs=n_jobs, random_state=seed)
    if name == "xgb":
        kw = {k: v for k, v in p.items()}
        return XGBClassifier(**kw, scale_pos_weight=pos_weight if class_weight else 1.0,
                             n_jobs=n_jobs, random_state=seed, verbosity=0)
    if name == "svm":
        return SkPipeline([("nys", Nystroem(kernel="rbf", n_components=p.get("n_components", 500),
                                            random_state=seed)),
                           ("svc", LinearSVC(C=p.get("C", 1.0), dual="auto", class_weight=cw,
                                             max_iter=5000, random_state=seed))])
    if name == "svm_exact":
        return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=cw, random_state=seed)
    raise ValueError(f"unknown model {name!r}")


def make_prep(cols: list[str]) -> tuple[ColumnTransformer, list[str], int]:
    """ColumnTransformer + output names (before clustering) + number of trailing traj columns."""
    num, flags, traj = column_kinds(cols)
    counts = [c for c in num if is_count(c)]
    other = [c for c in num if not is_count(c)]
    tr = []
    if counts:
        tr.append(("counts", SkPipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                         ("sc", StandardScaler())]), counts))
    if other:
        tr.append(("num", StandardScaler(), other))
    if flags:
        tr.append(("flags", "passthrough", flags))
    if traj:
        tr.append(("traj", "passthrough", traj))            # must stay last: TrajectoryCluster slices the tail
    names = counts + other + flags
    return ColumnTransformer(tr, remainder="drop", sparse_threshold=0), names, len(traj)


def make_pipeline(name: str, cols: list[str], cfg: dict, seed: int, balance: str = "smote",
                  n_jobs: int = 1, y_train: np.ndarray | None = None, sampler=None,
                  use_cluster: bool = True) -> Pipeline:
    """balance: 'smote' | 'none' | 'class_weight'. `sampler` overrides SMOTE (tests use a spy)."""
    prep, _, n_traj = make_prep(cols)
    k = cfg.get("features", {}).get("cluster_k", 4)
    pos_weight = 1.0
    if y_train is not None and balance == "class_weight":
        pos = max(int(np.sum(y_train == 1)), 1)
        pos_weight = (len(y_train) - pos) / pos
    clf = make_classifier(name, cfg.get("model_params", {}).get(name.replace("_exact", ""), {}), seed,
                          n_jobs=n_jobs, class_weight=balance == "class_weight", pos_weight=pos_weight)
    steps = [("prep", prep),
             ("cluster", TrajectoryCluster(n_traj=n_traj, k=k, random_state=seed,
                                           enabled=use_cluster and n_traj > 0))]
    if balance == "smote":
        if sampler is None:
            kn = 5
            if y_train is not None:
                kn = int(max(1, min(5, np.bincount(np.asarray(y_train, int), minlength=2).min() - 1)))
            sampler = SMOTE(random_state=seed, k_neighbors=kn)
        steps.append(("smote", sampler))
    steps.append(("clf", clf))
    return Pipeline(steps)


def predict_scores(pipe, X) -> np.ndarray:
    """Positive-class probability if available, else the decision function (SVMs)."""
    if hasattr(pipe, "predict_proba") and hasattr(pipe[-1], "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def feature_names_out(pipe, cols: list[str]) -> list[str]:
    _, names, _ = make_prep(cols)
    return pipe.named_steps["cluster"].feature_names(names)
