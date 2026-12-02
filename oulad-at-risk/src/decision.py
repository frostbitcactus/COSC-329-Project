"""Decision analysis (§11): expected utility of contacting students, and capacity metrics.

Contacting costs C; a save is worth V; the intervention works with probability e.
Contact iff p·e·V > C  ⇔  p > C / (e·V).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def eu_threshold(C: float, V: float, e: float) -> float:
    return C / (e * V)


def net_utility(y, contact, C: float, V: float, e: float) -> float:
    """Realised expected net utility per student: each contacted at-risk student yields e·V,
    every contact costs C. (Uses true labels; expectation is over intervention success.)"""
    y = np.asarray(y)
    contact = np.asarray(contact, bool)
    return float((y[contact] * e * V - C).sum() / len(y))


def expected_utility_from_p(p, contact, C, V, e) -> float:
    """Model-expected net utility per student (uses calibrated p instead of labels)."""
    p = np.asarray(p)
    contact = np.asarray(contact, bool)
    return float((p[contact] * e * V - C).sum() / len(p))


def utility_curve(y, p, C, V, e, thresholds=None) -> pd.DataFrame:
    thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2) if thresholds is None else thresholds
    y = np.asarray(y)
    p = np.asarray(p)
    rows = []
    for t in thresholds:
        c = p >= t
        tp = int((y[c] == 1).sum())
        prec = tp / c.sum() if c.sum() else np.nan
        rec = tp / max(int(y.sum()), 1)
        f1 = 2 * prec * rec / (prec + rec) if c.sum() and (prec + rec) > 0 else 0.0
        rows.append({"threshold": t, "net_utility": net_utility(y, c, C, V, e),
                     "expected_utility": expected_utility_from_p(p, c, C, V, e),
                     "contacted_share": c.mean(), "precision": prec, "recall": rec, "f1": f1})
    return pd.DataFrame(rows)


def top_k_mask(score, k_share: float) -> np.ndarray:
    """Boolean mask of the top ceil(k_share·n) scores (ties broken by position, deterministic)."""
    score = np.asarray(score)
    n_k = int(np.ceil(k_share * len(score)))
    order = np.argsort(-score, kind="stable")
    m = np.zeros(len(score), bool)
    m[order[:n_k]] = True
    return m


def precision_at_k(y, score, k_share: float) -> float:
    m = top_k_mask(score, k_share)
    return float(np.asarray(y)[m].mean()) if m.any() else np.nan


def recall_at_k(y, score, k_share: float) -> float:
    y = np.asarray(y)
    m = top_k_mask(score, k_share)
    return float(y[m].sum() / max(y.sum(), 1))


def capacity_table(df: pd.DataFrame, ks, by_presentation: bool = True) -> pd.DataFrame:
    """precision@k / recall@k per model; `df` has model, score, label (+ code_module/code_presentation).
    Pooled = rank everyone together; per-presentation = rank within each course offering, then average
    (what an advisor responsible for one offering would see)."""
    rows = []
    for m, g in df.groupby("model"):
        for k in ks:
            r = {"model": m, "k": k, "precision_pooled": precision_at_k(g["label"], g["score"], k),
                 "recall_pooled": recall_at_k(g["label"], g["score"], k),
                 "base_rate": g["label"].mean()}
            if by_presentation:
                pp = g.groupby(["code_module", "code_presentation"])
                r["precision_per_pres"] = pp.apply(lambda x: precision_at_k(x["label"], x["score"], k)).mean()
                r["recall_per_pres"] = pp.apply(lambda x: recall_at_k(x["label"], x["score"], k)).mean()
            rows.append(r)
    return pd.DataFrame(rows)
