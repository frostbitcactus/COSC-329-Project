import numpy as np
import pandas as pd
import pytest

from src.decision import (capacity_table, eu_threshold, net_utility, precision_at_k, recall_at_k,
                          top_k_mask, utility_curve)


def test_eu_threshold_formula():
    assert eu_threshold(1, 10, 0.3) == pytest.approx(1 / 3)
    assert eu_threshold(2, 10, 0.5) == pytest.approx(0.4)


def test_net_utility_toy():
    y = np.array([1, 1, 0, 0, 0])
    contact = np.array([1, 0, 1, 0, 0], bool)
    # contacted: one at-risk (0.3*10 - 1 = 2) and one not (-1) -> total 1, per student 1/5
    assert net_utility(y, contact, 1, 10, 0.3) == pytest.approx(0.2)


def test_precision_recall_at_k_toy():
    y = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0])
    s = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .0])
    # top 20% = 2 students (scores .9 and .8): one at-risk
    assert precision_at_k(y, s, 0.2) == pytest.approx(0.5)
    assert recall_at_k(y, s, 0.2) == pytest.approx(1 / 3)
    # top 30% = 3 students: two at-risk
    assert precision_at_k(y, s, 0.3) == pytest.approx(2 / 3)
    assert recall_at_k(y, s, 0.3) == pytest.approx(2 / 3)
    assert top_k_mask(s, 0.05).sum() == 1          # ceil(0.5) = 1


def test_utility_curve_optimum_near_theory():
    """With perfectly calibrated p, the best threshold is the theoretical C/(eV)."""
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    cur = utility_curve(y, p, 1, 10, 0.3)
    best = cur.loc[cur["net_utility"].idxmax(), "threshold"]
    assert abs(best - 1 / 3) <= 0.02


def test_capacity_table_shapes():
    df = pd.DataFrame({"model": "m", "score": [.9, .1, .8, .2], "label": [1, 0, 0, 1],
                       "code_module": ["A", "A", "B", "B"], "code_presentation": "2013J"})
    t = capacity_table(df, [0.5])
    assert t["precision_pooled"].iloc[0] == pytest.approx(0.5)      # top-2 = .9 (1), .8 (0)
    assert t["precision_per_pres"].iloc[0] == pytest.approx(0.5)    # A: 1/1, B: 0/1
