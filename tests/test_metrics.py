import numpy as np
import pandas as pd
import pytest

from src.experiment import compute_metrics, summarize


def test_hand_computed_metrics():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    pred = [1, 1, 0, 1, 0, 0, 0, 0]          # TP=2 FN=1 FP=1 TN=4
    score = [.9, .8, .3, .7, .2, .1, .4, .35]
    m = compute_metrics(y, pred, score)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    # AUC: positives {.9,.8,.3} vs negatives {.7,.2,.1,.4,.35}: pairs won = 5+5+2 = 12 of 15
    assert m["roc_auc"] == pytest.approx(12 / 15)


def test_summary_sd_definitions():
    folds = pd.DataFrame({"trial": [0, 0, 1, 1], "fold": [0, 1, 0, 1], "model": "m",
                          "precision": [.5, .7, .6, .8], "recall": 1.0, "f1": 1.0, "roc_auc": 1.0})
    s = summarize(folds).iloc[0]
    assert s["precision_mean"] == pytest.approx(0.65)
    assert s["precision_sd_trials"] == pytest.approx(np.std([0.6, 0.7], ddof=1))
    assert s["precision_sd_folds"] == pytest.approx(np.std([.5, .7, .6, .8], ddof=1))
