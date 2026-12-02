import numpy as np

from src.cutoffs import compute_cutoffs
from src.experiment import cv_splits
from src.features import build_feature_matrix


def test_no_student_in_both_train_and_test(tables):
    fs = build_feature_matrix(tables, compute_cutoffs(tables, "midterm"), {})
    g = fs.student
    assert len(np.unique(g)) < len(g), "fixture must contain students with several registrations"
    for trial in range(3):
        splits = cv_splits(fs.y, g, 3, trial)
        seen = np.zeros(len(g), int)
        for tr, te in splits:
            assert not set(g[tr]) & set(g[te])
            seen[te] += 1
        assert (seen == 1).all()            # every row tested exactly once per trial
