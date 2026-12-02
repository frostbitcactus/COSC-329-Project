import numpy as np
from imblearn.over_sampling import SMOTE

from src.cutoffs import compute_cutoffs
from src.experiment import cv_splits
from src.features import build_feature_matrix
from src.models import make_pipeline


class SpySMOTE(SMOTE):
    calls = []

    def fit_resample(self, X, y, **kw):
        Xr, yr = super().fit_resample(X, y, **kw)
        SpySMOTE.calls.append((len(y), len(yr)))
        return Xr, yr


def test_smote_only_during_fit(tables, cfg):
    fs = build_feature_matrix(tables, compute_cutoffs(tables, "midterm"), cfg)
    tr, te = cv_splits(fs.y, fs.student, 3, 0)[0]
    SpySMOTE.calls = []
    pipe = make_pipeline("logreg", list(fs.X.columns), cfg, 0, sampler=SpySMOTE(random_state=0, k_neighbors=3))
    pipe.fit(fs.X.iloc[tr], fs.y[tr])
    assert len(SpySMOTE.calls) == 1
    n_in, n_out = SpySMOTE.calls[0]
    assert n_in == len(tr) and n_out > n_in            # resampled the training fold only
    y_before = fs.y[te].copy()
    pred = pipe.predict(fs.X.iloc[te])
    proba = pipe.predict_proba(fs.X.iloc[te])
    assert len(SpySMOTE.calls) == 1                    # never called at predict time
    assert len(pred) == len(te) == len(proba)          # test fold size unchanged
    assert np.array_equal(fs.y[te], y_before)          # test labels unchanged


def test_cluster_and_scaler_fit_on_train_only(tables, cfg):
    fs = build_feature_matrix(tables, compute_cutoffs(tables, "midterm"), cfg)
    tr, te = cv_splits(fs.y, fs.student, 3, 0)[0]
    pipe = make_pipeline("logreg", list(fs.X.columns), cfg, 0, y_train=fs.y[tr])
    pipe.fit(fs.X.iloc[tr], fs.y[tr])
    km = pipe.named_steps["cluster"].km_
    assert km.labels_.shape[0] == len(tr)              # k-means saw training rows only
    sc = pipe.named_steps["prep"].named_transformers_["num"]
    assert sc.n_samples_seen_ == len(tr)               # scaler saw training rows only
