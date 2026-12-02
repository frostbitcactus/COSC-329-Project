import pandas as pd
import pandas.testing as pdt

from src.run import resolve, run
from tests.conftest import FIXTURES


def _cfg(cfg, results):
    c = dict(cfg)
    c["paths"] = {"raw_dir": str(FIXTURES), "cache_dir": None, "results_dir": str(results)}
    return resolve(c, quick=True)


def test_quick_pipeline_end_to_end(cfg, tmp_path):
    c = _cfg(cfg, tmp_path / "a")
    run(c, ["features", "main"])
    out = tmp_path / "a" / "quick"
    summ = pd.read_csv(out / "tables" / "main_summary.csv")
    assert set(summ["model"]) == {"logreg", "nb", "rf", "xgb", "svm", "dummy"}
    folds = pd.read_csv(out / "raw" / "main_folds.csv")
    assert len(folds) == 2 * 3 * 5
    assert (out / "raw" / "oof_trial0.parquet").exists()
    assert (out / "tables" / "population.csv").exists()


def test_quick_run_reproducible(cfg, tmp_path):
    for name in ("a", "b"):
        run(_cfg(cfg, tmp_path / name), ["main"])
    cols = lambda d: d.drop(columns=[c for c in d.columns if "fit_seconds" in c])  # noqa: E731
    a = pd.read_csv(tmp_path / "a" / "quick" / "tables" / "main_summary.csv")
    b = pd.read_csv(tmp_path / "b" / "quick" / "tables" / "main_summary.csv")
    pdt.assert_frame_equal(cols(a), cols(b))
