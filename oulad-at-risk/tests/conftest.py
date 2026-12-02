import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.load import load_tables

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).with_name("fixtures")


@pytest.fixture(scope="session")
def _tables():
    return load_tables(FIXTURES)


@pytest.fixture
def tables(_tables):
    """Fresh deep copy per test so tests can mutate tables safely."""
    return {k: v.copy(deep=True) for k, v in _tables.items()}


@pytest.fixture
def cfg(tmp_path):
    c = yaml.safe_load((ROOT / "configs" / "main.yaml").read_text())
    c = copy.deepcopy(c)
    c["paths"] = {"raw_dir": str(FIXTURES), "cache_dir": None, "results_dir": str(tmp_path / "results")}
    c["n_jobs"] = 1
    c["models"] = ["logreg", "nb", "rf", "xgb", "svm"]
    c["model_params"]["rf"]["n_estimators"] = 30
    c["model_params"]["xgb"]["n_estimators"] = 30
    c["model_params"]["svm"]["n_components"] = 50
    c["dashboard"]["presentations"] = [["AAA", "2014J"]]
    c["ablations"]["exact_svm_rows"] = 200
    c["ablations"]["tuning_iter"] = 2
    return c


def mini_tables(courses, assess):
    """Minimal table dict for cutoff unit tests."""
    return {"courses": pd.DataFrame(courses, columns=["code_module", "code_presentation",
                                                      "module_presentation_length"]),
            "assess": pd.DataFrame(assess, columns=["code_module", "code_presentation", "id_assessment",
                                                    "assessment_type", "date", "weight"])}
