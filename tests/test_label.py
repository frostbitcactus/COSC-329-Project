import pandas as pd
import pytest

from src.cutoffs import label_from_result


def test_all_four_outcomes():
    y = label_from_result(pd.Series(["Pass", "Distinction", "Fail", "Withdrawn"]))
    assert y.tolist() == [0, 0, 1, 1]


def test_unknown_outcome_raises():
    with pytest.raises(ValueError):
        label_from_result(pd.Series(["Pass", "Incomplete"]))
