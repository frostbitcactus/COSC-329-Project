import numpy as np

from src.cutoffs import compute_cutoffs
from tests.conftest import mini_tables


def test_midterm_picks_closest_deadline():
    t = mini_tables([("X", "2013J", 200)],
                    [("X", "2013J", 1, "TMA", 30, 10), ("X", "2013J", 2, "TMA", 95, 20),
                     ("X", "2013J", 3, "CMA", 130, 0), ("X", "2013J", 4, "Exam", 100, 100)])
    # half-way = 100; Exam at exactly 100 must be ignored; 95 (dist 5) beats 130 (dist 30)
    assert compute_cutoffs(t, "midterm").loc[("X", "2013J")] == 95


def test_midterm_tie_breaks_to_earlier():
    t = mini_tables([("X", "2013J", 200)],
                    [("X", "2013J", 1, "TMA", 110, 10), ("X", "2013J", 2, "CMA", 90, 0)])
    assert compute_cutoffs(t, "midterm").loc[("X", "2013J")] == 90


def test_null_dates_and_exams_excluded():
    t = mini_tables([("X", "2013J", 200)],
                    [("X", "2013J", 1, "TMA", np.nan, 10), ("X", "2013J", 2, "TMA", 40, 10),
                     ("X", "2013J", 3, "Exam", 99, 100), ("X", "2013J", 4, "Exam", np.nan, 100)])
    assert compute_cutoffs(t, "midterm").loc[("X", "2013J")] == 40
    assert compute_cutoffs(t, "early").loc[("X", "2013J")] == 40


def test_other_specs():
    t = mini_tables([("X", "2013J", 200), ("Y", "2014B", 241)],
                    [("X", "2013J", 1, "TMA", 19, 10), ("X", "2013J", 2, "CMA", 12, 0),
                     ("Y", "2014B", 3, "TMA", 50, 10)])
    assert compute_cutoffs(t, "early").to_dict() == {("X", "2013J"): 12, ("Y", "2014B"): 50}
    assert (compute_cutoffs(t, "day0") == 0).all()
    assert compute_cutoffs(t, "frac:0.25").to_dict() == {("X", "2013J"): 50, ("Y", "2014B"): 60}
    assert compute_cutoffs(t, "full").to_dict() == {("X", "2013J"): 200, ("Y", "2014B"): 241}


def test_fixture_midterm(tables):
    cut = compute_cutoffs(tables, "midterm")
    # AAA 2013B: length 240 -> half 120; TMA at 115 (dist 5) is closest
    assert cut.loc[("AAA", "2013B")] == 115
    assert len(cut) == 6
