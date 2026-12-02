import numpy as np
import pandas as pd
import pandas.testing as pdt

from src.cutoffs import build_population, compute_cutoffs
from src.features import build_feature_matrix

PRES = ("AAA", "2013J")


def _fs(tables, spec="midterm"):
    return build_feature_matrix(tables, compute_cutoffs(tables, spec), {})


def _student_in_pop(tables, cut):
    pop = build_population(tables, cut)
    p = pop[(pop.code_module == PRES[0]) & (pop.code_presentation == PRES[1])]
    return int(p["id_student"].iloc[0])


def _site(tables, typ="oucontent"):
    v = tables["vle"]
    return int(v[(v.code_module == PRES[0]) & (v.code_presentation == PRES[1]) & (v.activity_type == typ)]
               ["id_site"].iloc[0])


def _add_clicks(tables, sid, date, n=50, typ="oucontent"):
    row = pd.DataFrame({"code_module": [PRES[0]], "code_presentation": [PRES[1]], "id_student": [sid],
                        "date": [date], "activity_type": [typ], "sum_click": [n]})
    tables["clicks"] = pd.concat([tables["clicks"], row.astype(tables["clicks"].dtypes.to_dict())],
                                 ignore_index=True)


# ---------------------------------------------------------------- leakage: VLE
def test_no_leakage_vle(tables):
    cut = compute_cutoffs(tables, "midterm")
    c = int(cut.loc[PRES])
    base = _fs(tables).X
    sid = _student_in_pop(tables, cut)
    for d in (c + 1, c + 30, 400):
        _add_clicks(tables, sid, d, typ="forumng")
        _add_clicks(tables, sid, d, typ="oucontent")
    pdt.assert_frame_equal(base, _fs(tables).X)


def test_vle_positive_control(tables):
    """Clicks on/before the cutoff must change features (so the test above is not vacuous)."""
    cut = compute_cutoffs(tables, "midterm")
    base = _fs(tables).X
    _add_clicks(tables, _student_in_pop(tables, cut), int(cut.loc[PRES]))
    assert not base.equals(_fs(tables).X)


# ---------------------------------------------------------------- leakage: assessments
def _due_assessment(tables, cut):
    a = tables["assess"]
    a = a[(a.code_module == PRES[0]) & (a.code_presentation == PRES[1]) & (a.assessment_type != "Exam")]
    return int(a[a["date"] <= cut.loc[PRES]]["id_assessment"].iloc[0])


def test_no_leakage_assessment_late_submission(tables):
    cut = compute_cutoffs(tables, "midterm")
    base = _fs(tables).X
    sid = _student_in_pop(tables, cut)
    aid = _due_assessment(tables, cut)
    s = tables["sassess"]
    tables["sassess"] = s[~((s.id_student == sid) & (s.id_assessment == aid))]
    base = _fs(tables).X                       # baseline: student has NOT submitted this one
    late = pd.DataFrame({"id_assessment": [aid], "id_student": [sid],
                         "date_submitted": [int(cut.loc[PRES]) + 1], "is_banked": [0], "score": [99.0]})
    tables["sassess"] = pd.concat([tables["sassess"], late.astype(s.dtypes.to_dict())], ignore_index=True)
    pdt.assert_frame_equal(base, _fs(tables).X)


def test_no_leakage_exam_rows(tables):
    cut = compute_cutoffs(tables, "midterm")
    base = _fs(tables).X
    a = tables["assess"]
    exam = a[(a.code_module == PRES[0]) & (a.code_presentation == PRES[1]) & (a.assessment_type == "Exam")]
    # move the exam deadline before the cutoff and add an early exam submission: still ignored
    tables["assess"].loc[exam.index, "date"] = 1.0
    sid = _student_in_pop(tables, cut)
    s = tables["sassess"]
    row = pd.DataFrame({"id_assessment": [int(exam["id_assessment"].iloc[0])], "id_student": [sid],
                        "date_submitted": [2], "is_banked": [0], "score": [5.0]})
    tables["sassess"] = pd.concat([s, row.astype(s.dtypes.to_dict())], ignore_index=True)
    pdt.assert_frame_equal(base, _fs(tables).X)


def test_assessment_positive_control(tables):
    cut = compute_cutoffs(tables, "midterm")
    sid = _student_in_pop(tables, cut)
    aid = _due_assessment(tables, cut)
    s = tables["sassess"]
    tables["sassess"] = s[~((s.id_student == sid) & (s.id_assessment == aid))]
    base = _fs(tables).X
    on_time = pd.DataFrame({"id_assessment": [aid], "id_student": [sid],
                            "date_submitted": [int(cut.loc[PRES])], "is_banked": [0], "score": [99.0]})
    tables["sassess"] = pd.concat([tables["sassess"], on_time.astype(s.dtypes.to_dict())], ignore_index=True)
    assert not base.equals(_fs(tables).X)


def test_label_and_unregistration_not_features(tables):
    """Changing final_result / a later unregistration date changes y but never X."""
    cut = compute_cutoffs(tables, "midterm")
    fs0 = _fs(tables)
    sid = _student_in_pop(tables, cut)
    m = (tables["info"].id_student == sid) & (tables["info"].code_module == PRES[0]) & \
        (tables["info"].code_presentation == PRES[1])
    old = tables["info"].loc[m, "final_result"].iloc[0]
    tables["info"].loc[m, "final_result"] = "Pass" if old in ("Fail", "Withdrawn") else "Withdrawn"
    r = tables["reg"]
    r.loc[(r.id_student == sid) & (r.code_module == PRES[0]) & (r.code_presentation == PRES[1]),
          "date_unregistration"] = int(cut.loc[PRES]) + 5
    fs1 = _fs(tables)
    pdt.assert_frame_equal(fs0.X, fs1.X)
    assert (fs0.y != fs1.y).sum() == 1


# ---------------------------------------------------------------- matrix
EXPECTED = ["gender_m", "disability_y", "age_band_ord", "imd_band_ord", "imd_missing",
            "highest_education_ord", "num_of_prev_attempts", "studied_credits", "date_registration",
            "clicks_total", "active_days", "clicks_per_active_day", "clicks_precourse",
            "days_since_last_active", "never_active", "clicks_oucontent", "share_oucontent",
            "clicks_other", "weekly_slope", "recent_ratio", "clicks_total_z", "active_days_z",
            "forum_clicks", "forum_active_days", "forum_share", "collab_clicks",
            "n_due", "n_submitted", "submit_ratio", "missed_any", "mean_score", "weighted_score",
            "mean_days_late", "n_late", "any_banked", "tma_mean", "cma_mean"]


def test_feature_matrix(tables):
    cut = compute_cutoffs(tables, "midterm")
    fs = _fs(tables)
    pop = build_population(tables, cut)
    assert len(fs.X) == len(pop) == len(fs.y) == len(fs.meta)
    assert not fs.meta.duplicated(["code_module", "code_presentation", "id_student"]).any()
    for c in EXPECTED:
        assert c in fs.X.columns, c
    assert np.isfinite(fs.X.to_numpy()).all()
    assert sum(len(v) for v in fs.groups.values()) == fs.X.shape[1]
    assert len(fs.groups["E"]) == 12
    # never-active students get the sentinel gap
    na = fs.X["never_active"] == 1
    if na.any():
        assert (fs.X.loc[na, "days_since_last_active"] > fs.meta.loc[na, "cutoff"]).all()


def test_feature_matrix_all_cutoffs(tables):
    for spec in ["day0", "early", "frac:0.25", "midterm", "frac:0.75"]:
        fs = _fs(tables, spec)
        assert np.isfinite(fs.X.to_numpy()).all(), spec
        assert fs.X.shape[1] == 78


def test_weighted_score_falls_back_to_mean(tables):
    """All weights 0 (module GGG-style) -> weighted_score equals mean_score."""
    tables["assess"]["weight"] = 0.0
    fs = _fs(tables)
    np.testing.assert_allclose(fs.X["weighted_score"], fs.X["mean_score"])
