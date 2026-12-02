import numpy as np
import pandas as pd

from src.cutoffs import build_population, compute_cutoffs


def _set_unreg(tables, sid, value):
    reg = tables["reg"]
    reg.loc[reg["id_student"] == sid, "date_unregistration"] = value


def test_unregistered_before_cutoff_excluded(tables):
    cut = compute_cutoffs(tables, "midterm")
    c = cut.loc[("AAA", "2013B")]
    sids = tables["info"].query("code_module=='AAA' and code_presentation=='2013B'")["id_student"].tolist()
    a, b, d, e = sids[:4]
    _set_unreg(tables, a, c - 1)      # before cutoff -> dropped
    _set_unreg(tables, b, c)          # on the cutoff day -> dropped (<=)
    _set_unreg(tables, d, c + 1)      # after -> kept
    _set_unreg(tables, e, np.nan)     # null -> kept
    pop = build_population(tables, cut)
    kept = set(pop.loc[(pop.code_module == "AAA") & (pop.code_presentation == "2013B"), "id_student"])
    assert a not in kept and b not in kept
    assert d in kept and e in kept


def test_population_one_row_per_registration(tables):
    pop = build_population(tables, compute_cutoffs(tables, "midterm"))
    assert not pop.duplicated(["code_module", "code_presentation", "id_student"]).any()
    assert set(pop["at_risk"].unique()) <= {0, 1}
    # every remaining unregistration is after the cutoff
    u = pop["date_unregistration"]
    assert ((u > pop["cutoff"]) | u.isna()).all()


def test_later_cutoff_shrinks_population(tables):
    n = [len(build_population(tables, compute_cutoffs(tables, s))) for s in ["day0", "midterm", "frac:0.75"]]
    assert n[0] >= n[1] >= n[2]
