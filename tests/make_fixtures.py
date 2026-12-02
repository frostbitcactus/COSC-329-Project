"""Generate the tiny synthetic OULAD-shaped CSVs in tests/fixtures/ (deterministic).

    python tests/make_fixtures.py

Six presentations (AAA x4 so the temporal split works, BBB x2), ~45 students each, some
students registered in two modules (exercises grouped CV). Outcomes depend on a latent
engagement level so models have signal to learn.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).with_name("fixtures")
rng = np.random.default_rng(0)

PRESENTATIONS = [("AAA", "2013B", 240), ("AAA", "2013J", 268), ("AAA", "2014B", 241),
                 ("AAA", "2014J", 262), ("BBB", "2013J", 268), ("BBB", "2014J", 269)]
N_PER = 45
TYPES = ["oucontent", "homepage", "quiz", "forumng", "resource", "subpage", "url", "ouwiki", "glossary"]
REGIONS = ["Scotland", "London Region", "Wales", "South Region", "North Region"]
IMD = ["0-10%", "10-20", "20-30%", "50-60%", "90-100%", None]

courses, assess, sassess, vle, svle, info, reg = [], [], [], [], [], [], []
aid, site = 1000, 50000
shared_pool = list(range(9000, 9015))            # students who take two modules

for mod, pres, length in PRESENTATIONS:
    courses.append((mod, pres, length))
    # assessments: 4 TMAs, 2 CMAs (weight 0), Exam with date and a second Exam with null date
    plan = [("TMA", 25, 10), ("CMA", 40, 0), ("TMA", 70, 20), ("TMA", length // 2 - 5, 30),
            ("CMA", length // 2 + 20, 0), ("TMA", length - 40, 40), ("Exam", length, 100), ("Exam", None, 100)]
    aids = []
    for typ, d, w in plan:
        assess.append((mod, pres, aid, typ, d, w))
        aids.append((aid, typ, d))
        aid += 1
    sites = {}
    for t in TYPES:
        sites[t] = site
        vle.append((site, mod, pres, t, None, None))
        site += 1

    base = 1000 + 100 * len(courses)
    studs = list(range(base, base + N_PER))
    if pres.endswith("J") and pres.startswith("2013"):
        studs[:8] = shared_pool[:8] if mod == "AAA" else shared_pool[:8]   # same ids in AAA & BBB 2013J
    for sid in studs:
        u = rng.uniform()
        at_risk = rng.uniform() < 0.85 - 0.75 * u
        if at_risk:
            outcome = "Withdrawn" if rng.uniform() < 0.45 else "Fail"
        else:
            outcome = "Distinction" if u > 0.8 and rng.uniform() < 0.5 else "Pass"
        unreg = None
        if outcome == "Withdrawn":
            r = rng.uniform()
            unreg = None if r < 0.2 else int(rng.integers(-20, length - 10))
        info.append((mod, pres, sid, rng.choice(["M", "F"]), rng.choice(REGIONS),
                     rng.choice(["A Level or Equivalent", "Lower Than A Level", "HE Qualification"]),
                     IMD[rng.integers(len(IMD))], rng.choice(["0-35", "35-55", "55<="]),
                     int(rng.integers(0, 2)), int(rng.choice([60, 120])), rng.choice(["N", "Y"], p=[0.9, 0.1]),
                     outcome))
        reg.append((mod, pres, sid, int(rng.integers(-120, 5)) if rng.uniform() > 0.03 else None, unreg))
        last_day = unreg if unreg is not None else (length if not at_risk else int(rng.integers(30, length)))
        # clicks: active probability rises with u
        for day in range(-12, last_day + 1):
            if rng.uniform() < 0.05 + 0.25 * u:
                t = TYPES[rng.integers(len(TYPES))]
                svle.append((mod, pres, sid, sites[t], day, int(rng.integers(1, 6 + int(10 * u)))))
        # submissions (non-exam submitted with prob ~u; exam only if completed)
        for a_id, typ, d in aids:
            if typ == "Exam":
                if outcome in ("Pass", "Distinction", "Fail") and d is not None:
                    sassess.append((a_id, sid, d, 0, float(rng.integers(30, 100))))
                continue
            if d > last_day or rng.uniform() > 0.2 + 0.8 * u:
                continue
            sub = d + int(rng.integers(-5, 4))
            score = None if rng.uniform() < 0.02 else float(np.clip(30 + 65 * u + rng.normal(0, 10), 0, 100))
            sassess.append((a_id, sid, sub, int(rng.uniform() < 0.03), score))


def write(name, rows, cols):
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(OUT / name, index=False, na_rep="?")
    print(f"{name}: {len(df)} rows")


OUT.mkdir(exist_ok=True)
write("courses.csv", courses, ["code_module", "code_presentation", "module_presentation_length"])
write("assessments.csv", assess, ["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"])
write("studentAssessment.csv", sassess, ["id_assessment", "id_student", "date_submitted", "is_banked", "score"])
write("vle.csv", vle, ["id_site", "code_module", "code_presentation", "activity_type", "week_from", "week_to"])
write("studentVle.csv", svle, ["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"])
write("studentInfo.csv", info, ["code_module", "code_presentation", "id_student", "gender", "region",
                                "highest_education", "imd_band", "age_band", "num_of_prev_attempts",
                                "studied_credits", "disability", "final_result"])
write("studentRegistration.csv", reg, ["code_module", "code_presentation", "id_student", "date_registration",
                                       "date_unregistration"])
