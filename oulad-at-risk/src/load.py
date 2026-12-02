"""Load the 7 OULAD CSVs with explicit dtypes and cache them to parquet.

`load_tables` returns a dict of DataFrames:
    courses, info, reg, assess, sassess, vle, clicks

`clicks` is studentVle joined to vle.activity_type and aggregated to one row per
(code_module, code_presentation, id_student, date, activity_type). The ~10M-row
raw studentVle is never held in memory after the cache is built.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

KEY = ["code_module", "code_presentation", "id_student"]
PRES = ["code_module", "code_presentation"]

FILES = {
    "courses": "courses.csv",
    "info": "studentInfo.csv",
    "reg": "studentRegistration.csv",
    "assess": "assessments.csv",
    "sassess": "studentAssessment.csv",
    "vle": "vle.csv",
}

DTYPES = {
    "courses": {"code_module": "string", "code_presentation": "string",
                "module_presentation_length": "int32"},
    "info": {"code_module": "string", "code_presentation": "string", "id_student": "int64",
             "gender": "string", "region": "string", "highest_education": "string",
             "imd_band": "string", "age_band": "string", "num_of_prev_attempts": "int32",
             "studied_credits": "int32", "disability": "string", "final_result": "string"},
    "reg": {"code_module": "string", "code_presentation": "string", "id_student": "int64",
            "date_registration": "float64", "date_unregistration": "float64"},
    "assess": {"code_module": "string", "code_presentation": "string", "id_assessment": "int64",
               "assessment_type": "string", "date": "float64", "weight": "float64"},
    "sassess": {"id_assessment": "int64", "id_student": "int64", "date_submitted": "int32",
                "is_banked": "int8", "score": "float64"},
    "vle": {"id_site": "int64", "code_module": "string", "code_presentation": "string",
            "activity_type": "string", "week_from": "float64", "week_to": "float64"},
}

SVLE_DTYPES = {"code_module": "category", "code_presentation": "category", "id_student": "int64",
               "id_site": "int64", "date": "int32", "sum_click": "int32"}


def _read(path: Path, dtypes: dict) -> pd.DataFrame:
    return pd.read_csv(path, dtype=dtypes, na_values=["?", ""], keep_default_na=True)


def _build_clicks(raw_dir: Path, vle: pd.DataFrame) -> pd.DataFrame:
    svle = pd.read_csv(raw_dir / "studentVle.csv", dtype=SVLE_DTYPES)
    site_type = vle.set_index("id_site")["activity_type"].astype("category")
    svle["activity_type"] = svle["id_site"].map(site_type).astype("category")
    clicks = (svle.groupby(["code_module", "code_presentation", "id_student", "date", "activity_type"],
                           observed=True, sort=False)["sum_click"].sum().reset_index())
    for c in ["code_module", "code_presentation", "activity_type"]:
        clicks[c] = clicks[c].astype("string")
    clicks["date"] = clicks["date"].astype("int32")
    clicks["sum_click"] = clicks["sum_click"].astype("int64")
    return clicks


def load_tables(raw_dir: str | Path, cache_dir: str | Path | None = None, verbose: bool = False) -> dict:
    """Load all tables. If `cache_dir` is given, read/write parquet there."""
    raw_dir = Path(raw_dir)
    cache = Path(cache_dir) if cache_dir else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}
    t0 = time.time()
    for name, fname in FILES.items():
        pq = cache / f"{name}.parquet" if cache else None
        if pq is not None and pq.exists():
            tables[name] = pd.read_parquet(pq)
        else:
            tables[name] = _read(raw_dir / fname, DTYPES[name])
            if pq is not None:
                tables[name].to_parquet(pq, index=False)
    pq = cache / "clicks.parquet" if cache else None
    if pq is not None and pq.exists():
        tables["clicks"] = pd.read_parquet(pq)
    else:
        tables["clicks"] = _build_clicks(raw_dir, tables["vle"])
        if pq is not None:
            tables["clicks"].to_parquet(pq, index=False)
    for name, df in tables.items():
        for c in ("code_module", "code_presentation", "activity_type", "assessment_type"):
            if c in df.columns:
                df[c] = df[c].astype(str)
    if verbose:
        print(f"[load] {', '.join(f'{k}={len(v):,}' for k, v in tables.items())} "
              f"({time.time() - t0:.1f}s)")
    return tables
