"""Entry point:  python -m src.run --config configs/main.yaml [--stage STAGE] [--quick]

Stages: features, main, clusters, splits, ablations, interpret, figures, all.
--quick = 2 trials × 3 folds on a ~4,000-row subsample, written to results/quick/ (< 2 min).
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .cutoffs import compute_cutoffs, save_population_tables
from .features import build_feature_matrix, weekly_clicks
from .load import KEY, load_tables

STAGES = ["features", "main", "clusters", "splits", "ablations", "interpret", "figures"]


def load_config(path: str | Path, quick: bool = False, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if overrides:
        for k, v in overrides.items():
            cfg[k] = v
    return resolve(cfg, quick)


def resolve(cfg: dict, quick: bool) -> dict:
    """Fill cfg['_run'] with the effective sizes for this run."""
    cfg = copy.deepcopy(cfg)
    base = Path(cfg["paths"]["results_dir"])
    q = cfg.get("quick", {})
    a = cfg.get("ablations", {})
    s = cfg.get("splits", {})
    run = {"quick": quick, "out_dir": str(base / "quick") if quick else str(base),
           "trials": q.get("trials", 2) if quick else cfg["cv"]["trials"],
           "folds": q.get("folds", 3) if quick else cfg["cv"]["folds"],
           "n_rows": q.get("n_rows") if quick else None,
           "abl_trials": q.get("ablation_trials", 1) if quick else a.get("trials", 5),
           "abl_folds": q.get("folds", 3) if quick else a.get("folds", 10),
           "holdout_repeats": q.get("holdout_repeats", 2) if quick else s.get("holdout_repeats", 25),
           "tuning_iter": 2 if quick else a.get("tuning_iter", 20),
           "tuning_outer_folds": 1 if quick else None,         # None = all folds of trial 0
           "waiting_cutoffs": ["day0", cfg["cutoff"]] if quick else a.get("waiting_cutoffs"),
           "exact_svm_rows": min(1000, a.get("exact_svm_rows", 5000)) if quick else a.get("exact_svm_rows", 5000),
           "exact_svm_trials": 1 if quick else a.get("exact_svm_trials", 3),
           "temporal_seeds": 1 if quick else s.get("temporal_seeds", 5)}
    cfg["_run"] = run
    return cfg


def get_features(tables: dict, cfg: dict, spec: str | None = None):
    spec = spec or cfg["cutoff"]
    fs = build_feature_matrix(tables, compute_cutoffs(tables, spec), cfg, spec=spec)
    n = cfg["_run"].get("n_rows")
    if n:
        fs = fs.subsample(n, cfg.get("seed", 0))
    return fs


def stage_features(tables, cfg, out: Path):
    (out / "tables").mkdir(parents=True, exist_ok=True)
    save_population_tables(tables, cfg["population_cutoffs"], out / "tables")
    # full-course weekly curves by final_result (descriptive; figure 2)
    wk = weekly_clicks(tables, compute_cutoffs(tables, "full"))
    wk = wk.merge(tables["info"][KEY + ["final_result"]], on=KEY)
    curves = wk.groupby(["final_result", "week"])["clicks"].agg(["mean", "median", "size"]).reset_index()
    curves.to_csv(out / "tables" / "weekly_by_result.csv", index=False)
    fs = get_features(tables, cfg)
    desc = fs.X.describe().T
    desc.insert(0, "group", [next(g for g, cs in fs.groups.items() if c in cs) for c in desc.index])
    desc.to_csv(out / "tables" / "feature_summary.csv")
    print(f"[features] {fs.X.shape[0]:,} rows × {fs.X.shape[1]} cols "
          f"({', '.join(f'{g}:{len(c)}' for g, c in fs.groups.items())})")
    return fs


def write_env(out: Path):
    import imblearn
    import matplotlib
    import sklearn
    import xgboost
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__,
           "imbalanced-learn": imblearn.__version__, "xgboost": xgboost.__version__,
           "matplotlib": matplotlib.__version__}
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "tables" / "environment.json").write_text(json.dumps(env, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--stage", default="all", choices=STAGES + ["all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--raw-dir", default=None, help="override paths.raw_dir (tests use fixtures)")
    ap.add_argument("--results-dir", default=None, help="override paths.results_dir")
    ap.add_argument("--n-jobs", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.raw_dir:
        cfg["paths"]["raw_dir"] = args.raw_dir
        cfg["paths"]["cache_dir"] = None
    if args.results_dir:
        cfg["paths"]["results_dir"] = args.results_dir
    if args.n_jobs:
        cfg["n_jobs"] = args.n_jobs
    cfg = resolve(cfg, args.quick)
    return run(cfg, [args.stage] if args.stage != "all" else STAGES)


def run(cfg: dict, stages: list[str]):
    out = Path(cfg["_run"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    r = cfg["_run"]
    t_start = time.time()
    print(f"[run] stages={stages} quick={r['quick']} out={out}", flush=True)
    tables = load_tables(cfg["paths"]["raw_dir"], cfg["paths"].get("cache_dir"), verbose=True)
    write_env(out)
    timings = {}
    fs = None
    for st in stages:
        t0 = time.time()
        if st == "features":
            fs = stage_features(tables, cfg, out)
        else:
            fs = fs if fs is not None else get_features(tables, cfg)
            if st == "main":
                from .experiment import run_main
                run_main(fs, cfg, out, r["trials"], r["folds"])
            elif st == "clusters":
                from .clusters import archetype_analysis
                archetype_analysis(fs, out / "tables", seed=cfg.get("seed", 0))
            elif st == "splits":
                from .splits import run_splits
                run_splits(tables, fs, cfg, out)
            elif st == "ablations":
                from .ablations import run_ablations
                run_ablations(tables, fs, cfg, out)
            elif st == "interpret":
                from .interpret import run_interpret
                run_interpret(tables, fs, cfg, out)
            elif st == "figures":
                from .figures import make_figures
                make_figures(cfg, out)
        timings[st] = round(time.time() - t0, 1)
        print(f"[run] stage {st} finished in {timings[st] / 60:.1f} min", flush=True)
    tpath = out / "tables" / "runtime.json"
    prev = json.loads(tpath.read_text()) if tpath.exists() else {}
    prev.update(timings)
    tpath.write_text(json.dumps(prev, indent=2))
    print(f"[run] total {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
