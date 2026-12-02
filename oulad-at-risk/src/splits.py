"""Additional splits (§9): grouped hold-out at 30/20/10% and a temporal 2013 → 2014 split."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .experiment import METRICS, run_tasks


def holdout_tasks(fs, cfg, test_sizes, repeats) -> list[dict]:
    tasks = []
    for ts in test_sizes:
        for r in range(repeats):
            gss = GroupShuffleSplit(n_splits=1, test_size=ts, random_state=r)
            tr, te = next(gss.split(fs.X, fs.y, fs.student))
            tasks.append(dict(X=fs.X, y=fs.y, train=tr, test=te, models=cfg["models"], cfg=cfg,
                              seed=int(cfg.get("seed", 0) + 100_000 + 1000 * r + int(ts * 100)),
                              tags={"test_size": ts, "repeat": r}))
    return tasks


def temporal_tasks(fs, cfg, seeds) -> list[dict]:
    s = cfg["splits"]
    pres = fs.meta["code_presentation"]
    tr = np.where(pres.isin(s["temporal_train"]))[0]
    te = np.where(pres.isin(s["temporal_test"]))[0]
    return [dict(X=fs.X, y=fs.y, train=tr, test=te, models=cfg["models"], cfg=cfg,
                 seed=int(cfg.get("seed", 0) + 200_000 + i), tags={"repeat": i}) for i in range(seeds)]


def _agg(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)[METRICS]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    out["n_runs"] = df.groupby(by).size()
    return out.reset_index()


def run_splits(tables, fs, cfg, out: Path):
    r = cfg["_run"]
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    nj = cfg.get("n_jobs", 1)

    ho, _ = run_tasks(holdout_tasks(fs, cfg, cfg["splits"]["holdout_test_sizes"], r["holdout_repeats"]),
                      nj, label="holdout")
    ho.to_csv(out / "raw" / "holdout_runs.csv", index=False)
    ho_sum = _agg(ho, ["test_size", "model"])
    ho_sum.to_csv(out / "tables" / "holdout_summary.csv", index=False)
    print("[splits] hold-out (mean ± SD over repeats)\n" + ho_sum.round(4).to_string(index=False))

    tt = temporal_tasks(fs, cfg, r["temporal_seeds"])
    te_df, _ = run_tasks(tt, nj, label="temporal")
    te_df.to_csv(out / "raw" / "temporal_runs.csv", index=False)
    t_sum = _agg(te_df, ["model"])
    t_sum.insert(1, "n_train", len(tt[0]["train"]))
    t_sum.insert(2, "n_test", len(tt[0]["test"]))
    t_sum.to_csv(out / "tables" / "temporal_summary.csv", index=False)
    print(f"[splits] temporal train={cfg['splits']['temporal_train']} test={cfg['splits']['temporal_test']} "
          f"(SD over {r['temporal_seeds']} model seeds)\n" + t_sum.round(4).to_string(index=False))
