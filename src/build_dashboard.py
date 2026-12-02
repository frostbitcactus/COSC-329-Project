"""Build the self-contained dashboard (`dashboard/index.html`).

    python -m src.build_dashboard            # embed data into the HTML (re-scores first if needed)
    python -m src.build_dashboard --refresh  # re-score the call-list presentations, then build

Two inputs are embedded in one HTML file (no server, CDN or build step needed to open it):

* `results/dashboard/data.json` (from the interpret stage): main-experiment metrics, archetype cards,
  EU defaults.
* `results/dashboard/call_lists.json` (from `--refresh`): for each presentation in
  `dashboard.call_lists`, every enrolled student scored exactly like the demo command
  (`src.predict.score_presentation`: trained on all other presentations, calibrated, same reasons and
  same anonymised student numbers), plus each student's weekly clicks up to the cutoff.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .cutoffs import compute_cutoffs
from .decision import precision_at_k, recall_at_k
from .features import build_feature_matrix, weekly_clicks
from .load import load_tables
from .predict import resolve_model, score_presentation

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("dashboard_template.html")
PLACEHOLDER = "/*__DASHBOARD_DATA__*/null"


def refresh(cfg: dict, res: Path, raw_dir: str | None = None, n_jobs: int = -1) -> dict:
    """Score every call-list presentation; return (and save) the per-student payload."""
    cache = cfg["paths"]["cache_dir"]
    if raw_dir:
        cfg["paths"]["raw_dir"], cache = raw_dir, None
    cutoff = cfg["cutoff"]
    model = resolve_model(cfg, res, None)
    tables = load_tables(cfg["paths"]["raw_dir"], cache)
    cuts = compute_cutoffs(tables, cutoff)
    fs = build_feature_matrix(tables, cuts, cfg, spec=cutoff)
    wk = weekly_clicks(tables, cuts)
    out = []
    for mod, pres in cfg["dashboard"]["call_lists"]:
        t0 = time.time()
        df, info = score_presentation(mod, pres, cfg, tables, cuts, fs, cutoff, model, n_jobs)
        # same order as the demo's top_k_mask: stable sort on -risk, ties by position
        df = df.iloc[np.argsort(-df["risk"].to_numpy(), kind="stable")].reset_index(drop=True)
        w = wk[(wk["code_module"] == mod) & (wk["code_presentation"] == pres)]
        piv = w.pivot_table(index="id_student", columns="week", values="clicks", aggfunc="sum", fill_value=0)
        piv = piv.reindex(df["id_student"]).fillna(0)
        weeks = [int(c) for c in piv.columns]
        y, r = df["at_risk"].to_numpy(), df["risk"].to_numpy()
        info.update({"weeks": weeks, "cohort_mean": [round(float(v), 1) for v in piv.mean().to_numpy()],
                     "precision_at_10": precision_at_k(y, r, 0.10), "recall_at_10": recall_at_k(y, r, 0.10),
                     "seconds": round(time.time() - t0, 1)})
        info["students"] = [
            {"s": int(row.student), "r": round(float(row.risk), 4), "a": row.archetype,
             "why": [x for x in (row.reason_1, row.reason_2, row.reason_3) if x],
             "o": row.outcome, "y": int(row.at_risk), "w": [int(v) for v in clicks]}
            for row, clicks in zip(df.itertuples(), piv.to_numpy())]
        out.append(info)
        print(f"[dashboard] {mod} {pres}: n={info['n_students']}, cutoff day {info['cutoff_day']}, "
              f"at-risk {info['at_risk_rate']:.1%}, precision@10% {info['precision_at_10']:.1%}, "
              f"recall@10% {info['recall_at_10']:.1%} ({info['seconds']:.0f} s)", flush=True)
    payload = {"model": model, "cutoff": cutoff, "presentations": out}
    p = res / "dashboard" / "call_lists.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def _clean(o):
    """NaN/inf -> None so the embedded blob is strict JSON (browsers reject NaN)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def embed(data: dict, call_lists: dict, default: list[str], out_html: Path, template: Path = TEMPLATE) -> Path:
    """Write the HTML with the data embedded as a JSON script block."""
    payload = {
        "default": f"{default[0]} {default[1]}",
        "model": call_lists["model"], "cutoff": call_lists["cutoff"],
        "decision": {k: data["decision"][k] for k in ("C", "V", "e", "eu_threshold")},
        "model_summary": data["model_summary"],
        "clusters": data["clusters"],
        "curve_bins": data["meta"]["curve_bins"],
        "presentations": call_lists["presentations"],
    }
    blob = json.dumps(_clean(payload), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = template.read_text()
    if PLACEHOLDER not in html:
        raise ValueError("template is missing the data placeholder")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html.replace(PLACEHOLDER, blob))
    return out_html


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/main.yaml")
    ap.add_argument("--refresh", action="store_true", help="re-score the call-list presentations first")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default="dashboard/index.html")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    res = Path(a.results_dir or cfg["paths"]["results_dir"])
    cl_path = res / "dashboard" / "call_lists.json"
    if a.refresh or not cl_path.exists():
        call_lists = refresh(cfg, res)
    else:
        call_lists = json.loads(cl_path.read_text())
    data = json.loads((res / "dashboard" / "data.json").read_text())
    p = embed(data, call_lists, cfg["dashboard"]["default"], Path(a.out))
    print(f"[dashboard] wrote {p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
