# The Advisor's Monday — predicting at-risk students in OULAD

COSC 329 (Learning Analytics, UBC Okanagan) term project, 1-person option.

**Question.** Using only what an institution can see at a course's **midterm**, which students will **fail or
withdraw**? And if an advisor can only call a few students on Monday morning, who should they call?

**What this repo does.**
1. Builds leakage-safe features (demographics, VLE engagement, forum activity, assessments, engagement-trajectory
   clusters) from the Open University Learning Analytics Dataset at a per-presentation midterm cutoff.
2. Compares 5 classifiers (logistic regression, Gaussian NB, random forest, XGBoost, RBF-SVM via Nyström), each
   with SMOTE inside the pipeline, over **25 trials × 10-fold grouped CV**. It also runs hold-out and
   temporal (2013 → 2014) splits and 8 ablations.
3. Adds an interpretation layer: archetypes, feature importance, calibration, fairness, an
   **expected-utility contact threshold**, precision@k for limited advisor capacity, a dashboard data export,
   and a one-command demo that prints the advisor's call list.

The full build specification is [CLAUDE.md](CLAUDE.md). Every design choice and tradeoff, plus the surprising
results, are in [docs/decisions.md](docs/decisions.md).

---

## Results summary

Midterm cutoff (day 110–146 depending on the presentation). Population: 24,528 registrations still enrolled, of
which 37.3% are at risk. Mean ± SD over **25 trials × 10 folds**; the SD is **across the 25 trial-level means**.
SD across all 250 folds is in `results/tables/main_summary.csv` (`*_sd_folds`, ≈ 0.006–0.023).

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic regression | 0.7584 ± 0.0008 | **0.7872 ± 0.0006** | 0.7725 ± 0.0005 | 0.8998 ± 0.0002 |
| Gaussian NB | **0.8762 ± 0.0014** | 0.5025 ± 0.0033 | 0.6383 ± 0.0025 | 0.8471 ± 0.0003 |
| Random forest | 0.8085 ± 0.0013 | 0.7536 ± 0.0011 | **0.7800 ± 0.0008** | 0.9049 ± 0.0003 |
| XGBoost | 0.8353 ± 0.0016 | 0.7213 ± 0.0017 | 0.7740 ± 0.0014 | **0.9050 ± 0.0004** |
| SVM (Nyström) | 0.7732 ± 0.0015 | 0.7810 ± 0.0013 | 0.7770 ± 0.0011 | 0.9024 ± 0.0003 |
| *Stratified dummy* | 0.3725 ± 0.0040 | 0.3724 ± 0.0048 | 0.3724 ± 0.0042 | 0.4998 ± 0.0033 |

Highlights (full list in [docs/decisions.md → Observations](docs/decisions.md#observations)):

- **Splits.** Hold-out (10–30%) agrees with CV: XGBoost AUC 0.9032–0.9037. **Temporal** (train 2013, test
  2014): AUC 0.8806–0.8859. Last year's model still works, and logreg transfers best.
- **SMOTE** leaves AUC unchanged (±0.0014). It trades precision for recall, and class weights do the same job.
- **Assessments dominate.** Click features alone reach AUC 0.844; adding assessments raises it to 0.902.
  Forum clicks and demographics each add ≤ 0.003.
- **Cost of waiting** (XGBoost AUC): day 0 0.712 → first deadline 0.788 → 25% 0.841 → midterm 0.905 → 75% 0.945.
  But the students who withdraw early are already gone by the later cutoffs.
- **Decision analysis.** After isotonic calibration, the utility-optimal contact threshold is 0.33, exactly
  C/(eV) for C=1, V=10, e=0.3. Calling the top 10% of each presentation is 96–98% precise (XGBoost 0.975), but that list
  covers only ≈ 28% of at-risk students.
- **Leakage trap (demonstration, not a result).** Letting features see the whole course inflates AUC to 0.969.

---

## Materials

| Material | Where |
|---|---|
| Code | this repo, [`src/`](src/) (pipeline) + [`tests/`](tests/) |
| Data | OULAD, Kuzilek et al. (2017), *Scientific Data* 4:170171. Download: <https://archive.ics.uci.edu/dataset/349> (original page: <https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/>). **Not committed.** |
| Results | [`results/tables/`](results/tables/) (CSV), [`results/figures/`](results/figures/) (12 PNGs), [`results/raw/`](results/raw/) (per-fold CSVs), [`results/dashboard/data.json`](results/dashboard/data.json), [`results/demo/`](results/demo/) |
| EDA | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (outputs saved) |
| Design decisions + observations | [`docs/decisions.md`](docs/decisions.md) |
| Handoff summary (for report/slides/video) | [`docs/HANDOFF.md`](docs/HANDOFF.md) |
| Report | written separately (not in this repo) |
| Interactive dashboard | [`dashboard/index.html`](dashboard/index.html), one self-contained file (see [Dashboard](#dashboard)) |
| Demo video materials | [`docs/DEMO.md`](docs/DEMO.md) (run sheet + script) and [`docs/demo_slides.html`](docs/demo_slides.html) (3 slides) |
| Report slides + demo video | made separately (not in this repo) |

---

## Project and bug status

**Done.** Every feature in CLAUDE.md §6–§12b is implemented and has produced output from the full run.

| Feature | Status |
|---|---|
| §4 Cutoffs (midterm / early / day0 / frac) + population | ✅ |
| §6 Features A–E (demographics, engagement, forum, assessment, trajectory cluster) | ✅ |
| §7 Five models + exact-SVM check | ✅ |
| §8 Main experiment, 25 × 10 grouped CV | ✅ all 250 folds × 5 models |
| §9 Hold-out (30/20/10%, 25 repeats) + temporal split | ✅ |
| §10 Ablations 1–6 (+ exact SVM, leakage trap) | ✅ 5 trials × 10 folds each |
| §11 Importance, fairness, calibration, EU, capacity, dashboard export | ✅ |
| §12 Figures 1–12 | ✅ |
| §12b Demo command | ✅ (~30 s) |
| §13 Tests | ✅ 36 passing |

**Known issues and limitations**
- **No open bugs.** pytest prints a harmless `Nystroem n_components > n_samples` warning on the tiny fixtures.
- **macOS needs `brew install libomp`** for xgboost to import.
- **Archetypes are lopsided.** The silhouette-chosen archetypes put 87% of students in one "steady" cluster, and
  the four small clusters are all ≈ 95% at-risk. No "late surger" pattern exists at the midterm. See Observation 7.
- **Forum signal is clicks only.** OULAD has no posts or reply structure, so no social-network features.
- **Temporal SD reflects model seeds only.** The temporal split is a single fixed split, so its SD comes from 5 seeds.
- **Trial 0 only for some outputs.** Calibrated probabilities, EU curves, fairness and capacity use the trial-0
  out-of-fold predictions (24,528 rows), not all 25 trials.
- **Tiny platform differences.** Numbers were produced on macOS arm64 (Python 3.12.2). XGBoost / BLAS can differ
  in the last digits on other platforms.
- **`n_jobs: 8` in the config.** Lower it in `configs/main.yaml` on machines with fewer cores. Results don't
  depend on it.

---

## File structure → features

```
COSC-329-Project/
├── CLAUDE.md                  build specification
├── README.md                  this file
├── Makefile                   setup / test / eda / features / main / clusters / splits / ablations / interpret / figures / demo / dashboard / all / quick
├── requirements.txt           pinned versions
├── configs/main.yaml          cutoff, trials, folds, model params, EU defaults, quick-mode sizes
├── data/                      (gitignored) raw/ = 7 OULAD CSVs, cache/ = parquet cache
├── notebooks/
│   ├── make_eda.py            generates the notebook
│   └── 01_eda.ipynb           EDA: courses, students, clicks, forum, assessments
├── src/
│   ├── load.py                CSV → typed DataFrames, parquet cache, click aggregation (§2)
│   ├── cutoffs.py             cutoffs, population filter, label, population.csv (§3, §4)
│   ├── features.py            feature groups A–D, trajectory bins (E), FeatureSet (§5, §6)
│   ├── clusters.py            TrajectoryCluster transformer + archetype analysis (§6E)
│   ├── models.py              5 classifiers + leakage-safe imblearn pipeline (§7)
│   ├── experiment.py          metrics, grouped CV engine, main experiment, summaries (§8)
│   ├── splits.py              hold-out + temporal splits (§9)
│   ├── ablations.py           ablations 1–6, exact-SVM check, leakage trap (§10)
│   ├── decision.py            EU threshold, net utility, precision@k / recall@k (§11)
│   ├── interpret.py           calibration, EU, capacity, fairness, importance, dashboard (§11)
│   ├── figures.py             figures 1–12 (§12)
│   ├── predict.py             the advisor's call list demo (§12b)
│   ├── build_dashboard.py     scores the dashboard offerings and writes dashboard/index.html
│   ├── dashboard_template.html  HTML/CSS/JS of the dashboard (data is injected by build_dashboard.py)
│   └── run.py                 orchestrator: python -m src.run --stage … [--quick]
├── dashboard/index.html       interactive dashboard (open by double-clicking)
├── tests/                     pytest suite on synthetic fixtures (§13)
│   ├── fixtures/              7 tiny OULAD-shaped CSVs (+ make_fixtures.py generator)
│   └── test_*.py
├── results/
│   ├── tables/                every summary table (CSV) + runtime.json + environment.json
│   ├── figures/               01–12 PNGs, 150 dpi
│   ├── raw/                   per-fold / per-run CSVs (parquet OOF files are gitignored)
│   ├── dashboard/             data.json (interpret export, 0.82 MB) + call_lists.json (dashboard scores, 1.0 MB)
│   └── demo/                  call-list CSVs + console output of the chosen demo
└── docs/
    ├── decisions.md           every choice + tradeoff, and Observations
    ├── HANDOFF.md             one-file summary for the report / slides / video session
    ├── DEMO.md                demo-video run sheet and word-for-word script
    ├── demo_slides.html       3-slide deck for the video (arrow keys)
    └── img/                   dashboard screenshots
```

| Output | Produced by | Files |
|---|---|---|
| Population and class balance per cutoff | `cutoffs.py` | `tables/population.csv`, `tables/cutoffs_by_presentation.csv` |
| Main 25×10 CV | `experiment.py` | `raw/main_folds.csv`, `tables/main_summary.csv`, `tables/main_summary_pretty.csv` |
| Archetypes | `clusters.py` | `tables/cluster_selection.csv`, `tables/archetypes.csv` |
| Hold-out / temporal | `splits.py` | `tables/holdout_summary.csv`, `tables/temporal_summary.csv`, `raw/*_runs.csv` |
| Ablations | `ablations.py` | `tables/ablation_{smote,class_weight,demographics,feature_groups,waiting,tuning,leakage_trap}.csv`, `tables/exact_svm_check.csv` |
| Calibration | `interpret.py` | `tables/calibration.csv`, `tables/reliability.csv` |
| Expected utility | `interpret.py` + `decision.py` | `tables/eu_curves.csv`, `tables/eu_thresholds.csv` |
| Capacity (precision@k) | `decision.py` | `tables/capacity.csv` |
| Fairness | `interpret.py` | `tables/fairness.csv` |
| Importance | `interpret.py` | `tables/importance_permutation.csv`, `tables/importance_logreg.csv` |
| Dashboard data | `interpret.py` | `dashboard/data.json` |
| Interactive dashboard | `build_dashboard.py` | `dashboard/call_lists.json`, `../dashboard/index.html` |
| Figures | `figures.py` | `figures/01…12_*.png` |
| Demo | `predict.py` | `demo/<module>_<presentation>.csv` |

---

## Dashboard

![The dashboard at 1440×900](docs/img/dashboard.png)

**How to open:** double-click [`dashboard/index.html`](dashboard/index.html). It opens in any browser and works
offline, with no server and no install.

It shows the advisor's call list for one course offering at the midterm cutoff (AAA 2014J by default; also
BBB, DDD, FFF and GGG 2014J). You can do the following:
- set how many students the advisor can call, or switch to "everyone worth a call" (the expected-utility
  threshold; click "Worth a call if risk ≥ 0.33" to change C, V and e);
- watch the precision, recall, missed and net-utility tiles update;
- click a student to see all three reasons and their weekly clicks against the class average;
- turn on **Reveal outcomes** to see who actually failed or withdrew (misses are highlighted in amber,
  see [`docs/img/dashboard_revealed.png`](docs/img/dashboard_revealed.png)).

The ranks, student numbers, risks and reasons are the same as `python -m src.predict`. Rebuild with
`make dashboard`. URL hash options for screenshots: `#p=BBB%202014J`, `#cap=20`, `#mode=eu`, `#reveal`,
`#student=190`, `#costs`.

---

## Setup and running

Requires Python ≥ 3.11. On macOS, run `brew install libomp` first (needed by xgboost).

```bash
git clone https://github.com/frostbitcactus/COSC-329-Project.git
cd COSC-329-Project
make setup                     # .venv + pinned requirements
# download the OULAD zip from https://archive.ics.uci.edu/dataset/349 and extract the 7 CSVs to data/raw/
make test                      # 36 tests on synthetic fixtures, ~30-40 s, no OULAD needed
make quick                     # every stage on a 3k-row subsample -> results/quick/, ~1.5 min
make all                       # the full run -> results/, ~2 h 45 min
make demo                      # advisor's call list for AAA 2014J (~15-30 s)
make dashboard                 # rebuild dashboard/index.html (~45 s)
```

Individual stages (each reads the outputs of earlier ones from `results/`):

| Command | What | Runtime* |
|---|---|---|
| `make features` | parquet cache (first run, ~12 s), population tables, weekly curves | 0.1 min |
| `make main` | 25 trials × 10 folds × 5 models | 28.4 min |
| `make clusters` | archetype analysis | 0.2 min |
| `make splits` | hold-out (75 runs × 5 models) + temporal | 6.8 min |
| `make ablations` | ablations, tuning, exact SVM, leakage trap | 123.9 min (tuning ≈ 60 min) |
| `make interpret` | calibration, EU, capacity, fairness, importance, dashboard | 5.5 min |
| `make figures` | 12 PNGs from saved tables | 0.1 min |
| `make eda` | regenerate + execute the EDA notebook | ~0.5 min |
| `python -m src.predict --module AAA --presentation 2014J --capacity 0.10` | demo call list | 15–30 s |
| `make dashboard` | re-score 5 offerings + write `dashboard/index.html` | 0.7 min |

\* Measured on a 10-core Apple-silicon Mac with `n_jobs: 8`. Total ≈ 2 h 45 min. Stage `ablations` needs
`main` to have run (it picks the best two models for the cost-of-waiting curve), and `interpret` needs
`main` + `clusters`.

---

## Testing

```bash
make test        # or: .venv/bin/python -m pytest -q
```

The unit and integration tests run on tiny synthetic fixtures (`tests/fixtures/`, regenerated with
`python tests/make_fixtures.py`), so they need no OULAD download.

| Test file | Checks |
|---|---|
| `test_cutoffs.py` | midterm = closest deadline to half-way, tie → earlier, Exams and null dates excluded, other specs |
| `test_population.py` | unregistered before/on the cutoff dropped; after or null kept; one row per registration |
| `test_label.py` | all 4 outcomes map correctly; unknown outcome raises |
| `test_features.py` | **leakage**: clicks after the cutoff, late submissions, Exam rows, `final_result` and `date_unregistration` never change features (each with a positive control); expected columns, no NaN/inf, one row per registration, GGG weight fallback |
| `test_group_cv.py` | no `id_student` in both train and test in any fold; each row tested once per trial |
| `test_smote_train_only.py` | spy sampler is called once during `fit` only; test-fold size and labels unchanged; scaler and k-means see training rows only |
| `test_metrics.py` | hand-computed precision/recall/F1/AUC; both SD definitions |
| `test_decision.py` | EU threshold formula, net utility, precision@k / recall@k toy examples, optimum ≈ C/(eV) under perfect calibration |
| `test_pipeline_smoke.py` | `--quick` runs **all stages** end to end and writes every table + 12 figures; two runs give identical summaries |
| `test_predict_smoke.py` | the demo prints a non-empty, risk-sorted call list for xgb, logreg and svm |
| `test_dashboard.py` | `dashboard/index.html` exists, is < 5 MB, has no external scripts, and its embedded JSON parses (strict, no NaN) with anonymised students in call-list order; the builder round-trips data safely |

**Model-level acceptance criteria**, all met:
1. **Every model beats a stratified dummy on ROC-AUC.** Lowest model AUC is 0.8471 (NB) vs. 0.4998 for the dummy
   (`main_summary.csv`).
2. **The main run completes 25 × 10 folds for all 5 models.** `raw/main_folds.csv` has 1,250 rows (250 per model).
3. **Results are reproducible with a fixed seed.** Two `--quick` main runs give identical summaries (checked by
   `test_quick_run_reproducible` on fixtures, and on OULAD by comparing two quick runs).

---

## Reproducibility

- **Seeds.** Base seed 329 in `configs/main.yaml`. Every fit (SMOTE, k-means, RF, XGBoost, Nyström, LinearSVC)
  uses `329 + 1000·trial + fold`. CV shuffling uses `random_state = trial`, hold-out uses
  `random_state = repeat`. Results don't depend on `n_jobs`.
- **Versions.** Pinned in `requirements.txt`. The exact environment of the reported run is in
  `results/tables/environment.json`: Python 3.12.2, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1,
  imbalanced-learn 0.14.2, xgboost 3.4.1, matplotlib 3.11.2.
- **Committed vs. gitignored.** Small result files are committed. Large out-of-fold parquet files
  (`results/raw/*.parquet`) are gitignored; `make main` and `make interpret` regenerate them.
