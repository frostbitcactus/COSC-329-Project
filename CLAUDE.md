# CLAUDE.md — OULAD At-Risk Prediction ("The Advisor's Monday")

COSC 329 (Learning Analytics, UBCO) term project, 1-person option. This file is the build spec for this repo. Read it fully before writing code. When a decision isn't covered here, pick the simplest defensible option and record it in `docs/decisions.md` (the report needs these tradeoffs).

## 1. Goal

Predict which students will **fail or withdraw** from an Open University module, using only data available at a simulated **midterm cutoff**. Compare 5 classifiers (with SMOTE) over 10-fold CV × 25 shuffled trials, and report mean ± SD of precision, recall, F1 and ROC-AUC. Then add an interpretation layer: student engagement archetypes (k-means), plus an expected-utility "who should the advisor call?" analysis that feeds an interactive dashboard (built separately, outside this repo).

### Grading rubric (optimize for this)

| Item | Pts | What it means for the repo |
|---|---|---|
| Documentation | 5 | README lists all materials, project/bug status, and file structure mapped to features |
| Features completed | 30 | Every feature in §6–§12 is implemented and produces an output |
| Features working & tested | 10 | pytest suite plus model-level results; testing criteria stated in the README |
| Code link / testable | 5 | A fresh clone plus the README steps reproduces the results |
| Report (written separately) | 20 | Needs the result tables, figures and `docs/decisions.md` from this repo |

## 2. Data

OULAD (Kuzilek et al., 2017). Download the zip manually from the UCI ML Repository, https://archive.ics.uci.edu/dataset/349 (the "Download" button; ~450 MB unzipped). The original OU page has moved to https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/. Extract the 7 CSVs into `data/raw/`. **Never commit data.** `data/` goes in `.gitignore`, and the README links to the source.

| File | Key columns |
|---|---|
| `courses.csv` | code_module, code_presentation, module_presentation_length (days) |
| `studentInfo.csv` | code_module, code_presentation, id_student, gender, region, highest_education, imd_band, age_band, num_of_prev_attempts, studied_credits, disability, final_result |
| `studentRegistration.csv` | code_module, code_presentation, id_student, date_registration, date_unregistration |
| `assessments.csv` | code_module, code_presentation, id_assessment, assessment_type (TMA/CMA/Exam), date (deadline, days from start; may be null), weight |
| `studentAssessment.csv` | id_assessment, id_student, date_submitted, is_banked, score (may be null) |
| `vle.csv` | id_site, code_module, code_presentation, activity_type, week_from, week_to |
| `studentVle.csv` | code_module, code_presentation, id_student, id_site, date, sum_click (~10M rows; read with explicit dtypes and cache to parquet) |

All dates are integer days relative to the presentation start. Negative values mean before the course started.

**Unit of analysis:** one row per `(code_module, code_presentation, id_student)` registration. A student can appear in several modules, so CV must group by `id_student`.

## 3. Label

`at_risk = 1` if final_result ∈ {Fail, Withdrawn}; `0` if ∈ {Pass, Distinction}. The positive class is at-risk, and all metrics are computed for it.

## 4. Cutoffs (`src/cutoffs.py`)

All cutoffs are computed per presentation and are configurable:

- **`midterm` (primary):** among that presentation's non-Exam assessments with a non-null date, take the one whose deadline is closest to `module_presentation_length / 2`. The cutoff is its deadline day. Break ties with the earlier one.
- **`early`:** deadline of the first non-Exam assessment.
- **`day0`:** cutoff = 0 (demographics, registration and pre-course clicks only).
- **`frac:<x>`:** `round(x * length)`, for the cost-of-waiting curve (e.g., 0.25 and 0.75).

**Population at a cutoff:** drop registrations with `date_unregistration <= cutoff`, because their outcome is already known. Keep Withdrawn students whose unregistration date is null or after the cutoff. Log and save the population size and class balance for every cutoff to `results/tables/population.csv`.

## 5. Leakage rules (enforced by tests)

1. Use only VLE rows with `date <= cutoff`.
2. Use only assessment submissions with `date_submitted <= cutoff`. Count an assessment as "due" only if its deadline is `<= cutoff`.
3. Never use Exam rows, `date_unregistration` (beyond the population filter), or `final_result` (beyond the label) as features.
4. Fit SMOTE, scalers and k-means **inside the CV pipeline**, so they see training folds only.
5. Within-presentation normalization of engagement counts uses cohort statistics at the cutoff. This is label-free and realistic: at the cutoff an institution can see the whole cohort's clicks. Document it in decisions.md.

## 6. Features (`src/features.py`)

Every function takes `(tables, cutoff_by_presentation)` and returns a DataFrame keyed by the unit of analysis.

**A. Demographic / registration**
- `gender`, `region`, `disability`: one-hot.
- `age_band`, `imd_band`, `highest_education`: ordinal-encoded, with a missing indicator for imd_band.
  - Tradeoff: ordinal keeps SMOTE interpolation meaningful and dimensions low, at the cost of assuming equal spacing.
- `num_of_prev_attempts`, `studied_credits`, `date_registration` (registration lead time).

**B. Engagement (VLE, up to the cutoff)**
- `clicks_total`, `active_days`, `clicks_per_active_day`.
- `clicks_precourse` (date < 0).
- `days_since_last_active` (cutoff − last active day; if never active, cutoff + 1 or a large sentinel, plus a `never_active` flag).
- `clicks_<activity_type>` for the main types (oucontent, resource, quiz, homepage, subpage, url, forumng, ouwiki, oucollaborate, …; group rare types as `other`).
- `share_<type>` = clicks of that type / total.
- `weekly_slope`: least-squares slope of weekly clicks over the weeks up to the cutoff.
- `recent_ratio`: last-2-weeks clicks / mean weekly clicks before that, smoothed.
- Z-scored within presentation: `clicks_total_z`, `active_days_z`.

**C. Forum ("interaction in discussion forums")**
- `forum_clicks` (forumng), `forum_active_days`, `forum_share`.
- `collab_clicks` (oucollaborate + ouwiki).
- Note in decisions.md: OULAD has forum *clicks* only, with no posts or reply graph, so SNAPP-style isolation networks are impossible.

**D. Assessment (up to the cutoff)**
- `n_due`, `n_submitted`, `submit_ratio`, `missed_any`.
- `mean_score`, `weighted_score` (weight-averaged; fall back to the plain mean when weights sum to 0, e.g., module GGG).
- `mean_days_late` (date_submitted − deadline), `n_late`, `any_banked`.
- `tma_mean`, `cma_mean`.
- Missing scores: impute with 0 for not submitted, and add a flag.

**E. Trajectory cluster (`src/clusters.py`)**
- A transformer that, inside the pipeline, fits k-means on per-student weekly-click vectors (weeks −2 … cutoff week). Vectors are log1p-transformed and divided by the student's total, so shape is separated from volume (volume is already covered by B).
- It outputs a one-hot cluster id.
- A separate analysis script fits on the full population for descriptive archetypes. Pick k ∈ {3…6} by silhouette and elbow, then report per-cluster mean curves, size and at-risk rate. Name the clusters after inspecting them (e.g., "never started", "faders", "late surgers", "steady").

## 7. Models (`src/models.py`)

Use fixed, reasonable defaults. Do **not** heavily tune: tuning is discussed in the report as an improvement, and §10 includes one small tuning ablation.

| Name | Estimator |
|---|---|
| `logreg` | LogisticRegression(max_iter=2000, C=1.0) |
| `nb` | GaussianNB() |
| `rf` | RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1) |
| `xgb` | XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="logloss", n_jobs=-1) |
| `svm` | Nystroem(kernel="rbf", n_components=500) → LinearSVC(C=1.0, dual="auto"). Use decision_function for AUC. |

**Exact-SVM check:** SVC(kernel="rbf", C=1, gamma="scale") on a stratified 5,000-row subsample, 10-fold × 3 trials, compared with the Nystroem SVM on the same subsample. This justifies the approximation.

**Pipeline:** `imblearn.pipeline.Pipeline([("prep", ColumnTransformer: StandardScaler on numeric, passthrough on encoded), ("cluster", TrajectoryCluster), ("smote", SMOTE(random_state=seed)), ("clf", model)])`. All randomness is seeded from `(trial, fold)`.

## 8. Main experiment (`src/experiment.py`)

- Cutoff: `midterm`, with all features.
- For trial t in 0..24, use `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=t)` with groups = id_student.
- For each fold and each model, fit on train and predict on test. Record precision, recall and F1 at the 0.5 threshold (`predict`), plus ROC-AUC from scores.
- Outputs:
  - `results/raw/main_folds.csv` (trial, fold, model, metrics, fit seconds).
  - `results/tables/main_summary.csv` (mean ± SD per model per metric). Compute the SD across the 25 trial-level means, and also report the SD across all 250 folds; state which is which.
  - Out-of-fold scores for trial 0, saved to `results/raw/oof_trial0.parquet` (row key, model, score, label).

## 9. Additional splits (`src/splits.py`)

- **Hold-out:** GroupShuffleSplit at test sizes 0.3, 0.2 and 0.1, with 25 repeats each and all 5 models, using the same metrics.
- **Temporal:** train on 2013B + 2013J, test on 2014B + 2014J, all 5 models. Ask: "would last year's model work this year?"

## 10. Ablations (`src/ablations.py`)

These run on 5 trials × 10-fold to save time. State this in the README.

1. With vs. without SMOTE.
2. SMOTE vs. `class_weight="balanced"` (or `scale_pos_weight` for XGB). NB has no weight option, so note it.
3. With vs. without demographic features (group A).
4. Cost of waiting: cutoffs day0, early, frac:0.25, midterm and frac:0.75, using the best 2 models plus logreg.
5. Small tuning: RandomizedSearchCV (20 iterations, inner 3-fold) for rf and xgb on trial 0 only, to show the size of the gain.
6. Feature groups: B only, B + C, B + C + D, all.

## 11. Interpretation and decision analysis (`src/interpret.py`, `src/decision.py`)

- **Importance:** permutation importance (on held-out folds) for rf and xgb, plus logreg standardized coefficients. Show the top 15.
- **Fairness:** from trial-0 out-of-fold predictions, recall, precision and positive rate by imd_band, age_band, disability and gender.
- **Expected utility:** contacting a student costs `C`. A save is worth `V`, and the intervention works with probability `e`. Contact if `p * e * V > C`, so the threshold is `C / (e * V)`. Defaults: C=1, V=10, e=0.3, giving a threshold of 0.33.
  - Report the expected net utility vs. threshold curve for each model.
  - Compare the EU-optimal threshold with 0.5 and with the F1-optimal threshold.
  - Probabilities must be meaningful: check calibration (reliability plot) and apply CalibratedClassifierCV (isotonic) if needed. Note SVM/Nystroem has no predict_proba, so calibrate it.
- **Capacity:** precision@k and recall@k for k = 5%, 10% and 20% of students contacted (the advisor's Monday).
- **Dashboard export:** `results/dashboard/data.json` with an anonymized row index (no id_student), module, the best model's calibrated probability, label, cluster name, 5–6 key features, and cluster summary curves. Keep it under ~5 MB: subsample to one or two presentations if needed.

## 12. Figures (`src/figures.py` → `results/figures/*.png`, 150 dpi)

1. Class balance overall vs. at each cutoff.
2. Weekly-click curves by final_result.
3. Archetype mean curves with at-risk rate per cluster.
4. Main results: bar chart with error bars, 4 metrics × 5 models.
5. ROC curves (trial 0, out-of-fold).
6. Cost-of-waiting AUC vs. cutoff day.
7. SMOTE ablation.
8. Feature importance.
9. Calibration plot.
10. EU vs. threshold.
11. Fairness by IMD band.
12. "Leakage trap": AUC with leaked features (e.g., all clicks over the full course) vs. the honest pipeline. Mark it clearly as a demonstration, never a result.

## 12b. Demo command (`src/predict.py`) — for the video demo

A single command with clear input and output, used live in the demo video:

```
python -m src.predict --module BBB --presentation 2014J --cutoff midterm --capacity 0.10 [--model xgb]
```

- Train on all *other* presentations, using the same features and pipeline (including SMOTE), then score the chosen presentation at the cutoff.
- Print a short header: the course offering, cutoff day, number of students still enrolled, and the actual at-risk rate (labels are used only for the evaluation printed at the end).
- Print **the advisor's call list**: the top `capacity` share of students by risk. Columns: anonymized row #, risk %, archetype cluster, and 3 readable reasons (the largest contributors, e.g., "missed TMA 2", "no clicks in 12 days", "clicks down 60% vs. cohort").
- End with "how did we do": precision@capacity and recall@capacity vs. the true outcomes, plus the expected-utility threshold and how many students exceed it.
- Runtime under ~60 s. Also write the list to `results/demo/<module>_<presentation>.csv`.
- Add a smoke test: it runs on fixtures and prints a non-empty list.

## 13. Tests (`tests/`, pytest)

Tests use tiny synthetic fixture CSVs in `tests/fixtures/` (committed), so they run without OULAD. Required:

- `test_cutoffs`: the midterm pick on a synthetic course, tie-break, exams excluded.
- `test_population`: students unregistered before the cutoff are excluded; unregistered-after and null are kept.
- `test_label`: mapping of all 4 outcomes.
- `test_no_leakage_vle`: adding clicks after the cutoff leaves features unchanged.
- `test_no_leakage_assessment`: a submission after the cutoff, or an Exam row, leaves features unchanged.
- `test_feature_matrix`: expected columns, no NaN/inf, one row per registration.
- `test_group_cv`: no id_student appears in both train and test in any fold.
- `test_smote_train_only`: test-fold size and labels are unchanged, and the resampler is called only during fit (spy sampler).
- `test_metrics`: hand-computed toy example.
- `test_decision`: EU threshold formula and precision@k on a toy example.
- `test_pipeline_smoke`: the full pipeline runs end to end on fixtures in `--quick` mode.

Model-level acceptance criteria (README "Testing criteria"):

- All models beat a stratified dummy baseline on ROC-AUC.
- The main run completes 25 × 10 folds for all 5 models.
- Results are reproducible with a fixed seed (identical summary when run twice in quick mode).

## 14. Repo layout and commands

```
README.md  CLAUDE.md  requirements.txt  Makefile  .gitignore
configs/main.yaml        # cutoff, trials, folds, model params, EU defaults
data/raw/                # (gitignored) OULAD CSVs
data/cache/              # (gitignored) parquet cache
src/  load.py cutoffs.py features.py clusters.py models.py experiment.py
      splits.py ablations.py interpret.py decision.py figures.py run.py
tests/ fixtures/ test_*.py
notebooks/01_eda.ipynb   # EDA narrative with outputs saved (courses, students, clicks, forum, assessments)
results/ tables/ figures/ raw/ dashboard/   # commit tables + figures + dashboard json; gitignore large raw files
docs/decisions.md        # every feature-engineering choice + tradeoff
```

Makefile targets: `setup`, `test`, `eda`, `features`, `main`, `splits`, `ablations`, `interpret`, `figures`, `all`, `quick`. `python -m src.run --config configs/main.yaml [--quick]`, where `--quick` means 2 trials × 3 folds on a subsample, finishing in under 2 minutes.

Pin versions in requirements.txt: pandas, numpy, pyarrow, scikit-learn, imbalanced-learn, xgboost, matplotlib, pyyaml, pytest, jupyter. Target Python 3.11+.

## 15. README must include

- Project summary.
- Materials list: code, data link, results, report, slides.
- **Project and bug status:** what's done, known issues, limitations.
- File structure mapped to each feature in §6–§12.
- Setup and run steps with expected runtimes.
- Testing criteria and how to run the tests.
- Results summary table.
- Reproducibility notes: seeds, versions.

## 16. Build order

1. Scaffold the repo, load the data, build the parquet cache, run EDA → commit.
2. Cutoffs, population and label, with tests → commit.
3. Features A–D with leakage tests → commit.
4. Pipeline, models and the `--quick` main run → commit.
5. Full main experiment (run in the background; log progress) → commit results.
6. Clusters, splits and ablations → commit.
7. Interpretation, decision analysis, figures and the dashboard export → commit.
8. README, decisions.md and final test pass → push to GitHub.
9. Write `docs/HANDOFF.md` (see §17) → commit and push.

After each milestone, print a short status: what was built, test results, any surprises in the numbers (e.g., SMOTE not helping, NB doing poorly). Surprises are valuable for the report's Discussion section, so log them in `docs/decisions.md` under "Observations".

## 17. Handoff (`docs/HANDOFF.md`) — final step

The report, slides, demo-video script and dashboard are written afterwards in a separate Claude (Cowork) session. That session reads this repo's folder directly, so it needs one file that summarizes everything without re-running anything. Write `docs/HANDOFF.md` with:

1. **Status:** the repo URL; which features in §6–§12b are done, partial or skipped; known bugs; total runtime of the full run; Python and package versions.
2. **Data facts:** the population size and at-risk rate overall and at each cutoff (from population.csv), the midterm cutoff day for each presentation, and archetype names with size and at-risk rate.
3. **Headline results:** the main table (5 models × 4 metrics, mean ± SD) copied in as markdown, the best model, and the hold-out and temporal split results.
4. **Ablation results:** one line each, giving the numbers and the takeaway (SMOTE vs. none vs. class weights, demographics on/off, feature groups, cost-of-waiting AUCs by cutoff, tuning gain, exact vs. Nystroem SVM).
5. **Interpretation:** the top 10 features for the best model, calibration notes, the EU-optimal threshold vs. 0.5 vs. F1-optimal, precision@k and recall@k at 5/10/20%, and the fairness gaps that stand out.
6. **Observations:** anything surprising or unexpected, copied from decisions.md. These feed the report's Discussion section.
7. **Demo:** the exact demo command that gives the clearest story (try 2–3 presentations and pick one), with its full console output pasted in, plus one "miss" row worth showing on camera.
8. **File index:** the path of every figure with a one-line caption, the tables, `results/dashboard/data.json` with its size and schema, and `docs/decisions.md`.

Keep it factual. Use only numbers copied from the result files, and don't round away the SDs.
