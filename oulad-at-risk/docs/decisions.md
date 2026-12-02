# Design decisions and tradeoffs

Every choice not fixed by `CLAUDE.md`, with the reason and the tradeoff. Observations (surprises in the
numbers) are logged at the end and feed the report's Discussion section.

## Data loading
- **Click cache.** `studentVle.csv` (10.6M rows) is joined to `vle.activity_type` and aggregated to one row per
  (registration, day, activity_type) → 5.4M rows in `data/cache/clicks.parquet`. Nothing downstream needs
  `id_site` granularity, so no information used by any feature is lost.
- `?` is read as missing in every file.

## Cutoffs and population
- **Midterm** = the non-Exam deadline closest to half the presentation length (ties → earlier). Across the 22
  presentations this gives day 110–146 (mean 125.5), roughly 46–54% of the way through.
- An unregistration **on** the cutoff day counts as known (`date_unregistration <= cutoff` is dropped).
- Fallback (never triggered in OULAD): a presentation with no dated non-Exam assessment uses round(length/2).
- `full` cutoff (= module length) exists only for the leakage-trap demonstration (figure 12).

## Features (`src/features.py`)
### A. Demographic / registration (23 columns)
- `gender`, `disability`: single 0/1 column each; `region`: full one-hot over the 13 OULAD regions (fixed list so
  every cutoff/fixture yields identical columns; L2-regularised logreg tolerates the redundant dummy).
- `age_band`, `highest_education`, `imd_band`: ordinal codes. Tradeoff: SMOTE interpolation stays meaningful and
  dimensionality stays low, at the cost of assuming equal spacing between bands.
- `imd_band` missing (3.8% at midterm) → constant 4.5 (scale midpoint) + `imd_missing` flag. A constant (not a
  data median) keeps the imputation label- and fold-free. The raw data spells one band `10-20` (no `%`); both
  spellings map to 1.
- `date_registration` missing (45 rows) → presentation-population median + `date_registration_missing` flag.

### B. Engagement (26 columns)
- Only VLE rows with `date <= cutoff`. Pre-course clicks (date < 0) count toward totals.
- `days_since_last_active` for never-active students = cutoff + 30 (pre-course clicks start at day −25 in
  OULAD, so this exceeds any real gap) + `never_active` flag.
- Activity types: `oucontent, resource, quiz, homepage, subpage, url, page` get `clicks_`/`share_` columns; the
  remaining rare types (glossary, questionnaire, dataplus, …) are pooled as `other`. **forumng, oucollaborate and
  ouwiki are deliberately left to group C**, so the B vs B+C ablation isolates forum/collaboration signal
  (`clicks_total` in B still includes them).
- `weekly_slope`: OLS slope of weekly clicks over weeks −2 … cutoff week (week = ⌊(day+14)/7⌋). The final week is
  partial; all students in a presentation share the cutoff, so the bias is common to the cohort.
- `recent_ratio` = (clicks in last 14 days / 2 + 1) / (mean weekly clicks from day −14 to cutoff−14 + 1). The
  +1 smoothing keeps the ratio finite for inactive students.
- `clicks_total_z`, `active_days_z`: z-scored within presentation over the population at the cutoff. This uses
  cohort statistics (including test-fold students) but is label-free and mirrors what an institution can
  actually see at the cutoff (§5 rule 5).
- **Count transform in the pipeline:** click/day counts are heavy-tailed (clicks_total max 14,612 vs mean 944), so
  count columns are `log1p`-transformed before `StandardScaler` inside the pipeline. Tree models are unaffected;
  logreg, NB and the RBF-SVM benefit. The raw values stay in the feature matrix for readable demo reasons.

### C. Forum (4 columns)
- `forum_clicks`, `forum_active_days`, `forum_share` (forumng), `collab_clicks` (oucollaborate + ouwiki).
- OULAD records forum **clicks only** — no posts, authors or reply graph — so SNAPP-style isolation /
  centrality networks cannot be built. Forum clicks are a proxy for reading and posting combined.

### D. Assessment (13 columns)
- Visible set per registration = non-Exam assessments **due** by the cutoff (deadline ≤ cutoff) ∪ assessments
  **submitted** by the cutoff (early submissions of later assessments are real information at the cutoff).
- Not-submitted-by-cutoff and null scores are imputed 0 (`score_eff`); flags: `missed_any`, `no_submissions`,
  `no_assessment_info` (empty set; never happens at midterm, constant 0 there).
- `submit_ratio` = 1 when nothing is due yet (no missed work; e.g. day0).
- `weighted_score` = Σ w·score / Σ w; when Σ w = 0 (module GGG's CMAs/TMAs) it falls back to `mean_score`.
- `mean_days_late` is averaged over submitted assessments only (0 when none; `no_submissions` covers that case).
  Negative = early.
- Exam rows are removed by an inner join on non-Exam assessments before any filtering.

### E. Trajectory bins (12 columns, consumed by `TrajectoryCluster`, not model inputs)
- Instead of a variable-length weekly vector (the midterm week ranges 15–20 across presentations), clicks are
  binned into **12 equal-width bins from day −14 to the cutoff** (≈ 11 days per bin at midterm). This keeps the
  vector length fixed across presentations and cutoffs, so one k-means can be fitted on all students; the
  tradeoff is that a bin is not exactly a calendar week.

## Pipeline and models (`src/models.py`)
- `prep` = ColumnTransformer: log1p → StandardScaler on count columns; StandardScaler on other numeric columns
  (ordinals, scores, ratios, z-scores, slope); passthrough on 0/1 flags and one-hots; the 12 trajectory bins are
  passed through **last** so `TrajectoryCluster` can slice them off, cluster them and emit a one-hot id.
- Order is prep → cluster → SMOTE → clf, exactly as §7; SMOTE therefore also oversamples the cluster one-hot
  (fractional values for synthetic points — accepted; trees and linear models handle it).
- SMOTE `k_neighbors` = min(5, minority count − 1) so tiny fixture folds still run; it is 5 on OULAD.
- In-pipeline k-means uses `n_init=4` (speed: 1,250 fits); the descriptive archetype analysis uses `n_init=10`.
- SVM: Nystroem(rbf, 500) → LinearSVC(dual="auto", max_iter=5000). Scores for AUC come from
  `decision_function`; `predict` uses threshold 0.
- **Parallelism:** CV folds run in parallel processes (`n_jobs: 8` in the config) and each model is single-
  threaded (`n_jobs=1` for rf/xgb instead of −1). Same estimators, no oversubscription; results don't depend
  on the number of workers because every fit is seeded from (trial, fold).
- Seeds: per-fit seed = 329 + 1000·trial + fold (SMOTE, k-means, rf, xgb, Nystroem, LinearSVC). CV split
  shuffling uses `random_state = trial` as specified.

## Evaluation (`src/experiment.py`)
- Reported mean = mean over all 250 folds. **Headline SD = SD across the 25 trial-level means** (`*_sd_trials`);
  `*_sd_folds` = SD across all 250 folds is also saved. Trial-level SD measures the stability of the CV estimate;
  fold-level SD measures variability between test sets of ~2,450 rows.
- A stratified `DummyClassifier` is evaluated on the same splits as the acceptance baseline.

## Trajectory clusters (`src/clusters.py`)
- Shape vector = log1p(clicks per bin) / Σ log1p(clicks) as specified. Students with **no clicks in the window
  have no shape** (all-zero vector). Left to k-means they landed in the big "steady" cluster, which is wrong, so
  they form an explicit **"never started"** archetype (and an extra one-hot column inside the pipeline);
  k-means runs on active students only.
- k is chosen by silhouette on a 10,000-student sample (inertia/elbow also saved in `cluster_selection.csv`).
- Names are assigned by rules on each cluster's mean shape (not by hand), so they are reproducible:
  `b80` = the bin by which 80% of the cluster's clicks happened; late surgers = last-third mass exceeds
  first-third mass by > 0.10; steady = b80 in the last quarter; pre-course only = > 50% of mass in bin 0;
  early quitters = b80 in the first quarter; faders = the rest.
- The descriptive analysis (all students) and the in-pipeline clusterer (training fold only) are separate fits;
  only the in-pipeline one feeds the models.

## Splits (`src/splits.py`)
- Hold-out uses `GroupShuffleSplit` by student with `random_state = repeat` (0–24) for each test size.
- Temporal: train 2013B + 2013J, test 2014B + 2014J. Module CCC only exists in 2014, so it is **unseen at
  training time** — a harder but realistic test. A student who appears in both years (re-registration) can be
  in train and test; that mirrors deployment (last year's data includes them). The split is fixed, so the SD
  comes from 5 model seeds only (SMOTE, k-means, rf/xgb randomness).

## Ablations (`src/ablations.py`)
- All ablations use 5 trials × 10 folds = the **same splits and seeds as trials 0–4 of the main run**, so
  differences are paired.
- Class weights: `class_weight="balanced"` for logreg/rf/LinearSVC; XGBoost uses
  `scale_pos_weight = n_neg/n_pos` computed on the training fold. GaussianNB has no weight option and is omitted.
- Feature-group ablation: "B", "B+C", "B+C+D" use no trajectory cluster; "all" = A+B+C+D+E (the main pipeline).
- Cost of waiting: best two models by main-run AUC + logreg, each cutoff with its own population (later
  cutoffs drop already-withdrawn students, so the task gets easier *and* the population changes; both are
  reported).
- Tuning: `RandomizedSearchCV` (20 draws, inner `StratifiedGroupKFold(3)` so the inner CV is also grouped,
  AUC scoring) inside each of the 10 outer folds of trial 0. The comparison is default vs. tuned on the same
  outer folds.
- Exact SVM check: stratified 5,000-row subsample; `SVC(rbf, C=1, gamma="scale")` vs the Nystroem SVM, same
  pipeline (SMOTE etc.), 3 trials × 10-fold grouped CV.
- Leakage trap: identical midterm population, but features computed with the cutoff set to the full module
  length (all clicks and all non-Exam assessments). Labelled "DEMONSTRATION — NOT A RESULT" everywhere.

## Interpretation and decisions (`src/interpret.py`, `src/decision.py`)
- **Calibration** uses `CalibratedClassifierCV(method="isotonic", ensemble=False)` with an explicit grouped
  inner 3-fold split (passed as a list of index pairs, because the default inner CV is not grouped). It runs
  inside each outer fold of trial 0, so calibrated probabilities are still out-of-fold. This is applied to all 5
  models (needed for SVM, which has no probabilities).
- **Expected utility** is computed per student with the true labels: each contacted at-risk student yields
  e·V, every contact costs C. Thresholds are scanned 0.01–0.99 on calibrated probabilities. Reported rules:
  EU-optimal, theoretical C/(eV), 0.5, F1-optimal.
- **Capacity** (precision@k / recall@k) uses the raw out-of-fold scores (ranking only). Reported both pooled
  (rank all 24.5k students) and per presentation (rank within each course offering, then average) — the
  per-presentation number is what one advisor would experience.
- **Fairness** uses the best model's trial-0 out-of-fold predictions at threshold 0.5 and at the EU threshold.
  Demographic features stay in the model; the "without demographics" ablation shows what removing them costs.
- **Permutation importance** permutes column *blocks* on held-out folds (5 folds of trial 0 × 5 repeats):
  the 13 region dummies are permuted together, and so are the 12 trajectory bins (= the cluster feature).
  Permuting one dummy of a one-hot set alone is not meaningful.
- **Logreg coefficients** come from one fit on all rows. Inputs are standardized except 0/1 flags and the
  cluster one-hot (marked in the table's `input_scale` column).
- **Dashboard export**: BBB 2014J + FFF 2014J (two large presentations, ~3.5k students), risk = best model's
  calibrated out-of-fold probability, archetype from the descriptive (all-student) clustering, row ids are a
  random permutation (no `id_student`).

## Demo (`src/predict.py`)
- Trains on the other 21 presentations (all modules), so the demo presentation is never seen in training.
- Reasons: for XGBoost, per-student TreeSHAP contributions (`pred_contribs=True`) on the transformed features;
  for logreg, coefficient × standardized value; for other models a cohort-deviation fallback. Contributions are
  summed per reason family (e.g. all click features → "clicks down X% vs. cohort"), and the top 3 positive
  families with a meaningful text are shown. Cohort comparisons use the medians of the scored presentation
  (label-free).
- Anonymous student numbers are a seeded permutation; labels are only used in the "how did we do" block.

## Observations
- (quick mode, 4k rows) Naive Bayes has the highest precision (0.91) but the lowest recall (0.48): its
  independence assumption over many correlated click counts makes its probabilities extreme, so at 0.5 it
  flags only the most obvious cases.
