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

## Observations
- (quick mode, 4k rows) Naive Bayes has the highest precision (0.91) but the lowest recall (0.48): its
  independence assumption over many correlated click counts makes its probabilities extreme, so at 0.5 it
  flags only the most obvious cases.
