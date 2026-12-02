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
- The call list is sorted with a stable sort, so students with equal risk (isotonic calibration produces
  plateaus) keep a fixed order and the terminal and dashboard show identical ranks.

## Dashboard (`src/build_dashboard.py` → `dashboard/index.html`)
- One self-contained HTML file (inline CSS/JS, plain SVG, data embedded as a JSON block). It works from
  `file://` with no server, CDN or fonts.
- **Call lists use the demo model, not the CV out-of-fold risk in `data.json`.** Each offering in
  `dashboard.call_lists` is scored by `src.predict.score_presentation` (trained on the other 21 offerings), so
  the dashboard's ranks, student numbers, risks and reasons match `python -m src.predict` exactly. This
  matters in the video, where the same students are shown in both. `data.json` still supplies the archetype
  cards, the main-experiment metrics and the EU defaults.
- The archetype cards show the full-population clustering (k = 5, from `src/clusters.py`). The "type" in the
  call list comes from the call-list model's own k-means (fitted on the other offerings), as in the demo.
- **Kept deliberately sparse for the video.** It shows AAA 2014J only (no course picker) and the advisor's
  capacity slider is the only way to choose who is called (the "call everyone above the EU threshold" mode
  was removed). The main view is one control bar, one KPI strip, the call list and the student panel. The C / V / e cost sliders were removed;
  the net-benefit tile uses the config defaults (C = 1, V = 10, e = 0.3), and the EU-threshold analysis lives
  in the report figures and `tables/eu_thresholds.csv`, not the dashboard. This departs from instructions.md
  item 2 (cost sliders and threshold toggle). The six-model metrics table is behind an "All models" toggle in the footer. Each table row
  shows only the first clause of the top reason plus "+2"; all three reasons, in full, are in the student
  panel and the row tooltip. This departs from instructions.md, which asked for three reasons per row and
  the metrics in the footer, in favour of one-line rows that read on a screen recording.
- Precision, recall and "missed" KPIs use true outcomes (like the demo's "how did we do"). The net-utility
  KPI is the model's own estimate, Σ(p·e·V − C) over the students called, which needs no labels.
- Only a light theme is provided, so that a screen recording looks the same whatever the OS appearance.

## Quick mode (`--quick`)
- 2 trials × 3 folds on a 3,000-registration subsample (sampled by whole students), written to `results/quick/`.
  To stay under 2 minutes on real data: ablations use 1 trial, tuning uses 1 outer fold with 2 draws, the
  cost-of-waiting step uses only day0 and midterm, the exact-SVM check uses 1,000 rows and 1 trial, and
  permutation importance uses 2 repeats. Measured: 1.5 min on a 10-core Apple-silicon Mac (parquet cache warm).

## Observations
Numbers are from the full run (`results/tables/`) unless stated otherwise.

1. **Naive Bayes is the outlier.** Highest precision (0.8762) but recall 0.5025, F1 0.6383, AUC 0.8471. Its
   raw probabilities are badly calibrated (ECE 0.2061, Brier 0.2074; the reliability curve is non-monotone).
   Many correlated click counts violate the independence assumption, so probabilities become extreme.
   Isotonic calibration fixes it (ECE 0.0114), but its ranking stays the weakest.
2. **The top four models are practically tied.** AUC: XGBoost 0.9050, RF 0.9049, SVM 0.9024, logreg 0.8998.
   The differences (≤ 0.005) are smaller than the fold-to-fold SD (≈ 0.0062–0.0065).
3. **SMOTE does not improve ranking.** AUC with/without SMOTE differs by ≤ 0.0014 for every model. It moves the
   0.5 operating point: recall rises (logreg 0.7108 → 0.7870, SVM 0.7047 → 0.7812) and precision falls
   (logreg 0.8352 → 0.7583, RF 0.8532 → 0.8081). F1 rises slightly (+0.002 to +0.007). **Class weights do
   the same job** (F1 and AUC within ±0.004 of SMOTE) without synthetic data. A threshold choice
   (see the EU analysis) achieves the same effect after the fact.
4. **Assessment features carry the model.** Feature groups (XGBoost AUC): B 0.8440, B+C 0.8447, B+C+D 0.9023,
   all 0.9051. Adding D gives +0.058; forum features (C) add ~0.000 beyond general clicks; demographics +
   trajectory cluster add +0.003. `weighted_score` alone accounts for an AUC drop of 0.1207 when permuted
   (next: `mean_score` 0.0134).
5. **Demographics barely matter for accuracy.** Removing group A changes AUC by −0.0002 (SVM) to −0.0026
   (XGBoost). An institution could drop them with little cost (relevant to the fairness discussion).
6. **Logistic-regression coefficients flip signs under collinearity.** `tma_mean` (+0.9986) and `submit_ratio`
   (+0.6551) get *risk-increasing* coefficients even though both are protective on their own; they are
   strongly correlated with `weighted_score` (−1.8299) and `mean_score` (−1.4905). Individual coefficients
   should not be read causally.
7. **No "late surgers" exist at the midterm.** k = 4 by silhouette (0.5029; k = 3 gives 0.5007). The shape space
   is dominated by *when students stop*: steady 87.1% (at-risk 28.6%), faders 8.7% (95.1%), pre-course only
   1.2% (94.7%), early quitters 1.1% (94.6%), plus never started 1.9% (97.4%). Every non-steady archetype is
   ≈ 95% at-risk, so archetypes mainly re-detect disengagement that the click features already capture
   (trajectory-cluster permutation importance: 0.0011 for RF).
8. **The temporal split costs ~0.02 AUC and reverses the ranking.** Training on 2013 and testing on 2014:
   logreg 0.8859, NB 0.8468, RF 0.8837, SVM 0.8832, XGBoost 0.8806. The simplest model transfers best; the
   training set is also less than half the size (10,639 rows) and module CCC is unseen.
9. **Hold-out agrees with CV.** XGBoost AUC 0.9032–0.9037 and RF 0.9027–0.9042 at test sizes 10–30%; the SD
   shrinks as the test set grows (XGBoost 0.0048 → 0.0031).
10. **Tuning is not worth much.** On trial 0, tuning adds +0.0012 AUC for RF (gain SD 0.0011) and +0.0026 for
    XGBoost (gain SD 0.0019). The tuned XGBoost prefers shallower trees (max_depth 3, 200 trees).
11. **The Nystroem approximation costs nothing.** On the same 5,000-row subsample: Nystroem 0.8942 vs exact RBF
    SVC 0.8934.
12. **Cost of waiting.** XGBoost AUC: day 0 0.7121, first deadline 0.7878, 25% 0.8408, midterm 0.9051, 75%
    0.9445. But the population shrinks as students leave: at-risk share 47.8% → 33.6%, and Withdrawn students
    still enrolled fall from 7,067 (day 0) to 2,099 (midterm) to 728 (75%). Waiting improves accuracy mostly
    by letting the easy cases reveal themselves — and removes the students you most wanted to reach.
13. **The leakage trap is large.** With whole-course clicks and assessments on the same midterm students, AUC
    jumps to 0.9622 (logreg) / 0.9691 (XGBoost), +0.06 over the honest pipeline. (Demonstration only.)
14. **The top of the list is "already gone".** precision@5% ≈ 0.99 for every model except NB, but recall@10% is
    only ≈ 0.27. The highest-risk students have usually stopped clicking and submitting weeks ago — easy to
    detect, possibly too late to help. The actionable value is in the 0.3–0.8 risk band.
15. **The EU-optimal threshold matches theory after calibration.** For XGBoost, the utility-maximising threshold
    is 0.33 (= C/(eV)): 50.01 net utility per 100 students, contacting 40.6%. At 0.5 the utility is 47.06
    (contacting 29.6%); at the F1-optimal 0.37 it is 49.69. The curve is flat: every threshold from 0.25 to 0.44 is within 1 utility point per 100 students of the optimum.
16. **Fairness.** At threshold 0.5 the flagged rate tracks the base rate in every IMD band, and precision is flat
    (0.809–0.858 across bands; 0.795 for missing IMD). Recall is higher in deprived bands (0–10%: 0.775) than affluent ones (90–100%: 0.675), and
    lowest for students with missing IMD (0.569). Women have lower recall than men (0.685 vs 0.748); the 55+
    group (n = 177) has the lowest precision (0.757). Disabled students: recall 0.763 vs 0.715.
17. **Demo misses are instructive.** In AAA 2014J, 6 of the 34 flagged students passed; one (#190, risk 74%,
    activity down 98% and silent for 23 days) finished with a Distinction — a break is not a dropout.
