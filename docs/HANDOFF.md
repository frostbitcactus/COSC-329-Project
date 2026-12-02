# HANDOFF — OULAD at-risk prediction ("The Advisor's Monday")

One-file summary for writing the report, slides, demo-video script and dashboard **without re-running
anything**. Every number here is copied from `results/tables/*.csv` (paths given). "±" values are SDs as
labelled; they have not been rounded away.

---

## 1. Status

- **Repo:** <https://github.com/frostbitcactus/COSC-329-Project>. The project is at the repo root, branch `main`.
- **Features (CLAUDE.md §6–§12b): all done.** None are partial or skipped.
  - §6 features A–E
  - §7 five models plus the exact-SVM check
  - §8 main 25×10 CV
  - §9 hold-out and temporal splits
  - §10 ablations 1–6, plus the leakage trap
  - §11 importance, fairness, calibration, EU, capacity and the dashboard export
  - §12 all 12 figures
  - §12b the demo
  - §13 36 tests, all passing
- **Known bugs:** none. Limitations are listed in README → "Project and bug status". The main ones: forum data
  is clicks only; calibration, EU, fairness and capacity use trial-0 out-of-fold predictions; the temporal SD
  comes from model seeds only.
- **Runtime of the full run** (`results/tables/runtime.json`, 10-core Apple-silicon Mac, `n_jobs: 8`):

  | Stage | Time |
  |---|---|
  | features | 8.5 s |
  | main | 1704.1 s (28.4 min) |
  | clusters | 13.4 s |
  | splits | 405.6 s (6.8 min) |
  | ablations | 7431.8 s (123.9 min) |
  | interpret | 332.9 s (5.5 min) |
  | figures | 8.0 s |
  | **Total** | **≈ 9,904 s ≈ 2 h 45 min** |

  `--quick` (all stages) takes 1.5 min. The demo takes 15–20 s with a warm cache (17 s wall-clock measured).
- **Versions** (`results/tables/environment.json`): Python 3.12.2 on macOS-15.7.2-arm64, pandas 3.1.2,
  numpy 2.5.5, scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1, matplotlib 3.11.2.

---

## 2. Data facts

**Population and class balance** (`results/tables/population.csv`). At-risk means Fail or Withdrawn. Each
cutoff drops students already unregistered by that day. `mean_cutoff_day` is averaged over the 22
presentations.

| Cutoff | Mean cutoff day | n | n at-risk | At-risk rate | Withdrawn still enrolled | Fail |
|---|---|---|---|---|---|---|
| all registrations | – | 32,593 | 17,208 | 0.5280 | 10,156 | 7,052 |
| day0 | 0.0 | 29,496 | 14,111 | 0.4784 | 7,067 | 7,044 |
| early (1st deadline) | 27.45 | 27,851 | 12,466 | 0.4476 | 5,422 | 7,044 |
| frac:0.25 | 63.77 | 26,241 | 10,856 | 0.4137 | 3,812 | 7,044 |
| **midterm** | 125.55 | **24,528** | 9,143 | **0.3728** | 2,099 | 7,044 |
| frac:0.75 | 191.77 | 23,156 | 7,771 | 0.3356 | 728 | 7,043 |

**Midterm cutoff day per presentation** (`results/tables/cutoffs_by_presentation.csv`, spec = midterm):

| Presentation | Cutoff day | n at midterm | At-risk rate |
|---|---|---|---|
| AAA 2013J | 117 | 353 | 0.2125 |
| AAA 2014J | 117 | 332 | 0.2380 |
| BBB 2013B | 124 | 1,371 | 0.4143 |
| BBB 2013J | 131 | 1,678 | 0.3611 |
| BBB 2014B | 117 | 1,191 | 0.3896 |
| BBB 2014J | 110 | 1,693 | 0.3196 |
| CCC 2014B | 137 | 1,179 | 0.4377 |
| CCC 2014J | 144 | 1,615 | 0.3715 |
| DDD 2013B | 116 | 1,002 | 0.4910 |
| DDD 2013J | 123 | 1,432 | 0.4211 |
| DDD 2014B | 116 | 893 | 0.4636 |
| DDD 2014J | 146 | 1,286 | 0.3841 |
| EEE 2013J | 124 | 860 | 0.2919 |
| EEE 2014B | 117 | 559 | 0.3614 |
| EEE 2014J | 131 | 933 | 0.2669 |
| FFF 2013B | 131 | 1,296 | 0.3966 |
| FFF 2013J | 131 | 1,738 | 0.3700 |
| FFF 2014B | 129 | 1,149 | 0.4308 |
| FFF 2014J | 136 | 1,628 | 0.3139 |
| GGG 2013J | 124 | 909 | 0.3487 |
| GGG 2014B | 117 | 777 | 0.3848 |
| GGG 2014J | 124 | 654 | 0.3211 |

**Engagement archetypes at the midterm** (`results/tables/archetypes.csv`, `cluster_selection.csv`).

k-means runs on the shape of each student's click curve: log1p clicks in 12 equal time bins from day −14 to the
cutoff, divided by the student's own total. Students with no clicks in that window form a separate "never
started" group. k = 4 was chosen by silhouette:

| k | Silhouette | Inertia |
|---|---|---|
| 3 | 0.5007 | 1124.80 |
| **4** | **0.5029** | 1033.44 |
| 5 | 0.4275 | 963.47 |
| 6 | 0.4221 | 908.99 |

Names come from rules on each cluster's mean curve shape (see decisions.md).

| Archetype | n | Share | At-risk rate | Mean clicks (day −14 → midterm) |
|---|---|---|---|---|
| steady | 21,355 | 87.1% | 0.2865 | 1041.8 |
| faders | 2,128 | 8.7% | 0.9511 | 224.7 |
| never started | 462 | 1.9% | 0.9740 | 0.0 |
| pre-course only | 303 | 1.2% | 0.9472 | 51.3 |
| early quitters | 280 | 1.1% | 0.9464 | 44.8 |

---

## 3. Headline results

**Main experiment.** Midterm cutoff, all features, SMOTE inside the pipeline, 25 trials ×
StratifiedGroupKFold(10) grouped by student, so 250 folds per model. Source: `results/tables/main_summary.csv`.

Mean ± **SD across the 25 trial-level means**:

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| logreg | 0.7584 ± 0.0008 | 0.7872 ± 0.0006 | 0.7725 ± 0.0005 | 0.8998 ± 0.0002 |
| nb | 0.8762 ± 0.0014 | 0.5025 ± 0.0033 | 0.6383 ± 0.0025 | 0.8471 ± 0.0003 |
| rf | 0.8085 ± 0.0013 | 0.7536 ± 0.0011 | 0.7800 ± 0.0008 | 0.9049 ± 0.0003 |
| svm | 0.7732 ± 0.0015 | 0.7810 ± 0.0013 | 0.7770 ± 0.0011 | 0.9024 ± 0.0003 |
| xgb | 0.8353 ± 0.0016 | 0.7213 ± 0.0017 | 0.7740 ± 0.0014 | 0.9050 ± 0.0004 |
| dummy (stratified) | 0.3725 ± 0.0040 | 0.3724 ± 0.0048 | 0.3724 ± 0.0042 | 0.4998 ± 0.0033 |

**SD across all 250 folds** (same models):

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| logreg | 0.0107 | 0.0136 | 0.0094 | 0.0065 |
| nb | 0.0166 | 0.0226 | 0.0183 | 0.0086 |
| rf | 0.0112 | 0.0138 | 0.0096 | 0.0062 |
| svm | 0.0110 | 0.0130 | 0.0088 | 0.0064 |
| xgb | 0.0111 | 0.0142 | 0.0097 | 0.0062 |
| dummy | 0.0126 | 0.0164 | 0.0138 | 0.0100 |

**Best model:** XGBoost by ROC-AUC (0.9050). It is statistically indistinguishable from RF (0.9049). RF has the
best F1 (0.7800), logreg the best recall (0.7872) and NB the best precision (0.8762). XGBoost is the model
used for calibration, fairness, the dashboard and the demo.

**Hold-out.** GroupShuffleSplit by student, 25 repeats per test size. Mean ± SD over repeats
(`results/tables/holdout_summary.csv`):

| Test size | Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| 0.3 | logreg | 0.7574 ± 0.0074 | 0.7861 ± 0.0078 | 0.7715 ± 0.0059 | 0.8995 ± 0.0033 |
| 0.3 | nb | 0.8763 ± 0.0163 | 0.5073 ± 0.0178 | 0.6422 ± 0.0120 | 0.8470 ± 0.0043 |
| 0.3 | rf | 0.8070 ± 0.0098 | 0.7524 ± 0.0084 | 0.7787 ± 0.0057 | 0.9042 ± 0.0035 |
| 0.3 | svm | 0.7729 ± 0.0092 | 0.7796 ± 0.0084 | 0.7762 ± 0.0064 | 0.9016 ± 0.0033 |
| 0.3 | xgb | 0.8312 ± 0.0103 | 0.7226 ± 0.0102 | 0.7730 ± 0.0066 | 0.9037 ± 0.0031 |
| 0.2 | logreg | 0.7574 ± 0.0078 | 0.7845 ± 0.0093 | 0.7707 ± 0.0062 | 0.8985 ± 0.0039 |
| 0.2 | nb | 0.8746 ± 0.0175 | 0.5020 ± 0.0215 | 0.6374 ± 0.0155 | 0.8454 ± 0.0051 |
| 0.2 | rf | 0.8066 ± 0.0097 | 0.7523 ± 0.0094 | 0.7784 ± 0.0054 | 0.9036 ± 0.0041 |
| 0.2 | svm | 0.7714 ± 0.0098 | 0.7783 ± 0.0093 | 0.7748 ± 0.0070 | 0.9004 ± 0.0042 |
| 0.2 | xgb | 0.8305 ± 0.0101 | 0.7218 ± 0.0110 | 0.7722 ± 0.0075 | 0.9033 ± 0.0037 |
| 0.1 | logreg | 0.7579 ± 0.0102 | 0.7842 ± 0.0101 | 0.7707 ± 0.0071 | 0.8982 ± 0.0056 |
| 0.1 | nb | 0.8713 ± 0.0177 | 0.4946 ± 0.0199 | 0.6307 ± 0.0172 | 0.8436 ± 0.0070 |
| 0.1 | rf | 0.8089 ± 0.0124 | 0.7500 ± 0.0093 | 0.7783 ± 0.0078 | 0.9027 ± 0.0060 |
| 0.1 | svm | 0.7725 ± 0.0105 | 0.7774 ± 0.0104 | 0.7749 ± 0.0073 | 0.9006 ± 0.0057 |
| 0.1 | xgb | 0.8358 ± 0.0106 | 0.7174 ± 0.0109 | 0.7720 ± 0.0080 | 0.9032 ± 0.0048 |

**Temporal: "would last year's model work this year?"** Train on 2013B + 2013J (10,639 rows), test on
2014B + 2014J (13,889 rows). Mean ± SD over 5 model seeds (`results/tables/temporal_summary.csv`):

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| logreg | 0.7179 ± 0.0015 | 0.7773 ± 0.0033 | 0.7464 ± 0.0015 | 0.8859 ± 0.0006 |
| nb | 0.8410 ± 0.0037 | 0.5270 ± 0.0118 | 0.6479 ± 0.0082 | 0.8468 ± 0.0013 |
| rf | 0.7486 ± 0.0012 | 0.7492 ± 0.0043 | 0.7489 ± 0.0022 | 0.8837 ± 0.0005 |
| svm | 0.7429 ± 0.0040 | 0.7479 ± 0.0068 | 0.7454 ± 0.0024 | 0.8832 ± 0.0013 |
| xgb | 0.7392 ± 0.0048 | 0.7480 ± 0.0020 | 0.7436 ± 0.0022 | 0.8806 ± 0.0005 |

Answer: yes. AUC drops by about 0.02, and logreg transfers best. Module CCC exists only in 2014, so it is unseen
in training.

---

## 4. Ablation results

All on 5 trials × 10 folds, the same splits as trials 0–4 of the main run. Values are mean ± SD across trial
means. Source files are `results/tables/ablation_*.csv` and `exact_svm_check.csv`.

- **SMOTE vs. none** (`ablation_smote.csv`). AUC is unchanged and SMOTE trades precision for recall:

  | Model | AUC (SMOTE → none) | Recall (SMOTE → none) | Precision (SMOTE → none) |
  |---|---|---|---|
  | logreg | 0.8998 → 0.8999 | 0.7870 → 0.7108 | 0.7583 → 0.8352 |
  | nb | 0.8471 → 0.8485 | 0.4997 → 0.4906 | – |
  | rf | 0.9048 → 0.9042 | 0.7541 → 0.7066 | 0.8081 → 0.8532 |
  | svm | 0.9024 → 0.9036 | 0.7812 → 0.7047 | 0.7742 → 0.8510 |
  | xgb | 0.9051 → 0.9043 | 0.7215 → 0.7135 | – |

  F1 with SMOTE is slightly higher for every model: logreg 0.7723 vs. 0.7679, nb 0.6364 vs. 0.6299, rf 0.7801
  vs. 0.7729, svm 0.7776 vs. 0.7709, xgb 0.7741 vs. 0.7719.
- **SMOTE vs. class weights** (`ablation_class_weight.csv`). NB has no weight option. Class weights give
  essentially the same result:

  | Model | F1 (SMOTE / class weights) | AUC (SMOTE / class weights) |
  |---|---|---|
  | logreg | 0.7723 / 0.7722 | 0.8998 / 0.9001 |
  | rf | 0.7801 / 0.7811 | 0.9048 / 0.9044 |
  | svm | 0.7776 / 0.7788 | 0.9024 / 0.9042 |
  | xgb (`scale_pos_weight`) | 0.7741 / 0.7778 | 0.9051 / 0.9037 |

  XGBoost's recall rises to 0.7683 with weights (0.7215 with SMOTE).
- **Demographics on/off** (`ablation_demographics.csv`), AUC with → without group A: logreg 0.8998 → 0.8976,
  nb 0.8471 → 0.8467, rf 0.9048 → 0.9033, svm 0.9024 → 0.9022, xgb 0.9051 → 0.9025. The cost is at most
  0.0026 AUC.
- **Feature groups** (`ablation_feature_groups.csv`), AUC for B / B+C / B+C+D / all:

  | Model | B | B+C | B+C+D | all |
  |---|---|---|---|---|
  | logreg | 0.8287 | 0.8288 | 0.8975 | 0.8998 |
  | nb | 0.7950 | 0.7899 | 0.8466 | 0.8471 |
  | rf | 0.8466 | 0.8469 | 0.9032 | 0.9048 |
  | svm | 0.8449 | 0.8442 | 0.9018 | 0.9024 |
  | xgb | 0.8440 | 0.8447 | 0.9023 | 0.9051 |

  Assessment features (D) give the big jump. Forum (C) adds nothing; demographics plus the trajectory cluster
  add about 0.003.
- **Cost of waiting** (`ablation_waiting.csv`). ROC-AUC ± SD (trial means); the day is averaged over
  students:

  | Cutoff | Day | logreg | rf | xgb | Population at-risk rate |
  |---|---|---|---|---|---|
  | day0 | 0 | 0.7081 ± 0.0003 | 0.7073 ± 0.0008 | 0.7121 ± 0.0011 | 0.4784 |
  | early | 24.8 | 0.7748 ± 0.0001 | 0.7841 ± 0.0007 | 0.7878 ± 0.0002 | 0.4476 |
  | 25% | 63.9 | 0.8326 ± 0.0001 | 0.8405 ± 0.0005 | 0.8408 ± 0.0008 | 0.4137 |
  | midterm | 127.2 | 0.8998 ± 0.0003 | 0.9048 ± 0.0001 | 0.9051 ± 0.0004 | 0.3728 |
  | 75% | 192.1 | 0.9386 ± 0.0001 | 0.9452 ± 0.0002 | 0.9445 ± 0.0004 | 0.3356 |

- **Tuning** (`ablation_tuning.csv`). RandomizedSearchCV with 20 draws and a grouped inner 3-fold, on trial 0
  (10 folds):
  - RF: 0.9047 ± 0.0074 → 0.9059 ± 0.0076, a gain of +0.0012 (SD across folds 0.0011). Most common best
    parameters: n_estimators 300, min_samples_leaf 10, max_features 0.3, max_depth None.
  - XGBoost: 0.9051 ± 0.0069 → 0.9078 ± 0.0063, a gain of +0.0026 (SD 0.0019). Most common best parameters:
    max_depth 3, n_estimators 200, learning_rate 0.1, subsample 0.7, colsample_bytree 0.7,
    min_child_weight 3.
  - Takeaway: tuning is worth very little here.
- **Exact vs. Nyström SVM** (`exact_svm_check.csv`). Stratified 5,000-row subsample, 3 trials × 10 folds:
  Nyström AUC 0.8942 ± 0.0141 (fit 1.39 s) vs. exact RBF SVC 0.8934 ± 0.0147 (fit 1.20 s). The
  approximation loses nothing.
- **Leakage trap** (`ablation_leakage_trap.csv`), a **demonstration, not a result**. Honest midterm vs.
  whole-course features on the same students: logreg 0.8998 ± 0.0003 → 0.9622 ± 0.0001; xgb 0.9051 ± 0.0004 →
  0.9691 ± 0.0001.

---

## 5. Interpretation

**Top 10 features for XGBoost.** Permutation importance as the drop in ROC-AUC on held-out folds, mean ± SD
over 5 trial-0 folds × 5 repeats (`results/tables/importance_permutation.csv`):

1. weighted_score: 0.1207 ± 0.0178
2. mean_score: 0.0134 ± 0.0035
3. days_since_last_active: 0.0073 ± 0.0007
4. active_days_z: 0.0070 ± 0.0019
5. weekly_slope: 0.0054 ± 0.0024
6. tma_mean: 0.0051 ± 0.0022
7. submit_ratio: 0.0025 ± 0.0009
8. recent_ratio: 0.0023 ± 0.0004
9. highest_education_ord: 0.0020 ± 0.0008
10. missed_any: 0.0020 ± 0.0010

RF's top 5 are weighted_score 0.0274, mean_score 0.0114, tma_mean 0.0087, days_since_last_active 0.0043 and
submit_ratio 0.0029.

Logreg's largest standardized coefficients (`importance_logreg.csv`) are weighted_score −1.8299, mean_score
−1.4905, tma_mean +0.9986, any_banked +0.8092 and active_days_z −0.7267. The positive signs on tma_mean and
submit_ratio are collinearity effects; see Observation 6.

**Calibration** (`results/tables/calibration.csv`; trial-0 out-of-fold; isotonic CalibratedClassifierCV with a
grouped inner 3-fold):

| Model | Brier (raw → calibrated) | ECE (raw → calibrated) |
|---|---|---|
| logreg | 0.1221 → 0.1154 | 0.0620 → 0.0031 |
| nb | 0.2074 → 0.1445 | 0.2061 → 0.0114 |
| rf | 0.1147 → 0.1125 | 0.0408 → 0.0033 |
| xgb | 0.1122 → 0.1121 | 0.0156 → 0.0085 |
| svm | no raw probabilities → 0.1141 | → 0.0031 |

Calibration costs at most 0.0007 AUC.

**Thresholds.** C=1, V=10, e=0.3, so C/(eV) = 0.333. Source: `results/tables/eu_thresholds.csv`, XGBoost,
calibrated:

| Rule | Threshold | Net utility / 100 students | Contacted | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| EU-optimal | 0.33 | 50.01 | 40.6% | 0.7442 | 0.8100 | 0.7757 |
| C/(eV) theory | 0.33 | 50.01 | 40.6% | 0.7442 | 0.8100 | 0.7757 |
| F1-optimal | 0.37 | 49.69 | 36.8% | 0.7831 | 0.7736 | 0.7783 |
| default 0.5 | 0.50 | 47.06 | 29.6% | 0.8631 | 0.6857 | 0.7642 |

EU-optimal thresholds for the other models: logreg 0.34, nb 0.36, rf 0.35, svm 0.33. Every XGBoost threshold
from 0.25 to 0.44 is within 1 utility point per 100 students of the optimum.

**Capacity, the advisor's Monday** (`results/tables/capacity.csv`). XGBoost, raw trial-0 out-of-fold scores,
base rate 0.3728. "Per presentation" means ranking within each course offering and then averaging.

| k | Precision (pooled) | Recall (pooled) | Precision (per presentation) | Recall (per presentation) |
|---|---|---|---|---|
| 5% | 0.9984 | 0.1340 | 0.9900 | 0.1429 |
| 10% | 0.9976 | 0.2676 | 0.9754 | 0.2791 |
| 20% | 0.9649 | 0.5178 | 0.9212 | 0.5179 |

**Fairness gaps** (`results/tables/fairness.csv`; XGBoost, threshold 0.5, trial-0 out-of-fold):
- **IMD band.** The flagged rate tracks the base rate. Precision is flat at 0.809–0.858 across bands (0.795
  for missing IMD).
  - Recall falls with affluence: 0–10% band 0.775 (base rate 0.497), 90–100% band 0.675 (base rate 0.280).
  - Missing IMD has the lowest recall, 0.569 (n = 934).
- **Gender.** Recall F 0.685 vs. M 0.748; precision 0.819 vs. 0.847.
- **Age.** Recall 0–35: 0.731, 35–55: 0.692, 55+: 0.636 (n = 177; precision 0.757).
- **Disability.** Recall Y 0.763 vs. N 0.715.

---

## 6. Observations

These are copied from `docs/decisions.md` → Observations; numbers are from the full run.

1. **Naive Bayes is the outlier.** Highest precision (0.8762) but recall 0.5025, F1 0.6383, AUC 0.8471. Its raw
   probabilities are badly calibrated (ECE 0.2061, Brier 0.2074; the reliability curve is non-monotone). Many
   correlated click counts violate the independence assumption. Isotonic calibration fixes the probabilities
   (ECE 0.0114), but its ranking stays the weakest.
2. **The top four models are practically tied.** AUC: XGBoost 0.9050, RF 0.9049, SVM 0.9024, logreg 0.8998.
   The differences (≤ 0.005) are smaller than the fold-to-fold SD (≈ 0.0062–0.0065).
3. **SMOTE does not improve ranking.** AUC with and without it differs by ≤ 0.0014. SMOTE moves the 0.5
   operating point: recall up, precision down, F1 +0.002 to +0.007. Class weights do the same job, and a
   threshold choice achieves the same effect.
4. **Assessment features carry the model.** XGBoost AUC: B 0.8440, B+C 0.8447, B+C+D 0.9023, all 0.9051.
   `weighted_score` alone accounts for an AUC drop of 0.1207 when permuted.
5. **Demographics barely matter for accuracy.** Removing them costs at most 0.0026 AUC.
6. **Logreg coefficients flip signs under collinearity.** `tma_mean` (+0.9986) and `submit_ratio` (+0.6551)
   carry risk-increasing coefficients next to `weighted_score` (−1.8299) and `mean_score` (−1.4905). Don't
   read them causally.
7. **No "late surgers" exist at the midterm.** The shape space is dominated by when students stop. Every
   non-steady archetype is ≈ 95% at-risk, so archetypes mostly re-detect disengagement; the trajectory cluster's
   RF permutation importance is 0.0011.
8. **The temporal split costs about 0.02 AUC and reverses the ranking.** logreg 0.8859 > rf 0.8837 > svm 0.8832
   > xgb 0.8806 > nb 0.8468.
9. **Hold-out agrees with CV.** The SD shrinks as the test set grows (XGBoost 0.0048 → 0.0031).
10. **Tuning gains are tiny:** +0.0012 for RF and +0.0026 for XGBoost. Tuned XGBoost prefers depth 3.
11. **The Nyström approximation costs nothing:** 0.8942 vs. 0.8934 for the exact SVC.
12. **Waiting buys accuracy by losing students.** AUC rises from 0.7121 to 0.9445 between day 0 and 75%, while
    Withdrawn students still enrolled fall from 7,067 to 2,099 (midterm) to 728.
13. **The leakage trap adds about +0.06 AUC** (0.9691 for XGBoost).
14. **The top of the list is "already gone".** Precision@5% ≈ 0.99, but recall@10% is only ≈ 0.27. The
    highest-risk students stopped weeks ago; the actionable value is in the 0.3–0.8 risk band.
15. **The EU-optimal threshold equals theory after calibration:** 0.33, versus 0.5 and the F1-optimal 0.37,
    with a flat optimum from 0.25 to 0.44.
16. **Fairness.** Recall is higher in deprived IMD bands, lowest for missing IMD, and lower for women and
    older students. Precision is roughly flat.
17. **Demo misses are instructive.** One flagged student with a 23-day silence finished with a Distinction.

---

## 7. Demo

**Command with the clearest story.** I tried five presentations at the midterm, 10% capacity
(the dashboard build printed this comparison when it scored all five):

| Presentation | Cutoff day | Enrolled | Base rate | Precision@10% | Recall@10% | List length | Notes |
|---|---|---|---|---|---|---|---|
| **AAA 2014J** | 117 | 332 | 23.8% | 82.4% | 35.4% | 34 | **chosen** |
| BBB 2014J | 110 | 1,693 | 32.0% | 95.3% | 29.9% | 170 | too long for camera |
| FFF 2014J | 136 | 1,628 | 31.4% | 99.4% | 31.7% | 163 | too long for camera |
| GGG 2014J | 124 | 654 | 32.1% | 100.0% | 31.4% | 66 | no misses to discuss |
| DDD 2014J | 146 | 1,286 | 38.4% | 100.0% | 26.1% | 129 | no misses to discuss |

AAA 2014J is the best for video: the list fits on screen, it gives a 3.5× lift over the base rate, and it has
real misses to discuss.

```
.venv/bin/python -m src.predict --module AAA --presentation 2014J --cutoff midterm --capacity 0.10
```

Full console output (`results/demo/AAA_2014J_console.txt`; the list is also in `results/demo/AAA_2014J.csv`
with true outcomes). Students with equal risk keep a stable order, so the dashboard shows the same ranks:

```
================================================================================================
 THE ADVISOR'S MONDAY — AAA 2014J   cutoff: midterm (day 117)   model: xgb (calibrated)
 Students still enrolled at the cutoff: 332    actual at-risk rate: 23.8% (shown for evaluation only)
 Trained on 24,196 registrations from the other 21 presentations
================================================================================================
 CALL LIST — top 10% by risk (34 students)

   #  student   risk  archetype       reasons
 ---  -------  -----  --------------- ----------------------------------------------------------
   1  #   164   >99%  faders          nothing submitted (3 due); no clicks in 99 days; clicks down 82% vs. cohort
   2  #   231   >99%  faders          avg score 9 vs. cohort 60, missed TMA 2 +1; no clicks in 65 days; clicks down 87% vs. cohort
   3  #    68   >99%  faders          avg score 13 vs. cohort 60, missed TMA 2 +1; clicks down 99% vs. cohort; no clicks in 83 days
   4  #    71   >99%  faders          avg score 5 vs. cohort 60, missed TMA 2 +1; no clicks in 98 days; clicks down 97% vs. cohort
   5  #   160   >99%  faders          nothing submitted (3 due); no clicks in 83 days; activity down 96% in last 2 weeks
   6  #   197   >99%  faders          nothing submitted (3 due); no clicks in 60 days; clicks down 85% vs. cohort
   7  #   235   >99%  faders          avg score 7 vs. cohort 60, missed TMA 2 +1; no clicks in 63 days; activity down 89% in last 2 weeks
   8  #   244   >99%  faders          nothing submitted (3 due); no clicks in 94 days; clicks down 100% vs. cohort
   9  #   325    99%  faders          avg score 14 vs. cohort 60, missed TMA 2 +1; no clicks in 62 days; activity down 94% in last 2 weeks
  10  #   137    98%  faders          avg score 15 vs. cohort 60, missed TMA 2 +1; activity down 98% in last 2 weeks; no clicks in 24 days
  11  #    24    98%  steady          nothing submitted (3 due); no clicks in 50 days; activity down 88% in last 2 weeks
  12  #   133    98%  faders          avg score 17 vs. cohort 60, missed TMA 2 +1; no clicks in 63 days; activity down 95% in last 2 weeks
  13  #   286    94%  faders          avg score 40 vs. cohort 60, missed TMA 3; clicks down 100% vs. cohort; no clicks in 107 days
  14  #   192    94%  steady          avg score 24 vs. cohort 60, missed TMA 3; no clicks in 30 days; activity down 87% in last 2 weeks
  15  #    67    94%  faders          avg score 36 vs. cohort 60; clicks down 86% vs. cohort; no clicks in 66 days
  16  #   290    91%  steady          avg score 24 vs. cohort 60, missed TMA 3; no clicks in 20 days; 2 late submission(s)
  17  #    90    91%  steady          avg score 33 vs. cohort 60, missed TMA 3; activity down 97% in last 2 weeks; 2 late submission(s)
  18  #    80    89%  faders          nothing submitted (3 due); activity down 87% in last 2 weeks; repeat attempt (1 previous)
  19  #   161    88%  steady          avg score 13 vs. cohort 60, missed TMA 2 +1; activity down 97% in last 2 weeks; repeat attempt (1 previous)
  20  #   184    80%  faders          avg score 24 vs. cohort 60, missed TMA 3; no clicks in 36 days; activity down 96% in last 2 weeks
  21  #   135    80%  steady          avg score 12 vs. cohort 60, missed TMA 1 +1; clicks down 74% vs. cohort; registered later than most (day -37 vs. -66)
  22  #    13    77%  steady          avg score 34 vs. cohort 60, missed TMA 3; no clicks in 22 days; activity down 94% in last 2 weeks
  23  #   177    77%  steady          avg score 13 vs. cohort 60, missed TMA 2 +1; clicks down 72% vs. cohort; heavy load (120 credits)
  24  #    89    77%  steady          avg score 12 vs. cohort 60, missed TMA 2 +1; 1 late submission(s); registered later than most (day -38 vs. -66)
  25  #     1    76%  steady          avg score 29 vs. cohort 60, missed TMA 3; activity down 60% in last 2 weeks; 1 late submission(s)
  26  #   127    75%  steady          avg score 15 vs. cohort 60, missed TMA 2 +1; clicks down 44% vs. cohort; activity down 21% in last 2 weeks
  27  #    17    75%  steady          avg score 33 vs. cohort 60, missed TMA 3; activity down 88% in last 2 weeks; clicks down 26% vs. cohort
  28  #   317    75%  early quitters  no clicks in 80 days; clicks down 98% vs. cohort; few forum clicks (4 vs. cohort 86)
  29  #   190    74%  steady          activity down 98% in last 2 weeks; no clicks in 23 days; registered later than most (day -38 vs. -66)
  30  #   214    74%  steady          avg score 25 vs. cohort 60, missed TMA 3; clicks down 76% vs. cohort; few forum clicks (15 vs. cohort 86)
  31  #   124    66%  steady          avg score 41 vs. cohort 60, missed TMA 3; activity down 92% in last 2 weeks; no clicks in 12 days
  32  #    38    66%  faders          avg score 30 vs. cohort 60, missed TMA 3; clicks down 61% vs. cohort; activity down 45% in last 2 weeks
  33  #   254    66%  steady          avg score 24 vs. cohort 60, missed TMA 3; activity down 30% in last 2 weeks; heavy load (300 credits)
  34  #   311    66%  faders          avg score 19 vs. cohort 60, missed TMA 3; few forum clicks (3 vs. cohort 86); activity down 79% in last 2 weeks
================================================================================================
 HOW DID WE DO (true outcomes revealed)
   precision@10%: 82.4% of the 34 students called did fail/withdraw (base rate 23.8%)
   recall@10%:    the list contains 35.4% of all 79 at-risk students
   expected-utility threshold C/(eV) = 1/(0.3×10) = 0.33: 106 students (31.9%) exceed it; 50.9% of them were truly at risk
   (runtime 14 s)
================================================================================================
```

**"Miss" row to show on camera:** rank 29, **student #190**. Risk 74%, archetype "steady", with reasons
"activity down 98% in last 2 weeks; no clicks in 23 days; registered later than most (day -38 vs. -66)". The
true outcome was **Distinction**. A two-to-three-week break looks exactly like disengagement to the model;
the call would have been a friendly check-in, not a rescue.

The other misses in that list (all Pass) are #13, #1, #214, #124 and #38: low midterm averages (25–41) with a
missed TMA 3, and they still passed.

---

## 8. File index

**Figures** (`results/figures/`, 150 dpi):

| File | Caption |
|---|---|
| `01_class_balance.png` | At-risk share overall vs. the population still enrolled at each cutoff (n labelled) |
| `02_weekly_clicks_by_result.png` | Mean weekly VLE clicks per student by final result, whole course |
| `03_archetypes.png` | Five engagement archetypes: mean click curve (day −14 → midterm), size and at-risk rate |
| `04_main_results.png` | Main results: 4 metrics × 5 models, error bars = SD across 250 folds, dummy AUC line |
| `05_roc_curves.png` | ROC curves, trial-0 out-of-fold, with AUC per model |
| `06_cost_of_waiting.png` | AUC vs. cutoff day (logreg, RF, XGBoost) with population at-risk rate per cutoff |
| `07_smote_ablation.png` | No rebalancing vs. SMOTE vs. class weights: recall, precision, F1 and AUC per model |
| `08_feature_importance.png` | Top-15 permutation importance (XGBoost, RF) and logreg standardized coefficients |
| `09_calibration.png` | Reliability diagrams before and after isotonic calibration, with Brier scores |
| `10_eu_vs_threshold.png` | Net utility per 100 students vs. contact threshold, with optima, C/(eV) and 0.5 marked |
| `11_fairness_imd.png` | Actual at-risk rate, flagged rate and recall by IMD band (XGBoost, threshold 0.5) |
| `12_leakage_trap_DEMO.png` | Honest vs. leaked-feature AUC, labelled "DEMONSTRATION — NOT A RESULT" |

**Tables** (`results/tables/`):
- **Population:** `population.csv`, `cutoffs_by_presentation.csv`, `weekly_by_result.csv`,
  `feature_summary.csv`.
- **Main:** `main_summary.csv` (`*_mean`, `*_sd_trials`, `*_sd_folds`) and `main_summary_pretty.csv`.
- **Clusters:** `cluster_selection.csv`, `archetypes.csv`.
- **Splits:** `holdout_summary.csv`, `temporal_summary.csv`.
- **Ablations:** `ablation_smote.csv`, `ablation_class_weight.csv`, `ablation_demographics.csv`,
  `ablation_feature_groups.csv`, `ablation_waiting.csv`, `ablation_tuning.csv`, `exact_svm_check.csv`,
  `ablation_leakage_trap.csv`.
- **Interpretation:** `calibration.csv`, `reliability.csv`, `eu_curves.csv`, `eu_thresholds.csv`,
  `capacity.csv`, `fairness.csv`, `importance_permutation.csv`, `importance_logreg.csv`.
- **Run metadata:** `runtime.json`, `environment.json`.
- **Per-fold raw files** (`results/raw/`): `main_folds.csv`, `holdout_runs.csv`, `temporal_runs.csv`,
  `ablation_*_folds.csv`, `exact_svm_folds.csv`. The out-of-fold parquet files are gitignored and regenerated
  by `make main` / `make interpret`.

**Video materials:** [`docs/DEMO.md`](DEMO.md) (setup checklist, run sheet, word-for-word script, fallback plan)
and [`docs/demo_slides.html`](demo_slides.html) (3 slides: title, pipeline, progress).

**Interactive dashboard:** [`dashboard/index.html`](../dashboard/index.html) (0.09 MB, self-contained, opens by
double-click), built by `make dashboard` from `data.json` plus `results/dashboard/call_lists.json`. It
shows AAA 2014J only (more offerings can be added in `configs/main.yaml`). Risks, ranks and student numbers match
`src.predict`. Screenshots: `docs/img/dashboard.png` (default) and `docs/img/dashboard_revealed.png`
(outcomes revealed, #190 selected).

**Dashboard export:** `results/dashboard/data.json` (818,244 bytes ≈ 0.82 MB, compact JSON). It covers BBB 2014J
(1,693 students) and FFF 2014J (1,628), 3,321 students in total. Schema:

```
{
  "meta":     { description, model: "xgb", cutoff: "midterm", n_students: 3321,
                presentations: [["BBB","2014J"],["FFF","2014J"]],
                curve_bins: "12 equal-width bins from day -14 to the cutoff",
                key_features: [clicks_total, active_days, days_since_last_active, submit_ratio,
                               weighted_score, forum_clicks] },
  "decision": { C, V, e, eu_threshold: 0.3333,
                thresholds: [ {model, rule, threshold, net_utility_per_student, net_utility_per_100,
                               contacted_share, precision, recall, f1} ×4 rules ] },
  "model_summary": [ rows of main_summary.csv (5 models + dummy, *_mean / *_sd_trials / *_sd_folds) ],
  "clusters": [ { name, n, share, at_risk_rate,
                  mean_clicks_curve: [12 floats], mean_shape_curve: [12 floats] } ×5 ],
  "students": [ { row (anonymised 0..3320), module, presentation, cutoff_day,
                  risk (calibrated out-of-fold probability), label (1 = Fail/Withdrawn), archetype,
                  clicks_total, active_days, days_since_last_active, submit_ratio, weighted_score,
                  forum_clicks } ×3321 ]
}
```

The cluster curves and sizes describe the whole midterm population (24,528 students), not only the two
exported presentations.

**Design decisions:** `docs/decisions.md` records every feature-engineering choice and tradeoff, plus the
observations above.
