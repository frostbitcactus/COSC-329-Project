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
