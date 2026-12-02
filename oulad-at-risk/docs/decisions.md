# Design decisions and tradeoffs

Every choice not fixed by `CLAUDE.md`, with the reason and the tradeoff. Observations (surprises in the
numbers) are logged at the end and feed the report's Discussion section.

## Data loading
- **Click cache.** `studentVle.csv` (10.6M rows) is joined to `vle.activity_type` and aggregated to one row per
  (registration, day, activity_type) → 5.4M rows in `data/cache/clicks.parquet`. Nothing downstream needs
  `id_site` granularity, so no information used by any feature is lost.
- `?` is read as missing in every file.
