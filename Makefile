PY ?= .venv/bin/python
CFG ?= configs/main.yaml

.PHONY: setup test eda features main clusters splits ablations interpret figures demo dashboard all quick

setup:            ## create venv + install pinned deps (macOS: brew install libomp for xgboost)
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

test:             ## pytest suite on synthetic fixtures (no OULAD needed)
	$(PY) -m pytest -q

eda:              ## regenerate + execute notebooks/01_eda.ipynb
	$(PY) notebooks/make_eda.py
	cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb

features:         ## parquet cache, population.csv, feature sanity tables
	$(PY) -m src.run --config $(CFG) --stage features

main:             ## 25 trials x 10-fold CV, 5 models (§8)
	$(PY) -m src.run --config $(CFG) --stage main

clusters:         ## archetype analysis (§6E)
	$(PY) -m src.run --config $(CFG) --stage clusters

splits:           ## hold-out + temporal (§9)
	$(PY) -m src.run --config $(CFG) --stage splits

ablations:        ## 5 trials x 10-fold ablations (§10)
	$(PY) -m src.run --config $(CFG) --stage ablations

interpret:        ## importance, fairness, calibration, EU, capacity, dashboard json (§11)
	$(PY) -m src.run --config $(CFG) --stage interpret

figures:          ## results/figures/*.png (§12)
	$(PY) -m src.run --config $(CFG) --stage figures

demo:             ## advisor's call list (§12b) for the offering used in the video
	$(PY) -m src.predict --module AAA --presentation 2014J --cutoff midterm --capacity 0.10

dashboard:        ## dashboard/index.html from results/dashboard/*.json (re-scores call lists, ~45 s)
	$(PY) -m src.build_dashboard --refresh

all:              ## everything, in order
	$(PY) -m src.run --config $(CFG) --stage all

quick:            ## 2 trials x 3 folds on a subsample -> results/quick/ (< 2 min)
	$(PY) -m src.run --config $(CFG) --stage all --quick
