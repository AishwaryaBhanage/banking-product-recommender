# Next-Best Banking Product Recommender

For each bank customer, rank 24 banking products by how likely the customer is
to **add** each one next month, and test statistically which ranking method is
best.

Only public data is used: the
[Santander Product Recommendation](https://www.kaggle.com/c/santander-product-recommendation/data)
dataset from Kaggle (`train_ver2.csv`, about 13M rows of monthly customer
snapshots from January 2015 to May 2016).

## Status

| Step | What | State |
|---|---|---|
| 1 | Load and clean with Polars | Done, run on the full file |
| 2 | "Add" labels (not held in month t, held in month t+1) | Not started |
| 3 | Temporal train / validation / test split | Not started |
| 4 | Models: popularity, collaborative filtering, LightGBM, hybrid | Not started |
| 5 | MAP@7 and NDCG@7 per customer | Not started |
| 6 | Hypothesis tests: paired bootstrap, Wilcoxon, Holm, slices | Not started |
| 7 | FastAPI `GET /recommend/{customer_id}` | Not started |

Results will be added here once the evaluation has run.

## Data profile

From `artifacts/metrics/data_profile.json`, produced by the cleaning stage:

| | |
|---|---|
| Rows (one per customer per month) | 13,647,309 |
| Customers | 956,645 |
| Months | 17 (2015-01-28 to 2016-05-28) |
| Duplicate customer-months | 0 |
| Missing income | 20.5% |
| Missing segment | 1.4% |
| Missing age / tenure / activity | 0.2% each |

Two things in the data shape the later steps:

- The customer base jumps from about 632k to 830k in July 2015, so a customer's
  first month must never be read as "added every product they hold".
- Ownership is very uneven: 66% of customer-months hold a current account, while
  several products are held in under 0.2%.

## Layout

```
configs/config.yaml        Every path and parameter; nothing is hard-coded
data/                      raw/ (Kaggle file), interim/ (clean Parquet), processed/
src/bank_recsys/
  config.py                Config loader
  data/schema.py           Columns kept from the raw file and their clean names
  data/load.py             Read, clean, sample by customer, profile
  pipelines/               One runnable command per stage
  models/ evaluation/ api/ Filled in by later steps
tests/                     pytest unit tests
scripts/download_data.sh   Kaggle download
artifacts/                 Metrics (JSON), plots, trained models
notebooks/                 Exploration only; the pipeline never depends on them
```

## How to run

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"

# Lint and test
.venv/bin/ruff check .
.venv/bin/pytest

# Data (needs a Kaggle API token and the competition rules accepted)
uv pip install kaggle
./scripts/download_data.sh
.venv/bin/python -m bank_recsys.pipelines.prepare_data
```

`prepare_data` writes `data/interim/clean.parquet`, a 5% customer-level sample
for fast development, and `artifacts/metrics/data_profile.json`.

## Data cleaning decisions

- **Explicit types.** Every column is read as text and cast on purpose, so a bad
  value becomes a countable null rather than a wrong guess.
- **No imputation at load time.** Missing age, tenure and income stay null. A
  fill value computed over all months would leak future information into
  training.
- **Missing product flag means "not held".** This is the one place a null is
  replaced.
- **Development sample is drawn by customer, not by row**, so each sampled
  customer keeps a complete month-by-month history.
