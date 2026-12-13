# Next-Best Banking Product Recommender

[![CI](https://github.com/AishwaryaBhanage/banking-product-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/AishwaryaBhanage/banking-product-recommender/actions/workflows/ci.yml)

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
| 2 | "Add" labels (not held in month t, held in month t+1) | Done, run on the full file |
| 3 | History features and temporal train / validation / test split | Done, run on the full file |
| 4 | Models: popularity and re-activation baselines done; collaborative filtering, LightGBM, hybrid | In progress |
| 5 | MAP@7 and NDCG@7 per customer | MAP@7 done; NDCG@7 not started |
| 6 | Hypothesis tests: paired bootstrap, Wilcoxon, Holm, slices | Not started |
| 7 | FastAPI `GET /recommend/{customer_id}` | Not started |

## Results so far (validation month only)

MAP@7 on the validation pair, March to April 2016. The test month has not been
scored yet and will be opened once, after all models are fixed.

| Model | MAP@7, customers with at least one add (26,736) | MAP@7, all customers (923,414) |
|---|---|---|
| Popularity (most-added products, learned on training months) | 0.624 | 0.0181 |
| Re-activation (recently lapsed products first, then popularity) | 0.763 | 0.0221 |

The primary evaluation set is customers who add at least one product; 97% of
customers add nothing in a month and score 0 under any model. Confidence
intervals and paired tests come in step 6.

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
| Rows with a missing product flag | 16,063 (0.1%), all in Jan-Jun 2015 |

Two things in the data shape the later steps:

- The customer base jumps from about 632k to 830k in July 2015, so a customer's
  first month must never be read as "added every product they hold".
- Ownership is very uneven: 66% of customer-months hold a current account, while
  several products are held in under 0.2%.

## Labels

A label row is one customer in one month t, with that month's features and
holdings and 24 `add_` columns. An add for product p means: not held in month t,
held in month t+1.

- Only customers present in **both** month t and the exact next calendar month
  are labelled. Customers who first appear in t+1, or who skip a month, get no
  label row for that pair.
- Every feature on a label row comes from month t. The `add_` columns are the
  only information taken from month t+1.

From `artifacts/metrics/label_summary.json`:

| | |
|---|---|
| Label rows (customer-month pairs) | 12,682,421 across 16 month pairs |
| Adds | 561,710 |
| Pairs with no add at all | 96.5% |
| Test pair, April to May 2016 | 926,663 customers, 35,843 adds |
| Test customers with at least one add | 27,875 (3.0%) |

Adds in the test pair are concentrated in a few products: direct debit (10,163),
the two payroll products (5,513 and 5,488), credit card (4,248) and current
account (3,854). Twelve of the 24 products have fewer than 50 adds that month,
and three have none.

## History features and split

Why history features: in the training months, 52% of adds (171,464 of 331,102)
are products the customer had held at some point in the previous five months,
and 54% in the validation month (17,651 of 32,962). Most adds are a lapsed
product coming back, so what a customer held recently is the strongest signal
available. This figure was measured on training and validation months only; the
test month played no part in the decision.

History features describe what a customer held **before** month t, over a fixed
5-month window so they mean the same thing in every month:

| Feature group | Count | Read from |
|---|---|---|
| Age, tenure, income, segment, activity, recently joined | 6 | month t |
| Income-missing flag | 1 | month t |
| Product held | 24 | month t |
| `held_lag1_<product>` | 24 | month t-1 |
| `held_any_5m_<product>` | 24 | months t-5 to t-1 |
| `history_months` (how many of those months have a row) | 1 | months t-5 to t-1 |

- Lags are matched by calendar month. A customer with no row in a lag month gets
  null, never the next-oldest row. Null keeps "no data" apart from "not held",
  and `history_months` says how much of the window was observed.
- Months before 2015-06 are dropped because they have no full 5-month window.
  Customers who joined recently are kept, with nulls.

Splits are defined by month t, with the boundaries in `configs/config.yaml`:

| Split | Month t | Label rows | Customers with an add |
|---|---|---|---|
| Train | 2015-06 to 2016-02 (9 months) | 7,700,888 | 262,904 |
| Validation | 2016-03 | 923,414 | 26,736 |
| Test | 2016-04 | 926,663 | 27,875 |

No training row's features read a month later than February 2016. The last
training row is labelled from March 2016 holdings, which the validation rows use
as features; that mirrors real use, where month t is known when predicting t+1.

**The final model is trained on the training months only.** Validation is used to
compare and tune models and is not added back for a refit before the test month
(`final_fit_splits: [train]` in the config). The test score therefore comes from
exactly the model that was selected on validation.

## Limitations

- **Most "adds" are re-activations, not first-time purchases.** Reported result
  for the test pair (April to May 2016), measured after the modelling choices
  were fixed: 22,717 of 35,843 adds (63%) are products the customer had already
  held in any earlier month of the data, and 12,933 (36%) were held as recently
  as March. (The 52% and 54% quoted above use a five-month look-back, so they
  are lower than this any-earlier-month figure.) Payroll, pension payroll and direct debit switch off and on when a
  salary or bill lands a month late: 74% of direct-debit adds and about 70% of
  payroll adds are re-activations, against 13% for the e-account. The data starts
  in January 2015, so 63% is a lower bound. The add definition is kept because
  it is the one the Kaggle competition used, but a high score here mostly means
  "predicts which lapsed product comes back", not "finds a new product to sell".

## Definitions

- **Recently joined (not "cold start").** The slice analysis uses the bank's own
  flag `ind_nuevo` (column `joined_recently`): the customer joined within the
  last 6 months. These customers are not history-free: 72% of their
  customer-months already hold at least one product. True cold start, a
  customer's first appearance in the data, cannot be evaluated here, because a
  first appearance has no previous month to compare against (4,693 customers in
  May 2016).
- **Labelable pair.** A customer is labelled for month t only if they have a row
  in both month t and month t+1. "Seen before" is not enough: 8,018 customers
  skip at least one month.

## Layout

```
configs/config.yaml        Every path and parameter; nothing is hard-coded
data/                      raw/ (Kaggle file), interim/ (clean Parquet), processed/
src/bank_recsys/
  config.py                Config loader
  data/schema.py           Columns kept from the raw file and their clean names
  data/load.py             Read, clean, sample by customer, profile
  labels.py                "Add" labels from consecutive calendar months
  features.py              History features from the months before month t
  split.py                 Temporal split, boundaries read from the config
  models/baselines.py      Popularity and re-activation baselines
  evaluation/metrics.py    Top-k ranking and per-customer average precision
  pipelines/               One runnable command per stage
  api/                     Filled in by a later step
tests/                     pytest unit tests
scripts/download_data.sh   Kaggle download
artifacts/                 Metrics (JSON), plots, trained models
notebooks/                 Exploration only; the pipeline never depends on them
```

## How to run

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"

# Lint and test (GitHub Actions runs the same three commands on every push)
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest

# Data (needs a Kaggle API token and the competition rules accepted)
uv pip install kaggle
./scripts/download_data.sh
.venv/bin/python -m bank_recsys.pipelines.prepare_data
.venv/bin/python -m bank_recsys.pipelines.build_labels
.venv/bin/python -m bank_recsys.pipelines.build_dataset
.venv/bin/python -m bank_recsys.pipelines.evaluate_baselines
```

`prepare_data` writes `data/interim/clean.parquet`, a 5% customer-level sample
for fast development, and `artifacts/metrics/data_profile.json`. `build_labels`
writes `data/interim/labels.parquet` and `artifacts/metrics/label_summary.json`.
`build_dataset` writes one Parquet file per month to `data/processed/dataset/`
and `artifacts/metrics/split_summary.json`; `evaluate_baselines` writes
`artifacts/metrics/baselines_validation.json`.

## Data cleaning decisions

- **Explicit types.** Every column is read as text and cast on purpose, so a bad
  value becomes a countable null rather than a wrong guess.
- **No imputation at load time.** Missing age, tenure and income stay null. A
  fill value computed over all months would leak future information into
  training.
- **A missing product flag is filled with 0 ("not held").** Only the two payroll
  flags are ever missing (16,063 rows, all between January and June 2015). The
  risk of a 0-fill is a fake add, "unknown in month t, held in month t+1"; we
  counted those on the raw file and there are none, so the fill changes no label.
- **Development sample is drawn by customer, not by row**, so each sampled
  customer keeps a complete month-by-month history.
