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
| 2 | "Add" labels (not held in month t, held in month t+1) | Done, run on the full file |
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

## Limitations

- **Most "adds" are re-activations, not first-time purchases.** In the test pair
  (April to May 2016), 22,717 of 35,843 adds (63%) are products the customer had
  already held in an earlier month, and 12,933 (36%) were held as recently as
  March. Payroll, pension payroll and direct debit switch off and on when a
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
.venv/bin/python -m bank_recsys.pipelines.build_labels
```

`prepare_data` writes `data/interim/clean.parquet`, a 5% customer-level sample
for fast development, and `artifacts/metrics/data_profile.json`. `build_labels`
writes `data/interim/labels.parquet` and `artifacts/metrics/label_summary.json`.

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
