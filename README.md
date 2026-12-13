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
| 4 | Models: popularity, re-activation, collaborative filtering, LightGBM, hybrid | Done, trained on the training months |
| 5 | MAP@7 and NDCG@7 per customer | Done on validation; models frozen, test month not yet scored |
| 6 | Hypothesis tests: paired bootstrap, Wilcoxon, Holm, slices | Not started |
| 7 | FastAPI `GET /recommend/{customer_id}` | Not started |

## Results so far (validation month only)

Validation pair, March to April 2016. **The test month has not been scored** and
will be opened once, after the statistical test plan is fixed.

| Model | MAP@7, adders | NDCG@7, adders | MAP@7, all customers | NDCG@7, all customers |
|---|---|---|---|---|
| Collaborative filtering (item-item cosine on holdings) | 0.556 | 0.637 | 0.0161 | 0.0184 |
| Popularity (most-added products) | 0.624 | 0.708 | 0.0181 | 0.0205 |
| Re-activation (recently lapsed products first) | 0.763 | 0.811 | 0.0221 | 0.0235 |
| LightGBM (multiclass, 80 features) | 0.874 | 0.904 | 0.0253 | 0.0262 |
| Hybrid (LightGBM + 24 CF scores) | 0.874 | 0.904 | 0.0253 | 0.0262 |

"Adders" are the 26,736 validation customers who add at least one product; this
is the primary evaluation set. 97% of the 923,414 customers add nothing and
score 0 under any model, which is why the all-customers numbers are small.

What the validation numbers say, before any significance testing:

- LightGBM beats the re-activation rule by about 0.11 MAP@7.
- The hybrid is indistinguishable from LightGBM (difference of 0.00002 in mean
  MAP@7; it ranks better for 815 customers and worse for 775). The CF scores are a fixed linear function of the month-t holdings,
  which LightGBM already sees, so they add no new information.
- Collaborative filtering alone is worse than popularity. It is built from which
  products are held together, and that is a different question from which
  product is added next.

Caveat: validation was used to stop LightGBM training and to choose one of six
settings, so the two LightGBM rows are slightly optimistic. The baselines have
no such advantage. The test month gives the fair comparison. Confidence
intervals and paired tests come in step 6.

## Models

- **Popularity**: products ranked by number of adds in the training months.
- **Re-activation**: products held in the previous five months but not now, most
  recent first, then popularity.
- **Collaborative filtering**: item-item cosine similarity from month-t holdings
  in the training months (no labels). Score = sum of similarity to products held.
- **LightGBM**: one multiclass model trained on 331,102 add rows (one row per
  customer and added product). It predicts which product is added, given that
  an add happens, so its outputs are ranking scores, not probabilities of adding.
- **Hybrid**: the same LightGBM setting with 24 CF scores as extra features.

All five return a customers-by-products score matrix with held products set to
-inf, and are scored by the same metric code.

LightGBM details: fixed seed, early stopping on validation log-loss, and a grid
of six settings (`num_leaves` x `min_child_samples`) chosen on validation MAP@7.
The six settings score between 0.8736 and 0.8743, so the choice barely matters.
The chosen setting is `num_leaves=31, min_child_samples=100`, 116 rounds.

One problem worth recording: the first training run diverged. The training loss
itself rose after round 10, because several products have between 0 and 40 add
examples and unregularised multiclass boosting gave them extreme leaf values.
L2 regularisation (`lambda_l2=10`) and a minimum leaf weight
(`min_sum_hessian_in_leaf=5`) fixed it. These are applied to every setting and
were not tuned.

Top LightGBM features by gain: direct debit held (11.6%), current account held
(10.6%), pension payroll held (9.4%), pension payroll held in the last five
months (8.9%), direct debit held in the last five months (7.2%), credit card
held (6.5%), credit card held in the last five months (5.8%), tenure (4.9%),
payroll account held (4.3%), age (4.2%). Full lists are in
`artifacts/metrics/training_summary.json`.

## Frozen models

The five models were frozen before the test month was scored: popularity,
re-activation, collaborative filtering, LightGBM and the hybrid (holdings CF).
Their files are committed in `artifacts/models/`, and the test results record
each file's SHA-256. The statistical analysis code and its settings (the four
comparisons, 10,000 resamples, the seed, the age bands) were committed in the
same commit, also before the test month was scored.

**No changes after test scoring.**

## Feature-group ablation (validation only, descriptive)

The chosen LightGBM setting was retrained three times, each time without one
group of features (same seed, same early stopping). This does not change the
final model. The interval is a 95% paired bootstrap over the 26,736 validation
adders (10,000 resamples).

| Features removed | Features left | MAP@7 | NDCG@7 | Drop in MAP@7 | 95% interval |
|---|---|---|---|---|---|
| None (full model) | 80 | 0.8743 | 0.9040 | | |
| History: lag-1, any-of-5-months, `history_months` (49) | 31 | 0.8241 | 0.8654 | 0.0501 | 0.0476 to 0.0526 |
| Month-t holdings: the 24 flags | 56 | 0.8141 | 0.8582 | 0.0601 | 0.0576 to 0.0627 |
| Demographics: age, tenure, income, segment, activity, recently joined, `income_missing` (7) | 73 | 0.8669 | 0.8961 | 0.0074 | 0.0061 to 0.0087 |

![Ablation](artifacts/plots/ablation.png)

How to read it:

- Holdings and history each cost five to six MAP points when removed.
  Demographics cost less than one.
- A drop measures what the other groups cannot replace, not a group's total
  value. Last month's holdings (lag-1) are a close stand-in for this month's,
  so each of those two groups hides part of the other's contribution.
- Held products are still masked when scoring the model without holdings
  features, because the mask is part of how every model is scored.
- `joined_recently` was counted with the demographics so that all 80 features
  belong to exactly one group.

## Hybrid investigation (validation only)

The hybrid matched LightGBM, so it was checked for a bug and then given one
pre-registered second attempt.

**Bug check: no bug.** The 24 CF columns are in the hybrid's training and
validation matrices with no nulls and no constant column, and the model uses
them (21% of its gain, 35% of its splits). But regressing each CF column on the
24 month-t holdings flags gives R² = 1.000 for all 24: the CF scores are the
holdings restated. The hybrid moved gain from the holdings flags (51% in
LightGBM, 37% in the hybrid) to the CF columns without learning anything new.

**One add-based attempt.** The rule was fixed before training: a single
attempt, the chosen LightGBM setting, no new grid, same seed and early
stopping, and the validation number is final whatever it is.

- Similarity: item-item cosine on "the same customer added both products",
  from add events only. For a row in month t it uses label pairs that ended
  before t (an expanding window), so each training month has its own matrix.
- Feature per product: sum of similarity to the products the customer added in
  the pairs starting t-5 to t-1, plus a "no recent adds" flag (25 columns).
- A row's own label (the pair t to t+1) is never read, and validation and test
  labels are not loaded at all. Both rules are unit-tested.

| Model, validation adders | MAP@7 | NDCG@7 |
|---|---|---|
| LightGBM | 0.8743 | 0.9040 |
| Hybrid (holdings CF) | 0.8743 | 0.9040 |
| Hybrid (add-based CF) | 0.8754 | 0.9049 |

The add-based hybrid is 0.0011 MAP@7 above LightGBM. It ranks better for 1,021
customers, worse for 955 and the same for 24,760. The new columns carry 4.6% of
the gain. 56% of validation adders have a recent add to build the feature from.

Result, as agreed in advance: this is final and no further variants were tried.
The gain is about one tenth of a MAP point on a month that was also used for
early stopping, and no significance test has been run on it. Collaborative
filtering adds little to nothing on this data: with 24 products, the holdings
and history features already carry most of the signal. The experiment is in
`pipelines/experiment_add_cf.py` and its numbers in
`artifacts/metrics/add_cf_experiment.json`; it is kept apart from the five
models in the main comparison.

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
  models/cf.py             Item-item collaborative filtering
  models/add_cf.py         Add-based CF features (one pre-registered experiment)
  models/gbm.py            Multiclass LightGBM: features, training, importances
  models/predict.py        Save, load and score all five models through one path
  evaluation/metrics.py    Top-k ranking, per-customer average precision and NDCG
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
.venv/bin/python -m bank_recsys.pipelines.train_models
.venv/bin/python -m bank_recsys.pipelines.evaluate
.venv/bin/python -m bank_recsys.pipelines.experiment_add_cf   # optional: add-based CF experiment
```

`prepare_data` writes `data/interim/clean.parquet`, a 5% customer-level sample
for fast development, and `artifacts/metrics/data_profile.json`. `build_labels`
writes `data/interim/labels.parquet` and `artifacts/metrics/label_summary.json`.
`build_dataset` writes one Parquet file per month to `data/processed/dataset/`
and `artifacts/metrics/split_summary.json`. `train_models` saves the models to
`artifacts/models/` (not committed) and writes `training_summary.json`;
`evaluate` writes `validation_metrics.json`. Scoring the test month needs
`--split test --final`, so it cannot happen by accident.

On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`.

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
