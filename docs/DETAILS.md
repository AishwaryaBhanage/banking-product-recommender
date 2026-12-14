# Next-Best Banking Product Recommender: full details

This is the complete write-up. The short overview is in the [README](../README.md).
Commands and file paths below are relative to the repository root.

[![CI](https://github.com/AishwaryaBhanage/banking-product-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/AishwaryaBhanage/banking-product-recommender/actions/workflows/ci.yml)

For each bank customer, rank 24 banking products by how likely the customer is
to **add** each one next month, and test statistically which ranking method is
best.

Only public data is used: the
[Santander Product Recommendation](https://www.kaggle.com/c/santander-product-recommendation/data)
dataset from Kaggle (`train_ver2.csv`, about 13M rows of monthly customer
snapshots from January 2015 to May 2016).

## Screenshots

The local demo app (React frontend, FastAPI, Postgres). Details are in
"Frontend (local demo)" below.

**Recommend:** a customer's top 3 products with the reasons behind each score.

![Recommend page](recommend.png)

**Model report:** test-month results, paired comparisons and the ablation.

![Model report page](report.png)

**Activity:** request log, latency and the rule behind any hidden product.

![Activity page](activity.png)

## Status

| Step | What | State |
|---|---|---|
| 1 | Load and clean with Polars | Done, run on the full file |
| 2 | "Add" labels (not held in month t, held in month t+1) | Done, run on the full file |
| 3 | History features and temporal train / validation / test split | Done, run on the full file |
| 4 | Models: popularity, re-activation, collaborative filtering, LightGBM, hybrid | Done, trained on the training months |
| 5 | MAP@7 and NDCG@7 per customer | Done; test month scored once |
| 6 | Hypothesis tests: paired bootstrap, Wilcoxon, Holm, slices | Done on the test month |
| 7 | FastAPI `GET /recommend/{customer_id}`, with Postgres, logging, feedback and SHAP reasons | Done |

## Results (test month, April to May 2016)

The test month was scored once, after the models and the analysis plan were
frozen (see "Frozen models"). 27,875 of the 926,663 test customers add at least
one product; they are the primary evaluation set.

| Model | MAP@7, adders | NDCG@7, adders | MAP@7, all customers | NDCG@7, all customers |
|---|---|---|---|---|
| Collaborative filtering (item-item cosine on holdings) | 0.581 | 0.657 | 0.0175 | 0.0198 |
| Popularity (most-added products) | 0.637 | 0.724 | 0.0192 | 0.0218 |
| Re-activation (recently lapsed products first) | 0.770 | 0.821 | 0.0232 | 0.0247 |
| LightGBM (multiclass, 80 features) | 0.886 | 0.913 | 0.0266 | 0.0275 |
| Hybrid (LightGBM + 24 CF scores) | 0.886 | 0.913 | 0.0266 | 0.0274 |

### Hypothesis tests

Four paired comparisons, fixed in the config before the test month was scored.
Each compares two models on the same 27,875 adders, using per-customer AP@7.
The main result is the 95% paired bootstrap interval of the mean difference
(10,000 customer-level resamples, seed 42). The Wilcoxon signed-rank test is
supporting evidence; its p-values are Holm-adjusted across the four.

| Comparison (A − B) | Mean difference in MAP@7 | 95% interval | A better / worse / same | Tied pairs | Wilcoxon p (Holm) |
|---|---|---|---|---|---|
| LightGBM − re-activation (headline) | +0.1157 | +0.1124 to +0.1189 | 27.8% / 6.0% / 66.2% | 66.2% | < 1e-300 |
| Hybrid − LightGBM (expected: none) | +0.0001 | −0.0007 to +0.0008 | 2.8% / 2.8% / 94.4% | 94.4% | 0.90 |
| LightGBM − CF | +0.3042 | +0.2998 to +0.3087 | 54.4% / 7.0% / 38.6% | 38.6% | < 1e-300 |
| CF − popularity | −0.0558 | −0.0601 to −0.0516 | 33.9% / 38.0% / 28.0% | 28.0% | 6e-131 |

![Paired differences on the test month](../artifacts/plots/forest.png)

What this supports:

- **LightGBM beats the re-activation rule** by 0.116 MAP@7, and the interval is
  far from zero. It ranks better for 28% of adders and worse for 6%.
- **The hybrid is not different from LightGBM.** The interval is centred on zero
  and is about ±0.0008 wide, so any real difference is smaller than that.
  This is a failure to find a difference, bounded by the interval, not proof of
  exact equality.
- **Collaborative filtering on holdings is worse than popularity**, by 0.056.
- The NDCG@7 differences have the same signs and similar sizes; they are in
  `artifacts/metrics/stats_results.json`.

How to read the statistics:

- Wilcoxon drops tied pairs, so it speaks only for customers the two models
  rank differently (34% of adders in the headline comparison, 6% for the
  hybrid). It also tests direction and rank, not the size of the mean gap. That
  is why the bootstrap interval is the main result.
- With about 28,000 customers, tiny p-values are expected for any real
  difference. The size of the effect is the informative number.
- Customers who add nothing score 0 under every model. The all-customers
  difference is therefore the adders' difference times 3.0% (the share of
  adders), and was not tested separately.
- These are one month and one bank. The interval covers sampling of customers
  within this month, not month-to-month variation.

### Slices (descriptive, no tests)

MAP@7 of LightGBM and the re-activation rule among test-month adders.

| Slice | n | LightGBM | Re-activation | Difference |
|---|---|---|---|---|
| All adds are re-activations | 15,153 | 0.980 | 0.977 | +0.003 |
| All adds are first-time adds | 12,246 | 0.769 | 0.511 | +0.258 |
| Mixed | 476 | 0.875 | 0.829 | +0.046 |
| Recently joined (`ind_nuevo` = 1) | 4,686 | 0.874 | 0.496 | +0.378 |
| Others | 23,189 | 0.888 | 0.825 | +0.063 |
| Age under 25 | 2,480 | 0.908 | 0.760 | +0.148 |
| Age 25 to 34 | 5,676 | 0.894 | 0.773 | +0.121 |
| Age 35 to 49 | 12,304 | 0.890 | 0.793 | +0.097 |
| Age 50 to 64 | 5,563 | 0.870 | 0.757 | +0.114 |
| Age 65 and over | 1,852 | 0.849 | 0.662 | +0.187 |

- **The whole gain is on first-time adds.** When a customer re-activates a
  product, the simple rule is already at 0.98 and LightGBM adds nothing. When
  the add is a first-time add, LightGBM scores 0.77 against 0.51. First-time
  adds are also where LightGBM itself is weakest.
- "First-time" means not held in the previous five months; older history is
  not looked at.
- **Recently joined customers** gain most, because they have little history for
  the rule to use.
- **Age:** LightGBM's MAP@7 falls from 0.91 under 25 to 0.85 at 65 and over, a
  spread of 0.06. It is better than the rule in every band. No test was run on
  this spread, and the oldest band is the smallest (1,852 customers).

### Train vs test

The frozen LightGBM and the re-activation rule on adders in three months.
"Train" is the last training pair (February to March 2016), so it is an
in-sample number.

| Metric, adders | Model | Train (in-sample) | Validation | Test |
|---|---|---|---|---|
| Adders | | 27,735 | 26,736 | 27,875 |
| MAP@7 | LightGBM | 0.894 | 0.874 | 0.886 |
| | Re-activation | 0.781 | 0.763 | 0.770 |
| NDCG@7 | LightGBM | 0.920 | 0.904 | 0.913 |
| | Re-activation | 0.828 | 0.811 | 0.821 |
| MAP@3 * | LightGBM | 0.876 | 0.852 | 0.866 |
| | Re-activation | 0.755 | 0.735 | 0.739 |
| NDCG@3 * | LightGBM | 0.894 | 0.871 | 0.884 |
| | Re-activation | 0.788 | 0.765 | 0.771 |
| Hit@1 * | LightGBM | 83.3% | 80.9% | 82.2% |
| | Re-activation | 68.8% | 67.7% | 67.8% |
| Hit@3 * | LightGBM | 94.9% | 92.9% | 94.1% |
| | Re-activation | 89.0% | 85.8% | 86.7% |

\* **Added after the freeze, descriptive only, not pre-registered.** Hit@1 is
the share of adders with an added product ranked first; Hit@3 is the share with
one in the top 3.

Overfitting check: LightGBM's train−test gap is 0.009 MAP@7 (0.894 against
0.886), and the re-activation rule, which has nothing to overfit, moves by a
similar 0.011 between the same two months, so the model overfits very little
and most of the gap is ordinary month-to-month variation.

How the starred numbers were produced: the test month was not scored again.
Each customer's saved AP@7 and NDCG@7, with their number of adds, identify
exactly which of the seven slots were hits, and the @3 and Hit metrics are
computed from those hit patterns (`evaluation/reconstruct.py`, unit-tested).
On validation the rebuilt numbers were checked against a direct re-ranking and
are identical. The train month has no saved scores and was ranked with the
frozen models. An earlier version of this table did re-rank the test adders
with the frozen models to get Hit@1 and Hit@3; it gave the same two numbers.

### Why @7 and @3

- **@7** is the cut-off of the Kaggle competition's metric and was the
  pre-registered one: the model choice, the hypothesis tests and the slices
  all use it.
- **@3** matches the API, which returns a customer's top 3 products. It was
  added after the freeze and is reported for description only.

## Validation results (March to April 2016)

These were seen during development and were used to stop LightGBM training and
choose its setting. The test results above are the fair comparison.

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

The test month confirmed the validation picture: the ordering of the five
models is the same, and LightGBM's lead over the re-activation rule was 0.111
on validation and 0.116 on test.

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

## API, database and frontend (local demo)

A FastAPI service in front of the frozen LightGBM, with Postgres 16 for the
customer features, a log of every recommendation, and feedback. Features are
from the latest month in the data (May 2016), so recommendations are for June
2016. This is a local demo, not a production setup.

```
.venv/bin/python -m bank_recsys.pipelines.build_serving      # once: May 2016 feature table
docker compose up -d --build                                  # Postgres + API + frontend; runs the migrations
docker compose run --rm api python -m bank_recsys.pipelines.load_features_db   # once: 931,453 rows
curl http://127.0.0.1:8000/recommend/1338190                  # or open http://localhost:5173
```

To run the API outside Docker, start only the database (`docker compose up -d db`), set
`DATABASE_URL=postgresql+psycopg://recsys:recsys_local@localhost:5433/recsys`,
then run `alembic upgrade head` and `uvicorn --factory bank_recsys.api.app:create_app`.

| Endpoint | What it does |
|---|---|
| `GET /recommend/{customer_id}` | Top 3 products not already held, each with a score, up to 3 customer reasons and up to 3 internal factors. Writes one row to `recommendation_log` and returns its `log_id`. |
| `GET /customers/{customer_id}` | Current holdings, age band and tenure. |
| `GET /customers/random` | A random existing customer id, for the demo. |
| `GET /logs?limit=20` | The latest log rows, newest first, with any filtered products. |
| `GET /report` | The saved offline results (test metrics, paired differences, slice, ablation). Read from JSON; nothing is recomputed. |
| `POST /feedback` | `{log_id, product, accepted}` for a product that was recommended in that log. One per product per log. |
| `GET /stats` | Request count, p50 and p95 latency from the log, accepted and rejected feedback counts. |
| `GET /health` | Model version and a database check; `503` if the database is unreachable. |

```
$ curl http://127.0.0.1:8000/recommend/1338190
{
  "log_id": 1,
  "customer_id": 1338190,
  "features_month": "2016-05",
  "recommended_for": "2016-06",
  "model_version": "lightgbm-21771a642c4c",
  "recommendations": [
    {"rank": 1, "product": "ind_recibo_ult1", "name": "Direct debit", "score": 0.481155,
     "customer_reasons": [
       {"feature": "ind_cco_fin_ult1", "text": "currently holds current account", "contribution": 0.5631}, ...],
     "internal_factors": [
       {"feature": "income", "text": "household income", "contribution": 0.0484},
       {"feature": "is_active", "text": "active customer", "contribution": 0.0433}, ...]},
    {"rank": 2, "product": "ind_nom_pens_ult1", "name": "Pension payroll", "score": 0.194869, ...},
    {"rank": 3, "product": "ind_nomina_ult1", "name": "Payroll", "score": 0.173073, ...}
  ],
  "filtered": []
}
```

(Shortened and reformatted for reading.)

How it works:

- **Tables** (SQLAlchemy, created by Alembic migrations in `migrations/`):
  `customer_features` (one row per customer, the 80 model features,
  `customer_id` primary key, 230 MB), `recommendation_log` (customer, ranked
  products with scores and reasons as JSON, products removed by a business
  rule, model version, latency, timestamp)
  and `feedback` (log id, product, accepted, timestamp).
- **Configuration** comes from environment variables: `DATABASE_URL`
  (required, never stored in a file), and optionally `MODEL_FILE`,
  `FROZEN_HASHES_FILE`, `FEATURES_FILE` and `TOP_N`. The password in
  `docker-compose.yml` is a local-only default.
- **Frozen-model check:** startup fails unless the model file's SHA-256 equals
  the one recorded when the test month was scored. The recommendations and
  scores are identical to those of the earlier in-memory version.
- **`score` is a ranking score, not a probability of buying.** Most customers
  add nothing in a month.
- **Reasons** are exact TreeSHAP values from LightGBM (`pred_contrib`): the
  features that raised that product's raw score the most for this customer, in
  plain words. They explain the model's score; they are not causes of customer
  behaviour. The product's own "does not hold it" flag is left out, because it
  is true of every recommended product.
- **Unknown customer:** `404`, and nothing is logged. A customer who holds
  every product gets an empty list.

### Frontend (local demo)

A React + Vite + TypeScript app in `frontend/` with three pages (React Router,
plain CSS, no state library). `docker compose up -d --build` serves it at
http://localhost:5173; the API allows browser calls from that origin only.

![Demo](demo.gif)

| Page | What it shows | Full-size image |
|---|---|---|
| Recommend | Customer lookup, a random customer or an example; a profile panel (age band, tenure, holdings, model version, log ID) beside the top 3, each with a relative score, reasons, collapsible internal model factors and demo feedback; a note when a rule hid a product | [recommend.png](recommend.png) |
| Model report | Headline tiles, test MAP@7 per model with intervals, first-time adds against re-activations, the four pre-registered paired comparisons as a table, and the ablation, read from the saved result files by `GET /report` | [report.png](report.png) |
| Activity | `/stats` as tiles and the 20 latest log rows, including the rule behind any hidden product | [activity.png](activity.png) |

The header shows whether the API and database are reachable (it polls
`GET /health`), and the footer shows the model version being served. The layout
uses a white page with a navy header and collapses to one column on narrow screens.

- **The score bar is relative, never a percentage.** It shows each product's
  score against the customer's top product (top = 1.00). The model's scores
  rank products; they are not probabilities of buying.
- **Reasons are split in two.** `customer_reasons` uses holdings and history
  features only, the kind of thing that could be said to a customer.
  `internal_factors` holds the demographic features (age, tenure, income,
  segment, activity) for staff, and never contains an income amount.
- **Feedback is demo feedback.** Accept or Dismiss is stored in the `feedback`
  table. Nothing is retrained from it.
- **Per-model intervals on the report page** were computed after the freeze
  from the saved per-customer test scores, with no re-scoring. They are
  descriptive; the pre-registered tests are the paired differences.
- **States:** loading, unknown customer (the API's 404 message), and API
  unreachable.
- **Tests:** `cd frontend && npm test` runs the Vitest component tests. GitHub
  Actions runs them, and the production build, in a second CI job on every push.

To develop without Docker: start the API, then `cd frontend && npm install && npm run dev`.

### Business rules

**The frozen model broke an eligibility rule in 244 of its 2,794,359 top-3
recommendations for May 2016, and a rule filter in the API now blocks all of
them.** The model is unchanged: the filter runs after scoring and before the
top 3 is taken, so a blocked product is replaced by the next-best one and
every customer still gets three recommendations.

| Rule | Name in the log | Broken without the filter | With it |
|---|---|---|---|
| 1. Junior account for a customer aged 18 or over | `minors_only_product_for_adult` | 244 | 0 |
| 2. Credit card, loan or mortgage for a customer under 18 | `adults_only_product_for_minor` | 0 | 0 |
| 4. Any of those four products when age is not recorded | `age_restricted_product_age_unknown` | 0 | 0 |

- **Why the model breaks rule 1.** All 244 customers are aged 18 or 19, and
  for 235 of them the junior account was the top recommendation. The model
  copies the data, where 1,181 adults still hold a junior account.
- **Rules 2 and 4 had no breaks**, because the model learned them from the
  data. Nothing guaranteed them for a new customer; the filter does.
- **Every filtered product is logged with its rule's name**, in the
  `filtered` column of `recommendation_log` and in the response. "Filtered"
  means the model had the product in its top 3 and a rule removed it.
- The rules are in `configs/config.yaml` (`api.rules`) and applied in
  `api/rules.py`. `pipelines/audit_rules.py` produces these counts
  (`artifacts/metrics/rule_audit.json`).

**The headline numbers in this README are unfiltered.** MAP, NDCG, Hit, the
hypothesis tests and the slices all describe the model's ranking without the
filter, and the test month was not re-scored with it. The filter's effect was
measured on the validation month only:

| Validation adders (26,736) | MAP@7 | NDCG@7 |
|---|---|---|
| Unfiltered (as reported) | 0.87427 | 0.90403 |
| With the rule filter | 0.87403 | 0.90379 |

The filter lowers validation MAP@7 by 0.0002: it is worse for 7 adders and
better for 2. The 7 are customers aged 18 or over who really did add a junior
account that month, which the filter now refuses to recommend. The rule is a
business decision, not an accuracy improvement.

**Rule 3 (payroll and pension payroll in the same top 3) is not filtered.**
It happens for 349,272 customers (37.5%), but it reflects real behaviour: in
the training months 98.6% of customers who add payroll add pension payroll in
the same month, and 89.7% the other way round. Removing one of the pair would
free a slot but would lower the offline metric. It is left as an open product
decision.

### Latency

100 sequential local requests to `/recommend` for random customers, one uvicorn
worker, client on the same laptop. This measures the service, not a network.

| Version | p50 | p95 |
|---|---|---|
| Before: features in memory, no reasons, no log | 2.5 ms | 3.0 ms |
| After: Postgres features, SHAP reasons, log write | 13.8 ms | 15.4 ms |

Where the extra time goes (p50, measured in-process):

| Stage | p50 |
|---|---|
| Fetch the customer's row from Postgres | 1.8 ms |
| Score 24 products | 0.4 ms |
| SHAP reasons | 8.6 ms |
| Write the log row | 2.1 ms |

Postgres itself adds about 4 ms (fetch plus log write). Most of the increase
is the SHAP explanation, which is a new feature and not a database cost.
`latency_ms` in the log and in `/stats` covers fetch, score and reasons, not
the log write.

### Load test

The latency table above is one request at a time. The load test sends many at
once: each level runs a fixed number of virtual users, and each user sends a
request, waits for the answer, then sends the next. 2,000 requests per level
over 1,000 customers (sampled with the global seed), after 100 warm-up
requests. Latency is measured on the client, so it includes HTTP and the log
write. One uvicorn worker in Docker, client on the same 10-core laptop.

| Users at once | Requests per second | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|
| 1 | 57 | 15.9 ms | 23.8 ms | 39.4 ms | 0 |
| 10 | 199 | 45.6 ms | 68.5 ms | 93.0 ms | 0 |
| 50 | 208 | 215.4 ms | 374.2 ms | 789.8 ms | 0 |

- **The service tops out at about 200 requests per second.** Going from 10 to
  50 users adds almost no throughput (199 to 208); the extra users only wait
  longer, so p50 rises about five times, in line with the five times more users.
- **Nothing failed.** All 6,000 measured requests returned 200.
- **Where the limit is was not measured.** A likely cause is the single Python
  process (SHAP is most of each request), which more uvicorn workers would
  relieve, but that is a guess until it is profiled.
- **Limits of the test.** One run on a laptop that was also running the client,
  Postgres and the frontend, so the numbers are indicative. In a closed loop a
  slow answer also delays that user's next request, which makes the tail look
  better than it would under a fixed arrival rate.

Results are saved in `artifacts/metrics/load_test.json`. The settings are under
`load_test` in the config. Every request writes a real row to
`recommendation_log`; the rows from this run were deleted afterwards so the
Activity page still shows the demo's own requests.

```
.venv/bin/python -m bank_recsys.pipelines.load_test      # the API must be running
```

### Tests

The API tests run against a real Postgres with a tiny model and 50 customers.
They build the schema with the real migrations and need
`TEST_DATABASE_URL` (the database name must contain "test"); without it they
are skipped. GitHub Actions runs them on every push against a Postgres 16
service container, so CI runs the full suite with nothing skipped. Locally:

```
docker compose up -d db
TEST_DATABASE_URL=postgresql+psycopg://recsys:recsys_local@localhost:5433/recsys_test .venv/bin/pytest
```

Not built: authentication and deployment. Next steps for serving
would be a feature store in place of the loaded table, and caching or
precomputing the SHAP reasons.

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

![Ablation](../artifacts/plots/ablation.png)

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

- **The ranking is measured on adders only** (27,875 of 926,663 test customers,
  3%), because a customer who adds nothing has no correct answer to rank. Every
  customer still gets a top 3 from the API.
- **The model ranks which product, given an add.** It does not predict whether
  a customer adds anything, because it was trained on add rows only. Its
  outputs are ranking scores, not probabilities of buying.
- **The first-time-add gain is effectively LightGBM against popularity.** In
  that slice the re-activation rule has nothing to re-activate and falls back
  to its popularity ordering.
- **Not comparable to the Kaggle leaderboard.** The all-customers MAP@7 here
  (0.0266) is for May 2016; the leaderboard scores June 2016.
- **Old data, small catalogue, offline only.** The data is from 2015 and 2016,
  there are only 24 products, and one bank. Offline ranking quality does not
  guarantee more products sold.
- **The trained models are committed** so the frozen result can be reproduced;
  their SHA-256 hashes are recorded in `artifacts/metrics/test_metrics.json`.

## Next steps

- **A first-stage model for "will this customer add anything?"**, followed by
  this ranker for the customers it selects.
- **An online A/B test.** Offline MAP does not guarantee conversion uplift;
  only a live experiment can show that recommendations change what customers do.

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
  evaluation/stats.py      Paired bootstrap, Wilcoxon, Holm, effect sizes
  evaluation/slices.py     Add type and age bands for the descriptive slices
  evaluation/plots.py      Forest plot and ablation chart
  evaluation/reconstruct.py  Hit patterns rebuilt from saved AP and NDCG (no re-scoring)
  evaluation/metrics.py    Top-k ranking, per-customer average precision and NDCG
  pipelines/               One runnable command per stage
  api/app.py               FastAPI service: recommend, customers, feedback, stats, health
  api/db.py                Postgres tables (SQLAlchemy)
  api/explain.py           SHAP reasons in plain words
  api/rules.py             Business-rule filter applied after scoring
  api/settings.py          Settings from environment variables
migrations/                Alembic migrations
docker-compose.yml         Postgres 16, the API and the frontend, for a local demo
frontend/                  React + Vite + TypeScript app (three pages)
docs/                      Screenshots and a short GIF of the app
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
.venv/bin/python -m bank_recsys.pipelines.ablation                  # validation only
.venv/bin/python -m bank_recsys.pipelines.evaluate --split test --final   # refuses to run twice
.venv/bin/python -m bank_recsys.pipelines.run_stats                 # tests, slices, forest plot
.venv/bin/python -m bank_recsys.pipelines.report_splits             # read-only train / validation / test table
.venv/bin/python -m bank_recsys.pipelines.build_serving             # May 2016 feature table for the API
docker compose up -d --build                                        # Postgres + API (see "API and database")
.venv/bin/python -m bank_recsys.pipelines.load_test                 # optional: load test of the running API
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
