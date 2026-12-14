# Next-Best Banking Product Recommender

[![CI](https://github.com/AishwaryaBhanage/banking-product-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/AishwaryaBhanage/banking-product-recommender/actions/workflows/ci.yml)

For each bank customer, rank 24 banking products by how likely the customer is
to **add** each one next month, and test statistically which ranking method is
best. Built on the public
[Santander Product Recommendation](https://www.kaggle.com/c/santander-product-recommendation/data)
dataset (about 13M monthly customer snapshots, January 2015 to May 2016).

The full write-up, with every table, test and design decision, is in
**[docs/DETAILS.md](docs/DETAILS.md)**.

## Screenshots

**Recommend:** a customer's top 3 products with the reasons behind each score.

![Recommend page](docs/recommend.png)

**Model report:** test-month results, paired comparisons and the ablation.

![Model report page](docs/report.png)

**Activity:** request log, latency and the rule behind any hidden product.

![Activity page](docs/activity.png)

## Results

Five models were compared on a held-out month (April to May 2016). The models
and the analysis plan were frozen first, and the test month was scored once.
Results are for the 27,875 of 926,663 test customers who added a product.

| Model | Test MAP@7 |
|---|---|
| Hybrid (LightGBM + collaborative filtering scores) | 0.886 |
| **LightGBM** | **0.886** |
| Re-activation rule | 0.770 |
| Popularity | 0.637 |
| Item-item collaborative filtering | 0.581 |

- **LightGBM beats the best simple rule by 0.116 MAP@7** (95% paired bootstrap
  interval 0.112 to 0.119; Wilcoxon signed-rank with Holm correction, p < 0.001).
- **The hybrid adds nothing measurable over LightGBM** (difference 0.0001,
  interval −0.0007 to 0.0008), so the simpler model is the one served.
- **The gain is on first-time adds**: 0.769 against 0.511 for the rule. On
  re-activations the rule is already as good (0.980 against 0.977).

![Paired differences on the test month](artifacts/plots/forest.png)

These numbers describe the unfiltered model ranking. Scores rank products; they
are not probabilities of buying.

## How it works

- **Data and labels (Polars).** A label is an "add": a product not held in
  month t and held in month t+1. Features use the current month and the five
  before it.
- **Temporal split.** Train on June 2015 to February 2016, validate on March
  2016, test on April 2016. No random split, so no future information leaks
  into training.
- **Evaluation.** Per-customer MAP@7 and NDCG@7; paired bootstrap (10,000
  resamples), Wilcoxon signed-rank and Holm correction across four
  pre-registered comparisons.
- **Serving.** FastAPI reads features from Postgres, scores with the frozen
  LightGBM model (checked by SHA-256 at startup), explains each recommendation
  with SHAP, applies configurable eligibility rules, and logs every request.
  Median latency is about 14 ms for one request at a time. In a load test
  with one uvicorn worker it answers about 200 requests per second with no
  errors; p95 is 24 ms with 1 user, 69 ms with 10 and 374 ms with 50.
- **Frontend.** React, Vite and TypeScript, three pages, shown above.

## Data

Built on the Kaggle
[Santander Product Recommendation](https://www.kaggle.com/c/santander-product-recommendation/data)
dataset. Under the competition rules the data cannot be redistributed, so none
is included here: the repository holds only code, aggregate results and the
trained models. To reproduce, accept the rules on Kaggle, run
`./scripts/download_data.sh` to put `train_ver2.csv` into `data/raw/`, then run
the pipeline commands in [docs/DETAILS.md](docs/DETAILS.md#how-to-run). The
demo and the screenshots use the May 2016 feature table built locally from
that file. Code is MIT licensed (see [LICENSE](LICENSE)).

## Run the demo

Needs Docker, Python 3.12 and the Kaggle data. The full pipeline commands are
in [docs/DETAILS.md](docs/DETAILS.md#how-to-run).

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
.venv/bin/python -m bank_recsys.pipelines.build_serving      # once: May 2016 feature table
docker compose up -d --build                                  # Postgres + API + frontend
docker compose run --rm api python -m bank_recsys.pipelines.load_features_db   # once
open http://localhost:5173
```

Tests: `.venv/bin/pytest` (108 tests; the API tests need a test database, see
the details) and `npm test` in `frontend/` (9 tests).
GitHub Actions runs both, plus ruff and the frontend build, on every push.

## Stack

Python 3.12, Polars, LightGBM, SciPy, FastAPI, SQLAlchemy, Alembic,
PostgreSQL 16, React, TypeScript, Vite, Docker Compose, GitHub Actions.

## Limitations

- Most adds (63% in the test month) are re-activations of a product the
  customer held before, so a high score mostly means predicting which lapsed
  product comes back.
- One bank, 24 products, data from 2015 and 2016; nothing here was tested online.
- The validation month was reused for several decisions, so only the test-month
  numbers are a clean estimate.
- SHAP reasons explain the model's score, not what causes a customer to buy.

More in [docs/DETAILS.md](docs/DETAILS.md#limitations).
