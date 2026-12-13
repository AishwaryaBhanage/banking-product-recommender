"""Score the popularity and re-activation baselines on the validation month.

Run with:  python -m bank_recsys.pipelines.evaluate_baselines
"""

import json
from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import average_precision_at_k, top_k
from bank_recsys.features import recency_col
from bank_recsys.labels import add_col
from bank_recsys.models.baselines import fit_popularity, popularity_scores, reactivation_scores
from bank_recsys.split import TRAIN, VALIDATION


def main() -> None:
    cfg = load_config()
    k = cfg["evaluation"]["top_k"]
    window = cfg["features"]["history_window"]
    out_file = Path(cfg["evaluation"]["baselines_file"])
    dataset = pl.scan_parquet(Path(cfg["features"]["dataset_dir"]) / "*.parquet")

    # Popularity is learned from training months only.
    popularity = fit_popularity(dataset.filter(pl.col("split") == TRAIN))

    validation = dataset.filter(pl.col("split") == VALIDATION).collect()
    held = validation.select(PRODUCT_COLS).to_numpy()
    actual = validation.select([add_col(p) for p in PRODUCT_COLS]).to_numpy()
    recency = validation.select([recency_col(p) for p in PRODUCT_COLS]).to_numpy().astype(float)
    is_adder = actual.sum(axis=1) > 0

    scores = {
        "popularity": popularity_scores(popularity, held),
        "reactivation": reactivation_scores(popularity, held, recency, window),
    }
    results = {
        "split": VALIDATION,
        "k": k,
        "customers": int(len(actual)),
        "adders": int(is_adder.sum()),
        "models": {},
    }
    for name, score_matrix in scores.items():
        ap = average_precision_at_k(top_k(score_matrix, k), actual, k)
        results["models"][name] = {
            f"map@{k}_adders": round(float(ap[is_adder].mean()), 4),
            f"map@{k}_all_customers": round(float(ap.mean()), 4),
        }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
