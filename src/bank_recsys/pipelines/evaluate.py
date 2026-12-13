"""Score all five saved models on one split with the same metric code.

Run with:  python -m bank_recsys.pipelines.evaluate                (validation)
           python -m bank_recsys.pipelines.evaluate --split test --final

The test month is scored only when --final is given, so it cannot happen by accident,
and only once: the run refuses to overwrite existing test results.
"""

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import average_precision_at_k, ndcg_at_k, top_k
from bank_recsys.evaluation.slices import add_type
from bank_recsys.features import any_col
from bank_recsys.labels import add_col
from bank_recsys.models.predict import MODEL_FILES, MODEL_NAMES, load_models, score_models
from bank_recsys.split import TEST, VALIDATION


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=[VALIDATION, TEST], default=VALIDATION)
    parser.add_argument("--final", action="store_true", help="required to score the test month")
    args = parser.parse_args()
    if args.split == TEST and not args.final:
        raise SystemExit("Refusing to score the test month without --final.")

    cfg = load_config()
    metrics_file = Path(cfg["evaluation"]["metrics_dir"]) / f"{args.split}_metrics.json"
    if args.split == TEST and metrics_file.exists():
        raise SystemExit(f"The test month is scored once. {metrics_file} already exists.")
    k = cfg["evaluation"]["top_k"]
    window = cfg["features"]["history_window"]
    dataset = pl.scan_parquet(Path(cfg["features"]["dataset_dir"]) / "*.parquet")
    frame = dataset.filter(pl.col("split") == args.split).collect()
    actual = frame.select([add_col(p) for p in PRODUCT_COLS]).to_numpy()
    is_adder = actual.sum(axis=1) > 0

    models_dir = Path(cfg["models"]["dir"])
    models = load_models(models_dir)
    scores = score_models(frame, models, PRODUCT_COLS, window)

    results = {
        "split": args.split,
        "k": k,
        "customers": int(len(actual)),
        "adders": int(is_adder.sum()),
        "model_sha256": {
            name: hashlib.sha256((models_dir / name).read_bytes()).hexdigest()
            for name in MODEL_FILES
        },
        "models": {},
    }
    # Slice columns are customer facts from month t, used only to group the results.
    held_in_window = frame.select([any_col(p, window) for p in PRODUCT_COLS]).to_numpy()
    per_customer = {
        "customer_id": frame["customer_id"],
        "is_adder": is_adder,
        "add_type": add_type(actual, held_in_window),
        "joined_recently": frame["joined_recently"],
        "age": frame["age"],
    }
    for name in MODEL_NAMES:
        recommended = top_k(scores[name], k)
        ap = average_precision_at_k(recommended, actual, k)
        ndcg = ndcg_at_k(recommended, actual, k)
        results["models"][name] = {
            f"map@{k}_adders": round(float(ap[is_adder].mean()), 4),
            f"ndcg@{k}_adders": round(float(ndcg[is_adder].mean()), 4),
            f"map@{k}_all_customers": round(float(ap.mean()), 4),
            f"ndcg@{k}_all_customers": round(float(ndcg.mean()), 4),
        }
        per_customer[f"ap_{name}"] = ap
        per_customer[f"ndcg_{name}"] = ndcg

    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(results, indent=2))

    # Per-customer scores feed the paired statistical tests.
    per_customer_file = Path(cfg["evaluation"]["per_customer_dir"]) / f"{args.split}.parquet"
    per_customer_file.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(per_customer).write_parquet(per_customer_file)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
