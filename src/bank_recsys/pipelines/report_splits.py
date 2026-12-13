"""Read-only report: the frozen LightGBM and re-activation rule on train, validation and test.

Run with:  python -m bank_recsys.pipelines.report_splits

Nothing is trained or chosen here and no test result file is rewritten. Adders
are re-ranked with the frozen models to get Hit@1 and Hit@3, which the saved
per-customer scores do not hold; the recomputed AP@k must equal the saved one
exactly, which shows the ranking is the one already reported. "Train" is the
last training pair only, so it is an in-sample number.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import average_precision_at_k, hit_at_k, ndcg_at_k, top_k
from bank_recsys.labels import add_col
from bank_recsys.models.predict import MODEL_FILES, load_models, score_models
from bank_recsys.split import TEST, VALIDATION, split_from_config

MODELS = ["lightgbm", "reactivation"]


def main() -> None:
    cfg = load_config()
    k = cfg["evaluation"]["top_k"]
    window = cfg["features"]["history_window"]
    metrics_dir = Path(cfg["evaluation"]["metrics_dir"])
    models_dir = Path(cfg["models"]["dir"])
    split = split_from_config(cfg)
    months = {
        "train_last_pair": split.train_last,
        VALIDATION: split.validation,
        TEST: split.test,
    }

    # The models must be the frozen ones that produced the reported test results.
    frozen = json.loads((metrics_dir / "test_metrics.json").read_text())["model_sha256"]
    for name in MODEL_FILES:
        if hashlib.sha256((models_dir / name).read_bytes()).hexdigest() != frozen[name]:
            raise SystemExit(f"{name} is not the frozen model.")
    models = load_models(models_dir)

    results: dict = {"set": "adders", "k": k, "note": "train is in-sample", "splits": {}}
    for name, month in months.items():
        frame = pl.read_parquet(Path(cfg["features"]["dataset_dir"]) / f"{month:%Y-%m}.parquet")
        frame = frame.filter(pl.col("n_adds") > 0)
        actual = frame.select([add_col(p) for p in PRODUCT_COLS]).to_numpy()
        scores = score_models(frame, models, PRODUCT_COLS, window)

        saved_file = Path(cfg["evaluation"]["per_customer_dir"]) / f"{name}.parquet"
        saved = pl.read_parquet(saved_file) if saved_file.exists() else None
        results["splits"][name] = {"pair_starts": f"{month:%Y-%m}", "adders": frame.height}
        for model in MODELS:
            recommended = top_k(scores[model], k)
            ap = average_precision_at_k(recommended, actual, k)
            if saved is not None:
                expected = frame.select("customer_id").join(saved, on="customer_id", how="left")
                if not np.array_equal(ap, expected[f"ap_{model}"].to_numpy()):
                    raise SystemExit(f"{name}/{model}: AP differs from the saved scores.")
            results["splits"][name][model] = {
                f"map@{k}": round(float(ap.mean()), 4),
                f"ndcg@{k}": round(float(ndcg_at_k(recommended, actual, k).mean()), 4),
                "hit@1": round(float(hit_at_k(recommended, actual, 1).mean()), 4),
                "hit@3": round(float(hit_at_k(recommended, actual, 3).mean()), 4),
            }
        results["splits"][name]["matches_saved_scores"] = saved is not None

    (metrics_dir / "train_vs_test.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
