"""Read-only report: the frozen LightGBM and re-activation rule on train, validation and test.

Run with:  python -m bank_recsys.pipelines.report_splits

Nothing is trained or chosen here, and the TEST MONTH IS NOT RE-SCORED: its
@3 and Hit metrics are rebuilt from the saved per-customer AP@7 and NDCG@7
(see evaluation/reconstruct.py). Validation is done the same way and also
checked against a direct re-ranking, which proves the rebuild is exact.
"Train" is the last training pair only; it has no saved scores, so it is ranked
with the frozen models. It is an in-sample number.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import average_precision_at_k, hit_at_k, ndcg_at_k, top_k
from bank_recsys.evaluation.reconstruct import hits_from_scores, metrics_from_hits
from bank_recsys.labels import add_col
from bank_recsys.models.predict import MODEL_FILES, load_models, score_models
from bank_recsys.split import TEST, VALIDATION, split_from_config

MODELS = ["lightgbm", "reactivation"]
TRAIN_LAST = "train_last_pair"


def summarise(hits: np.ndarray, n_adds: np.ndarray, k: int) -> dict[str, float]:
    at_k, at_3, at_1 = (metrics_from_hits(hits, n_adds, cut) for cut in (k, 3, 1))
    values = {
        f"map@{k}": at_k["ap"],
        f"ndcg@{k}": at_k["ndcg"],
        "map@3": at_3["ap"],
        "ndcg@3": at_3["ndcg"],
        "hit@1": at_1["hit"],
        "hit@3": at_3["hit"],
    }
    return {name: round(float(v.mean()), 4) for name, v in values.items()}


def main() -> None:
    cfg = load_config()
    k = cfg["evaluation"]["top_k"]
    window = cfg["features"]["history_window"]
    metrics_dir = Path(cfg["evaluation"]["metrics_dir"])
    models_dir = Path(cfg["models"]["dir"])
    split = split_from_config(cfg)
    months = {TRAIN_LAST: split.train_last, VALIDATION: split.validation, TEST: split.test}

    # The models must be the frozen ones that produced the reported test results.
    frozen = json.loads((metrics_dir / "test_metrics.json").read_text())["model_sha256"]
    for name in MODEL_FILES:
        if hashlib.sha256((models_dir / name).read_bytes()).hexdigest() != frozen[name]:
            raise SystemExit(f"{name} is not the frozen model.")
    models = load_models(models_dir)

    results: dict = {
        "set": "adders",
        "note": "@3 and Hit metrics were added after the freeze; descriptive, not pre-registered",
        "splits": {},
    }
    for name, month in months.items():
        month_file = Path(cfg["features"]["dataset_dir"]) / f"{month:%Y-%m}.parquet"
        adders = pl.scan_parquet(month_file).filter(pl.col("n_adds") > 0)
        entry: dict = {"pair_starts": f"{month:%Y-%m}"}

        ranked = {}
        if name != TEST:  # the test month is never ranked again
            frame = adders.collect()
            actual = frame.select([add_col(p) for p in PRODUCT_COLS]).to_numpy()
            n_adds = frame["n_adds"].to_numpy()
            scores = score_models(frame, models, PRODUCT_COLS, window)
            ranked = {m: top_k(scores[m], k) for m in MODELS}

        if name == TRAIN_LAST:
            entry["source"] = "ranked with the frozen models (in-sample)"
            for model in MODELS:
                hits = np.take_along_axis(actual, np.maximum(ranked[model], 0), axis=1)
                hits = hits * (ranked[model] >= 0)
                entry[model] = summarise(hits, n_adds, k)
        else:
            entry["source"] = "rebuilt from saved per-customer AP and NDCG"
            saved = pl.read_parquet(Path(cfg["evaluation"]["per_customer_dir"]) / f"{name}.parquet")
            saved = saved.filter(pl.col("is_adder")).join(
                adders.select("customer_id", "n_adds").collect(), on="customer_id", how="left"
            )
            saved_adds = saved["n_adds"].to_numpy()
            for model in MODELS:
                hits = hits_from_scores(
                    saved[f"ap_{model}"].to_numpy(),
                    saved[f"ndcg_{model}"].to_numpy(),
                    saved_adds,
                    k,
                )
                entry[model] = summarise(hits, saved_adds, k)
                if ranked:  # validation: the rebuild must equal a direct re-ranking
                    direct = {
                        "map@3": average_precision_at_k(ranked[model], actual, 3),
                        "ndcg@3": ndcg_at_k(ranked[model], actual, 3),
                        "hit@1": hit_at_k(ranked[model], actual, 1),
                        "hit@3": hit_at_k(ranked[model], actual, 3),
                    }
                    for metric, values in direct.items():
                        if round(float(values.mean()), 4) != entry[model][metric]:
                            raise SystemExit(f"{name}/{model}/{metric}: rebuild differs.")
            entry["rebuild_checked_against_direct_ranking"] = bool(ranked)
        entry["adders"] = int(adders.select(pl.len()).collect().item())
        results["splits"][name] = entry

    (metrics_dir / "train_vs_test.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
