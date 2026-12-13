"""One pre-registered experiment: LightGBM plus add-based CF features.

Run with:  python -m bank_recsys.pipelines.experiment_add_cf   (after train_models)

Rule fixed in advance: a single attempt, the chosen LightGBM setting, no new grid,
and the validation result is final whatever it is. The validation and test labels
are never loaded: add events are read only up to the pair before the validation month.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import average_precision_at_k, ndcg_at_k, top_k
from bank_recsys.features import MONTH, month_number, month_number_expr
from bank_recsys.labels import add_col
from bank_recsys.models.add_cf import add_cf_feature_names, add_cf_features, add_events
from bank_recsys.models.baselines import mask_held
from bank_recsys.models.gbm import (
    add_rows,
    feature_matrix,
    feature_names,
    gbm_scores,
    top_importances,
    train_gbm,
)
from bank_recsys.models.predict import load_models, score_models
from bank_recsys.split import VALIDATION, split_from_config

ADD_COLS = [add_col(p) for p in PRODUCT_COLS]
NAME = "hybrid_add_cf"


def with_add_cf(frame: pl.DataFrame, events: pl.DataFrame, window: int) -> tuple[np.ndarray, float]:
    """Model features plus add-CF features, built month by month.

    Also returns the share of rows with at least one recent add.
    """
    months = frame.select(month_number_expr("date").alias(MONTH))[MONTH].to_numpy()
    extra = np.zeros((frame.height, len(PRODUCT_COLS) + 1), dtype=np.float32)
    for month_t in np.unique(months):
        rows = months == month_t
        ids = frame["customer_id"].filter(pl.Series(rows))
        extra[rows] = add_cf_features(events, ids, int(month_t), PRODUCT_COLS, window)
    features = np.hstack([feature_matrix(frame, PRODUCT_COLS, window), extra])
    return features, float(1 - extra[:, -1].mean())


def main() -> None:
    cfg = load_config()
    k = cfg["evaluation"]["top_k"]
    window = cfg["features"]["history_window"]
    gbm_cfg = cfg["models"]["gbm"]
    out = cfg["experiments"]["add_cf"]
    chosen = json.loads(Path(cfg["models"]["summary_file"]).read_text())["chosen_params"]

    validation_month = month_number(split_from_config(cfg).validation)
    events = add_events(pl.scan_parquet(cfg["labels"]["labels_file"]), validation_month - 1)

    dataset = pl.scan_parquet(Path(cfg["features"]["dataset_dir"]) / "*.parquet")
    adders = pl.col("n_adds") > 0
    train = dataset.filter(pl.col("split").is_in(cfg["split"]["final_fit_splits"]) & adders)
    train = train.collect()
    valid = dataset.filter((pl.col("split") == VALIDATION) & adders).collect()

    x_train, coverage_train = with_add_cf(train, events, window)
    x_valid, coverage_valid = with_add_cf(valid, events, window)
    adds_train, adds_valid = (f.select(ADD_COLS).to_numpy() for f in (train, valid))
    held_valid = valid.select(PRODUCT_COLS).to_numpy()
    names = [*feature_names(PRODUCT_COLS, window), *add_cf_feature_names(PRODUCT_COLS)]

    booster = train_gbm(
        *add_rows(x_train, adds_train),
        *add_rows(x_valid, adds_valid),
        names,
        n_classes=len(PRODUCT_COLS),
        params={**gbm_cfg["fixed_params"], **chosen},
        seed=cfg["seed"],
        max_rounds=gbm_cfg["max_rounds"],
        early_stopping_rounds=gbm_cfg["early_stopping_rounds"],
    )
    model_file = Path(out["model_file"])
    model_file.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(model_file, num_iteration=booster.best_iteration)

    # Score next to the saved LightGBM and holdings-CF hybrid, on the same customers.
    scores = score_models(valid, load_models(Path(cfg["models"]["dir"])), PRODUCT_COLS, window)
    scores = {name: scores[name] for name in ("lightgbm", "hybrid")}
    scores[NAME] = mask_held(gbm_scores(booster, x_valid), held_valid)
    per_customer: dict[str, object] = {"customer_id": valid["customer_id"]}
    metrics = {}
    for name, matrix in scores.items():
        recommended = top_k(matrix, k)
        per_customer[f"ap_{name}"] = average_precision_at_k(recommended, adds_valid, k)
        per_customer[f"ndcg_{name}"] = ndcg_at_k(recommended, adds_valid, k)
        metrics[name] = {
            f"map@{k}_adders": round(float(per_customer[f"ap_{name}"].mean()), 5),
            f"ndcg@{k}_adders": round(float(per_customer[f"ndcg_{name}"].mean()), 5),
        }

    def versus(other: str) -> dict[str, float | int]:
        difference = per_customer[f"ap_{NAME}"] - per_customer[f"ap_{other}"]
        return {
            f"mean_map@{k}_difference": round(float(difference.mean()), 5),
            "customers_better": int((difference > 1e-12).sum()),
            "customers_worse": int((difference < -1e-12).sum()),
            "customers_same": int((np.abs(difference) <= 1e-12).sum()),
        }

    gain = booster.feature_importance(importance_type="gain")
    results = {
        "rule": "single pre-registered attempt; the validation result is final",
        "split": VALIDATION,
        "adders": valid.height,
        "params": {**gbm_cfg["fixed_params"], **chosen},
        "best_iteration": booster.best_iteration,
        "share_of_adders_with_a_recent_add": {
            "train": round(coverage_train, 4),
            "validation": round(coverage_valid, 4),
        },
        "add_cf_gain_share": round(float(gain[-len(PRODUCT_COLS) - 1 :].sum() / gain.sum()), 4),
        "top_10_features_by_gain": top_importances(booster, 10),
        "models": metrics,
        f"{NAME}_vs_lightgbm": versus("lightgbm"),
        f"{NAME}_vs_hybrid": versus("hybrid"),
    }
    metrics_file = Path(out["metrics_file"])
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(results, indent=2))
    per_customer_file = Path(cfg["evaluation"]["per_customer_dir"]) / "validation_add_cf.parquet"
    pl.DataFrame(per_customer).write_parquet(per_customer_file)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
