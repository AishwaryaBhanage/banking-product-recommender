"""Stage 4: fit popularity, CF similarity, LightGBM and the hybrid on the training months.

Run with:  python -m bank_recsys.pipelines.train_models

The validation month is used for early stopping and to choose one LightGBM
setting from a small grid. The test month is never read here.
"""

import json
from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.evaluation.metrics import average_precision_at_k, top_k
from bank_recsys.labels import add_col
from bank_recsys.models.baselines import fit_popularity, mask_held
from bank_recsys.models.cf import fit_similarity
from bank_recsys.models.gbm import (
    add_rows,
    feature_matrix,
    feature_names,
    gbm_scores,
    hybrid_feature_names,
    top_importances,
    train_gbm,
)
from bank_recsys.models.predict import Models, hybrid_matrix, save_models
from bank_recsys.split import VALIDATION

ADD_COLS = [add_col(p) for p in PRODUCT_COLS]


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    k = cfg["evaluation"]["top_k"]
    window = cfg["features"]["history_window"]
    fit_splits = cfg["split"]["final_fit_splits"]
    gbm_cfg = cfg["models"]["gbm"]
    grid = gbm_cfg["grid"]
    if len(grid) > 6:
        raise ValueError("The LightGBM grid is capped at 6 settings.")

    dataset = pl.scan_parquet(Path(cfg["features"]["dataset_dir"]) / "*.parquet")
    fit_rows = dataset.filter(pl.col("split").is_in(fit_splits))

    popularity = fit_popularity(fit_rows)
    similarity = fit_similarity(dataset, fit_splits)

    # LightGBM learns from customers who added something. Everyone else has no target.
    train = fit_rows.filter(pl.col("n_adds") > 0).collect()
    valid = dataset.filter((pl.col("split") == VALIDATION) & (pl.col("n_adds") > 0)).collect()
    held_train, held_valid = (f.select(PRODUCT_COLS).to_numpy() for f in (train, valid))
    adds_train, adds_valid = (f.select(ADD_COLS).to_numpy() for f in (train, valid))
    x_train, x_valid = (feature_matrix(f, PRODUCT_COLS, window) for f in (train, valid))

    def fit(features_train, features_valid, names, params):
        """Train one model and return it with its validation MAP@k on adders."""
        rows_train, target_train = add_rows(features_train, adds_train)
        rows_valid, target_valid = add_rows(features_valid, adds_valid)
        booster = train_gbm(
            rows_train,
            target_train,
            rows_valid,
            target_valid,
            names,
            n_classes=len(PRODUCT_COLS),
            params={**gbm_cfg["fixed_params"], **params},
            seed=seed,
            max_rounds=gbm_cfg["max_rounds"],
            early_stopping_rounds=gbm_cfg["early_stopping_rounds"],
        )
        scores = mask_held(gbm_scores(booster, features_valid), held_valid)
        map_at_k = float(average_precision_at_k(top_k(scores, k), adds_valid, k).mean())
        return booster, map_at_k

    grid_results = []
    best = None
    for params in grid:
        booster, map_at_k = fit(x_train, x_valid, feature_names(PRODUCT_COLS, window), params)
        result = {
            "params": params,
            "best_iteration": booster.best_iteration,
            "validation_logloss": round(float(booster.best_score["valid_0"]["multi_logloss"]), 5),
            f"validation_map@{k}_adders": round(map_at_k, 4),
        }
        grid_results.append(result)
        print(result)
        if best is None or map_at_k > best[1]:
            best = (booster, map_at_k, params)
    lightgbm_model, _, best_params = best

    # The hybrid is the same model with the same setting; only the 24 CF columns are new.
    hybrid_model, hybrid_map = fit(
        hybrid_matrix(x_train, held_train, similarity),
        hybrid_matrix(x_valid, held_valid, similarity),
        hybrid_feature_names(PRODUCT_COLS, window),
        best_params,
    )

    models_dir = Path(cfg["models"]["dir"])
    save_models(Models(popularity, similarity, lightgbm_model, hybrid_model), models_dir)

    summary = {
        "fit_splits": fit_splits,
        "seed": seed,
        "training_add_rows": int(adds_train.sum()),
        "validation_add_rows": int(adds_valid.sum()),
        "fixed_params": gbm_cfg["fixed_params"],
        "grid": grid_results,
        "chosen_params": best_params,
        "lightgbm": {
            "n_features": len(feature_names(PRODUCT_COLS, window)),
            "best_iteration": lightgbm_model.best_iteration,
            "top_10_features_by_gain": top_importances(lightgbm_model, 10),
        },
        "hybrid": {
            "n_features": len(hybrid_feature_names(PRODUCT_COLS, window)),
            "best_iteration": hybrid_model.best_iteration,
            f"validation_map@{k}_adders": round(hybrid_map, 4),
            "top_10_features_by_gain": top_importances(hybrid_model, 10),
        },
    }
    summary_file = Path(cfg["models"]["summary_file"])
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k_: v for k_, v in summary.items() if k_ != "grid"}, indent=2))


if __name__ == "__main__":
    main()
