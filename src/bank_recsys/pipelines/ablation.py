"""Feature-group ablation on the VALIDATION month. Descriptive only.

Run with:  python -m bank_recsys.pipelines.ablation   (after train_models)

The chosen LightGBM setting is retrained three times, each time without one
group of features. The saved model is not changed and the test month is not read.
Held products are still masked when scoring: the mask is part of how every
model is scored, not a model feature.
"""

import json
from pathlib import Path

import polars as pl

from bank_recsys.config import load_config
from bank_recsys.data.schema import FEATURE_COLS, PRODUCT_COLS
from bank_recsys.evaluation.metrics import average_precision_at_k, ndcg_at_k, top_k
from bank_recsys.evaluation.plots import interval_bar_chart
from bank_recsys.evaluation.stats import paired_bootstrap_ci
from bank_recsys.features import any_col, lag1_col
from bank_recsys.labels import add_col
from bank_recsys.models.baselines import mask_held
from bank_recsys.models.gbm import add_rows, feature_matrix, feature_names, gbm_scores, train_gbm
from bank_recsys.models.predict import load_models
from bank_recsys.split import VALIDATION

ADD_COLS = [add_col(p) for p in PRODUCT_COLS]
GROUP_LABELS = {
    "history": "History (lag-1, any-of-5-months, history_months)",
    "holdings": "Month-t holdings (24 flags)",
    "demographics": "Demographics (age, tenure, income, segment, ...)",
}


def feature_groups(window: int) -> dict[str, list[str]]:
    """The three groups. Together they cover all 80 features exactly once."""
    return {
        "history": [
            *[lag1_col(p) for p in PRODUCT_COLS],
            *[any_col(p, window) for p in PRODUCT_COLS],
            "history_months",
        ],
        "holdings": list(PRODUCT_COLS),
        "demographics": [*FEATURE_COLS, "income_missing"],
    }


def main() -> None:
    cfg = load_config()
    k = cfg["evaluation"]["top_k"]
    window = cfg["features"]["history_window"]
    gbm_cfg = cfg["models"]["gbm"]
    stats_cfg = cfg["stats"]
    chosen = json.loads(Path(cfg["models"]["summary_file"]).read_text())["chosen_params"]
    params = {**gbm_cfg["fixed_params"], **chosen}

    dataset = pl.scan_parquet(Path(cfg["features"]["dataset_dir"]) / "*.parquet")
    adders = pl.col("n_adds") > 0
    train = dataset.filter(pl.col("split").is_in(cfg["split"]["final_fit_splits"]) & adders)
    train = train.collect()
    valid = dataset.filter((pl.col("split") == VALIDATION) & adders).collect()
    x_train, x_valid = (feature_matrix(f, PRODUCT_COLS, window) for f in (train, valid))
    adds_train, adds_valid = (f.select(ADD_COLS).to_numpy() for f in (train, valid))
    held_valid = valid.select(PRODUCT_COLS).to_numpy()
    names = feature_names(PRODUCT_COLS, window)

    def metrics(scores):
        recommended = top_k(mask_held(scores, held_valid), k)
        return (
            average_precision_at_k(recommended, adds_valid, k),
            ndcg_at_k(recommended, adds_valid, k),
        )

    full = load_models(Path(cfg["models"]["dir"])).lightgbm
    full_ap, full_ndcg = metrics(gbm_scores(full, x_valid))

    def interval(difference):
        low, high = paired_bootstrap_ci(
            difference, stats_cfg["n_resamples"], cfg["seed"], stats_cfg["alpha"]
        )
        return [round(low, 5), round(high, 5)]

    results = {
        "split": VALIDATION,
        "note": "descriptive; the final model is not changed by this",
        "adders": valid.height,
        "params": params,
        "n_resamples": stats_cfg["n_resamples"],
        "seed": cfg["seed"],
        "full_model": {
            "n_features": len(names),
            f"map@{k}": round(float(full_ap.mean()), 5),
            f"ndcg@{k}": round(float(full_ndcg.mean()), 5),
        },
        "ablations": {},
    }
    for group, dropped in feature_groups(window).items():
        keep = [i for i, name in enumerate(names) if name not in dropped]
        booster = train_gbm(
            *add_rows(x_train[:, keep], adds_train),
            *add_rows(x_valid[:, keep], adds_valid),
            [names[i] for i in keep],
            n_classes=len(PRODUCT_COLS),
            params=params,
            seed=cfg["seed"],
            max_rounds=gbm_cfg["max_rounds"],
            early_stopping_rounds=gbm_cfg["early_stopping_rounds"],
        )
        ap, ndcg = metrics(gbm_scores(booster, x_valid[:, keep]))
        results["ablations"][group] = {
            "dropped_features": len(dropped),
            "remaining_features": len(keep),
            "best_iteration": booster.best_iteration,
            f"map@{k}": round(float(ap.mean()), 5),
            f"ndcg@{k}": round(float(ndcg.mean()), 5),
            f"map@{k}_drop": round(float((full_ap - ap).mean()), 5),
            f"map@{k}_drop_ci95": interval(full_ap - ap),
            f"ndcg@{k}_drop": round(float((full_ndcg - ndcg).mean()), 5),
            f"ndcg@{k}_drop_ci95": interval(full_ndcg - ndcg),
        }
        print(group, results["ablations"][group])

    Path(stats_cfg["ablation_file"]).write_text(json.dumps(results, indent=2))
    interval_bar_chart(
        [
            {
                "label": GROUP_LABELS[group].replace(" (", "\n("),
                "mean": r[f"map@{k}_drop"],
                "low": r[f"map@{k}_drop_ci95"][0],
                "high": r[f"map@{k}_drop_ci95"][1],
            }
            for group, r in results["ablations"].items()
        ],
        Path(stats_cfg["plots_dir"]) / "ablation.png",
        f"Drop in validation MAP@{k} when one feature group is removed (adders)",
        f"Full model MAP@{k} minus ablated model MAP@{k}, with 95% paired bootstrap interval",
    )
    print(json.dumps(results["full_model"], indent=2))


if __name__ == "__main__":
    main()
