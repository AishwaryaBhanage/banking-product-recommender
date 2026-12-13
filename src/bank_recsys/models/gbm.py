"""One multiclass LightGBM: given a customer who adds a product, which product is it?

Training data is one row per (customer, added product). The model therefore
outputs "which product, given that an add happens". These are ranking scores,
not probabilities that the customer adds anything.
"""

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.features import model_feature_sources
from bank_recsys.models.cf import cf_col

# Fixed mapping, so the encoding never depends on which rows happen to be loaded.
SEGMENT_CODES = {"01 - TOP": 0, "02 - PARTICULARES": 1, "03 - UNIVERSITARIO": 2}


def feature_names(product_cols: Sequence[str] = PRODUCT_COLS, window: int = 5) -> list[str]:
    """The model features, in the fixed column order used for training and prediction."""
    return [f["feature"] for f in model_feature_sources(product_cols, window)]


def hybrid_feature_names(product_cols: Sequence[str] = PRODUCT_COLS, window: int = 5) -> list[str]:
    return [*feature_names(product_cols, window), *[cf_col(p) for p in product_cols]]


def feature_matrix(
    frame: pl.DataFrame, product_cols: Sequence[str] = PRODUCT_COLS, window: int = 5
) -> np.ndarray:
    """(rows, features) float matrix. Missing values become NaN, which LightGBM handles."""
    columns = [
        pl.col(name).replace_strict(SEGMENT_CODES, default=None, return_dtype=pl.Float32)
        if name == "segment"
        else pl.col(name).cast(pl.Float32)
        for name in feature_names(product_cols, window)
    ]
    return frame.select(columns).to_numpy()


def add_rows(features: np.ndarray, adds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One training row per (customer, added product).

    A customer who adds two products appears twice with the same features and
    two different targets. Customers who add nothing contribute no rows.
    """
    row_index, product_index = np.nonzero(adds)
    return features[row_index], product_index


def train_gbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    names: list[str],
    n_classes: int,
    params: dict[str, Any],
    seed: int,
    max_rounds: int,
    early_stopping_rounds: int,
) -> lgb.Booster:
    """Train until the validation log-loss stops improving."""
    full_params = {
        "objective": "multiclass",
        "num_class": n_classes,
        "metric": "multi_logloss",
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
        **params,
    }
    categorical = [name for name in ("segment",) if name in names]  # absent in some ablations
    train_set = lgb.Dataset(
        x_train, label=y_train, feature_name=names, categorical_feature=categorical
    )
    valid_set = lgb.Dataset(x_valid, label=y_valid, reference=train_set)
    return lgb.train(
        full_params,
        train_set,
        num_boost_round=max_rounds,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )


def gbm_scores(booster: lgb.Booster, features: np.ndarray) -> np.ndarray:
    """(rows, products) class scores from the best iteration found by early stopping."""
    return booster.predict(features, num_iteration=booster.best_iteration)


def top_importances(booster: lgb.Booster, n: int = 10) -> list[dict[str, Any]]:
    """The n features that reduced the loss most (LightGBM 'gain'), as shares of the total."""
    gain = booster.feature_importance(importance_type="gain")
    total = gain.sum()
    order = np.argsort(-gain)[:n]
    names = booster.feature_name()
    return [{"feature": names[i], "gain_share": round(float(gain[i] / total), 4)} for i in order]
