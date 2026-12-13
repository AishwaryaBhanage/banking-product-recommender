"""Score all five models through one code path, so they are compared like for like.

Every model returns a (customers, products) matrix in which products the
customer already holds in month t are -inf.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.features import recency_col
from bank_recsys.models.baselines import mask_held, popularity_scores, reactivation_scores
from bank_recsys.models.cf import cf_scores
from bank_recsys.models.gbm import feature_matrix, gbm_scores

MODEL_NAMES = ["popularity", "reactivation", "cf", "lightgbm", "hybrid"]
# The four saved files behind the five models (re-activation reuses the popularity counts).
MODEL_FILES = ["popularity.npy", "cf_similarity.npy", "lightgbm.txt", "hybrid.txt"]


@dataclass
class Models:
    popularity: np.ndarray  # (products,) add counts in the training months
    similarity: np.ndarray  # (products, products) item-item cosine similarity
    lightgbm: lgb.Booster
    hybrid: lgb.Booster


def save_models(models: Models, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "popularity.npy", models.popularity)
    np.save(directory / "cf_similarity.npy", models.similarity)
    models.lightgbm.save_model(
        directory / "lightgbm.txt", num_iteration=models.lightgbm.best_iteration
    )
    models.hybrid.save_model(directory / "hybrid.txt", num_iteration=models.hybrid.best_iteration)


def load_models(directory: Path) -> Models:
    return Models(
        popularity=np.load(directory / "popularity.npy"),
        similarity=np.load(directory / "cf_similarity.npy"),
        lightgbm=lgb.Booster(model_file=directory / "lightgbm.txt"),
        hybrid=lgb.Booster(model_file=directory / "hybrid.txt"),
    )


def hybrid_matrix(features: np.ndarray, held: np.ndarray, similarity: np.ndarray) -> np.ndarray:
    """The model features plus one CF score per product, computed from month-t holdings."""
    return np.hstack([features, cf_scores(held, similarity).astype(np.float32)])


def score_models(
    frame: pl.DataFrame,
    models: Models,
    product_cols: Sequence[str] = PRODUCT_COLS,
    window: int = 5,
) -> dict[str, np.ndarray]:
    """Masked score matrix for each of the five models on the given rows."""
    held = frame.select(product_cols).to_numpy()
    recency = frame.select([recency_col(p) for p in product_cols]).to_numpy().astype(float)
    features = feature_matrix(frame, product_cols, window)
    return {
        "popularity": popularity_scores(models.popularity, held),
        "reactivation": reactivation_scores(models.popularity, held, recency, window),
        "cf": mask_held(cf_scores(held, models.similarity), held),
        "lightgbm": mask_held(gbm_scores(models.lightgbm, features), held),
        "hybrid": mask_held(
            gbm_scores(models.hybrid, hybrid_matrix(features, held, models.similarity)), held
        ),
    }
