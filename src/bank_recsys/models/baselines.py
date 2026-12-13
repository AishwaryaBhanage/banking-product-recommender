"""The two rule-based baselines: popularity and re-activation.

Both return a score matrix (customers, products); higher = recommended earlier.
"""

from collections.abc import Sequence

import numpy as np
import polars as pl

from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.labels import add_col


def mask_held(scores: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Score -inf for products already held in month t: they cannot be added."""
    return np.where(held == 1, -np.inf, scores)


def fit_popularity(train: pl.LazyFrame, product_cols: Sequence[str] = PRODUCT_COLS) -> np.ndarray:
    """Number of adds of each product in the given rows. Pass training rows only."""
    counts = train.select([pl.col(add_col(p)).sum() for p in product_cols]).collect()
    return counts.to_numpy()[0].astype(float)


def popularity_scores(popularity: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Same ranking for everyone: most-added products first, minus what they hold."""
    scores = np.broadcast_to(popularity, held.shape).astype(float)
    return mask_held(scores, held)


def reactivation_scores(
    popularity: np.ndarray, held: np.ndarray, recency: np.ndarray, window: int = 5
) -> np.ndarray:
    """Lapsed products first (most recently held first), then popularity.

    recency: (customers, products) months since the product was last held within
    the window (1 = last month), NaN if not held in the window.

    A lapsed product gets a bonus of window + 1 - recency (so 5 for last month,
    1 for five months ago). Popularity is squeezed into [0, 1), so it only orders
    products inside the same bonus tier and fills the list after lapsed products.
    """
    tie_break = popularity / (popularity.max() + 1.0)
    lapsed = ~np.isnan(recency) & (held == 0)
    bonus = np.where(lapsed, window + 1 - np.nan_to_num(recency, nan=0.0), 0.0)
    return mask_held(bonus + tie_break, held)
