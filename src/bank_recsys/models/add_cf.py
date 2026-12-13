"""Add-based collaborative filtering features: "customers who added A also added B".

One pre-registered experiment. The definitions below were fixed before training.

A "pair s" is the label pair month s -> month s+1. It ends at month s+1, which
is when its adds become visible. For a row whose month is t:

- similarity matrix   built from pairs that ENDED BEFORE t, i.e. s <= t-2.
                      Two products are similar when the same customers added both
                      (at any time in those pairs).
- recent adds         the products this customer added in pairs s = t-window .. t-1.
                      These all end by month t, so they are history, not label.
- feature for p       sum of similarity between p and the customer's recent adds,
                      plus one flag, no_recent_adds.

The row's own label is pair t. Neither the matrix nor the recent adds read it.
"""

from collections.abc import Sequence

import numpy as np
import polars as pl

from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.features import MONTH, month_number_expr
from bank_recsys.labels import add_col
from bank_recsys.models.cf import cooccurrence, cosine_similarity

NO_RECENT_ADDS = "no_recent_adds"


def add_cf_col(product: str) -> str:
    return f"add_cf_score_{product}"


def add_cf_feature_names(product_cols: Sequence[str] = PRODUCT_COLS) -> list[str]:
    return [*[add_cf_col(p) for p in product_cols], NO_RECENT_ADDS]


def add_events(
    labels: pl.LazyFrame, last_pair: int, product_cols: Sequence[str] = PRODUCT_COLS
) -> pl.DataFrame:
    """Label rows with at least one add, for pairs up to and including `last_pair`.

    `last_pair` is a month index (see features.month_number). Later pairs are
    never loaded, so validation and test labels can be kept out of memory.
    """
    adds = [add_col(p) for p in product_cols]
    return (
        labels.with_columns(month_number_expr("date").alias(MONTH))
        .filter(pl.col(MONTH) <= last_pair)
        .filter(pl.any_horizontal([pl.col(a) == 1 for a in adds]))
        .select("customer_id", MONTH, *adds)
        .collect()
    )


def _added_per_customer(
    events: pl.DataFrame, first_pair: int | None, last_pair: int, product_cols: Sequence[str]
) -> pl.DataFrame:
    """One row per customer: which products they added in pairs first_pair..last_pair."""
    in_range = pl.col(MONTH) <= last_pair
    if first_pair is not None:
        in_range = in_range & (pl.col(MONTH) >= first_pair)
    return (
        events.filter(in_range)
        .group_by("customer_id")
        .agg([pl.col(add_col(p)).max() for p in product_cols])
    )


def fit_add_similarity(
    events: pl.DataFrame, month_t: int, product_cols: Sequence[str] = PRODUCT_COLS
) -> np.ndarray:
    """Item-item cosine similarity of adds, from pairs that ended before month t."""
    added = _added_per_customer(events, None, month_t - 2, product_cols)
    return cosine_similarity(cooccurrence(added.select(pl.exclude("customer_id")).to_numpy()))


def recent_adds(
    events: pl.DataFrame,
    customer_ids: pl.Series,
    month_t: int,
    product_cols: Sequence[str] = PRODUCT_COLS,
    window: int = 5,
) -> np.ndarray:
    """(customers, products) flags: added in pairs t-window .. t-1. Pair t is not read."""
    recent = _added_per_customer(events, month_t - window, month_t - 1, product_cols)
    aligned = pl.DataFrame({"customer_id": customer_ids}).join(
        recent, on="customer_id", how="left", maintain_order="left"
    )
    return aligned.select([pl.col(add_col(p)).fill_null(0) for p in product_cols]).to_numpy()


def add_cf_features(
    events: pl.DataFrame,
    customer_ids: pl.Series,
    month_t: int,
    product_cols: Sequence[str] = PRODUCT_COLS,
    window: int = 5,
) -> np.ndarray:
    """(customers, products + 1): the add-CF score per product, then the no-recent-adds flag."""
    recent = recent_adds(events, customer_ids, month_t, product_cols, window).astype(np.float64)
    scores = recent @ fit_add_similarity(events, month_t, product_cols)
    no_recent = (recent.sum(axis=1) == 0).astype(np.float64)
    return np.hstack([scores, no_recent[:, None]]).astype(np.float32)
