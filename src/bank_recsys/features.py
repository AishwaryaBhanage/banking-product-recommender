"""History features: what a customer held in the months BEFORE month t.

For every product p and a fixed window of N months (N = 5 by default):
- held_lag1_<p>      held in month t-1
- held_any_Nm_<p>    held in at least one of the months t-N .. t-1
- recency_<p>        how many months ago it was last held (1 = last month);
                     used by the re-activation baseline only, not by the model
plus history_months, the number of months in the window the customer has a row for.

Rules:
- Only rows with a month strictly before t are read. Month t and later never are.
- Months are matched by calendar month. If a customer has no row for a month,
  that month contributes nothing: the value is null, never the next-oldest row.
"""

from collections.abc import Sequence
from datetime import date

import polars as pl

from bank_recsys.data.schema import FEATURE_COLS, PRODUCT_COLS

MONTH = "_month_index"


def month_number(d: date) -> int:
    """Months since year 0, so consecutive calendar months differ by exactly 1."""
    return d.year * 12 + d.month


def month_number_expr(col: str = "date") -> pl.Expr:
    return pl.col(col).dt.year().cast(pl.Int32) * 12 + pl.col(col).dt.month().cast(pl.Int32)


def lag1_col(product: str) -> str:
    return f"held_lag1_{product}"


def any_col(product: str, window: int) -> str:
    return f"held_any_{window}m_{product}"


def recency_col(product: str) -> str:
    return f"recency_{product}"


def history_features(
    clean: pl.LazyFrame,
    month_t: date,
    product_cols: Sequence[str] = PRODUCT_COLS,
    window: int = 5,
) -> pl.LazyFrame:
    """One row per customer seen in months t-window .. t-1, with their history features."""
    t = month_number(month_t)
    past = clean.with_columns(month_number_expr().alias(MONTH)).filter(
        pl.col(MONTH).is_between(t - window, t - 1)  # strictly before month t
    )
    return past.group_by("customer_id").agg(
        pl.len().cast(pl.Int8).alias("history_months"),
        # Value from the month t-1 row. No such row -> empty -> null.
        *[
            pl.col(p).filter(pl.col(MONTH) == t - 1).first().alias(lag1_col(p))
            for p in product_cols
        ],
        *[pl.col(p).max().alias(any_col(p, window)) for p in product_cols],
        # Months since the product was last held. Never held in the window -> null.
        *[
            (pl.lit(t) - pl.col(MONTH).filter(pl.col(p) == 1).max())
            .cast(pl.Int8)
            .alias(recency_col(p))
            for p in product_cols
        ],
    )


def add_history(
    labels: pl.LazyFrame,
    clean: pl.LazyFrame,
    month_t: date,
    product_cols: Sequence[str] = PRODUCT_COLS,
    window: int = 5,
) -> pl.LazyFrame:
    """Label rows of month t with history features attached.

    Customers with no row anywhere in the window keep null history values and
    get history_months = 0.
    """
    rows = labels.filter(month_number_expr() == month_number(month_t))
    history = history_features(clean, month_t, product_cols, window)
    return rows.join(history, on="customer_id", how="left").with_columns(
        pl.col("history_months").fill_null(0),
        pl.col("income").is_null().cast(pl.Int8).alias("income_missing"),
    )


def model_feature_sources(
    product_cols: Sequence[str] = PRODUCT_COLS, window: int = 5
) -> list[dict[str, str]]:
    """Every model feature with the month(s) it is read from. No entry reads past month t."""
    in_window = f"months t-{window} .. t-1"
    return [
        *[{"feature": f, "source": "month t"} for f in FEATURE_COLS],
        {"feature": "income_missing", "source": "month t"},
        *[{"feature": p, "source": "month t"} for p in product_cols],
        *[{"feature": lag1_col(p), "source": "month t-1"} for p in product_cols],
        *[{"feature": any_col(p, window), "source": in_window} for p in product_cols],
        {"feature": "history_months", "source": in_window},
    ]
