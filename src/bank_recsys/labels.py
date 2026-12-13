"""Build "add" labels: products a customer does not hold in month t but holds in month t+1.

Rules (each one prevents a specific mistake):
- A customer is labelled for month t only if they have a row in month t AND in
  the exact next calendar month. Matching is by calendar month, never by "the
  customer's next row", so a customer who skips a month gets no label for it.
- A customer who first appears in month t+1 gets no label row. Having no earlier
  row is not the same as holding nothing.
- Every column on a label row comes from month t, except the add_ columns.
  Nothing else from month t+1 is carried over, so no future information leaks
  into the features.
"""

from collections.abc import Sequence
from datetime import date

import polars as pl

from bank_recsys.data.schema import PRODUCT_COLS

ADD_PREFIX = "add_"
KEY = "_month"


def add_col(product: str) -> str:
    """Name of the label column for a product."""
    return f"{ADD_PREFIX}{product}"


def build_labels(clean: pl.LazyFrame, product_cols: Sequence[str] = PRODUCT_COLS) -> pl.LazyFrame:
    """Return one row per customer per month t that has a row in month t+1.

    Output columns: every column of `clean` as it was in month t, `label_month`
    (the date of the month t+1 row), and one `add_<product>` column per product
    (1 = not held in t and held in t+1, else 0).
    """
    month_t = clean.with_columns(pl.col("date").dt.month_start().alias(KEY))

    # The same table seen as "next month": its key is moved back one month so
    # that a month t+1 row lines up with the month t row of the same customer.
    month_t_plus_1 = clean.select(
        "customer_id",
        pl.col("date").dt.month_start().dt.offset_by("-1mo").alias(KEY),
        pl.col("date").alias("label_month"),
        *[pl.col(p).alias(f"_next_{p}") for p in product_cols],
    )

    # Inner join = present in both months. Customers only in t, or only in t+1, drop out.
    pairs = month_t.join(month_t_plus_1, on=["customer_id", KEY], how="inner")

    adds = [
        ((pl.col(p) == 0) & (pl.col(f"_next_{p}") == 1)).cast(pl.Int8).alias(add_col(p))
        for p in product_cols
    ]
    month_t_columns = clean.collect_schema().names()
    return pairs.select(*month_t_columns, "label_month", *adds)


def reactivation_summary(
    clean: pl.LazyFrame,
    labels: pl.LazyFrame,
    month_t: date,
    product_cols: Sequence[str] = PRODUCT_COLS,
) -> dict:
    """For one label month, count adds of a product the customer had held before month t.

    Such an add is a re-activation (the product switched off and came back), not
    a first-time purchase. Data starts in January 2015, so "never held before"
    only means "not held since then": the re-activation share is a lower bound.
    """
    held_before = (
        clean.filter(pl.col("date") < month_t)
        .group_by("customer_id")
        .agg([pl.col(p).max().alias(f"_before_{p}") for p in product_cols])
    )
    counts = (
        labels.filter(pl.col("date") == month_t)
        .join(held_before, on="customer_id", how="left")
        .select(
            *[pl.col(add_col(p)).sum().alias(f"adds_{p}") for p in product_cols],
            *[
                ((pl.col(add_col(p)) == 1) & (pl.col(f"_before_{p}") == 1)).sum().alias(f"re_{p}")
                for p in product_cols
            ],
        )
        .collect()
        .row(0, named=True)
    )
    adds = sum(counts[f"adds_{p}"] for p in product_cols)
    reactivations = sum(counts[f"re_{p}"] for p in product_cols)
    return {
        "month_t": str(month_t),
        "adds": adds,
        "reactivations": reactivations,
        "reactivation_share": round(reactivations / adds, 4) if adds else 0.0,
        "per_product": {
            p: {
                "adds": counts[f"adds_{p}"],
                "reactivations": counts[f"re_{p}"],
                "reactivation_share": round(counts[f"re_{p}"] / counts[f"adds_{p}"], 4),
            }
            for p in sorted(product_cols, key=lambda p: -counts[f"adds_{p}"])
            if counts[f"adds_{p}"] > 0
        },
    }


def summarise_labels(labels: pl.LazyFrame, product_cols: Sequence[str] = PRODUCT_COLS) -> dict:
    """Count label pairs per month, the share of pairs with no add, and adds per product."""
    add_cols = [add_col(p) for p in product_cols]
    with_total = labels.with_columns(pl.sum_horizontal(add_cols).alias("_n_adds"))

    per_month = (
        with_total.group_by("date", "label_month")
        .agg(
            pl.len().alias("pairs"),
            (pl.col("_n_adds") == 0).sum().alias("pairs_with_no_add"),
            pl.col("_n_adds").sum().alias("adds"),
            *[pl.col(c).sum() for c in add_cols],
        )
        .sort("date")
        .collect()
    )
    pairs = per_month["pairs"].sum()
    no_add = per_month["pairs_with_no_add"].sum()
    return {
        "pairs": pairs,
        "adds": per_month["adds"].sum(),
        "share_pairs_with_no_add": round(no_add / pairs, 4) if pairs else 0.0,
        "per_month": [
            {
                "month_t": str(row["date"]),
                "label_month": str(row["label_month"]),
                "pairs": row["pairs"],
                "share_with_no_add": round(row["pairs_with_no_add"] / row["pairs"], 4),
                "adds": row["adds"],
                "adds_per_product": dict(
                    sorted(
                        ((p, row[add_col(p)]) for p in product_cols),
                        key=lambda item: -item[1],
                    )
                ),
            }
            for row in per_month.iter_rows(named=True)
        ],
    }
