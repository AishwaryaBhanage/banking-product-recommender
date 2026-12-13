"""Read the raw Santander CSV and turn it into a clean, typed table.

Design choices (each one is deliberate):
- Every column is read as text and cast explicitly. A bad value then becomes a
  null we can count, instead of a crash or a silently wrong inferred type.
- Missing values stay null, for features AND product flags. Nothing is imputed
  here: a fill statistic computed over all months would leak future data into
  training, and filling an unknown product flag with 0 would turn "unknown in
  month t, held in month t+1" into an add that never happened. The label step
  leaves unknown flags out instead.
- Everything is lazy, so the 13M-row file is streamed rather than loaded whole.
"""

from pathlib import Path

import polars as pl

from bank_recsys.data.schema import PRODUCT_COLS, RAW_COLS, RENAME


def scan_raw(path: Path) -> pl.LazyFrame:
    """Lazily read the raw CSV with every kept column as text."""
    return pl.scan_csv(path, infer_schema=False).select(RAW_COLS)


def _number(col: str, dtype: type[pl.DataType]) -> pl.Expr:
    """Parse a padded text column such as ' 35' or '     NA' into a number (or null)."""
    return pl.col(col).str.strip_chars().cast(pl.Float64, strict=False).cast(dtype, strict=False)


def clean(raw: pl.LazyFrame, age_max: int = 110) -> pl.LazyFrame:
    """Rename, cast and standardise missing values. One row per customer per month."""
    typed = raw.rename(RENAME).select(
        pl.col("date").str.strip_chars().str.to_date("%Y-%m-%d", strict=False),
        _number("customer_id", pl.Int32),
        _number("age", pl.Int16),
        _number("tenure_months", pl.Int32),
        _number("income", pl.Float64),
        pl.col("segment").str.strip_chars(),
        _number("is_active", pl.Int8),
        _number("joined_recently", pl.Int8),
        *[_number(p, pl.Int8) for p in PRODUCT_COLS],
    )
    return typed.filter(
        pl.col("date").is_not_null() & pl.col("customer_id").is_not_null()
    ).with_columns(
        # Out-of-range values are data errors or sentinels (tenure uses -999999).
        pl.when(pl.col("age").is_between(0, age_max)).then(pl.col("age")),
        pl.when(pl.col("tenure_months") >= 0).then(pl.col("tenure_months")),
        pl.when(pl.col("income") > 0).then(pl.col("income")),
        pl.when(pl.col("segment") != "").then(pl.col("segment")),
    )


def sample_customers(df: pl.LazyFrame, fraction: float, seed: int) -> pl.LazyFrame:
    """Keep ALL monthly rows of a random share of customers.

    Sampling customers (not rows) keeps each customer's month-to-month history
    intact, which the label step needs to compare month t with month t+1.
    """
    ids = df.select("customer_id").unique().sort("customer_id").collect()
    kept = ids.sample(fraction=fraction, seed=seed)
    return df.join(kept.lazy(), on="customer_id", how="semi")


def profile(df: pl.LazyFrame) -> dict[str, object]:
    """Summarise a clean table: size, date range, null rates and a uniqueness check."""
    stats = df.select(
        pl.len().alias("rows"),
        pl.col("customer_id").n_unique().alias("customers"),
        pl.col("date").n_unique().alias("months"),
        pl.col("date").min().cast(pl.String).alias("first_month"),
        pl.col("date").max().cast(pl.String).alias("last_month"),
        pl.struct("customer_id", "date").n_unique().alias("unique_customer_months"),
        pl.any_horizontal(pl.col(PRODUCT_COLS).is_null()).sum().alias("unknown_product_rows"),
        pl.all().exclude(PRODUCT_COLS).null_count().name.prefix("nulls_"),
    ).collect()
    row = stats.row(0, named=True)
    rows = row["rows"]
    return {
        "rows": rows,
        "customers": row["customers"],
        "months": row["months"],
        "first_month": row["first_month"],
        "last_month": row["last_month"],
        "duplicate_customer_months": rows - row["unique_customer_months"],
        "rows_with_unknown_product_flag": row["unknown_product_rows"],
        "null_rate": {
            k.removeprefix("nulls_"): round(v / rows, 4) if rows else 0.0
            for k, v in row.items()
            if k.startswith("nulls_")
        },
    }
