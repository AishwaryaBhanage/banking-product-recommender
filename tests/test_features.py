"""Unit tests for history features, on tiny tables with two products, a and b.

Month t is June 2015 in every test, so the 5-month window is January .. May.
"""

from datetime import date

import polars as pl

from bank_recsys.features import add_history, history_features, model_feature_sources

PRODUCTS = ["a", "b"]
DEC = date(2014, 12, 28)
JAN, FEB, MAR, APR, MAY = (date(2015, m, 28) for m in range(1, 6))
JUN, JUL = date(2015, 6, 28), date(2015, 7, 28)


def make_clean(rows: list[tuple[int, date, int, int]]) -> pl.LazyFrame:
    """Rows are (customer_id, date, holds_a, holds_b)."""
    return pl.LazyFrame(
        rows,
        schema={"customer_id": pl.Int32, "date": pl.Date, "a": pl.Int8, "b": pl.Int8},
        orient="row",
    )


def history_row(rows: list[tuple[int, date, int, int]], customer_id: int = 1) -> dict:
    features = history_features(make_clean(rows), JUN, PRODUCTS, window=5).collect()
    return features.filter(pl.col("customer_id") == customer_id).row(0, named=True)


def test_lag_and_window_features_for_a_full_history() -> None:
    row = history_row(
        [(1, JAN, 1, 0), (1, FEB, 0, 0), (1, MAR, 0, 0), (1, APR, 0, 0), (1, MAY, 0, 1)]
    )
    assert row["history_months"] == 5
    assert (row["held_lag1_a"], row["held_lag1_b"]) == (0, 1)
    assert (row["held_any_5m_a"], row["held_any_5m_b"]) == (1, 1)
    assert (row["recency_a"], row["recency_b"]) == (5, 1)


def test_features_never_read_month_t_or_later() -> None:
    past = [(1, m, 0, 0) for m in (JAN, FEB, MAR, APR, MAY)]
    # The customer holds both products in month t and t+1. The features must not see that.
    quiet_future = [(1, JUN, 0, 0), (1, JUL, 0, 0)]
    loud_future = [(1, JUN, 1, 1), (1, JUL, 1, 1)]

    row = history_row(past + loud_future)
    assert (row["held_lag1_a"], row["held_any_5m_a"], row["recency_a"]) == (0, 0, None)
    assert row["history_months"] == 5
    assert row == history_row(past + quiet_future)


def test_features_ignore_months_older_than_the_window() -> None:
    # Held only in December, which is month t-6: outside the 5-month window.
    row = history_row([(1, DEC, 1, 1), *[(1, m, 0, 0) for m in (JAN, FEB, MAR, APR, MAY)]])
    assert row["held_any_5m_a"] == 0
    assert row["recency_a"] is None
    assert row["history_months"] == 5


def test_missing_lag_month_gives_null_not_a_shifted_row() -> None:
    # No May row. April (t-2) shows the product held; it must not be read as "last month".
    row = history_row([(1, MAR, 0, 0), (1, APR, 1, 0)])
    assert row["held_lag1_a"] is None
    assert row["held_any_5m_a"] == 1
    assert row["recency_a"] == 2
    assert row["history_months"] == 2


def test_customer_with_no_history_gets_nulls_and_zero_history_months() -> None:
    clean = make_clean([(1, JUN, 1, 0), (2, MAY, 1, 0), (2, JUN, 1, 0)])
    labels = pl.LazyFrame(
        {"customer_id": [1, 2], "date": [JUN, JUN], "income": [None, 50000.0]},
        schema={"customer_id": pl.Int32, "date": pl.Date, "income": pl.Float64},
    )
    out = add_history(labels, clean, JUN, PRODUCTS, window=5).collect().sort("customer_id")

    new_customer = out.row(0, named=True)
    assert new_customer["history_months"] == 0
    assert new_customer["held_lag1_a"] is None
    assert new_customer["held_any_5m_a"] is None
    assert new_customer["income_missing"] == 1
    assert out.row(1, named=True)["held_lag1_a"] == 1


def test_add_history_keeps_only_month_t_label_rows() -> None:
    clean = make_clean([(1, MAY, 0, 0)])
    labels = pl.LazyFrame(
        {"customer_id": [1, 1], "date": [MAY, JUN], "income": [1.0, 1.0]},
        schema={"customer_id": pl.Int32, "date": pl.Date, "income": pl.Float64},
    )
    out = add_history(labels, clean, JUN, PRODUCTS, window=5).collect()
    assert out["date"].to_list() == [JUN]


def test_no_model_feature_is_sourced_after_month_t() -> None:
    sources = {f["source"] for f in model_feature_sources(PRODUCTS, window=5)}
    assert sources == {"month t", "month t-1", "months t-5 .. t-1"}
    names = [f["feature"] for f in model_feature_sources(PRODUCTS, window=5)]
    assert not any(n.startswith(("add_", "recency_")) or n == "label_month" for n in names)
