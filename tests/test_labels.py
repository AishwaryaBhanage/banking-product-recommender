"""Unit tests for label construction, on tiny hand-made tables with two products, a and b."""

from datetime import date

import polars as pl

from bank_recsys.labels import build_labels, reactivation_summary, summarise_labels

PRODUCTS = ["a", "b"]
JAN, FEB, MAR = date(2015, 1, 28), date(2015, 2, 28), date(2015, 3, 28)


def make_clean(rows: list[tuple[int, date, int, int, int]]) -> pl.LazyFrame:
    """Rows are (customer_id, date, age, holds_a, holds_b)."""
    return pl.LazyFrame(
        rows,
        schema={
            "customer_id": pl.Int32,
            "date": pl.Date,
            "age": pl.Int16,
            "a": pl.Int8,
            "b": pl.Int8,
        },
        orient="row",
    )


def labels_for(rows: list[tuple[int, date, int, int, int]]) -> pl.DataFrame:
    return build_labels(make_clean(rows), PRODUCTS).collect().sort("customer_id", "date")


def test_new_product_in_next_month_is_exactly_one_add() -> None:
    # Holds a in January, holds a and b in February -> one add: b.
    labels = labels_for([(1, JAN, 30, 1, 0), (1, FEB, 30, 1, 1)])
    assert labels.height == 1
    assert labels["add_a"][0] == 0  # already held, so not an add
    assert labels["add_b"][0] == 1
    assert labels["date"][0] == JAN
    assert labels["label_month"][0] == FEB


def test_dropped_product_is_not_an_add() -> None:
    # Holds a and b in January, only a in February -> zero adds.
    labels = labels_for([(1, JAN, 30, 1, 1), (1, FEB, 30, 1, 0)])
    assert labels.height == 1
    assert labels.select("add_a", "add_b").row(0) == (0, 0)


def test_customer_first_seen_in_next_month_gets_no_label_row() -> None:
    # Customer 2 arrives in February holding both products. That is not two adds.
    labels = labels_for([(1, JAN, 30, 1, 0), (1, FEB, 30, 1, 0), (2, FEB, 40, 1, 1)])
    assert labels["customer_id"].to_list() == [1]


def test_customer_who_skips_a_month_gets_no_label_for_it() -> None:
    # Present in January and March, absent in February: January has no next month.
    labels = labels_for([(1, JAN, 30, 0, 0), (1, MAR, 30, 1, 1)])
    assert labels.height == 0


def test_months_are_matched_by_calendar_month_not_by_day() -> None:
    labels = labels_for([(1, date(2015, 1, 31), 30, 0, 0), (1, date(2015, 2, 27), 30, 1, 0)])
    assert labels.height == 1
    assert labels["add_a"][0] == 1


def test_label_row_carries_only_month_t_values() -> None:
    # Age and holdings change in February; the label row must show January's values.
    labels = labels_for([(1, JAN, 30, 1, 0), (1, FEB, 31, 1, 1)])
    row = labels.row(0, named=True)
    assert row["age"] == 30
    assert (row["a"], row["b"]) == (1, 0)
    assert labels.columns == [
        "customer_id",
        "date",
        "age",
        "a",
        "b",
        "label_month",
        "add_a",
        "add_b",
    ]


def test_each_consecutive_pair_gets_its_own_label_row() -> None:
    labels = labels_for([(1, JAN, 30, 0, 0), (1, FEB, 30, 1, 0), (1, MAR, 30, 1, 1)])
    assert labels["date"].to_list() == [JAN, FEB]
    assert labels["add_a"].to_list() == [1, 0]
    assert labels["add_b"].to_list() == [0, 1]


def test_summary_counts_pairs_adds_and_zero_add_share() -> None:
    rows = [
        (1, JAN, 30, 1, 0),
        (1, FEB, 30, 1, 1),  # customer 1: one add (b)
        (2, JAN, 40, 1, 1),
        (2, FEB, 40, 1, 1),  # customer 2: no add
    ]
    summary = summarise_labels(build_labels(make_clean(rows), PRODUCTS), PRODUCTS)
    assert summary["pairs"] == 2
    assert summary["adds"] == 1
    assert summary["share_pairs_with_no_add"] == 0.5
    assert summary["per_month"][0]["adds_per_product"] == {"b": 1, "a": 0}


def test_reactivation_counts_adds_of_products_held_before_month_t() -> None:
    rows = [
        # Customer 1 held a in January, lost it in February, got it back in March: re-activation.
        (1, JAN, 30, 1, 0),
        (1, FEB, 30, 0, 0),
        (1, MAR, 30, 1, 0),
        # Customer 2 never held b before adding it in March: first-time add.
        (2, JAN, 40, 0, 0),
        (2, FEB, 40, 0, 0),
        (2, MAR, 40, 0, 1),
    ]
    clean = make_clean(rows)
    result = reactivation_summary(clean, build_labels(clean, PRODUCTS), FEB, PRODUCTS)
    assert result["adds"] == 2
    assert result["reactivations"] == 1
    assert result["reactivation_share"] == 0.5
    assert result["per_product"]["a"]["reactivation_share"] == 1.0
    assert result["per_product"]["b"]["reactivation_share"] == 0.0
