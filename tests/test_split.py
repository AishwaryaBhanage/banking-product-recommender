"""Unit tests for the temporal split."""

from datetime import date

import polars as pl
import pytest

from bank_recsys.split import Split, months_between, parse_month, split_expr, split_from_config

SPLIT = Split(
    train_first=date(2015, 6, 1),
    train_last=date(2016, 2, 1),
    validation=date(2016, 3, 1),
    test=date(2016, 4, 1),
)


def test_split_months_are_disjoint_and_ordered() -> None:
    train, validation, test = set(SPLIT.train_months), {SPLIT.validation}, {SPLIT.test}
    assert not train & validation
    assert not train & test
    assert not validation & test
    assert max(train) < SPLIT.validation < SPLIT.test
    assert len(SPLIT.train_months) == 9
    assert SPLIT.all_months == sorted(SPLIT.all_months)


@pytest.mark.parametrize(
    "months",
    [
        ("2016-03", "2016-02", "2016-03", "2016-04"),  # train_first after train_last
        ("2015-06", "2016-03", "2016-03", "2016-04"),  # training overlaps validation
        ("2015-06", "2016-02", "2016-04", "2016-04"),  # validation equals test
        ("2015-06", "2016-02", "2016-05", "2016-04"),  # validation after test
    ],
)
def test_overlapping_or_unordered_split_is_rejected(months: tuple[str, str, str, str]) -> None:
    with pytest.raises(ValueError):
        Split(*[parse_month(m) for m in months])


def test_split_is_read_from_config() -> None:
    cfg = {
        "split": {
            "train_first": "2015-06",
            "train_last": "2016-02",
            "validation": "2016-03",
            "test": "2016-04",
        }
    }
    assert split_from_config(cfg) == SPLIT


def test_months_between_crosses_a_year_boundary() -> None:
    assert months_between(date(2015, 11, 1), date(2016, 2, 1)) == [
        date(2015, 11, 1),
        date(2015, 12, 1),
        date(2016, 1, 1),
        date(2016, 2, 1),
    ]


def test_each_row_gets_exactly_one_split_from_its_month_t() -> None:
    dates = [
        date(2015, 5, 28),  # before training starts
        date(2015, 6, 28),
        date(2016, 2, 28),
        date(2016, 3, 28),
        date(2016, 4, 28),
        date(2016, 5, 28),  # after the test month
    ]
    out = pl.DataFrame({"date": dates}).with_columns(split_expr(SPLIT))
    assert out["split"].to_list() == [None, "train", "train", "validation", "test", None]
    assert [SPLIT.name_for(d) for d in dates] == out["split"].to_list()
