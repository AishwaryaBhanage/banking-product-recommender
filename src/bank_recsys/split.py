"""Temporal train / validation / test split.

A label row belongs to month t (its features) and is labelled from month t+1.
Splits are defined by month t. Training months come first, then one validation
month, then one test month, so no training row is built from a later month than
any validation or test row.
"""

from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl

TRAIN, VALIDATION, TEST = "train", "validation", "test"


def parse_month(text: str) -> date:
    """'2015-06' -> date(2015, 6, 1)."""
    year, month = text.split("-")
    return date(int(year), int(month), 1)


def months_between(first: date, last: date) -> list[date]:
    """Every calendar month from first to last, inclusive, as first-of-month dates."""
    months = []
    year, month = first.year, first.month
    while (year, month) <= (last.year, last.month):
        months.append(date(year, month, 1))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


@dataclass(frozen=True)
class Split:
    """Month t boundaries of each split, as first-of-month dates."""

    train_first: date
    train_last: date
    validation: date
    test: date

    def __post_init__(self) -> None:
        if not self.train_first <= self.train_last < self.validation < self.test:
            raise ValueError(
                "Split months must be ordered: train_first <= train_last < validation < test"
            )

    @property
    def train_months(self) -> list[date]:
        return months_between(self.train_first, self.train_last)

    @property
    def all_months(self) -> list[date]:
        return [*self.train_months, self.validation, self.test]

    def name_for(self, month_t: date) -> str | None:
        """Which split a month t belongs to, or None if it is in none of them."""
        month = month_t.replace(day=1)
        if self.train_first <= month <= self.train_last:
            return TRAIN
        if month == self.validation:
            return VALIDATION
        if month == self.test:
            return TEST
        return None


def split_from_config(cfg: dict[str, Any]) -> Split:
    s = cfg["split"]
    return Split(
        train_first=parse_month(s["train_first"]),
        train_last=parse_month(s["train_last"]),
        validation=parse_month(s["validation"]),
        test=parse_month(s["test"]),
    )


def split_expr(split: Split, date_col: str = "date") -> pl.Expr:
    """Polars expression giving each row's split name from its month t date."""
    month = pl.col(date_col).dt.month_start()
    return (
        pl.when(month.is_between(split.train_first, split.train_last))
        .then(pl.lit(TRAIN))
        .when(month == split.validation)
        .then(pl.lit(VALIDATION))
        .when(month == split.test)
        .then(pl.lit(TEST))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("split")
    )
