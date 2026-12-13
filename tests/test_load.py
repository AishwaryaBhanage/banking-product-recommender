"""Unit tests for loading and cleaning, run on a tiny hand-made CSV."""

from pathlib import Path

import polars as pl
import pytest

from bank_recsys.data.load import clean, profile, sample_customers, scan_raw
from bank_recsys.data.schema import PRODUCT_COLS, RAW_COLS

FEATURES = [
    "fecha_dato",
    "ncodpers",
    "age",
    "antiguedad",
    "renta",
    "segmento",
    "ind_actividad_cliente",
    "ind_nuevo",
]
# (date, id, age, tenure, income, segment, active, new, value for every product flag)
ROWS = [
    ("2015-01-28", "  101", " 35", "     12", "50000.5", "02 - PARTICULARES", "1.0", "0", "1"),
    ("2015-02-28", "  101", " 35", "     13", "50000.5", "02 - PARTICULARES", "1.0", "0", "0"),
    ("2015-01-28", "  102", " NA", "-999999", "NA", "", "", " NA", "NA"),
    ("2015-01-28", "  103", "164", "      3", "", "03 - UNIVERSITARIO", "0", "1", ""),
]


@pytest.fixture
def raw_csv(tmp_path: Path) -> Path:
    """A CSV with the raw file's quirks: padded text, 'NA', sentinels, an extra column."""
    header = [*FEATURES, *PRODUCT_COLS, "unused_column"]
    lines = [",".join(header)]
    for *features, product_value in ROWS:
        lines.append(",".join([*features, *[product_value] * len(PRODUCT_COLS), "x"]))
    path = tmp_path / "raw.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def cleaned(raw_csv: Path) -> pl.DataFrame:
    return clean(scan_raw(raw_csv)).collect().sort("customer_id", "date")


def test_scan_raw_keeps_only_needed_columns_as_text(raw_csv: Path) -> None:
    schema = scan_raw(raw_csv).collect_schema()
    assert schema.names() == RAW_COLS
    assert set(schema.dtypes()) == {pl.String}


def test_clean_casts_padded_text_to_typed_columns(cleaned: pl.DataFrame) -> None:
    first = cleaned.row(0, named=True)
    assert first["customer_id"] == 101
    assert first["age"] == 35
    assert first["tenure_months"] == 12
    assert first["income"] == 50000.5
    assert first["is_active"] == 1
    assert cleaned.schema["date"] == pl.Date
    assert cleaned.schema["customer_id"] == pl.Int32
    assert all(cleaned.schema[p] == pl.Int8 for p in PRODUCT_COLS)


def test_clean_turns_na_and_sentinels_into_nulls_without_imputing(cleaned: pl.DataFrame) -> None:
    missing = cleaned.filter(pl.col("customer_id") == 102).row(0, named=True)
    for col in ("age", "tenure_months", "income", "segment", "is_active", "joined_recently"):
        assert missing[col] is None, col


def test_clean_nulls_implausible_age(cleaned: pl.DataFrame) -> None:
    assert cleaned.filter(pl.col("customer_id") == 103)["age"][0] is None


def test_clean_keeps_unknown_product_flag_as_null_not_zero(cleaned: pl.DataFrame) -> None:
    # Customer 102 has "NA" flags, customer 103 has empty ones: both are unknown, not "not held".
    for customer_id in (102, 103):
        assert cleaned.filter(pl.col("customer_id") == customer_id)[PRODUCT_COLS[0]][0] is None
    assert cleaned.filter(pl.col("customer_id") == 101)[PRODUCT_COLS[0]].to_list() == [1, 0]


def test_sample_customers_keeps_whole_histories_and_is_reproducible() -> None:
    df = pl.LazyFrame(
        {
            "customer_id": [c for c in range(200) for _ in range(3)],
            "month": [m for _ in range(200) for m in range(3)],
        }
    )
    sample = sample_customers(df, fraction=0.1, seed=42).collect()
    again = sample_customers(df, fraction=0.1, seed=42).collect()

    assert sample["customer_id"].n_unique() == 20
    # Every sampled customer keeps all 3 of their monthly rows.
    assert sample.group_by("customer_id").len()["len"].to_list() == [3] * 20
    assert sample.sort("customer_id", "month").equals(again.sort("customer_id", "month"))


def test_profile_reports_size_nulls_and_duplicates(cleaned: pl.DataFrame) -> None:
    report = profile(cleaned.lazy())
    assert report["rows"] == 4
    assert report["customers"] == 3
    assert report["months"] == 2
    assert report["duplicate_customer_months"] == 0
    assert report["rows_with_unknown_product_flag"] == 2
    assert report["null_rate"]["income"] == 0.5
