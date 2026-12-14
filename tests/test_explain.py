"""Unit tests for the SHAP reasons and the request-time feature row. No database needed."""

import numpy as np
import polars as pl
import pytest

from bank_recsys.api import db
from bank_recsys.api.app import row_to_features
from bank_recsys.api.explain import CUSTOMER, INTERNAL, contributions, describe, top_reasons
from bank_recsys.data.schema import PRODUCT_COLS
from bank_recsys.models.gbm import add_rows, feature_matrix, feature_names, train_gbm
from test_models import N_PRODUCTS, WINDOW, arrays, make_dataset

CARD = "ind_tjcr_fin_ult1"


def test_describe_puts_each_feature_in_plain_words() -> None:
    nan = float("nan")
    assert describe(f"held_any_5m_{CARD}", 1.0) == "held credit card in the last 5 months"
    assert describe(f"held_any_5m_{CARD}", 0.0) == "has not held credit card in the last 5 months"
    assert describe(f"held_lag1_{CARD}", 1.0) == "held credit card last month"
    assert describe(f"held_lag1_{CARD}", nan) == "no record for last month"
    assert describe("ind_recibo_ult1", 1.0) == "currently holds direct debit"
    assert describe("ind_recibo_ult1", 0.0) == "does not hold direct debit"
    assert describe("age", 34.0) == "age 34"
    assert describe("age", nan) == "age not recorded"
    assert describe("tenure_months", 52.0) == "customer for 52 months"
    assert describe("income", 85000.4) == "household income"  # the amount is never shown
    assert describe("income", nan) == "income not recorded"
    assert describe("segment", 2.0) == "university segment"
    assert describe("is_active", 0.0) == "inactive customer"
    assert describe("history_months", 5.0) == "5 of the last 5 months on record"


def test_every_model_feature_can_be_described() -> None:
    for name in feature_names():
        for value in (0.0, 1.0, float("nan")):
            if name == "history_months" and np.isnan(value):
                continue  # never missing: it is filled with 0
            assert isinstance(describe(name, value), str)


def test_top_reasons_are_split_into_customer_and_internal_groups() -> None:
    names = ["age", "ind_recibo_ult1", CARD, f"held_any_5m_{CARD}", "tenure_months", "income"]
    contribution = np.array([0.2, 0.3, 5.0, 0.7, 0.4, 0.9])
    values = np.array([40.0, 1.0, 0.0, 1.0, 12.0, 85000.0])

    customer = top_reasons(contribution, names, values, product=CARD, group=CUSTOMER)
    # Holdings and history only. The product's own flag (5.0) is skipped.
    assert [r["feature"] for r in customer] == [f"held_any_5m_{CARD}", "ind_recibo_ult1"]
    assert customer[0]["text"] == "held credit card in the last 5 months"

    internal = top_reasons(contribution, names, values, product=CARD, group=INTERNAL)
    assert [r["feature"] for r in internal] == ["income", "tenure_months", "age"]
    assert [r["contribution"] for r in internal] == [0.9, 0.4, 0.2]
    assert internal[0]["text"] == "household income"
    assert not any(char.isdigit() for char in internal[0]["text"])


def test_top_reasons_keep_only_the_largest_positive_contributions() -> None:
    names = [f"held_lag1_{CARD}", "ind_recibo_ult1", f"held_any_5m_{CARD}", "history_months"]
    contribution = np.array([0.2, -0.9, 0.7, 0.4])
    values = np.array([1.0, 1.0, 1.0, 5.0])
    reasons = top_reasons(contribution, names, values, product=CARD, group=CUSTOMER, n=2)
    assert [r["feature"] for r in reasons] == [f"held_any_5m_{CARD}", "history_months"]
    assert top_reasons(-np.abs(contribution), names, values, product=CARD, group=CUSTOMER) == []
    assert top_reasons(contribution, names, values, product=CARD, group=INTERNAL) == []


def test_contributions_add_up_to_the_models_raw_score() -> None:
    matrices = []
    for frame in (make_dataset(600, seed=1), make_dataset(300, seed=2)):
        _, adds = arrays(frame)
        matrices.extend(add_rows(feature_matrix(frame, PRODUCT_COLS, WINDOW), adds))
    booster = train_gbm(
        *matrices,
        feature_names(),
        n_classes=N_PRODUCTS,
        params={"num_leaves": 4, "min_child_samples": 5},
        seed=42,
        max_rounds=5,
        early_stopping_rounds=3,
    )
    features = feature_matrix(make_dataset(1, seed=5), PRODUCT_COLS, WINDOW)
    shap = contributions(booster, features)
    assert shap.shape == (N_PRODUCTS, 81)
    raw = booster.predict(features, raw_score=True, num_iteration=booster.best_iteration)
    assert shap.sum(axis=1) == pytest.approx(raw[0], abs=1e-6)


def test_request_time_features_equal_the_training_feature_matrix() -> None:
    frame = make_dataset(40, seed=11).with_columns(
        pl.when(pl.col("customer_id") % 7 == 0).then(None).otherwise(pl.col("age")).alias("age")
    )
    expected = feature_matrix(frame, PRODUCT_COLS, WINDOW)
    for i, row in enumerate(frame.select("customer_id", *db.FEATURES).iter_rows(named=True)):
        row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
        assert np.array_equal(row_to_features(row), expected[i : i + 1], equal_nan=True)
