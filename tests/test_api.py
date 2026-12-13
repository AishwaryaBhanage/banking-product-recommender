"""API tests on a tiny model and feature table, so CI needs no real data."""

import hashlib
import json
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from bank_recsys.api.app import create_app
from bank_recsys.data.schema import PRODUCT_COLS, PRODUCT_NAMES
from bank_recsys.models.gbm import add_rows, feature_matrix, feature_names, train_gbm
from test_models import N_PRODUCTS, WINDOW, arrays, make_dataset

HOLDS_EVERYTHING = 7


@pytest.fixture(scope="module")
def config(tmp_path_factory) -> dict:
    """A tiny trained model, a 50-customer feature table and the config pointing at them."""
    folder: Path = tmp_path_factory.mktemp("api")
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
    model_file = folder / "lightgbm.txt"
    booster.save_model(model_file)
    hashes_file = folder / "frozen.json"
    sha256 = hashlib.sha256(model_file.read_bytes()).hexdigest()
    hashes_file.write_text(json.dumps({"model_sha256": {"lightgbm.txt": sha256}}))

    customers = make_dataset(50, seed=3).with_columns(
        (pl.col("customer_id") + 1000).alias("customer_id"),
    )
    customers = customers.with_columns(
        [
            pl.when(pl.col("customer_id") == 1000 + HOLDS_EVERYTHING)
            .then(1)
            .otherwise(pl.col(p))
            .cast(pl.Int8)
            .alias(p)
            for p in PRODUCT_COLS
        ]
    )
    features_file = folder / "serving.parquet"
    customers.select("customer_id", *feature_names()).write_parquet(features_file)
    return {
        "features": {"history_window": WINDOW},
        "api": {
            "serving_month": "2016-05",
            "features_file": str(features_file),
            "model_file": str(model_file),
            "frozen_hashes_file": str(hashes_file),
            "top_n": 3,
        },
    }


@pytest.fixture(scope="module")
def client(config):
    with TestClient(create_app(config)) as test_client:
        yield test_client


def test_known_customer_gets_three_products_none_already_held(client, config) -> None:
    table = pl.read_parquet(config["api"]["features_file"])
    for customer_id in (1000, 1001, 1049):
        response = client.get(f"/recommend/{customer_id}")
        assert response.status_code == 200
        body = response.json()
        assert body["customer_id"] == customer_id
        assert (body["features_month"], body["recommended_for"]) == ("2016-05", "2016-06")
        recommendations = body["recommendations"]
        assert [r["rank"] for r in recommendations] == [1, 2, 3]
        assert len({r["product"] for r in recommendations}) == 3
        scores = [r["score"] for r in recommendations]
        assert scores == sorted(scores, reverse=True)
        held = table.filter(pl.col("customer_id") == customer_id).row(0, named=True)
        for r in recommendations:
            assert held[r["product"]] == 0
            assert r["name"] == PRODUCT_NAMES[r["product"]]


def test_customer_holding_every_product_gets_an_empty_list(client) -> None:
    response = client.get(f"/recommend/{1000 + HOLDS_EVERYTHING}")
    assert response.status_code == 200
    assert response.json()["recommendations"] == []


def test_unknown_customer_returns_404_with_a_clear_message(client) -> None:
    for customer_id in (5, 999, 1050, 99999999):
        response = client.get(f"/recommend/{customer_id}")
        assert response.status_code == 404
        assert f"Customer {customer_id} not found" in response.json()["detail"]
    assert client.get("/recommend/not-a-number").status_code == 422


def test_health_reports_status_and_model_version(client, config) -> None:
    body = client.get("/health").json()
    sha256 = hashlib.sha256(Path(config["api"]["model_file"]).read_bytes()).hexdigest()
    assert body == {
        "status": "ok",
        "model_version": f"lightgbm-{sha256[:12]}",
        "features_month": "2016-05",
        "customers": 50,
    }


def test_response_is_deterministic_for_the_same_customer(client) -> None:
    first = client.get("/recommend/1003").json()
    assert all(client.get("/recommend/1003").json() == first for _ in range(5))


def test_startup_fails_when_the_model_is_not_the_frozen_one(config, tmp_path) -> None:
    wrong = tmp_path / "frozen.json"
    wrong.write_text(json.dumps({"model_sha256": {"lightgbm.txt": "0" * 64}}))
    bad_config = {**config, "api": {**config["api"], "frozen_hashes_file": str(wrong)}}
    with (
        pytest.raises(RuntimeError, match="not the frozen model"),
        TestClient(create_app(bad_config)),
    ):
        pass
