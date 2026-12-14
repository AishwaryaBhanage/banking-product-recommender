"""API tests on a tiny model and a 50-customer table in a real Postgres.

They need TEST_DATABASE_URL (CI provides a Postgres service container) and are
skipped without it. The database name must contain "test", because the tables
are dropped and rebuilt.
"""

import hashlib
import json
import os
from pathlib import Path

import polars as pl
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.engine import make_url

from bank_recsys.api import db
from bank_recsys.api.app import create_app
from bank_recsys.api.explain import INTERNAL_FEATURES
from bank_recsys.api.rules import ADULTS_ONLY_FOR_MINOR, AGE_UNKNOWN, MINORS_ONLY_FOR_ADULT
from bank_recsys.api.settings import Settings
from bank_recsys.data.schema import PRODUCT_COLS, PRODUCT_NAMES
from bank_recsys.models.gbm import add_rows, feature_matrix, feature_names, train_gbm
from bank_recsys.pipelines.load_features_db import load_features
from bank_recsys.split import parse_month
from test_models import N_PRODUCTS, WINDOW, arrays, make_dataset

HOLDS_EVERYTHING = 1007
FIRST_ID, LAST_ID = 1000, 1049
ROOT = Path(__file__).resolve().parents[1]
JUNIOR, CARD, LOAN, MORTGAGE = (
    "ind_ctju_fin_ult1",
    "ind_tjcr_fin_ult1",
    "ind_pres_fin_ult1",
    "ind_hip_fin_ult1",
)
MINOR, NO_AGE = 1010, 1011
RULES = {"adult_age": 18, "minors_only": [JUNIOR], "adults_only": [CARD, LOAN, MORTGAGE]}


@pytest.fixture(scope="module")
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set; the API tests need a Postgres database.")
    if "test" not in (make_url(url).database or ""):
        pytest.fail("TEST_DATABASE_URL must point at a database whose name contains 'test'.")
    # Build the schema with the real migrations, from nothing.
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    return url


@pytest.fixture(scope="module")
def customers() -> pl.DataFrame:
    table = make_dataset(50, seed=3).with_columns(pl.col("customer_id") + FIRST_ID)
    return (
        table.with_columns(
            [
                pl.when(pl.col("customer_id") == HOLDS_EVERYTHING)
                .then(1)
                .otherwise(pl.col(p))
                .cast(pl.Int8)
                .alias(p)
                for p in PRODUCT_COLS
            ]
        )
        .with_columns(
            pl.when(pl.col("customer_id") == MINOR)
            .then(15)
            .when(pl.col("customer_id") == NO_AGE)
            .then(None)
            .otherwise(pl.col("age"))
            .cast(pl.Int16)
            .alias("age"),
            # Nobody holds the rule products, so only the rules can keep them out.
            *[
                pl.when(pl.col("customer_id") == HOLDS_EVERYTHING)
                .then(pl.col(p))
                .otherwise(0)
                .cast(pl.Int8)
                .alias(p)
                for p in (JUNIOR, CARD, LOAN, MORTGAGE)
            ],
        )
        .select("customer_id", *feature_names())
    )


@pytest.fixture(scope="module")
def settings(tmp_path_factory, database_url, customers) -> Settings:
    """A tiny trained model, its recorded hash, and the customers loaded into Postgres."""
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
    assert load_features(customers, database_url) == 50
    return Settings(
        database_url=database_url,
        model_file=model_file,
        frozen_hashes_file=hashes_file,
        features_file=folder / "unused.parquet",
        serving_month=parse_month("2016-05"),
        top_n=3,
        n_reasons=3,
        age_bands=(25, 35, 50, 65),
        rules=RULES,
        frontend_origin="http://localhost:5173",
        test_month="2016-04",
        report_files={
            "test_metrics": ROOT / "artifacts/metrics/test_metrics.json",
            "stats": ROOT / "artifacts/metrics/stats_results.json",
            "ablation": ROOT / "artifacts/metrics/ablation_results.json",
            "model_cis": ROOT / "artifacts/metrics/model_cis.json",
        },
    )


@pytest.fixture(scope="module")
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def log_rows(settings: Settings) -> int:
    engine = db.make_engine(settings.database_url)
    with engine.connect() as connection:
        count = connection.execute(select(func.count()).select_from(db.recommendation_log))
        return count.scalar_one()


# ---------- /recommend ----------


def test_recommend_returns_three_ranked_products_with_reasons_and_a_log_id(client) -> None:
    body = client.get("/recommend/1000").json()
    assert body["customer_id"] == 1000
    assert (body["features_month"], body["recommended_for"]) == ("2016-05", "2016-06")
    assert body["model_version"].startswith("lightgbm-")
    assert isinstance(body["log_id"], int)
    recommendations = body["recommendations"]
    assert [r["rank"] for r in recommendations] == [1, 2, 3]
    assert len({r["product"] for r in recommendations}) == 3
    scores = [r["score"] for r in recommendations]
    assert scores == sorted(scores, reverse=True)
    for r in recommendations:
        assert r["name"] == PRODUCT_NAMES[r["product"]]
        assert "reasons" not in r
        for group in ("customer_reasons", "internal_factors"):
            assert len(r[group]) <= 3
            contributions = [reason["contribution"] for reason in r[group]]
            assert contributions == sorted(contributions, reverse=True)
            assert all(c > 0 for c in contributions)
            assert all(reason["text"] for reason in r[group])
        # Customer reasons are holdings and history only; internal factors are demographics only.
        assert not {reason["feature"] for reason in r["customer_reasons"]} & INTERNAL_FEATURES
        assert {reason["feature"] for reason in r["internal_factors"]} <= INTERNAL_FEATURES
        assert all(reason["feature"] != r["product"] for reason in r["customer_reasons"])


def test_no_raw_income_value_appears_in_a_response(client, customers) -> None:
    income_reasons = 0
    for row in customers.iter_rows(named=True):
        response = client.get(f"/recommend/{row['customer_id']}")
        if row["income"] is not None and row["income"] == row["income"]:  # skip missing / NaN
            assert f"{row['income']:,.0f}" not in response.text
        for r in response.json()["recommendations"]:
            for reason in r["customer_reasons"] + r["internal_factors"]:
                if reason["feature"] == "income":
                    income_reasons += 1
                    assert not any(char.isdigit() for char in reason["text"])
    assert income_reasons > 0  # income does show up as a factor, just never as a number


def test_a_held_product_is_never_recommended(client, customers) -> None:
    for row in customers.iter_rows(named=True):
        body = client.get(f"/recommend/{row['customer_id']}").json()
        for r in body["recommendations"]:
            assert row[r["product"]] == 0, (row["customer_id"], r["product"])
        n_free = sum(row[p] == 0 for p in PRODUCT_COLS)
        assert len(body["recommendations"]) == min(3, n_free)


def test_customer_holding_every_product_gets_an_empty_list(client) -> None:
    response = client.get(f"/recommend/{HOLDS_EVERYTHING}")
    assert response.status_code == 200
    assert response.json()["recommendations"] == []


def test_every_answer_is_written_to_the_log(client, settings) -> None:
    before = log_rows(settings)
    body = client.get("/recommend/1001").json()
    assert log_rows(settings) == before + 1
    engine = db.make_engine(settings.database_url)
    with engine.connect() as connection:
        row = (
            connection.execute(
                select(db.recommendation_log).where(db.recommendation_log.c.id == body["log_id"])
            )
            .mappings()
            .one()
        )
    assert row["customer_id"] == 1001
    assert row["recommendations"] == body["recommendations"]
    assert row["model_version"] == body["model_version"]
    assert row["latency_ms"] > 0
    assert row["created_at"] is not None


def test_unknown_customer_returns_404_and_is_not_logged(client, settings) -> None:
    before = log_rows(settings)
    for customer_id in (5, FIRST_ID - 1, LAST_ID + 1, 99999999):
        response = client.get(f"/recommend/{customer_id}")
        assert response.status_code == 404
        assert f"Customer {customer_id} not found" in response.json()["detail"]
    assert client.get("/recommend/not-a-number").status_code == 422
    assert log_rows(settings) == before


def test_response_is_deterministic_for_the_same_customer(client) -> None:
    first = client.get("/recommend/1003").json()
    for _ in range(3):
        again = client.get("/recommend/1003").json()
        assert again["log_id"] != first["log_id"]  # each answer gets its own log row
        assert again["recommendations"] == first["recommendations"]


def test_business_rules_hold_for_every_customer_and_filtered_products_are_logged(
    settings, customers
) -> None:
    from dataclasses import replace

    def answers(app_settings: Settings, top_n: int) -> dict[int, dict]:
        with TestClient(create_app(replace(app_settings, top_n=top_n))) as c:
            return {i: c.get(f"/recommend/{i}").json() for i in customers["customer_id"]}

    def products(answer: dict) -> list[str]:
        return [r["product"] for r in answer["recommendations"]]

    ages = dict(zip(customers["customer_id"], customers["age"], strict=True))
    # Ask for every eligible product, so a rule cannot pass just because a product ranked low.
    with_rules = answers(settings, top_n=24)
    without_rules = answers(replace(settings, rules={}), top_n=24)
    rules_seen = set()
    for customer_id, answer in with_rules.items():
        if customer_id == HOLDS_EVERYTHING:
            continue
        age, offered = ages[customer_id], products(answer)
        expected = {}
        if age is None:
            expected = dict.fromkeys([JUNIOR, CARD, LOAN, MORTGAGE], AGE_UNKNOWN)
        elif age >= 18:
            expected = {JUNIOR: MINORS_ONLY_FOR_ADULT}
        else:
            expected = dict.fromkeys([CARD, LOAN, MORTGAGE], ADULTS_ONLY_FOR_MINOR)
        assert not set(expected) & set(offered), customer_id
        # Nobody holds these products, so each is removed, and named with its rule.
        assert {f["product"]: f["rule"] for f in answer["filtered"]} == expected
        # The rules only remove products; the order of the rest is unchanged.
        unfiltered = products(without_rules[customer_id])
        assert offered == [p for p in unfiltered if p not in expected]
        assert without_rules[customer_id]["filtered"] == []
        rules_seen |= set(expected.values())
    assert rules_seen == {MINORS_ONLY_FOR_ADULT, ADULTS_ONLY_FOR_MINOR, AGE_UNKNOWN}

    # The filtered products are stored in the log row with the rule's name.
    engine = db.make_engine(settings.database_url)
    with engine.connect() as connection:
        stored = connection.execute(
            select(db.recommendation_log.c.filtered).where(
                db.recommendation_log.c.id == with_rules[MINOR]["log_id"]
            )
        ).scalar_one()
    assert stored == with_rules[MINOR]["filtered"] != []


def test_top_three_is_refilled_after_a_product_is_filtered(client) -> None:
    for customer_id in (MINOR, NO_AGE, 1000):
        body = client.get(f"/recommend/{customer_id}").json()
        assert len(body["recommendations"]) == 3
        assert not {f["product"] for f in body["filtered"]} & {
            r["product"] for r in body["recommendations"]
        }


# ---------- /customers ----------


def test_customer_endpoint_returns_holdings_age_band_and_tenure(client, customers) -> None:
    row = customers.filter(pl.col("customer_id") == 1002).row(0, named=True)
    body = client.get("/customers/1002").json()
    assert body["customer_id"] == 1002
    assert body["tenure_months"] == row["tenure_months"]
    assert body["age_band"] in {"<25", "25-34", "35-49", "50-64", "65+"}
    assert [h["product"] for h in body["holdings"]] == [p for p in PRODUCT_COLS if row[p] == 1]
    assert all(h["name"] == PRODUCT_NAMES[h["product"]] for h in body["holdings"])
    assert client.get("/customers/1").status_code == 404


def test_holdings_and_recommendations_never_overlap(client) -> None:
    for customer_id in range(FIRST_ID, FIRST_ID + 10):
        held = {h["product"] for h in client.get(f"/customers/{customer_id}").json()["holdings"]}
        recommended = client.get(f"/recommend/{customer_id}").json()["recommendations"]
        assert held.isdisjoint(r["product"] for r in recommended)


# ---------- /feedback and /stats ----------


def test_feedback_is_stored_once_per_recommended_product(client) -> None:
    answer = client.get("/recommend/1004").json()
    product = answer["recommendations"][0]["product"]
    payload = {"log_id": answer["log_id"], "product": product, "accepted": True}
    response = client.post("/feedback", json=payload)
    assert response.status_code == 201
    assert response.json() == {"id": response.json()["id"], **payload}

    assert client.post("/feedback", json=payload).status_code == 409  # already given
    not_recommended = next(
        p for p in PRODUCT_COLS if p not in {r["product"] for r in answer["recommendations"]}
    )
    wrong_product = client.post("/feedback", json={**payload, "product": not_recommended})
    assert wrong_product.status_code == 422
    assert client.post("/feedback", json={**payload, "log_id": 10**12}).status_code == 404
    assert client.post("/feedback", json={"log_id": answer["log_id"]}).status_code == 422


def test_stats_count_requests_latency_and_feedback(client) -> None:
    before = client.get("/stats").json()
    answer = client.get("/recommend/1005").json()
    first, second = (r["product"] for r in answer["recommendations"][:2])
    client.post("/feedback", json={"log_id": answer["log_id"], "product": first, "accepted": True})
    client.post(
        "/feedback", json={"log_id": answer["log_id"], "product": second, "accepted": False}
    )
    after = client.get("/stats").json()
    assert after["requests"] == before["requests"] + 1
    assert after["feedback_accepted"] == before["feedback_accepted"] + 1
    assert after["feedback_rejected"] == before["feedback_rejected"] + 1
    assert 0 < after["latency_ms_p50"] <= after["latency_ms_p95"]


# ---------- /customers/random, /logs, /report, CORS ----------


def test_random_customer_is_always_an_existing_customer(client) -> None:
    seen = set()
    for _ in range(30):
        customer_id = client.get("/customers/random").json()["customer_id"]
        assert FIRST_ID <= customer_id <= LAST_ID
        assert client.get(f"/customers/{customer_id}").status_code == 200
        seen.add(customer_id)
    assert len(seen) > 1


def test_logs_return_the_latest_rows_newest_first_with_filtered_rules(client) -> None:
    answers = [client.get(f"/recommend/{i}").json() for i in (1000, MINOR, 1002)]
    rows = client.get("/logs", params={"limit": 3}).json()
    assert [row["id"] for row in rows] == [a["log_id"] for a in reversed(answers)]
    for row, answer in zip(rows, reversed(answers), strict=True):
        assert row["customer_id"] == answer["customer_id"]
        assert row["products"] == [r["name"] for r in answer["recommendations"]]
        assert row["filtered"] == answer["filtered"]
        assert row["latency_ms"] > 0 and row["created_at"]
    assert len(client.get("/logs").json()) <= 20
    assert client.get("/logs", params={"limit": 0}).status_code == 422


def test_report_serves_the_saved_results_unchanged(client) -> None:
    body = client.get("/report").json()
    saved = json.loads((ROOT / "artifacts/metrics/test_metrics.json").read_text())
    stats = json.loads((ROOT / "artifacts/metrics/stats_results.json").read_text())
    assert (body["k"], body["adders"], body["customers"]) == (
        7,
        saved["adders"],
        saved["customers"],
    )
    assert [m["model"] for m in body["models"]] == list(saved["models"])
    for m in body["models"]:
        assert round(m["map_adders"], 4) == saved["models"][m["model"]]["map@7_adders"]
        assert m["ci95"][0] < m["map_adders"] < m["ci95"][1]
    assert [c["mean_difference"] for c in body["comparisons"]] == [
        c["mean_difference"] for c in stats["comparisons"]
    ]
    assert {s["group"] for s in body["add_type_slice"]} == {"reactivation", "first_time", "mixed"}
    assert {a["group"] for a in body["ablation"]} == {"history", "holdings", "demographics"}
    assert body["ablation_split"] == "validation"


def test_report_is_503_when_the_saved_files_are_missing(settings, tmp_path) -> None:
    from dataclasses import replace

    missing = replace(settings, report_files={"test_metrics": tmp_path / "none.json"})
    with TestClient(create_app(missing)) as c:
        assert c.get("/report").status_code == 503


def test_cors_allows_only_the_frontend_origin(client) -> None:
    allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    other = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers


# ---------- /health and startup ----------


def test_health_reports_model_version_and_database(client, settings) -> None:
    sha256 = hashlib.sha256(settings.model_file.read_bytes()).hexdigest()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": f"lightgbm-{sha256[:12]}",
        "features_month": "2016-05",
        "database": "ok",
    }


def test_health_returns_503_when_the_database_is_unreachable(settings) -> None:
    from dataclasses import replace

    unreachable = replace(
        settings, database_url="postgresql+psycopg://nobody:nothing@127.0.0.1:1/none_test"
    )
    with TestClient(create_app(unreachable)) as broken:
        response = broken.get("/health")
    assert response.status_code == 503
    assert response.json()["database"] == "unavailable"
    assert response.json()["status"] == "degraded"


def test_startup_fails_when_the_model_is_not_the_frozen_one(settings, tmp_path) -> None:
    from dataclasses import replace

    wrong = tmp_path / "frozen.json"
    wrong.write_text(json.dumps({"model_sha256": {"lightgbm.txt": "0" * 64}}))
    with (
        pytest.raises(RuntimeError, match="not the frozen model"),
        TestClient(create_app(replace(settings, frozen_hashes_file=wrong))),
    ):
        pass
