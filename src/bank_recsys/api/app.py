"""FastAPI service: top products for one customer from the frozen LightGBM.

Run with:  DATABASE_URL=... uvicorn --factory bank_recsys.api.app:create_app

The model is loaded once at startup, and startup fails if it is not the frozen
one. Customer features are read from Postgres per request; every answered
request is written to recommendation_log.
"""

import hashlib
import json
import random
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import Engine, func, insert, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from bank_recsys.api import db
from bank_recsys.api.explain import CUSTOMER, INTERNAL, contributions, top_reasons
from bank_recsys.api.rules import NOT_BLOCKED, RULE_NAMES, blocked_by
from bank_recsys.api.settings import Settings, load_settings
from bank_recsys.data.schema import PRODUCT_COLS, PRODUCT_NAMES
from bank_recsys.evaluation.metrics import EMPTY, top_k
from bank_recsys.evaluation.slices import age_band
from bank_recsys.models.baselines import mask_held
from bank_recsys.models.gbm import SEGMENT_CODES, gbm_scores

# ---------- response and request models ----------


class Reason(BaseModel):
    feature: str
    text: str = Field(description="The feature and this customer's value, in plain words")
    contribution: float = Field(description="SHAP value: how much it raised the raw score")


class Recommendation(BaseModel):
    rank: int = Field(description="1 is the best recommendation")
    product: str = Field(description="Product code from the Santander data")
    name: str
    score: float = Field(
        description=(
            "Ranking score between 0 and 1: the model's share for this product given "
            "that the customer adds something. Not a probability of buying."
        )
    )
    customer_reasons: list[Reason] = Field(
        description=(
            "Holdings and history features that raised this product's score the most. "
            "They explain the score; they are not causes."
        )
    )
    internal_factors: list[Reason] = Field(
        description=(
            "Demographic features (age, tenure, income, segment, activity) that raised "
            "the score. For staff only; income amounts are never shown."
        )
    )


class Filtered(BaseModel):
    product: str
    rule: str = Field(description="Name of the business rule that removed the product")


class RecommendationResponse(BaseModel):
    log_id: int = Field(description="Id of this answer in recommendation_log; use it for feedback")
    customer_id: int
    features_month: str
    recommended_for: str
    model_version: str
    recommendations: list[Recommendation] = Field(
        description=(
            "Best first. Products already held, and products the customer is not "
            "eligible for, are never included."
        )
    )
    filtered: list[Filtered] = Field(
        description="Products the model had in its top N that a business rule removed."
    )


class Holding(BaseModel):
    product: str
    name: str


class Customer(BaseModel):
    customer_id: int
    features_month: str
    age_band: str
    tenure_months: int | None
    holdings: list[Holding]


class FeedbackIn(BaseModel):
    log_id: int
    product: str
    accepted: bool


class FeedbackOut(BaseModel):
    id: int
    log_id: int
    product: str
    accepted: bool


class Stats(BaseModel):
    requests: int
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    feedback_accepted: int
    feedback_rejected: int


class LogRow(BaseModel):
    id: int
    customer_id: int
    created_at: datetime
    latency_ms: float
    model_version: str
    products: list[str] = Field(description="Names of the recommended products, best first")
    filtered: list[Filtered]


class RandomCustomer(BaseModel):
    customer_id: int


class ModelResult(BaseModel):
    model: str
    map_adders: float
    ci95: tuple[float, float] = Field(
        description="Per-model bootstrap interval; descriptive, added after the freeze"
    )


class Comparison(BaseModel):
    a: str
    b: str
    mean_difference: float
    ci95: tuple[float, float]


class SliceResult(BaseModel):
    group: str
    n: int
    map_lightgbm: float
    map_reactivation: float


class AblationResult(BaseModel):
    group: str
    dropped_features: int
    map_drop: float
    ci95: tuple[float, float]


class Report(BaseModel):
    k: int
    test_month: str
    customers: int
    adders: int
    models: list[ModelResult]
    comparisons: list[Comparison] = Field(description="Pre-registered paired differences, A - B")
    add_type_slice: list[SliceResult]
    ablation_split: str
    ablation_full_map: float
    ablation: list[AblationResult]
    notes: list[str]


class Health(BaseModel):
    status: str
    model_version: str
    features_month: str
    database: str


# ---------- service ----------


def row_to_features(row: dict[str, Any]) -> np.ndarray:
    """(1, features) float32 matrix from one customer_features row.

    Must equal models.gbm.feature_matrix for the same customer (unit-tested).
    """
    values = [SEGMENT_CODES.get(row[n]) if n == "segment" else row[n] for n in db.FEATURES]
    return np.array([[np.nan if v is None else v for v in values]], dtype=np.float32)


@dataclass
class Service:
    """Everything created at startup and shared by all requests."""

    booster: lgb.Booster
    engine: Engine
    settings: Settings
    model_version: str
    report: Report | None = None  # None when the saved metric files are not available

    @property
    def features_month(self) -> str:
        return f"{self.settings.serving_month:%Y-%m}"

    @property
    def recommended_for(self) -> str:
        month = self.settings.serving_month
        return f"{date(month.year + month.month // 12, month.month % 12 + 1, 1):%Y-%m}"

    def customer_row(self, customer_id: int) -> dict[str, Any] | None:
        query = select(db.customer_features).where(
            db.customer_features.c.customer_id == customer_id
        )
        with self.engine.connect() as connection:
            row = connection.execute(query).mappings().first()
        return dict(row) if row is not None else None

    def recommend(self, row: dict[str, Any]) -> tuple[list[Recommendation], list[Filtered]]:
        """The top products after the business rules, and what the rules removed."""
        top_n = self.settings.top_n
        features = row_to_features(row)
        held = np.array([[row[p] or 0 for p in PRODUCT_COLS]])
        model_scores = mask_held(gbm_scores(self.booster, features), held)
        scores, filtered = model_scores, []
        if self.settings.rules:
            age = np.array([np.nan if row["age"] is None else row["age"]], dtype=float)
            blocked = blocked_by(age, self.settings.rules)[0]
            scores = np.where(blocked == NOT_BLOCKED, model_scores, -np.inf)
            # Filtered = the model had it in the top N and a rule took it out.
            filtered = [
                Filtered(product=PRODUCT_COLS[i], rule=RULE_NAMES[blocked[i]])
                for i in top_k(model_scores, top_n)[0]
                if i != EMPTY and blocked[i] != NOT_BLOCKED
            ]
        picked = [int(i) for i in top_k(scores, top_n)[0] if i != EMPTY]
        shap = contributions(self.booster, features) if picked else None

        def reasons(index: int, group: str) -> list[dict[str, Any]]:
            return top_reasons(
                shap[index, :-1],
                db.FEATURES,
                features[0],
                PRODUCT_COLS[index],
                group,
                self.settings.n_reasons,
            )

        recommendations = [
            Recommendation(
                rank=rank,
                product=PRODUCT_COLS[index],
                name=PRODUCT_NAMES[PRODUCT_COLS[index]],
                score=round(float(scores[0, index]), 6),
                customer_reasons=reasons(index, CUSTOMER),
                internal_factors=reasons(index, INTERNAL),
            )
            for rank, index in enumerate(picked, start=1)
        ]
        return recommendations, filtered

    def log(
        self,
        customer_id: int,
        recommendations: list[Recommendation],
        filtered: list[Filtered],
        latency: float,
    ) -> int:
        statement = (
            insert(db.recommendation_log)
            .values(
                customer_id=customer_id,
                recommendations=[r.model_dump() for r in recommendations],
                filtered=[f.model_dump() for f in filtered],
                model_version=self.model_version,
                latency_ms=latency,
            )
            .returning(db.recommendation_log.c.id)
        )
        with self.engine.begin() as connection:
            return int(connection.execute(statement).scalar_one())


def load_report(files: dict[str, Path], test_month: str) -> Report | None:
    """The report page's numbers, read from the saved metric files. Nothing is recomputed."""
    if not files or not all(path.exists() for path in files.values()):
        return None
    test, stats, ablation, cis = (
        json.loads(files[name].read_text())
        for name in ("test_metrics", "stats", "ablation", "model_cis")
    )
    k = test["k"]
    return Report(
        k=k,
        test_month=test_month,
        customers=test["customers"],
        adders=test["adders"],
        models=[
            ModelResult(model=name, map_adders=values[f"map@{k}"], ci95=values["ci95"])
            for name, values in cis["models"].items()
        ],
        comparisons=[
            Comparison(a=c["a"], b=c["b"], mean_difference=c["mean_difference"], ci95=c["ci95"])
            for c in stats["comparisons"]
        ],
        add_type_slice=[
            SliceResult(**{key: row[key] for key in SliceResult.model_fields})
            for row in stats["slices_lightgbm_vs_reactivation"]["add_type"]
        ],
        ablation_split=ablation["split"],
        ablation_full_map=ablation["full_model"][f"map@{k}"],
        ablation=[
            AblationResult(
                group=group,
                dropped_features=values["dropped_features"],
                map_drop=values[f"map@{k}_drop"],
                ci95=values[f"map@{k}_drop_ci95"],
            )
            for group, values in ablation["ablations"].items()
        ],
        notes=[
            "All numbers are for the unfiltered model ranking on customers who add a product.",
            "The test month was scored once, after the models were frozen.",
            "Per-model intervals are descriptive and were added after the freeze; "
            "the pre-registered tests are the paired differences.",
            "The ablation was run on the validation month.",
        ],
    )


def load_service(settings: Settings) -> Service:
    sha256 = hashlib.sha256(settings.model_file.read_bytes()).hexdigest()
    frozen = json.loads(settings.frozen_hashes_file.read_text())["model_sha256"]
    recorded = frozen[settings.model_file.name]
    if sha256 != recorded:
        raise RuntimeError(
            f"{settings.model_file} is not the frozen model: SHA-256 {sha256[:12]}... "
            f"does not match the recorded {recorded[:12]}..."
        )
    return Service(
        booster=lgb.Booster(model_file=settings.model_file),
        engine=db.make_engine(settings.database_url),
        settings=settings,
        model_version=f"lightgbm-{sha256[:12]}",
        report=load_report(settings.report_files, settings.test_month),
    )


# ---------- app ----------


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Tests pass their own settings; production reads the environment.

    uvicorn calls this as a factory, so importing this module has no side effects.
    """
    settings = settings if settings is not None else load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = load_service(settings)
        yield
        app.state.service.engine.dispose()

    app = FastAPI(title="Next-best banking product recommender", lifespan=lifespan)
    # Browsers may call this API only from the frontend's own origin.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.frontend_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def not_found(service: Service, customer_id: int) -> HTTPException:
        return HTTPException(
            status_code=404,
            detail=(
                f"Customer {customer_id} not found. Recommendations exist only for "
                f"customers with a record in {service.features_month}."
            ),
        )

    @app.get("/health", response_model=Health)
    def health(request: Request) -> JSONResponse:
        service: Service = request.app.state.service
        try:
            with service.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            database = "ok"
        except SQLAlchemyError:
            database = "unavailable"
        body = Health(
            status="ok" if database == "ok" else "degraded",
            model_version=service.model_version,
            features_month=service.features_month,
            database=database,
        )
        return JSONResponse(body.model_dump(), status_code=200 if database == "ok" else 503)

    @app.get("/recommend/{customer_id}")
    def recommend(customer_id: int, request: Request) -> RecommendationResponse:
        service: Service = request.app.state.service
        started = time.perf_counter()
        row = service.customer_row(customer_id)
        if row is None:
            raise not_found(service, customer_id)
        recommendations, filtered = service.recommend(row)
        # Time to fetch the features, score and explain; the log write itself is not included.
        latency_ms = (time.perf_counter() - started) * 1000
        log_id = service.log(customer_id, recommendations, filtered, latency_ms)
        return RecommendationResponse(
            log_id=log_id,
            customer_id=customer_id,
            features_month=service.features_month,
            recommended_for=service.recommended_for,
            model_version=service.model_version,
            recommendations=recommendations,
            filtered=filtered,
        )

    @app.get("/customers/random")
    def random_customer(request: Request) -> RandomCustomer:
        """A random existing customer id, for the demo's Random button."""
        service: Service = request.app.state.service
        ids = db.customer_features.c.customer_id
        with service.engine.connect() as connection:
            low, high = connection.execute(select(func.min(ids), func.max(ids))).one()
            if low is None:
                raise HTTPException(404, "The customer table is empty.")
            # First id at or above a random point: one index lookup, no full scan.
            picked = connection.execute(
                select(ids).where(ids >= random.randint(low, high)).order_by(ids).limit(1)
            ).scalar_one()
        return RandomCustomer(customer_id=picked)

    @app.get("/customers/{customer_id}")
    def customer(customer_id: int, request: Request) -> Customer:
        service: Service = request.app.state.service
        row = service.customer_row(customer_id)
        if row is None:
            raise not_found(service, customer_id)
        age = np.array([np.nan if row["age"] is None else row["age"]], dtype=float)
        return Customer(
            customer_id=customer_id,
            features_month=service.features_month,
            age_band=str(age_band(age, service.settings.age_bands)[0]),
            tenure_months=row["tenure_months"],
            holdings=[
                Holding(product=p, name=PRODUCT_NAMES[p]) for p in PRODUCT_COLS if row[p] == 1
            ],
        )

    @app.post("/feedback", status_code=201)
    def feedback(body: FeedbackIn, request: Request) -> FeedbackOut:
        service: Service = request.app.state.service
        log = db.recommendation_log
        try:
            with service.engine.begin() as connection:
                recommended = connection.execute(
                    select(log.c.recommendations).where(log.c.id == body.log_id)
                ).scalar_one_or_none()
                if recommended is None:
                    raise HTTPException(404, f"Recommendation log {body.log_id} not found.")
                if body.product not in {r["product"] for r in recommended}:
                    raise HTTPException(
                        422, f"Product {body.product} was not recommended in log {body.log_id}."
                    )
                feedback_id = connection.execute(
                    insert(db.feedback).values(**body.model_dump()).returning(db.feedback.c.id)
                ).scalar_one()
        except IntegrityError:
            raise HTTPException(
                409, f"Feedback for {body.product} in log {body.log_id} already exists."
            ) from None
        return FeedbackOut(id=int(feedback_id), **body.model_dump())

    @app.get("/logs")
    def logs(request: Request, limit: int = Query(default=20, ge=1, le=100)) -> list[LogRow]:
        """The latest recommendation_log rows, newest first."""
        service: Service = request.app.state.service
        log = db.recommendation_log
        with service.engine.connect() as connection:
            rows = connection.execute(select(log).order_by(log.c.id.desc()).limit(limit))
            return [
                LogRow(
                    id=row["id"],
                    customer_id=row["customer_id"],
                    created_at=row["created_at"],
                    latency_ms=round(row["latency_ms"], 3),
                    model_version=row["model_version"],
                    products=[r["name"] for r in row["recommendations"]],
                    filtered=row["filtered"],
                )
                for row in rows.mappings()
            ]

    @app.get("/report")
    def report(request: Request) -> Report:
        """Saved offline results for the report page. Read from JSON; nothing is recomputed."""
        service: Service = request.app.state.service
        if service.report is None:
            raise HTTPException(503, "The saved metric files are not available.")
        return service.report

    @app.get("/stats")
    def stats(request: Request) -> Stats:
        service: Service = request.app.state.service
        latency = db.recommendation_log.c.latency_ms
        accepted = db.feedback.c.accepted
        with service.engine.connect() as connection:
            requests, p50, p95 = connection.execute(
                select(
                    func.count(),
                    func.percentile_cont(0.5).within_group(latency),
                    func.percentile_cont(0.95).within_group(latency),
                ).select_from(db.recommendation_log)
            ).one()
            counts = dict(
                connection.execute(select(accepted, func.count()).group_by(accepted)).all()
            )
        return Stats(
            requests=requests,
            latency_ms_p50=None if p50 is None else round(p50, 3),
            latency_ms_p95=None if p95 is None else round(p95, 3),
            feedback_accepted=counts.get(True, 0),
            feedback_rejected=counts.get(False, 0),
        )

    return app
