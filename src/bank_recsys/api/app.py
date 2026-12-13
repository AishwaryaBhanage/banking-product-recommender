"""FastAPI service: top products for one customer from the frozen LightGBM.

Run with:  uvicorn bank_recsys.api.app:app

The model and the serving-month feature table are loaded once at startup.
Startup fails if the model file is not the frozen one.
"""

import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from bank_recsys.config import load_config
from bank_recsys.data.schema import PRODUCT_COLS, PRODUCT_NAMES
from bank_recsys.evaluation.metrics import EMPTY, top_k
from bank_recsys.models.baselines import mask_held
from bank_recsys.models.gbm import feature_matrix, gbm_scores
from bank_recsys.split import parse_month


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


class RecommendationResponse(BaseModel):
    customer_id: int
    features_month: str = Field(description="Month the customer's features are read from")
    recommended_for: str = Field(description="Month the recommendations are for")
    model_version: str
    recommendations: list[Recommendation] = Field(
        description="Best first. Products already held are never included."
    )


class Health(BaseModel):
    status: str
    model_version: str
    features_month: str
    customers: int


@dataclass
class Service:
    """Everything loaded at startup and shared by all requests."""

    booster: lgb.Booster
    features: pl.DataFrame  # one row per customer, sorted by customer_id
    customer_ids: np.ndarray  # sorted, for binary search
    model_version: str
    features_month: date
    window: int
    top_n: int

    @property
    def recommended_for(self) -> date:
        month = self.features_month
        return date(month.year + month.month // 12, month.month % 12 + 1, 1)

    def recommend(self, customer_id: int) -> list[Recommendation] | None:
        """Top products for one customer, or None if the customer is unknown."""
        row = int(np.searchsorted(self.customer_ids, customer_id))
        if row >= len(self.customer_ids) or self.customer_ids[row] != customer_id:
            return None
        customer = self.features.slice(row, 1)
        held = customer.select(PRODUCT_COLS).to_numpy()
        features = feature_matrix(customer, PRODUCT_COLS, self.window)
        scores = mask_held(gbm_scores(self.booster, features), held)
        return [
            Recommendation(
                rank=rank,
                product=PRODUCT_COLS[index],
                name=PRODUCT_NAMES[PRODUCT_COLS[index]],
                score=round(float(scores[0, index]), 6),
            )
            for rank, index in enumerate(top_k(scores, self.top_n)[0], start=1)
            if index != EMPTY
        ]


def load_service(cfg: dict[str, Any]) -> Service:
    api_cfg = cfg["api"]
    model_file = Path(api_cfg["model_file"])
    sha256 = hashlib.sha256(model_file.read_bytes()).hexdigest()
    frozen = json.loads(Path(api_cfg["frozen_hashes_file"]).read_text())["model_sha256"]
    if sha256 != frozen[model_file.name]:
        raise RuntimeError(
            f"{model_file} is not the frozen model: SHA-256 {sha256[:12]}... does not match "
            f"the recorded {frozen[model_file.name][:12]}..."
        )
    features = pl.read_parquet(api_cfg["features_file"]).sort("customer_id")
    return Service(
        booster=lgb.Booster(model_file=model_file),
        features=features,
        customer_ids=features["customer_id"].to_numpy(),
        model_version=f"lightgbm-{sha256[:12]}",
        features_month=parse_month(api_cfg["serving_month"]),
        window=cfg["features"]["history_window"],
        top_n=api_cfg["top_n"],
    )


def create_app(cfg: dict[str, Any] | None = None) -> FastAPI:
    """Build the app. Tests pass their own config; production reads configs/config.yaml."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = load_service(cfg if cfg is not None else load_config())
        yield

    app = FastAPI(title="Next-best banking product recommender", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> Health:
        service: Service = request.app.state.service
        return Health(
            status="ok",
            model_version=service.model_version,
            features_month=f"{service.features_month:%Y-%m}",
            customers=len(service.customer_ids),
        )

    @app.get("/recommend/{customer_id}")
    def recommend(customer_id: int, request: Request) -> RecommendationResponse:
        service: Service = request.app.state.service
        recommendations = service.recommend(customer_id)
        if recommendations is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Customer {customer_id} not found. Recommendations exist only for "
                    f"customers with a record in {service.features_month:%Y-%m}."
                ),
            )
        return RecommendationResponse(
            customer_id=customer_id,
            features_month=f"{service.features_month:%Y-%m}",
            recommended_for=f"{service.recommended_for:%Y-%m}",
            model_version=service.model_version,
            recommendations=recommendations,
        )

    return app


app = create_app()
