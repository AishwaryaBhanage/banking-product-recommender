"""Database tables (SQLAlchemy Core). The schema is created by the Alembic migrations.

customer_features    one row per customer: the 80 model features for the serving month
recommendation_log   one row per answered /recommend request
feedback             accept / reject for one product of one logged recommendation
"""

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Identity,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Table,
    UniqueConstraint,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import TypeEngine

from bank_recsys.models.gbm import feature_names

metadata = MetaData()

# The feature list is fixed by the frozen model, so it is fixed here too.
FEATURES: list[str] = feature_names()
_SPECIAL_TYPES: dict[str, TypeEngine] = {
    "income": Float(),
    "segment": String(32),
    "tenure_months": Integer(),
}


def feature_columns() -> list[Column]:
    """One nullable column per model feature. Flags and small counts are SMALLINT."""
    return [
        Column(name, _SPECIAL_TYPES.get(name, SmallInteger()), nullable=True) for name in FEATURES
    ]


customer_features = Table(
    "customer_features",
    metadata,
    Column("customer_id", Integer, primary_key=True, autoincrement=False),
    *feature_columns(),
)

recommendation_log = Table(
    "recommendation_log",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("customer_id", Integer, nullable=False, index=True),
    Column("recommendations", JSONB, nullable=False),  # ranked products with scores
    # Products a business rule removed from the top N: [{"product": ..., "rule": ...}]
    Column("filtered", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("model_version", String(64), nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

feedback = Table(
    "feedback",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("log_id", BigInteger, ForeignKey("recommendation_log.id"), nullable=False, index=True),
    Column("product", String(32), nullable=False),
    Column("accepted", Boolean, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("log_id", "product", name="uq_feedback_log_product"),
)


def make_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True, connect_args={"connect_timeout": 3})
