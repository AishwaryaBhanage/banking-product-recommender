"""Initial tables: customer_features, recommendation_log, feedback.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

from bank_recsys.api.db import feature_columns

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # One column per model feature. The list is fixed by the frozen model.
    op.create_table(
        "customer_features",
        sa.Column("customer_id", sa.Integer, primary_key=True, autoincrement=False),
        *feature_columns(),
    )
    op.create_table(
        "recommendation_log",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("customer_id", sa.Integer, nullable=False),
        sa.Column("recommendations", JSONB, nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("latency_ms", sa.Float, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_recommendation_log_customer_id", "recommendation_log", ["customer_id"])
    op.create_table(
        "feedback",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("log_id", sa.BigInteger, sa.ForeignKey("recommendation_log.id"), nullable=False),
        sa.Column("product", sa.String(32), nullable=False),
        sa.Column("accepted", sa.Boolean, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.UniqueConstraint("log_id", "product", name="uq_feedback_log_product"),
    )
    op.create_index("ix_feedback_log_id", "feedback", ["log_id"])


def downgrade() -> None:
    op.drop_table("feedback")
    op.drop_table("recommendation_log")
    op.drop_table("customer_features")
