"""Add deployment idempotency columns and active deployment partial unique index.

Revision ID: 0003_add_deployment_idempotency_and_active_constraint
Revises: 0002_add_ground_truth_perf_metrics
Create Date: 2026-12-16 13:35:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_add_deployment_idempotency_and_active_constraint"
down_revision: str | None = "0002_add_ground_truth_perf_metrics"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "deployments",
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "deployments",
        sa.Column("request_hash", sa.String(length=64), nullable=True),
    )

    # Defensive deduplication: if legacy rows ever contain multiple ACTIVE deployments
    # for the same (model_id, environment), keep only the most recently updated row ACTIVE.
    op.execute(
        sa.text(
            """
            UPDATE deployments
            SET status = 'INACTIVE'
            WHERE status = 'ACTIVE'
              AND id NOT IN (
                  SELECT id FROM (
                      SELECT d1.id
                      FROM deployments d1
                      WHERE d1.status = 'ACTIVE'
                        AND NOT EXISTS (
                            SELECT 1
                            FROM deployments d2
                            WHERE d2.model_id = d1.model_id
                              AND d2.environment = d1.environment
                              AND d2.status = 'ACTIVE'
                              AND (
                                  d2.updated_at > d1.updated_at
                                  OR (
                                      d2.updated_at = d1.updated_at
                                      AND d2.created_at > d1.created_at
                                  )
                                  OR (
                                      d2.updated_at = d1.updated_at
                                      AND d2.created_at = d1.created_at
                                      AND CAST(d2.id AS TEXT) > CAST(d1.id AS TEXT)
                                  )
                              )
                        )
                  ) AS keep_active
              )
            """
        )
    )

    op.create_index(
        "uq_deployments_model_idempotency",
        "deployments",
        ["model_id", "idempotency_key"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
        sqlite_where=sa.text("idempotency_key IS NOT NULL"),
    )
    op.create_index(
        "uq_deployments_active_model_env",
        "deployments",
        ["model_id", "environment"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE'"),
        sqlite_where=sa.text("status = 'ACTIVE'"),
    )


def downgrade() -> None:
    op.drop_index("uq_deployments_active_model_env", table_name="deployments")
    op.drop_index("uq_deployments_model_idempotency", table_name="deployments")
    op.drop_column("deployments", "request_hash")
    op.drop_column("deployments", "idempotency_key")
