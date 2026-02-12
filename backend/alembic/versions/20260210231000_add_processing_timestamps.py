"""add processing timestamps to gap_analyses

Revision ID: 20260210231000
Revises: 20260210230000
Create Date: 2026-02-10 23:10:00
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect


# revision identifiers, used by Alembic.
revision = "20260210231000"
down_revision = "20260210230000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    cols = {c["name"] for c in inspector.get_columns("gap_analyses")}
    if "processing_started_at" not in cols:
        op.add_column(
            "gap_analyses",
            sa.Column("processing_started_at", sa.DateTime(timezone=True), nullable=True),
        )
    if "last_error_at" not in cols:
        op.add_column(
            "gap_analyses",
            sa.Column("last_error_at", sa.DateTime(timezone=True), nullable=True),
        )


def downgrade() -> None:
    op.drop_column("gap_analyses", "last_error_at")
    op.drop_column("gap_analyses", "processing_started_at")
