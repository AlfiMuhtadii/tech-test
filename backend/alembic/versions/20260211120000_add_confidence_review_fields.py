"""add confidence and review fields

Revision ID: 20260211120000
Revises: 20260211090000
Create Date: 2026-02-11
"""
from alembic import op
import sqlalchemy as sa


revision = "20260211120000"
down_revision = "20260211090000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("gap_results", sa.Column("confidence_score", sa.Float(), nullable=True))
    op.add_column("gap_results", sa.Column("decision", sa.String(length=32), nullable=True))
    op.add_column("gap_results", sa.Column("review_required", sa.Boolean(), nullable=True))
    op.add_column("gap_results", sa.Column("review_reasons", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("gap_results", "review_reasons")
    op.drop_column("gap_results", "review_required")
    op.drop_column("gap_results", "decision")
    op.drop_column("gap_results", "confidence_score")
