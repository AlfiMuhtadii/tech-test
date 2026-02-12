"""Remove skill category columns from gap_results.

Revision ID: 20260211090000
Revises: 20260210231000
Create Date: 2026-02-11 09:00:00
"""

from alembic import op
import sqlalchemy as sa

revision = "20260211090000"
down_revision = "20260210231000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("gap_results") as batch:
        batch.drop_column("hard_skills_missing")
        batch.drop_column("soft_skills_missing")
        batch.drop_column("technical_skills_missing")
        batch.drop_column("transversal_soft_skills_missing")
        batch.drop_column("language_skills_missing")


def downgrade() -> None:
    with op.batch_alter_table("gap_results") as batch:
        batch.add_column(sa.Column("hard_skills_missing", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("soft_skills_missing", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("technical_skills_missing", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("transversal_soft_skills_missing", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("language_skills_missing", sa.JSON(), nullable=True))

