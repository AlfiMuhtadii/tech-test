"""add onet skill kind discriminator

Revision ID: 20260211133000
Revises: 20260211130000
Create Date: 2026-02-11 21:30:00.000000
"""

from alembic import op
import sqlalchemy as sa


revision = "20260211133000"
down_revision = "20260211130000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "onet_skills",
        sa.Column("skill_kind", sa.String(length=32), nullable=True),
    )
    op.execute(
        """
        UPDATE onet_skills
        SET skill_kind = CASE
            WHEN source = 'technology' THEN 'technology'
            ELSE 'general'
        END
        """
    )
    op.alter_column("onet_skills", "skill_kind", nullable=False)
    op.create_index("ix_onet_skills_skill_kind", "onet_skills", ["skill_kind"])


def downgrade() -> None:
    op.drop_index("ix_onet_skills_skill_kind", table_name="onet_skills")
    op.drop_column("onet_skills", "skill_kind")
