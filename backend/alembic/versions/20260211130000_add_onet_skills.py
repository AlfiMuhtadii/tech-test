"""add onet_skills

Revision ID: 20260211130000
Revises: 20260211120000
Create Date: 2026-02-11 20:10:00.000000
"""

from alembic import op
import sqlalchemy as sa


revision = "20260211130000"
down_revision = "20260211120000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "onet_skills",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("label_norm", sa.Text(), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=True),
        sa.Column("onet_soc_code", sa.String(length=16), nullable=True),
        sa.Column("element_id", sa.String(length=32), nullable=True),
        sa.Column("scale_id", sa.String(length=8), nullable=True),
        sa.Column("data_value", sa.String(length=16), nullable=True),
    )
    op.create_index("ix_onet_skills_label", "onet_skills", ["label"])
    op.create_index("ix_onet_skills_label_norm", "onet_skills", ["label_norm"])


def downgrade() -> None:
    op.drop_index("ix_onet_skills_label_norm", table_name="onet_skills")
    op.drop_index("ix_onet_skills_label", table_name="onet_skills")
    op.drop_table("onet_skills")
