"""add abstract skill reviews table

Revision ID: 20260211190000
Revises: 20260211183000
Create Date: 2026-02-11 19:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "20260211190000"
down_revision: Union[str, None] = "20260211183000"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


human_review_decision = postgresql.ENUM("ACCEPT", "REJECT", "SKIP", name="human_review_decision", create_type=False)


def upgrade() -> None:
    human_review_decision.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "abstract_skill_reviews",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("gap_analysis_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("skill_key", sa.String(length=255), nullable=False),
        sa.Column("skill_label", sa.String(length=255), nullable=False),
        sa.Column("system_decision", sa.String(length=16), nullable=True),
        sa.Column("human_decision", human_review_decision, nullable=False),
        sa.Column("role_score", sa.Float(), nullable=True),
        sa.Column("role_low", sa.Float(), nullable=True),
        sa.Column("role_high", sa.Float(), nullable=True),
        sa.Column("reviewer", sa.String(length=128), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["gap_analysis_id"], ["gap_analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("gap_analysis_id", "skill_key", name="uq_abstract_skill_review_gap_skill"),
    )
    op.create_index("ix_abstract_skill_reviews_gap_analysis_id", "abstract_skill_reviews", ["gap_analysis_id"], unique=False)
    op.create_index("ix_abstract_skill_reviews_skill_key", "abstract_skill_reviews", ["skill_key"], unique=False)
    op.create_index("ix_abstract_skill_reviews_reviewed_at", "abstract_skill_reviews", ["reviewed_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_abstract_skill_reviews_reviewed_at", table_name="abstract_skill_reviews")
    op.drop_index("ix_abstract_skill_reviews_skill_key", table_name="abstract_skill_reviews")
    op.drop_index("ix_abstract_skill_reviews_gap_analysis_id", table_name="abstract_skill_reviews")
    op.drop_table("abstract_skill_reviews")
    human_review_decision.drop(op.get_bind(), checkfirst=True)
