"""add skill ontology tables

Revision ID: 20260211150000
Revises: 20260211133000
Create Date: 2026-02-11 23:50:00.000000
"""

from alembic import op
import sqlalchemy as sa


revision = "20260211150000"
down_revision = "20260211133000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "skill_canonicals",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("canonical_key", sa.Text(), nullable=False, unique=True),
        sa.Column("canonical_label", sa.Text(), nullable=False),
    )
    op.create_index("ix_skill_canonicals_canonical_key", "skill_canonicals", ["canonical_key"])

    op.create_table(
        "skill_aliases",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("canonical_id", sa.Integer(), sa.ForeignKey("skill_canonicals.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_key", sa.Text(), nullable=False),
        sa.Column("source_label", sa.Text(), nullable=False),
        sa.UniqueConstraint("source", "source_key", name="uq_skill_alias_source_key"),
    )
    op.create_index("ix_skill_aliases_source_key", "skill_aliases", ["source_key"])
    op.create_index("ix_skill_aliases_canonical_id", "skill_aliases", ["canonical_id"])

    op.create_table(
        "skill_relations",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("parent_canonical_id", sa.Integer(), sa.ForeignKey("skill_canonicals.id", ondelete="CASCADE"), nullable=False),
        sa.Column("child_canonical_id", sa.Integer(), sa.ForeignKey("skill_canonicals.id", ondelete="CASCADE"), nullable=False),
        sa.Column("relation_type", sa.String(length=32), nullable=False, server_default="narrower_than"),
        sa.UniqueConstraint(
            "parent_canonical_id",
            "child_canonical_id",
            "relation_type",
            name="uq_skill_relation_triplet",
        ),
    )
    op.create_index("ix_skill_relations_parent", "skill_relations", ["parent_canonical_id"])
    op.create_index("ix_skill_relations_child", "skill_relations", ["child_canonical_id"])


def downgrade() -> None:
    op.drop_index("ix_skill_relations_child", table_name="skill_relations")
    op.drop_index("ix_skill_relations_parent", table_name="skill_relations")
    op.drop_table("skill_relations")

    op.drop_index("ix_skill_aliases_canonical_id", table_name="skill_aliases")
    op.drop_index("ix_skill_aliases_source_key", table_name="skill_aliases")
    op.drop_table("skill_aliases")

    op.drop_index("ix_skill_canonicals_canonical_key", table_name="skill_canonicals")
    op.drop_table("skill_canonicals")

