"""add onet concept tables

Revision ID: 20260211173000
Revises: 20260211150000
Create Date: 2026-02-11 17:30:00
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "20260211173000"
down_revision = "20260211150000"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "onet_concepts",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("concept_key", sa.String(length=255), nullable=False),
        sa.Column("concept_type", sa.String(length=32), nullable=False),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("label_norm", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("onet_soc_code", sa.String(length=16), nullable=True),
        sa.Column("element_id", sa.String(length=32), nullable=True),
        sa.Column("scale_id", sa.String(length=8), nullable=True),
        sa.Column("data_value", sa.String(length=16), nullable=True),
        sa.UniqueConstraint("concept_key", name="uq_onet_concepts_concept_key"),
    )
    op.create_index("ix_onet_concepts_label_norm", "onet_concepts", ["label_norm"], unique=False)
    op.create_index("ix_onet_concepts_concept_type", "onet_concepts", ["concept_type"], unique=False)
    op.create_index("ix_onet_concepts_element_id", "onet_concepts", ["element_id"], unique=False)

    op.create_table(
        "onet_concept_aliases",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("concept_id", sa.Integer(), sa.ForeignKey("onet_concepts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("alias_text", sa.Text(), nullable=False),
        sa.Column("alias_norm", sa.Text(), nullable=False),
        sa.UniqueConstraint("concept_id", "alias_norm", name="uq_onet_concept_aliases_concept_alias_norm"),
    )
    op.create_index("ix_onet_concept_aliases_alias_norm", "onet_concept_aliases", ["alias_norm"], unique=False)

    op.create_table(
        "onet_concept_relations",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("subject_concept_id", sa.Integer(), sa.ForeignKey("onet_concepts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("predicate", sa.String(length=48), nullable=False),
        sa.Column("object_concept_id", sa.Integer(), sa.ForeignKey("onet_concepts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=True),
        sa.UniqueConstraint(
            "subject_concept_id",
            "predicate",
            "object_concept_id",
            "source",
            name="uq_onet_concept_relations_unique_edge",
        ),
    )
    op.create_index("ix_onet_concept_relations_subject", "onet_concept_relations", ["subject_concept_id"], unique=False)
    op.create_index("ix_onet_concept_relations_object", "onet_concept_relations", ["object_concept_id"], unique=False)
    op.create_index("ix_onet_concept_relations_predicate", "onet_concept_relations", ["predicate"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_onet_concept_relations_predicate", table_name="onet_concept_relations")
    op.drop_index("ix_onet_concept_relations_object", table_name="onet_concept_relations")
    op.drop_index("ix_onet_concept_relations_subject", table_name="onet_concept_relations")
    op.drop_table("onet_concept_relations")

    op.drop_index("ix_onet_concept_aliases_alias_norm", table_name="onet_concept_aliases")
    op.drop_table("onet_concept_aliases")

    op.drop_index("ix_onet_concepts_element_id", table_name="onet_concepts")
    op.drop_index("ix_onet_concepts_concept_type", table_name="onet_concepts")
    op.drop_index("ix_onet_concepts_label_norm", table_name="onet_concepts")
    op.drop_table("onet_concepts")
