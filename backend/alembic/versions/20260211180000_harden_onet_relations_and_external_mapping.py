"""harden onet relation enum and canonical external mapping

Revision ID: 20260211180000
Revises: 20260211173000
Create Date: 2026-02-11 18:00:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260211180000"
down_revision = "20260211173000"
branch_labels = None
depends_on = None


onet_relation_type = sa.Enum(
    "BROADER",
    "NARROWER",
    "RELATED",
    "REQUIRES",
    "USED_BY",
    name="onet_relation_type",
    native_enum=False,
)

external_skill_provider = sa.Enum(
    "ESCO",
    "ONET",
    name="external_skill_provider",
    native_enum=False,
)


def upgrade() -> None:
    op.drop_table("onet_concept_relations")
    onet_relation_type.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "onet_concept_relations",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("subject_concept_id", sa.Integer(), sa.ForeignKey("onet_concepts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("relation_type", onet_relation_type, nullable=False),
        sa.Column("object_concept_id", sa.Integer(), sa.ForeignKey("onet_concepts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=True),
        sa.UniqueConstraint(
            "subject_concept_id",
            "relation_type",
            "object_concept_id",
            "source",
            name="uq_onet_concept_relations_unique_edge",
        ),
    )
    op.create_index("ix_onet_concept_relations_subject", "onet_concept_relations", ["subject_concept_id"], unique=False)
    op.create_index("ix_onet_concept_relations_object", "onet_concept_relations", ["object_concept_id"], unique=False)
    op.create_index("ix_onet_concept_relations_type", "onet_concept_relations", ["relation_type"], unique=False)

    external_skill_provider.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "skill_external_mappings",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("canonical_id", sa.Integer(), sa.ForeignKey("skill_canonicals.id", ondelete="CASCADE"), nullable=False),
        sa.Column("provider", external_skill_provider, nullable=False),
        sa.Column("external_key", sa.Text(), nullable=False),
        sa.Column("external_label", sa.Text(), nullable=False),
        sa.Column("external_type", sa.String(length=64), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("is_primary", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.UniqueConstraint("provider", "external_key", name="uq_skill_external_provider_key"),
    )
    op.create_index("ix_skill_external_mappings_canonical_id", "skill_external_mappings", ["canonical_id"], unique=False)
    op.create_index("ix_skill_external_mappings_provider", "skill_external_mappings", ["provider"], unique=False)
    op.create_index("ix_skill_external_mappings_external_key", "skill_external_mappings", ["external_key"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_skill_external_mappings_external_key", table_name="skill_external_mappings")
    op.drop_index("ix_skill_external_mappings_provider", table_name="skill_external_mappings")
    op.drop_index("ix_skill_external_mappings_canonical_id", table_name="skill_external_mappings")
    op.drop_table("skill_external_mappings")
    external_skill_provider.drop(op.get_bind(), checkfirst=True)

    op.drop_index("ix_onet_concept_relations_type", table_name="onet_concept_relations")
    op.drop_index("ix_onet_concept_relations_object", table_name="onet_concept_relations")
    op.drop_index("ix_onet_concept_relations_subject", table_name="onet_concept_relations")
    op.drop_table("onet_concept_relations")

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
    onet_relation_type.drop(op.get_bind(), checkfirst=True)
