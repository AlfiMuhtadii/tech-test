"""add governance for canonical mappings and ontology snapshots

Revision ID: 20260211183000
Revises: 20260211180000
Create Date: 2026-02-11 18:30:00
"""

from alembic import op
import sqlalchemy as sa


revision = "20260211183000"
down_revision = "20260211180000"
branch_labels = None
depends_on = None


mapping_decision_source = sa.Enum("AUTO", "OVERRIDE", name="mapping_decision_source", native_enum=False)


def upgrade() -> None:
    mapping_decision_source.create(op.get_bind(), checkfirst=True)

    op.add_column(
        "skill_external_mappings",
        sa.Column("decision_source", mapping_decision_source, nullable=False, server_default="AUTO"),
    )
    op.add_column(
        "skill_external_mappings",
        sa.Column("ontology_version", sa.String(length=64), nullable=True),
    )

    op.create_table(
        "canonical_skill_overrides",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("canonical_id", sa.Integer(), sa.ForeignKey("skill_canonicals.id", ondelete="CASCADE"), nullable=False),
        sa.Column("locked_primary_provider", sa.Enum("ESCO", "ONET", name="external_skill_provider", native_enum=False), nullable=False),
        sa.Column("locked_external_key", sa.Text(), nullable=False),
        sa.Column("reviewer", sa.String(length=128), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.UniqueConstraint("canonical_id", name="uq_canonical_skill_overrides_canonical_id"),
    )
    op.create_index(
        "ix_canonical_skill_overrides_provider_key",
        "canonical_skill_overrides",
        ["locked_primary_provider", "locked_external_key"],
        unique=False,
    )

    op.create_table(
        "ontology_snapshots",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("version_tag", sa.String(length=64), nullable=False),
        sa.Column("taxonomy_provider", sa.String(length=32), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("CURRENT_TIMESTAMP")),
        sa.UniqueConstraint("version_tag", name="uq_ontology_snapshots_version_tag"),
    )


def downgrade() -> None:
    op.drop_table("ontology_snapshots")

    op.drop_index("ix_canonical_skill_overrides_provider_key", table_name="canonical_skill_overrides")
    op.drop_table("canonical_skill_overrides")

    op.drop_column("skill_external_mappings", "ontology_version")
    op.drop_column("skill_external_mappings", "decision_source")
    mapping_decision_source.drop(op.get_bind(), checkfirst=True)
