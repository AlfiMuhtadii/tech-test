from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Enum, Float, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ExternalSkillProvider(str, enum.Enum):
    ESCO = "ESCO"
    ONET = "ONET"


class MappingDecisionSource(str, enum.Enum):
    AUTO = "AUTO"
    OVERRIDE = "OVERRIDE"


class SkillCanonical(Base):
    __tablename__ = "skill_canonicals"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    canonical_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    canonical_label: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        Index("ix_skill_canonicals_canonical_key", "canonical_key"),
    )


class SkillAlias(Base):
    __tablename__ = "skill_aliases"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    canonical_id: Mapped[int] = mapped_column(ForeignKey("skill_canonicals.id", ondelete="CASCADE"), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    source_key: Mapped[str] = mapped_column(Text, nullable=False)
    source_label: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        UniqueConstraint("source", "source_key", name="uq_skill_alias_source_key"),
        Index("ix_skill_aliases_source_key", "source_key"),
        Index("ix_skill_aliases_canonical_id", "canonical_id"),
    )


class SkillExternalMapping(Base):
    __tablename__ = "skill_external_mappings"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    canonical_id: Mapped[int] = mapped_column(ForeignKey("skill_canonicals.id", ondelete="CASCADE"), nullable=False)
    provider: Mapped[ExternalSkillProvider] = mapped_column(
        Enum(ExternalSkillProvider, name="external_skill_provider", native_enum=False),
        nullable=False,
    )
    external_key: Mapped[str] = mapped_column(Text, nullable=False)
    external_label: Mapped[str] = mapped_column(Text, nullable=False)
    external_type: Mapped[str | None] = mapped_column(String(64))
    confidence: Mapped[float | None] = mapped_column(Float)
    is_primary: Mapped[bool] = mapped_column(default=False, nullable=False)
    decision_source: Mapped[MappingDecisionSource] = mapped_column(
        Enum(MappingDecisionSource, name="mapping_decision_source", native_enum=False),
        nullable=False,
        default=MappingDecisionSource.AUTO,
    )
    ontology_version: Mapped[str | None] = mapped_column(String(64))

    __table_args__ = (
        UniqueConstraint("provider", "external_key", name="uq_skill_external_provider_key"),
        Index("ix_skill_external_mappings_canonical_id", "canonical_id"),
        Index("ix_skill_external_mappings_provider", "provider"),
        Index("ix_skill_external_mappings_external_key", "external_key"),
    )


class CanonicalSkillOverride(Base):
    __tablename__ = "canonical_skill_overrides"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    canonical_id: Mapped[int] = mapped_column(ForeignKey("skill_canonicals.id", ondelete="CASCADE"), nullable=False)
    locked_primary_provider: Mapped[ExternalSkillProvider] = mapped_column(
        Enum(ExternalSkillProvider, name="external_skill_provider", native_enum=False),
        nullable=False,
    )
    locked_external_key: Mapped[str] = mapped_column(Text, nullable=False)
    reviewer: Mapped[str | None] = mapped_column(String(128))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    note: Mapped[str | None] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    __table_args__ = (
        UniqueConstraint("canonical_id", name="uq_canonical_skill_overrides_canonical_id"),
        Index("ix_canonical_skill_overrides_provider_key", "locked_primary_provider", "locked_external_key"),
    )


class OntologySnapshot(Base):
    __tablename__ = "ontology_snapshots"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    version_tag: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    taxonomy_provider: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[str | None] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)


class SkillRelation(Base):
    __tablename__ = "skill_relations"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    parent_canonical_id: Mapped[int] = mapped_column(
        ForeignKey("skill_canonicals.id", ondelete="CASCADE"),
        nullable=False,
    )
    child_canonical_id: Mapped[int] = mapped_column(
        ForeignKey("skill_canonicals.id", ondelete="CASCADE"),
        nullable=False,
    )
    relation_type: Mapped[str] = mapped_column(String(32), nullable=False, default="narrower_than")

    __table_args__ = (
        UniqueConstraint(
            "parent_canonical_id",
            "child_canonical_id",
            "relation_type",
            name="uq_skill_relation_triplet",
        ),
        Index("ix_skill_relations_parent", "parent_canonical_id"),
        Index("ix_skill_relations_child", "child_canonical_id"),
    )
