from __future__ import annotations

import enum

from sqlalchemy import Enum, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class OnetRelationType(str, enum.Enum):
    BROADER = "BROADER"
    NARROWER = "NARROWER"
    RELATED = "RELATED"
    REQUIRES = "REQUIRES"
    USED_BY = "USED_BY"


class OnetConcept(Base):
    __tablename__ = "onet_concepts"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    concept_key: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    concept_type: Mapped[str] = mapped_column(String(32), nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    label_norm: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    onet_soc_code: Mapped[str | None] = mapped_column(String(16))
    element_id: Mapped[str | None] = mapped_column(String(32))
    scale_id: Mapped[str | None] = mapped_column(String(8))
    data_value: Mapped[str | None] = mapped_column(String(16))

    __table_args__ = (
        Index("ix_onet_concepts_label_norm", "label_norm"),
        Index("ix_onet_concepts_concept_type", "concept_type"),
        Index("ix_onet_concepts_element_id", "element_id"),
    )


class OnetConceptAlias(Base):
    __tablename__ = "onet_concept_aliases"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    concept_id: Mapped[int] = mapped_column(ForeignKey("onet_concepts.id", ondelete="CASCADE"), nullable=False)
    alias_text: Mapped[str] = mapped_column(Text, nullable=False)
    alias_norm: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        UniqueConstraint("concept_id", "alias_norm", name="uq_onet_concept_aliases_concept_alias_norm"),
        Index("ix_onet_concept_aliases_alias_norm", "alias_norm"),
    )


class OnetConceptRelation(Base):
    __tablename__ = "onet_concept_relations"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    subject_concept_id: Mapped[int] = mapped_column(ForeignKey("onet_concepts.id", ondelete="CASCADE"), nullable=False)
    relation_type: Mapped[OnetRelationType] = mapped_column(
        Enum(OnetRelationType, name="onet_relation_type", native_enum=False),
        nullable=False,
    )
    object_concept_id: Mapped[int] = mapped_column(ForeignKey("onet_concepts.id", ondelete="CASCADE"), nullable=False)
    source: Mapped[str | None] = mapped_column(String(64))

    __table_args__ = (
        UniqueConstraint(
            "subject_concept_id",
            "relation_type",
            "object_concept_id",
            "source",
            name="uq_onet_concept_relations_unique_edge",
        ),
        Index("ix_onet_concept_relations_subject", "subject_concept_id"),
        Index("ix_onet_concept_relations_object", "object_concept_id"),
        Index("ix_onet_concept_relations_type", "relation_type"),
    )
