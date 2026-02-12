from __future__ import annotations

from sqlalchemy import ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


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

