from __future__ import annotations

from sqlalchemy import Text, String, Index
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class OnetSkill(Base):
    __tablename__ = "onet_skills"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    label_norm: Mapped[str] = mapped_column(Text, nullable=False)
    skill_kind: Mapped[str] = mapped_column(String(32), nullable=False, default="general")
    source: Mapped[str | None] = mapped_column(String(32))
    onet_soc_code: Mapped[str | None] = mapped_column(String(16))
    element_id: Mapped[str | None] = mapped_column(String(32))
    scale_id: Mapped[str | None] = mapped_column(String(8))
    data_value: Mapped[str | None] = mapped_column(String(16))

    __mapper_args__ = {
        "polymorphic_on": "skill_kind",
        "polymorphic_identity": "base",
    }

    __table_args__ = (
        Index("ix_onet_skills_label", "label"),
        Index("ix_onet_skills_label_norm", "label_norm"),
        Index("ix_onet_skills_skill_kind", "skill_kind"),
    )


class OnetGeneralSkill(OnetSkill):
    __mapper_args__ = {"polymorphic_identity": "general"}


class OnetTechnologySkill(OnetSkill):
    __mapper_args__ = {"polymorphic_identity": "technology"}
