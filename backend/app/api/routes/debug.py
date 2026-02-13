from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_async_session
from app.models.esco import EscoSkill
from app.models.onet import OnetSkill


router = APIRouter()


@router.get("/debug/skill-sources")
async def debug_skill_sources(session: AsyncSession = Depends(get_async_session)) -> dict[str, object]:
    onet_rows = (await session.execute(select(OnetSkill.source, func.count()).group_by(OnetSkill.source))).all()
    esco_rows = (
        await session.execute(
            select(
                func.count(EscoSkill.id),
                func.count(EscoSkill.alt_labels),
                func.count(EscoSkill.hidden_labels),
            )
        )
    ).first()

    onet_counts = {str(source): int(count) for source, count in onet_rows if source}
    esco_total = int(esco_rows[0]) if esco_rows else 0
    esco_with_alt = int(esco_rows[1]) if esco_rows else 0
    esco_with_hidden = int(esco_rows[2]) if esco_rows else 0

    return {
        "onet_total": int(sum(onet_counts.values())),
        "onet_by_source": onet_counts,
        "esco_total": esco_total,
        "esco_with_alt_labels": esco_with_alt,
        "esco_with_hidden_labels": esco_with_hidden,
    }
