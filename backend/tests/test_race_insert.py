import asyncio
import pytest

from app.schemas.gap_analysis import GapAnalysisCreate
from app.services.gap_analysis_service import create_or_get_gap_analysis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


@pytest.mark.asyncio
async def test_race_insert_same_fingerprint(engine, monkeypatch):
    async def _noop(_gap_analysis_id):
        return None

    monkeypatch.setattr("app.services.llm_service.process_gap_analysis", _noop)

    payload = GapAnalysisCreate(
        resume_text="resume",
        jd_text="jd",
        model="m",
        prompt_version="v1",
    )

    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def _call():
        async with maker() as session:
            try:
                return await create_or_get_gap_analysis(session, payload)
            except Exception:
                return await create_or_get_gap_analysis(session, payload)

    r1, r2 = await asyncio.gather(_call(), _call())
    assert r1.id == r2.id
