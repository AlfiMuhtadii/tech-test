import asyncio
import pytest
from sqlalchemy import select

from app.models.gap import GapAnalysis, GapAnalysisStatus, GapResult
from app.services.gap_analysis_ai import run_gap_analysis_ai
from .factories import make_gap_analysis


class ValidProvider:
    name = "valid"
    model = "valid-1"

    async def generate(self, prompt: str) -> str:
        return (
            '{'
            '"missing_skills":["a","b"],'
            '"top_priority_skills":["a"],'
            '"action_steps":[{"title":"t1","why":"w1","deliverable":"d1"},'
            '{"title":"t2","why":"w2","deliverable":"d2"},'
            '{"title":"t3","why":"w3","deliverable":"d3"}],'
            '"interview_questions":[{"question":"q1","focus_gap":"g1","what_good_looks_like":"w1"},'
            '{"question":"q2","focus_gap":"g2","what_good_looks_like":"w2"},'
            '{"question":"q3","focus_gap":"g3","what_good_looks_like":"w3"}],'
            '"roadmap_markdown":"## Gap Summary\\nSummary.\\n\\n## Priority Skills to Learn\\n- a\\n- b\\n- c\\n\\n## Concrete Steps\\n### Step 1  t1\\n**Why:** w1\\n**Deliverable:** d1\\n\\n### Step 2  t2\\n**Why:** w2\\n**Deliverable:** d2\\n\\n### Step 3  t3\\n**Why:** w3\\n**Deliverable:** d3\\n\\n## Expected Outcomes / Readiness\\n- outcome\\n\\n## Suggested Learning Order\\n1. a\\n2. b\\n3. c",'
            '"match_percent":75.5,'
            '"match_reason":"Matched 3 of 4 skills"'
            '}'
        )


class InvalidProvider:
    name = "invalid"
    model = "invalid-1"

    def __init__(self):
        self.calls = 0

    async def generate(self, prompt: str) -> str:
        self.calls += 1
        return "not-json"


class InconsistentMissingProvider:
    name = "inconsistent"
    model = "inconsistent-1"

    async def generate(self, prompt: str) -> str:
        return (
            "{"
            '"missing_skills":["PHP","Laravel"],'
            '"top_priority_skills":["PHP","WordPress","Laravel"],'
            '"action_steps":[{"title":"t1","why":"w1","deliverable":"d1"},'
            '{"title":"t2","why":"w2","deliverable":"d2"},'
            '{"title":"t3","why":"w3","deliverable":"d3"}],'
            '"interview_questions":[{"question":"q1","focus_gap":"Laravel","what_good_looks_like":"w1"},'
            '{"question":"q2","focus_gap":"Laravel","what_good_looks_like":"w2"},'
            '{"question":"q3","focus_gap":"Laravel","what_good_looks_like":"w3"}],'
            '"roadmap_markdown":"## Gap Summary\\nSummary.\\n\\n## Priority Skills to Learn\\n- Laravel\\n\\n## Concrete Steps\\n### Step 1  t1\\n**Why:** w1\\n**Deliverable:** d1\\n\\n### Step 2  t2\\n**Why:** w2\\n**Deliverable:** d2\\n\\n### Step 3  t3\\n**Why:** w3\\n**Deliverable:** d3\\n\\n## Expected Outcomes / Readiness\\n- outcome\\n\\n## Suggested Learning Order\\n1. Laravel",'
            '"match_percent":80,'
            '"match_reason":"test"'
            "}"
        )


@pytest.mark.asyncio
async def test_llm_json_valid_stores_gap_results(db_session):
    analysis = make_gap_analysis()
    db_session.add(analysis)
    await db_session.commit()

    await run_gap_analysis_ai(db_session, analysis.id, ValidProvider(), prompt="x")

    row = (await db_session.execute(select(GapAnalysis).where(GapAnalysis.id == analysis.id))).scalars().first()
    assert row.status == GapAnalysisStatus.DONE
    res = (await db_session.execute(select(GapResult).where(GapResult.gap_analysis_id == analysis.id))).scalars().first()
    assert res is not None
    assert res.roadmap_markdown


@pytest.mark.asyncio
async def test_llm_json_invalid_retry_then_failed_validation(db_session):
    analysis = make_gap_analysis()
    db_session.add(analysis)
    await db_session.commit()

    provider = InvalidProvider()
    await run_gap_analysis_ai(db_session, analysis.id, provider, prompt="x")

    row = (await db_session.execute(select(GapAnalysis).where(GapAnalysis.id == analysis.id))).scalars().first()
    assert row.status == GapAnalysisStatus.FAILED_VALIDATION
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_llm_missing_syncs_to_matcher_universe(db_session):
    analysis = make_gap_analysis(
        resume_text="Experienced with PHP in production.",
        jd_text="Must have PHP and Laravel skills.",
    )
    db_session.add(analysis)
    await db_session.commit()

    await run_gap_analysis_ai(db_session, analysis.id, InconsistentMissingProvider(), prompt="x")

    row = (await db_session.execute(select(GapAnalysis).where(GapAnalysis.id == analysis.id))).scalars().first()
    assert row.status == GapAnalysisStatus.DONE
    res = (await db_session.execute(select(GapResult).where(GapResult.gap_analysis_id == analysis.id))).scalars().first()
    assert res is not None
    assert [s.lower() for s in res.missing_skills] == ["laravel"]


@pytest.mark.asyncio
async def test_top_priority_is_subset_of_missing_or_weakly_matched(db_session):
    analysis = make_gap_analysis(
        resume_text="Experienced with PHP in production.",
        jd_text="Must have PHP and Laravel skills.",
    )
    db_session.add(analysis)
    await db_session.commit()

    await run_gap_analysis_ai(db_session, analysis.id, InconsistentMissingProvider(), prompt="x")

    res = (await db_session.execute(select(GapResult).where(GapResult.gap_analysis_id == analysis.id))).scalars().first()
    assert res is not None
    top = {s.lower() for s in (res.top_priority_skills or [])}
    missing = {s.lower() for s in (res.missing_skills or [])}
    weakly_matched = {"php"}  # JD∩Resume in this test payload.
    assert top.issubset(missing | weakly_matched)
