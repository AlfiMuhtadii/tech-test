import pytest
from sqlalchemy import select

from app.models.gap import GapAnalysis, GapAnalysisStatus, GapResult
from app.services.gap_analysis_ai import run_gap_analysis_ai
from .factories import make_gap_analysis


class PayloadProvider:
    name = "test-provider"
    model = "test-model"

    def __init__(self, missing_skills: list[str], top_priority_skills: list[str]):
        self.missing_skills = missing_skills
        self.top_priority_skills = top_priority_skills

    async def generate(self, prompt: str) -> str:
        return (
            "{"
            f'"missing_skills":{self._json_list(self.missing_skills)},'
            f'"top_priority_skills":{self._json_list(self.top_priority_skills)},'
            '"action_steps":[{"title":"Build Laravel API","why":"Learn Laravel deeply","deliverable":"Laravel API repo"},'
            '{"title":"Add Auth Module","why":"Practice production patterns","deliverable":"JWT auth flow"},'
            '{"title":"Ship to Staging","why":"Validate deployment quality","deliverable":"Staging URL"}],'
            '"interview_questions":[{"question":"How do you structure Laravel modules?","focus_gap":"Laravel","what_good_looks_like":"Clear architecture and tradeoffs"},'
            '{"question":"How do you test Laravel APIs?","focus_gap":"Laravel","what_good_looks_like":"Integration and unit strategy"},'
            '{"question":"How do you deploy Laravel safely?","focus_gap":"Laravel","what_good_looks_like":"Rollback and health checks"}],'
            '"roadmap_markdown":"## Gap Summary\\nSummary.\\n\\n## Priority Skills to Learn\\n- Laravel\\n\\n## Concrete Steps\\n### Step 1  Build Laravel API\\n**Why:** Learn Laravel deeply\\n**Deliverable:** Laravel API repo\\n\\n### Step 2  Add Auth Module\\n**Why:** Practice production patterns\\n**Deliverable:** JWT auth flow\\n\\n### Step 3  Ship to Staging\\n**Why:** Validate deployment quality\\n**Deliverable:** Staging URL\\n\\n## Expected Outcomes / Readiness\\n- outcome\\n\\n## Suggested Learning Order\\n1. Laravel",'
            '"match_percent":80,'
            '"match_reason":"test"'
            "}"
        )

    @staticmethod
    def _json_list(values: list[str]) -> str:
        quoted = [f'"{v}"' for v in values]
        return "[" + ",".join(quoted) + "]"


async def _run_and_get_result(db_session, provider: PayloadProvider):
    analysis = make_gap_analysis(
        resume_text="Experienced with PHP in production systems.",
        jd_text="Must have PHP and Laravel experience.",
        jd_skills_override=["PHP", "Laravel"],
    )
    db_session.add(analysis)
    await db_session.commit()

    await run_gap_analysis_ai(db_session, analysis.id, provider, prompt="x")
    row = (await db_session.execute(select(GapAnalysis).where(GapAnalysis.id == analysis.id))).scalars().first()
    res = (await db_session.execute(select(GapResult).where(GapResult.gap_analysis_id == analysis.id))).scalars().first()
    return row, res


@pytest.mark.asyncio
async def test_llm_missing_bertentangan_dibuang(db_session):
    row, res = await _run_and_get_result(db_session, PayloadProvider(["PHP", "Laravel"], ["Laravel"]))
    assert row.status == GapAnalysisStatus.DONE
    assert res is not None
    assert [s.lower() for s in res.missing_skills] == ["laravel"]


@pytest.mark.asyncio
async def test_top_priority_di_luar_domain_dibuang(db_session):
    row, res = await _run_and_get_result(db_session, PayloadProvider(["PHP", "Laravel"], ["WordPress", "Laravel"]))
    assert row.status == GapAnalysisStatus.DONE
    assert res is not None
    top = {s.lower() for s in (res.top_priority_skills or [])}
    missing = {s.lower() for s in (res.missing_skills or [])}
    weakly_matched = {"php"}
    assert top.issubset(missing | weakly_matched)
    assert "wordpress" not in top


@pytest.mark.asyncio
async def test_fallback_saat_missing_kosong_benar(db_session):
    row, res = await _run_and_get_result(db_session, PayloadProvider(["Kubernetes"], ["Kubernetes"]))
    assert row.status == GapAnalysisStatus.DONE
    assert res is not None
    assert [s.lower() for s in res.missing_skills] == ["laravel"]


@pytest.mark.asyncio
async def test_invariant_match_vs_missing_konsisten(db_session):
    row, res = await _run_and_get_result(db_session, PayloadProvider(["PHP", "Laravel"], ["Laravel"]))
    assert row.status == GapAnalysisStatus.DONE
    assert res is not None
    assert round(float(res.match_percent), 2) == 50.0
    assert [s.lower() for s in res.missing_skills] == ["laravel"]


@pytest.mark.asyncio
async def test_dedupe_dan_normalisasi_stabil(db_session):
    row, res = await _run_and_get_result(
        db_session,
        PayloadProvider(["Laravel", "laravel ", "LARAVEL"], ["Laravel", "laravel"]),
    )
    assert row.status == GapAnalysisStatus.DONE
    assert res is not None
    assert [s.lower() for s in res.missing_skills] == ["laravel"]
