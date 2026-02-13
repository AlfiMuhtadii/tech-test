import pytest
from sqlalchemy import select

from app.core import config as config_module
from app.models.gap import GapAnalysis, GapAnalysisStatus
from app.services import llm_service
from app.services.gap_analysis_service import _fingerprint, _normalize_text
from app.services.skill_matcher import match_skills


@pytest.mark.asyncio
async def test_retry_failed_status_resets_and_reprocesses(client, db_session, monkeypatch):
    called = {"count": 0}

    async def _fake_process(_gap_analysis_id):
        called["count"] += 1

    monkeypatch.setattr(llm_service, "process_gap_analysis", _fake_process)

    payload = {
        "resume_text": "A",
        "jd_text": "B",
        "model": "m",
        "prompt_version": "v1",
    }
    fp = _fingerprint(_normalize_text(payload["resume_text"]), _normalize_text(payload["jd_text"]), None)
    analysis = GapAnalysis(
        fingerprint=fp,
        resume_text=_normalize_text(payload["resume_text"]),
        jd_text=_normalize_text(payload["jd_text"]),
        status=GapAnalysisStatus.FAILED_LLM,
        model="m",
        prompt_version="v1",
    )
    db_session.add(analysis)
    await db_session.commit()

    res = await client.post("/api/v1/gap-analyses", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "PENDING"
    assert called["count"] == 1


class EmptyEmbeddingProvider:
    name = "empty"
    model = "empty-1"

    async def embed_texts(self, texts):
        return []


@pytest.mark.asyncio
async def test_embedding_empty_falls_back(monkeypatch):
    from app.services import skill_matcher as skill_matcher_module

    monkeypatch.setattr(skill_matcher_module, "get_embedding_provider", lambda: EmptyEmbeddingProvider())
    async def _empty_map():
        return {}
    monkeypatch.setattr(skill_matcher_module, "get_skill_taxonomy_map_db", _empty_map)
    monkeypatch.setattr(skill_matcher_module, "extract_skills", lambda _text: [])
    missing, match_percent, reason, *_ = await match_skills(
        resume_text="python docker",
        jd_text="python docker kubernetes",
        jd_skills_override=None,
    )
    assert ("Deterministic taxonomy overlap" in reason) or ("Fallback token match" in reason)
    assert isinstance(missing, list)
    assert match_percent >= 0


@pytest.mark.asyncio
async def test_suggest_occupations_empty_embeddings_fallback(monkeypatch, db_session):
    from app.services import skill_matcher as skill_matcher_module

    monkeypatch.setattr(skill_matcher_module, "get_embedding_provider", lambda: EmptyEmbeddingProvider())
    rows = [("1", "software engineer"), ("2", "data engineer")]
    res = await skill_matcher_module.suggest_occupations_semantic("software engineer", rows)
    assert isinstance(res, list)


def test_prompt_truncation(monkeypatch):
    from app.services import llm_service as llm_module

    original = config_module.settings.max_prompt_chars
    monkeypatch.setattr(config_module.settings, "max_prompt_chars", 100)
    prompt = llm_module._build_prompt(["a" * 200], 12.5, "reason")
    assert len(prompt) <= 100
    monkeypatch.setattr(config_module.settings, "max_prompt_chars", original)


def test_extract_skills_prefers_longest_phrase_over_single_token():
    from app.services import skill_matcher as skill_matcher_module

    mapping = {
        "social": "social",
        "social media": "Social Media",
        "social media design": "Social Media Design",
    }
    text = "Social Media Design - Feeds, promotional banners, and digital campaign content."
    extracted = skill_matcher_module._extract_skills_from_map(text, mapping)
    assert "Social Media Design" in extracted
    assert "social" not in extracted


@pytest.mark.asyncio
async def test_multilingual_leadership_detection():
    missing, _pct, _reason, _top = await match_skills(
        resume_text="Bisa memimpin tim besar maupun kecil.",
        jd_text="Must have leadership.",
        jd_skills_override=None,
    )
    assert "leadership" not in {m.lower() for m in missing}


def test_abstract_skill_rule_validation():
    from app.services import skill_matcher as skill_matcher_module

    abstract_profiles = {
        "leadership": {
            "aliases": {"leadership", "memimpin tim", "mengelola tim", "team lead"},
            "grounding": ["Leadership"],
        }
    }
    assert skill_matcher_module._rule_validate_abstract_skill(
        "leadership", "Bisa mengelola tim besar.", abstract_profiles
    )
    assert not skill_matcher_module._rule_validate_abstract_skill(
        "leadership", "Experienced in backend APIs.", abstract_profiles
    )
    assert skill_matcher_module._rule_validate_abstract_skill(
        "leadership",
        "Responsible for guiding junior designers and oversaw project delivery.",
        abstract_profiles,
    )
    assert skill_matcher_module._rule_validate_abstract_skill("kubernetes", "Kubernetes operator development.")
