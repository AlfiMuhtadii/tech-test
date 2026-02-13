from pydantic import BaseModel, Field, field_validator
from typing import Any, Literal
from uuid import UUID
from app.models.gap import GapAnalysisStatus
from app.core.config import settings


class GapAnalysisCreate(BaseModel):
    resume_text: str = Field(min_length=1, max_length=settings.max_resume_chars)
    jd_text: str = Field(min_length=1, max_length=settings.max_jd_chars)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    jd_skills_override: list[str] | None = None

    @field_validator("resume_text", "jd_text", mode="before")
    @classmethod
    def _strip_and_require_text(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("must be a string")
        cleaned = " ".join(v.split())
        if not cleaned:
            raise ValueError("must be non-empty")
        return cleaned

    @field_validator("model", "prompt_version", mode="before")
    @classmethod
    def _validate_identifiers(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("must be a string")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("must be non-empty")
        import re
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", cleaned):
            raise ValueError("invalid format")
        return cleaned

    @field_validator("jd_skills_override", mode="before")
    @classmethod
    def _normalize_override(cls, v):
        if v is None:
            return None
        if not isinstance(v, list):
            raise ValueError("must be a list")
        cleaned = [s.strip() for s in v if isinstance(s, str)]
        cleaned = [s for s in cleaned if s]
        if not cleaned:
            return None
        # de-dup while preserving order
        seen = set()
        uniq = []
        for s in cleaned:
            if s.lower() in seen:
                continue
            seen.add(s.lower())
            uniq.append(s)
        return uniq


class GapResultOut(BaseModel):
    missing_skills: Any
    top_priority_skills: list[str] | None = None
    action_steps: Any
    interview_questions: Any
    roadmap_markdown: str
    match_percent: float | None = None
    match_reason: str | None = None
    confidence_score: float | None = None
    decision: str | None = None
    review_required: bool | None = None
    review_reasons: Any | None = None

    class Config:
        from_attributes = True


class GapAnalysisOut(BaseModel):
    id: UUID
    status: GapAnalysisStatus
    result: GapResultOut | None = None
    error_message: str | None = None
    user_message: str | None = None

    class Config:
        from_attributes = True


class SkillDetectRequest(BaseModel):
    resume_text: str = Field(min_length=1, max_length=settings.max_resume_chars)
    jd_text: str = Field(min_length=1, max_length=settings.max_jd_chars)
    analysis_id: UUID | None = None


class SkillDecisionOut(BaseModel):
    skill: str
    decision: Literal["ACCEPT", "REVIEW", "REJECT"]
    source: str
    role_score: float | None = None
    role_low: float | None = None
    role_high: float | None = None
    conflict_with: str | None = None
    conflict_reason: str | None = None


class SkillDetectResponse(BaseModel):
    jd_skills: list[str]
    resume_skills: list[str]
    skill_decisions: list[SkillDecisionOut] = Field(default_factory=list)
    accepted_skills: list[str] = Field(default_factory=list)
    review_skills: list[str] = Field(default_factory=list)
    rejected_skills: list[str] = Field(default_factory=list)


class OccupationSuggestion(BaseModel):
    concept_uri: str
    preferred_label: str
    score: float


class OccupationSuggestResponse(BaseModel):
    suggestions: list[OccupationSuggestion]


class AbstractSkillReviewItemIn(BaseModel):
    skill: str = Field(min_length=1, max_length=255)
    human_decision: Literal["ACCEPT", "REJECT", "SKIP"]
    reviewer: str | None = Field(default=None, max_length=128)
    notes: str | None = Field(default=None, max_length=2000)
    system_decision: Literal["ACCEPT", "REVIEW", "REJECT"] | None = None
    role_score: float | None = None
    role_low: float | None = None
    role_high: float | None = None
    conflict_reason: str | None = Field(default=None, max_length=255)


class AbstractSkillReviewIn(BaseModel):
    items: list[AbstractSkillReviewItemIn] = Field(min_length=1, max_length=50)


class AbstractSkillReviewOut(BaseModel):
    saved: int
    recommended_low: float | None = None
    recommended_high: float | None = None
    total_labeled: int
    positives: int
    negatives: int
