from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession
from app.api.deps import get_async_session
from app.schemas.gap_analysis import (
    GapAnalysisCreate,
    GapAnalysisOut,
    SkillDetectRequest,
    SkillDetectResponse,
    OccupationSuggestResponse,
    OccupationSuggestion,
    AbstractSkillReviewIn,
    AbstractSkillReviewOut,
)
from app.services.skill_matcher import detect_skills_with_decisions, suggest_occupations_semantic
from app.services.occupation_repository import get_occupation_candidates
from app.services.gap_analysis_service import create_or_get_gap_analysis, get_gap_analysis
from app.services.review_learning import save_abstract_skill_reviews


router = APIRouter()


@router.post("/gap-analyses", response_model=GapAnalysisOut)
async def create_gap_analysis(
    payload: GapAnalysisCreate,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_async_session),
) -> GapAnalysisOut:
    try:
        return await create_or_get_gap_analysis(session=session, payload=payload, background_tasks=background_tasks)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/gap-analyses/detect-skills", response_model=SkillDetectResponse)
async def detect_gap_skills(payload: SkillDetectRequest) -> SkillDetectResponse:
    jd_skills, resume_skills, decisions = await detect_skills_with_decisions(payload.resume_text, payload.jd_text, payload.analysis_id)
    accepted = [str(d.get("skill", "")) for d in decisions if str(d.get("decision", "")) == "ACCEPT"]
    review = [str(d.get("skill", "")) for d in decisions if str(d.get("decision", "")) == "REVIEW"]
    rejected = [str(d.get("skill", "")) for d in decisions if str(d.get("decision", "")) == "REJECT"]
    return SkillDetectResponse(
        jd_skills=jd_skills,
        resume_skills=resume_skills,
        skill_decisions=decisions,
        accepted_skills=accepted,
        review_skills=review,
        rejected_skills=rejected,
    )


@router.post("/gap-analyses/suggest-occupations", response_model=OccupationSuggestResponse)
async def suggest_gap_occupations(
    payload: SkillDetectRequest, session: AsyncSession = Depends(get_async_session)
) -> OccupationSuggestResponse:
    occupations = await get_occupation_candidates(session)
    suggestions = await suggest_occupations_semantic(payload.resume_text, occupations)
    return OccupationSuggestResponse(
        suggestions=[OccupationSuggestion(concept_uri=uri, preferred_label=label, score=score) for uri, label, score in suggestions]
    )


@router.get("/gap-analyses/{gap_analysis_id}", response_model=GapAnalysisOut)
async def fetch_gap_analysis(
    gap_analysis_id: UUID,
    session: AsyncSession = Depends(get_async_session),
) -> GapAnalysisOut:
    result = await get_gap_analysis(session=session, gap_analysis_id=gap_analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Not found")
    return result


@router.post("/gap-analyses/{gap_analysis_id}/abstract-skill-reviews", response_model=AbstractSkillReviewOut)
async def submit_abstract_skill_review(
    gap_analysis_id: UUID,
    payload: AbstractSkillReviewIn,
    session: AsyncSession = Depends(get_async_session),
) -> AbstractSkillReviewOut:
    try:
        result = await save_abstract_skill_reviews(
            session=session,
            gap_analysis_id=gap_analysis_id,
            items=[i.model_dump() for i in payload.items],
        )
    except ValueError as exc:
        if str(exc) == "gap_analysis_not_found":
            raise HTTPException(status_code=404, detail="Not found") from exc
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return AbstractSkillReviewOut(**result)
