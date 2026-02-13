from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.gap import AbstractSkillReview, GapAnalysis, GapResult, HumanReviewDecision


def _skill_key(value: str) -> str:
    import re

    return " ".join(re.findall(r"[a-z0-9\+\#\-\.]+", str(value or "").lower())).strip()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * max(0.0, min(pct, 1.0))
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


async def save_abstract_skill_reviews(
    session: AsyncSession,
    gap_analysis_id: UUID,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    analysis = (await session.execute(select(GapAnalysis.id).where(GapAnalysis.id == gap_analysis_id))).scalar_one_or_none()
    if analysis is None:
        raise ValueError("gap_analysis_not_found")

    reviews_payload: dict[str, Any] = {}
    raw_review_reasons = (
        await session.execute(select(GapResult.review_reasons).where(GapResult.gap_analysis_id == gap_analysis_id))
    ).scalar_one_or_none()
    if isinstance(raw_review_reasons, dict):
        reviews_payload = raw_review_reasons
    abstract_reviews = reviews_payload.get("abstract_skill_reviews", []) if isinstance(reviews_payload, dict) else []
    by_key: dict[str, dict[str, Any]] = {}
    if isinstance(abstract_reviews, list):
        for item in abstract_reviews:
            if not isinstance(item, dict):
                continue
            key = _skill_key(str(item.get("skill", "")))
            if key:
                by_key[key] = item

    saved = 0
    for item in items:
        skill_label = str(item.get("skill", "")).strip()
        key = _skill_key(skill_label)
        if not key:
            continue
        human_decision = str(item.get("human_decision", "")).upper().strip()
        if human_decision not in {"ACCEPT", "REJECT", "SKIP"}:
            continue
        system_item = by_key.get(key, {})
        existing = (
            await session.execute(
                select(AbstractSkillReview).where(
                    AbstractSkillReview.gap_analysis_id == gap_analysis_id,
                    AbstractSkillReview.skill_key == key,
                )
            )
        ).scalars().first()
        row = existing or AbstractSkillReview(gap_analysis_id=gap_analysis_id, skill_key=key, skill_label=skill_label)
        row.skill_label = skill_label

        payload_system_decision = str(item.get("system_decision", "")).upper().strip()
        if payload_system_decision in {"ACCEPT", "REVIEW", "REJECT"}:
            row.system_decision = payload_system_decision
        else:
            row.system_decision = str(system_item.get("decision", "")).upper().strip() or None

        role_score = item.get("role_score", system_item.get("role_score"))
        row.role_score = float(role_score) if isinstance(role_score, (int, float)) else None
        role_low = item.get("role_low", system_item.get("role_low"))
        row.role_low = float(role_low) if isinstance(role_low, (int, float)) else None
        role_high = item.get("role_high", system_item.get("role_high"))
        row.role_high = float(role_high) if isinstance(role_high, (int, float)) else None

        row.human_decision = HumanReviewDecision(human_decision)
        reviewer = str(item.get("reviewer", "")).strip()
        row.reviewer = reviewer or None

        notes_raw = str(item.get("notes", "")).strip()
        if notes_raw:
            row.notes = notes_raw
        else:
            fallback_conflict_reason = str(item.get("conflict_reason", "")).strip()
            if not fallback_conflict_reason:
                fallback_conflict_reason = str(system_item.get("conflict_reason", "")).strip()
            row.notes = fallback_conflict_reason or None
        session.add(row)
        saved += 1

    await session.commit()

    calibration = await calibrate_abstract_thresholds(session)
    return {
        "saved": saved,
        **calibration,
    }


async def calibrate_abstract_thresholds(session: AsyncSession, skill_key: str | None = None) -> dict[str, Any]:
    stmt = select(AbstractSkillReview.role_score, AbstractSkillReview.human_decision)
    if skill_key:
        stmt = stmt.where(AbstractSkillReview.skill_key == _skill_key(skill_key))
    rows = (await session.execute(stmt)).all()

    positives: list[float] = []
    negatives: list[float] = []
    for score, decision in rows:
        if score is None:
            continue
        if decision == HumanReviewDecision.ACCEPT:
            positives.append(float(score))
        elif decision == HumanReviewDecision.REJECT:
            negatives.append(float(score))

    total = len(positives) + len(negatives)
    if not positives or not negatives:
        return {
            "recommended_low": None,
            "recommended_high": None,
            "total_labeled": total,
            "positives": len(positives),
            "negatives": len(negatives),
        }

    # Conservative band:
    # - low: upper quartile of negatives (hard reject below this)
    # - high: lower quartile of positives (accept above this)
    low = _percentile(negatives, 0.75)
    high = _percentile(positives, 0.25)
    if high <= low:
        mid = (high + low) / 2.0
        low = mid - 0.01
        high = mid + 0.01

    return {
        "recommended_low": round(low, 4),
        "recommended_high": round(high, 4),
        "total_labeled": total,
        "positives": len(positives),
        "negatives": len(negatives),
    }
