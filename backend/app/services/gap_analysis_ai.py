from __future__ import annotations

import hashlib
import json
import re
import time
import random
from datetime import datetime, timezone
import asyncio
import logging
from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel, ValidationError, field_validator, conlist
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import SQLAlchemyError

from app.models.gap import GapAnalysis, GapAnalysisStatus, GapResult, LlmRun, LlmRunStatus
from app.db.session import AsyncSessionLocal
from app.core.config import settings
from app.services.skill_matcher import match_skills, detect_skills, get_abstract_skill_review_flags
from app.services.skill_taxonomy import extract_skills, get_onet_skill_kind_map_db
from app.services.esco_repository import get_skill_depth_map

logger = logging.getLogger("app.gap_analysis_ai")


class LlmProvider(Protocol):
    name: str
    model: str

    async def generate(self, prompt: str) -> str:
        ...


class ActionStep(BaseModel):
    title: str
    why: str
    deliverable: str

    @field_validator("title", "why", "deliverable")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must be non-empty")
        return v


class InterviewQuestion(BaseModel):
    question: str
    focus_gap: str
    what_good_looks_like: str

    @field_validator("question", "focus_gap", "what_good_looks_like")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must be non-empty")
        return v


class GapAnalysisAIResult(BaseModel):
    missing_skills: list[str]
    top_priority_skills: list[str]
    action_steps: conlist(ActionStep, min_length=0, max_length=3)
    interview_questions: conlist(InterviewQuestion, min_length=0, max_length=3)
    roadmap_markdown: str
    match_percent: float
    match_reason: str

    @field_validator("missing_skills")
    @classmethod
    def _skills_non_empty(cls, v: list[str]) -> list[str]:
        if any(not s.strip() for s in v):
            raise ValueError("missing_skills must contain non-empty strings")
        return v

    @field_validator("roadmap_markdown")
    @classmethod
    def _roadmap_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("roadmap_markdown must be non-empty")
        _validate_roadmap_markdown(v)
        return v

    @field_validator("match_percent")
    @classmethod
    def _match_percent_range(cls, v: float) -> float:
        if v < 0 or v > 100:
            raise ValueError("match_percent must be between 0 and 100")
        return v

    @field_validator("match_reason")
    @classmethod
    def _match_reason_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("match_reason must be non-empty")
        return v

    @field_validator("top_priority_skills")
    @classmethod
    def _list_non_null(cls, v: list[str]) -> list[str]:
        if v is None:
            raise ValueError("must be a list")
        return v


class LlmCallError(RuntimeError):
    def __init__(self, message: str, duration_ms: int | None = None) -> None:
        super().__init__(message)
        self.duration_ms = int(duration_ms or 0)


def _hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _parse_json(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise ValueError("response must be a JSON string")
    text = raw.strip()
    if not text:
        raise ValueError("empty response")
    if text.startswith("```"):
        fence = text.split("```")
        if len(fence) >= 3:
            text = fence[1]
            if text.strip().lower().startswith("json"):
                text = text.strip()[4:]
            text = text.strip()
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("raw"), str):
        return _parse_json(data["raw"])
    if not isinstance(data, dict):
        raise ValueError("response must be a JSON object")
    return data


def _fallback_roadmap_markdown(missing_skills: list[str], steps: list[dict[str, str]]) -> str:
    missing = [s for s in missing_skills if s.strip()]
    def _step_fields(step: Any) -> dict[str, str]:
        if isinstance(step, dict):
            return {
                "title": str(step.get("title", "")).strip(),
                "why": str(step.get("why", "")).strip(),
                "deliverable": str(step.get("deliverable", "")).strip(),
            }
        if hasattr(step, "title") and hasattr(step, "why") and hasattr(step, "deliverable"):
            return {
                "title": str(getattr(step, "title", "")).strip(),
                "why": str(getattr(step, "why", "")).strip(),
                "deliverable": str(getattr(step, "deliverable", "")).strip(),
            }
        return {"title": "", "why": "", "deliverable": ""}

    steps_used = [_step_fields(s) for s in steps[:3] if s]
    gap_summary = (
        "The resume covers the core requirements, with only minor gaps."
        if not missing
        else (
            "The resume aligns with the role, but several JD skills are missing. "
            f"Priority gaps include {missing[0]}"
            + (f" and {missing[1]}." if len(missing) > 1 else ".")
        )
    )
    priority = "\n".join([f"- {s}" for s in missing[:3]]) if missing else "- None"
    steps_md = (
        "\n".join(
            [
                f"### Step {i+1}  {step['title']}\n**Why:** {step['why']}\n**Deliverable:** {step['deliverable']}"
                for i, step in enumerate(steps_used)
            ]
        )
        if steps_used
        else "No concrete steps generated."
    )
    outcomes = (
        "\n".join(
            [
                f"- Demonstrates applied skill in {missing[0]}.",
                f"- Produces reviewable evidence for {missing[1] if len(missing) > 1 else missing[0]}.",
                "- Shows readiness for senior-level implementation work.",
            ]
        )
        if missing
        else "- No outcomes generated."
    )
    learning_order = (
        "\n".join([f"{i+1}. {s}" for i, s in enumerate(missing[:3])]) if missing else "1. None"
    )
    return (
        "## Gap Summary\n"
        f"{gap_summary}\n\n## Priority Skills to Learn\n"
        f"{priority}\n\n## Concrete Steps\n"
        f"{steps_md}\n\n## Expected Outcomes / Readiness\n"
        f"{outcomes}\n\n## Suggested Learning Order\n"
        f"{learning_order}"
    )


def _inject_steps_into_roadmap(roadmap: str, steps: list[dict[str, str]]) -> str:
    import re

    if not roadmap:
        return roadmap
    if not steps:
        return roadmap

    steps_md = "\n".join(
        [
            f"### Step {idx+1}  {step.get('title','')}\n**Why:** {step.get('why','')}\n**Deliverable:** {step.get('deliverable','')}"
            for idx, step in enumerate(steps)
        ]
    )

    pattern = r"(## Concrete Steps\s*)(.*?)(\n## |\Z)"
    match = re.search(pattern, roadmap, flags=re.S)
    if not match:
        return roadmap
    prefix = match.group(1)
    suffix = match.group(3)
    return re.sub(pattern, f"{prefix}{steps_md}\n{suffix}", roadmap, flags=re.S)

def _fallback_action_steps(missing_skills: list[str]) -> list[dict[str, str]]:
    return []


def _fallback_interview_questions(missing_skills: list[str]) -> list[dict[str, str]]:
    return []

def _to_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned: list[str] = []
    for item in value:
        s = str(item).strip()
        if s:
            cleaned.append(s)
    return cleaned


def _coerce_local_payload(parsed: dict[str, Any]) -> None:
    missing = _to_str_list(parsed.get("missing_skills"))
    parsed["missing_skills"] = missing

    def _ensure_list(name: str) -> None:
        parsed[name] = _to_str_list(parsed.get(name))

    _ensure_list("top_priority_skills")

    steps = parsed.get("action_steps")
    if not isinstance(steps, list):
        parsed["action_steps"] = _fallback_action_steps(missing)
    else:
        fixed_steps = []
        for step in steps[:3]:
            title = str(step.get("title", "")).strip()
            why = str(step.get("why", "")).strip()
            deliverable = str(step.get("deliverable", "")).strip()
            if not title or not why or not deliverable:
                fixed_steps = _fallback_action_steps(missing)
                break
            fixed_steps.append({"title": title, "why": why, "deliverable": deliverable})
        if fixed_steps:
            parsed["action_steps"] = fixed_steps

    questions = parsed.get("interview_questions")
    if not isinstance(questions, list):
        parsed["interview_questions"] = _fallback_interview_questions(missing)
    else:
        fixed_questions = []
        for q in questions[:3]:
            question = str(q.get("question", "")).strip()
            focus = str(q.get("focus_gap", "")).strip()
            good = str(q.get("what_good_looks_like", "")).strip()
            if not question or not focus or not good:
                fixed_questions = _fallback_interview_questions(missing)
                break
            fixed_questions.append(
                {"question": question, "focus_gap": focus, "what_good_looks_like": good}
            )
        if fixed_questions:
            parsed["interview_questions"] = fixed_questions

    if not isinstance(parsed.get("match_percent"), (int, float)):
        parsed["match_percent"] = 0.0
    if not isinstance(parsed.get("match_reason"), str) or not parsed.get("match_reason"):
        parsed["match_reason"] = "Local LLM response normalized."
    if not parsed.get("top_priority_skills"):
        parsed["top_priority_skills"] = [s for s in missing[:3]]
    if parsed.get("top_priority_skills"):
        parsed["top_priority_skills"] = _to_str_list(parsed.get("top_priority_skills"))[:3]


def _filter_missing_against_jd_and_resume(
    missing: list[str], jd_text: str, resume_text: str
) -> list[str]:
    jd_lower = jd_text.lower()
    resume_lower = resume_text.lower()
    filtered: list[str] = []
    for skill in missing:
        s = str(skill).strip()
        if not s:
            continue
        s_key = _skill_key(s)
        if _phrase_in_text(s_key, jd_lower) and not _phrase_in_text(s_key, resume_lower):
            filtered.append(s)
    return filtered


def _skill_key(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9\+\#\.\-]+", str(value).lower()))


def _phrase_in_text(phrase_key: str, text: str) -> bool:
    if not phrase_key:
        return False
    phrase = re.sub(r"\s+", " ", phrase_key.strip())
    if not phrase:
        return False
    pattern = r"(?<![a-z0-9\+\#\.\-])" + re.escape(phrase) + r"(?![a-z0-9\+\#\.\-])"
    return re.search(pattern, text.lower()) is not None


def _refine_missing_skills(
    missing: list[str],
    jd_text: str,
    resume_text: str,
    jd_extracted: list[str],
    resume_extracted: list[str],
) -> list[str]:
    jd_lower = jd_text.lower()
    resume_lower = resume_text.lower()
    jd_keys = {_skill_key(s) for s in jd_extracted if s}
    resume_keys = {_skill_key(s) for s in resume_extracted if s}
    low_signal = {
        "must",
        "have",
        "required",
        "requirement",
        "requirements",
        "experience",
        "skill",
        "skills",
        "ability",
        "knowledge",
    }

    refined: list[str] = []
    seen: set[str] = set()
    for skill in missing:
        raw = str(skill).strip()
        if not raw:
            continue
        key = _skill_key(raw)
        if not key or key in seen:
            continue
        tokens = [t for t in re.findall(r"[a-z0-9\+\#\.\-]+", key) if t]
        token0 = tokens[0].strip(".-_") if tokens else ""
        if len(tokens) == 1 and token0 in low_signal:
            continue
        seen.add(key)

        in_jd = (key in jd_keys) or _phrase_in_text(key, jd_lower)
        in_resume = (key in resume_keys) or _phrase_in_text(key, resume_lower)
        if in_jd and not in_resume:
            refined.append(raw)
    return refined


def _dedupe_by_key(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        raw = str(item).strip()
        if not raw:
            continue
        key = _skill_key(raw)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(raw)
    return out


def _text_mentions_allowed_skill(
    text: str,
    required_skills: list[str],
    universe_skills: list[str],
) -> bool:
    t = str(text or "").strip().lower()
    if not t:
        return False
    for skill in required_skills:
        k = _skill_key(skill)
        if k and _phrase_in_text(k, t):
            return True
    # If no direct required-skill mention, accept only when no other known skill is mentioned.
    for skill in universe_skills:
        k = _skill_key(skill)
        if k and _phrase_in_text(k, t):
            return False
    return False


def _sanitize_llm_action_steps(
    steps: list[dict[str, str]],
    target_skills: list[str],
    universe_skills: list[str],
) -> list[dict[str, str]]:
    if not steps or not target_skills:
        return []
    out: list[dict[str, str]] = []
    for step in steps:
        title = str(step.get("title", "")).strip()
        why = str(step.get("why", "")).strip()
        deliverable = str(step.get("deliverable", "")).strip()
        if not title or not why or not deliverable:
            continue
        if not (
            _text_mentions_allowed_skill(title, target_skills, universe_skills)
            or _text_mentions_allowed_skill(why, target_skills, universe_skills)
            or _text_mentions_allowed_skill(deliverable, target_skills, universe_skills)
        ):
            continue
        out.append({"title": title, "why": why, "deliverable": deliverable})
    return out


def _sanitize_llm_questions(
    questions: list[dict[str, str]],
    target_skills: list[str],
    universe_skills: list[str],
) -> list[dict[str, str]]:
    if not questions or not target_skills:
        return []
    out: list[dict[str, str]] = []
    target_keys = {_skill_key(s): s for s in target_skills}
    for q in questions:
        question = str(q.get("question", "")).strip()
        focus_gap = str(q.get("focus_gap", "")).strip()
        what_good = str(q.get("what_good_looks_like", "")).strip()
        if not question or not what_good:
            continue
        focus_key = _skill_key(focus_gap)
        if focus_key not in target_keys:
            continue
        if not (
            _text_mentions_allowed_skill(question, target_skills, universe_skills)
            or _text_mentions_allowed_skill(what_good, target_skills, universe_skills)
            or _text_mentions_allowed_skill(focus_gap, target_skills, universe_skills)
        ):
            continue
        out.append({"question": question, "focus_gap": target_keys[focus_key], "what_good_looks_like": what_good})
    return out


def _select_growth_topics(
    resume_skills: list[str],
    jd_skills: list[str],
    ranked_skills: list[str] | None = None,
    random_seed: str | None = None,
    randomize_unweighted: bool = False,
) -> list[str]:
    ranked = _dedupe_by_key([str(s).strip() for s in (ranked_skills or []) if str(s).strip()])
    resume = _dedupe_by_key(resume_skills)
    jd_keys = {_skill_key(s) for s in jd_skills}
    resume_keys = {_skill_key(s): s for s in resume}
    overlap = [resume_keys[k] for k in resume_keys if k in jd_keys]

    if settings.taxonomy_provider == "esco" or randomize_unweighted:
        # ESCO has no native weight; allow stable randomized ordering for growth focus.
        rng = random.Random(random_seed or "growth-random")
        overlap = list(overlap)
        resume = list(resume)
        rng.shuffle(overlap)
        rng.shuffle(resume)
        candidates = _dedupe_by_key(overlap + resume)
    else:
        # O*NET / hybrid keeps weighted ranking first.
        candidates = _dedupe_by_key(ranked + overlap + resume)
    return candidates[:3]


def _compute_overlap_match(
    jd_skills: list[str],
    resume_skills: list[str],
) -> tuple[float, int, int]:
    jd_keys = {_skill_key(s) for s in jd_skills if _skill_key(s)}
    resume_keys = {_skill_key(s) for s in resume_skills if _skill_key(s)}
    if not jd_keys:
        return 0.0, 0, 0
    matched = len(jd_keys & resume_keys)
    total = len(jd_keys)
    return round((matched / total) * 100, 2), matched, total


def _validate_roadmap_markdown(text: str) -> None:
    import re

    # Normalize unicode dashes and whitespace
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    text = "\n".join(line.rstrip() for line in text.splitlines())

    # Normalize common heading variants from LLMs
    if "# Gap Summary" in text and "## Gap Summary" not in text:
        text = text.replace("# Gap Summary", "## Gap Summary", 1)
    if "# Priority Skills to Learn" in text and "## Priority Skills to Learn" not in text:
        text = text.replace("# Priority Skills to Learn", "## Priority Skills to Learn", 1)
    if "# Concrete Steps" in text and "## Concrete Steps" not in text:
        text = text.replace("# Concrete Steps", "## Concrete Steps", 1)
    if "# Expected Outcomes / Readiness" in text and "## Expected Outcomes / Readiness" not in text:
        text = text.replace("# Expected Outcomes / Readiness", "## Expected Outcomes / Readiness", 1)
    if "# Suggested Learning Order" in text and "## Suggested Learning Order" not in text:
        text = text.replace("# Suggested Learning Order", "## Suggested Learning Order", 1)

    required_headings = [
        "## Gap Summary",
        "## Priority Skills to Learn",
        "## Concrete Steps",
        "## Expected Outcomes / Readiness",
        "## Suggested Learning Order",
    ]
    positions: list[int] = []
    for heading in required_headings:
        idx = text.find(heading)
        if idx == -1:
            raise ValueError(f"roadmap_markdown missing heading: {heading}")
        positions.append(idx)
    if positions != sorted(positions):
        raise ValueError("roadmap_markdown headings out of order")

    # Tolerate empty sections; downstream inject/fallback can repair content.
    # We still enforce heading presence and ordering above.


    def _section_slice(start: str, end: str | None) -> str:
        s = text.split(start, 1)[1]
        if end:
            s = s.split(end, 1)[0]
        return s.strip()

    gap_summary = _section_slice("## Gap Summary", "## Priority Skills to Learn")
    if gap_summary:
        sentences = [s for s in re.split(r"[.!?]+", gap_summary) if s.strip()]
        if len(sentences) < 1:
            raise ValueError("roadmap_markdown Gap Summary must have at least 1 sentence")

    priority = _section_slice("## Priority Skills to Learn", "## Concrete Steps")
    priority_lines = [line.strip() for line in priority.splitlines() if line.strip()]
    priority_items = [
        line
        for line in priority_lines
        if line.startswith(("- ", "* ", "+ ")) or re.match(r"^\d+\.\s+", line)
    ]
    # Tolerate plain-line skill lists from some providers (no bullet prefix),
    # as long as the section is compact and not obviously prose/template text.
    if not priority_items and priority_lines:
        priority_items = [
            line
            for line in priority_lines
            if len(line.split()) <= 6 and not line.lower().startswith("##")
        ]
    if priority and not (1 <= len(priority_items) <= 10):
        raise ValueError("roadmap_markdown Priority Skills must have 1-10 bullets")

    steps = _section_slice("## Concrete Steps", "## Expected Outcomes / Readiness")
    step_titles = re.findall(r"^### Step [1-3][\s:]+.+$", steps, flags=re.M)
    if steps:
        if len(step_titles) < 1 or len(step_titles) > 3:
            raise ValueError("roadmap_markdown Concrete Steps must have 1-3 steps")
        if steps.count("**Why:**") < len(step_titles) or steps.count("**Deliverable:**") < len(step_titles):
            raise ValueError("roadmap_markdown Concrete Steps must include Why and Deliverable")

    outcomes = _section_slice("## Expected Outcomes / Readiness", "## Suggested Learning Order")
    outcome_items = [
        line
        for line in outcomes.splitlines()
        if line.strip().startswith(("- ", "* ", "+ "))
    ]
    if outcomes and len(outcome_items) < 1:
        raise ValueError("roadmap_markdown Expected Outcomes must have at least 1 bullet")

    order = _section_slice("## Suggested Learning Order", None)
    order_items = [line for line in order.splitlines() if re.match(r"^[1-3]\.\s+", line.strip())]
    if order and (len(order_items) < 1 or len(order_items) > 3):
        raise ValueError("roadmap_markdown Suggested Learning Order must have 1-3 items")


def _has_placeholder_text(text: str) -> bool:
    lowered = text.lower()
    markers = [
        "write 2",
        "write 3",
        "write 23",
        "provide exactly",
        "clear action title",
        "one concise sentence",
        "one measurable artifact",
        "repeat for step",
    ]
    return any(m in lowered for m in markers)


def _extract_critical_skills(jd_text: str) -> list[str]:
    # ESCO-regex mode: only pick skills from ontology that appear in "required/must" sentences
    critical_markers = ("must", "required", "mandatory", "wajib", "harus", "diwajibkan", "must-have")
    sentences = re.split(r"[.\n]", jd_text)
    critical_sentences = [s for s in sentences if any(m in s.lower() for m in critical_markers)]
    if not critical_sentences:
        return []
    return extract_skills(" ".join(critical_sentences))


def _repair_prompt(base_prompt: str, raw_response: str, error: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "The previous response did not match the required JSON schema.\n"
        f"Validation error: {error}\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{"
        "\"missing_skills\": [\"string\"], "
        "\"top_priority_skills\": [\"string\"], "
        "\"action_steps\": [{\"title\":\"\",\"why\":\"\",\"deliverable\":\"\"}, ... x3], "
        "\"interview_questions\": [{\"question\":\"\",\"focus_gap\":\"\",\"what_good_looks_like\":\"\"}, ... x3], "
        "\"roadmap_markdown\": \"string\", "
        "\"match_percent\": 0, "
        "\"match_reason\": \"string\""
        "}\n\n"
        "Here is the previous response to repair:\n"
        f"{raw_response}"
    )


def _rank_prompt(missing_skills: list[str], jd_text: str) -> str:
    skills = ", ".join(missing_skills)
    if len(jd_text) > settings.max_prompt_chars:
        jd_text = jd_text[: settings.max_prompt_chars]
    return (
        "You are ranking missing skills by importance for the target job description.\n"
        f"Job description:\n{jd_text}\n\n"
        f"Missing skills: {skills}\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\"ranked\": [\"skill1\", \"skill2\", \"skill3\"]}\n"
        "Rules:\n"
        "- Output exactly 3 items.\n"
        "- Each item must be copied from the Missing skills list.\n"
    )


def _infer_context(jd_text: str) -> str:
    import re

    jd = jd_text.lower()
    tags: list[str] = []
    if re.search(r"\bsaas\b", jd):
        tags.append("SaaS")
    if re.search(r"\berp\b", jd):
        tags.append("ERP")
    if re.search(r"\bmicroservices?\b", jd):
        tags.append("microservices")
    if re.search(r"\bapi\b", jd) or re.search(r"\bgrpc\b", jd) or re.search(r"\brest\b", jd):
        tags.append("API services")
    if re.search(r"\bdata\b", jd):
        tags.append("data workflows")
    if re.search(r"\bcloud\b", jd) or re.search(r"\baws\b", jd) or re.search(r"\bgcp\b", jd) or re.search(r"\bazure\b", jd):
        tags.append("cloud deployment")
    if tags:
        return " and ".join(tags[:3])
    return "this role"


def _build_action_steps(missing_skills: list[str], jd_text: str) -> list[dict[str, str]]:
    context = _infer_context(jd_text)
    variants = [
        context,
        f"{context} reliability",
        f"{context} scaling",
    ]
    steps: list[dict[str, str]] = []
    if not missing_skills:
        missing_skills = ["core skill"]
    for idx in range(3):
        skill = missing_skills[idx] if idx < len(missing_skills) else missing_skills[0]
        variant = variants[idx]
        steps.append(
            {
                "title": f"Build a {variant} module using {skill}",
                "why": f"Demonstrates practical use of {skill} in a {variant} context.",
                "deliverable": f"A small, reviewable project or case study showing {skill} applied to {variant}.",
            }
        )
    return steps


def _build_interview_questions(missing_skills: list[str], jd_text: str) -> list[dict[str, str]]:
    context = _infer_context(jd_text)
    questions: list[dict[str, str]] = []
    if not missing_skills:
        return questions
    patterns = [
        {
            "q": "Walk through a recent decision where you used {skill} in {variant}.",
            "w": "Specific design choice, tradeoffs, and measurable impact using {skill}.",
        },
        {
            "q": "What pitfalls do you watch for when applying {skill} in {variant}?",
            "w": "Mentions real failure modes, mitigations, and validation strategy.",
        },
        {
            "q": "How would you implement {skill} for a {variant} component end-to-end?",
            "w": "Clear steps from design to testing to deployment using {skill}.",
        },
    ]
    for idx in range(3):
        skill = missing_skills[idx] if idx < len(missing_skills) else missing_skills[0]
        variant = context if idx == 0 else f"{context} reliability" if idx == 1 else f"{context} scaling"
        pattern = patterns[idx]
        questions.append(
            {
                "question": pattern["q"].format(skill=skill, variant=variant),
                "focus_gap": skill,
                "what_good_looks_like": pattern["w"].format(skill=skill, variant=variant),
            }
        )
    return questions


def _count_skill_occurrences(skill: str, jd_text: str) -> int:
    import re

    tokens = re.findall(r"[a-z0-9\+\#\-\.]+", skill.lower())
    if not tokens:
        return 0
    if len(tokens) == 1:
        pattern = r"\b" + re.escape(tokens[0]) + r"\b"
        return len(re.findall(pattern, jd_text.lower()))
    phrase = r"\b" + r"\s+".join(re.escape(t) for t in tokens) + r"\b"
    return len(re.findall(phrase, jd_text.lower()))


async def _pre_rank_missing_skills(
    session: AsyncSession, missing_skills: list[str], jd_text: str
) -> list[str]:
    if not missing_skills:
        return []
    import re
    depth_map = await get_skill_depth_map(session)
    scored: list[tuple[float, int, str]] = []
    stopwords = {"and", "or", "the", "a", "an", "of", "to", "in", "on", "for", "with", "by", "at"}
    for idx, skill in enumerate(missing_skills):
        tokens = re.findall(r"[a-z0-9\+\#\-\.]+", skill.lower())
        if not tokens:
            continue
        if len(tokens) == 1 and (tokens[0] in stopwords or len(tokens[0]) < 3):
            continue
        freq = _count_skill_occurrences(skill, jd_text)
        depth = depth_map.get(skill.lower(), 0)
        length_bonus = min(len(skill) / 10.0, 2.0)
        score = (freq * 2.0) + (depth * 1.0) + length_bonus
        scored.append((score, idx, skill))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [s for _, _, s in scored]


async def _rank_missing_skills(
    session: AsyncSession, missing_skills: list[str], jd_text: str
) -> list[str]:
    pre_ranked = await _pre_rank_missing_skills(session, missing_skills, jd_text)
    return pre_ranked[:3]



async def _llm_classify_skills(
    provider: LlmProvider,
    skills: list[str],
) -> tuple[list[str], list[str]] | None:
    if getattr(provider, "name", "") == "heuristic":
        return None
    if getattr(provider, "name", "") == "local_llm":
        return None
    if not skills:
        return [], []
    prompt = (
        "Classify the following skills into hard vs soft.\n"
        "Return ONLY valid JSON with this schema:\n"
        "{\"hard\": [\"...\"], \"soft\": [\"...\"]}\n"
        "Rules:\n"
        "- Only use skills from the input list.\n"
        "- Do not invent new skills.\n\n"
        f"SKILLS:\n{', '.join(skills)}"
    )
    try:
        raw = await provider.generate(prompt)
        data = _parse_json(raw)
        hard = [str(s).strip() for s in data.get("hard", []) if str(s).strip() in skills]
        soft = [str(s).strip() for s in data.get("soft", []) if str(s).strip() in skills]
        return list(dict.fromkeys(hard)), list(dict.fromkeys(soft))
    except Exception:
        return None

async def run_gap_analysis_ai(
    session: AsyncSession,
    gap_analysis_id: UUID,
    provider: LlmProvider,
    prompt: str,
    *,
    fallback_to: str | None = None,
) -> None:
    try:
        analysis = (await session.execute(select(GapAnalysis).where(GapAnalysis.id == gap_analysis_id))).scalars().first()
    except SQLAlchemyError as e:
        logger.error(
            f"Database error fetching gap_analysis {gap_analysis_id}",
            extra={"gap_analysis_id": str(gap_analysis_id), "error": str(e)},
            exc_info=True,
        )
        raise ValueError(f"Database error: {e}") from e
    
    if analysis is None:
        logger.warning(f"Gap analysis {gap_analysis_id} not found")
        raise ValueError("gap_analysis not found")
    analysis.processing_started_at = datetime.now(timezone.utc)
    await session.commit()

    def _provider_timeout() -> float:
        return (
            settings.local_llm_timeout_seconds
            if getattr(provider, "name", "") == "local_llm"
            else settings.llm_timeout_seconds
        )

    async def _call_llm(call_prompt: str) -> tuple[dict[str, Any] | None, str | None, int]:
        start = time.perf_counter()
        try:
            raw = await asyncio.wait_for(provider.generate(call_prompt), timeout=_provider_timeout())
        except Exception as exc:  # noqa: BLE001
            duration_ms = int((time.perf_counter() - start) * 1000)
            error_text = str(exc) or repr(exc)
            raise LlmCallError(error_text, duration_ms) from exc

        duration_ms = int((time.perf_counter() - start) * 1000)
        try:
            parsed = _parse_json(raw)
        except Exception as exc:  # noqa: BLE001
            error_text = str(exc) or repr(exc)
            return None, error_text, duration_ms

        return parsed, None, duration_ms

    try:
        parsed, error, duration_ms = await _call_llm(prompt)
        if parsed is None:
            if getattr(provider, "name", "") == "local_llm":
                raise ValueError("local_invalid_json")
            repaired_prompt = _repair_prompt(prompt, "", error or "invalid JSON")
            parsed, error, duration_ms = await _call_llm(repaired_prompt)
            if parsed is None:
                await _log_llm_run(
                    session=session,
                    gap_analysis_id=gap_analysis_id,
                    provider=provider.name,
                    model=provider.model,
                    request_hash=_hash_prompt(repaired_prompt),
                    response_json={"error": error or "invalid JSON after repair", "fallback_to": fallback_to or "repair"},
                    status=LlmRunStatus.FAILED,
                    error_message=error or "invalid JSON after repair",
                    duration_ms=duration_ms,
                )
                await _mark_failed_validation(session, analysis, error or "invalid JSON after repair")
                return

        if getattr(provider, "name", "") == "local_llm":
            _coerce_local_payload(parsed)
            roadmap = parsed.get("roadmap_markdown") if isinstance(parsed, dict) else None
            try:
                if isinstance(roadmap, str):
                    _validate_roadmap_markdown(roadmap)
                else:
                    raise ValueError("roadmap missing")
            except Exception:
                parsed["roadmap_markdown"] = _fallback_roadmap_markdown(
                    parsed.get("missing_skills") or [],
                    parsed.get("action_steps") or [],
                )

        try:
            validated = GapAnalysisAIResult.model_validate(parsed)
        except ValidationError as exc:
            roadmap_error = any(
                err.get("loc", [None])[0] == "roadmap_markdown" for err in exc.errors()
            )
            if roadmap_error and isinstance(parsed, dict):
                parsed["roadmap_markdown"] = _fallback_roadmap_markdown(
                    parsed.get("missing_skills") or [],
                    parsed.get("action_steps") or [],
                )
                try:
                    validated = GapAnalysisAIResult.model_validate(parsed)
                except ValidationError:
                    validated = None
            else:
                validated = None
            if validated is None:
                if getattr(provider, "name", "") == "local_llm":
                    _coerce_local_payload(parsed)
                    try:
                        validated = GapAnalysisAIResult.model_validate(parsed)
                    except ValidationError as exc_local:
                        await _log_llm_run(
                            session=session,
                            gap_analysis_id=gap_analysis_id,
                            provider=provider.name,
                            model=provider.model,
                            request_hash=_hash_prompt(prompt),
                            response_json=parsed if isinstance(parsed, dict) else {"raw": parsed, "fallback_to": fallback_to},
                            status=LlmRunStatus.FAILED,
                            error_message=str(exc_local),
                            duration_ms=duration_ms,
                        )
                        raise ValueError("local_invalid_json") from exc_local
                repaired_prompt = _repair_prompt(prompt, json.dumps(parsed, ensure_ascii=True), str(exc))
                parsed2, error2, duration_ms = await _call_llm(repaired_prompt)
                if parsed2 is None:
                    await _log_llm_run(
                        session=session,
                        gap_analysis_id=gap_analysis_id,
                        provider=provider.name,
                        model=provider.model,
                        request_hash=_hash_prompt(repaired_prompt),
                        response_json={"error": error2 or "invalid JSON after repair", "fallback_to": fallback_to or "repair"},
                        status=LlmRunStatus.FAILED,
                        error_message=error2 or "invalid JSON after repair",
                        duration_ms=duration_ms,
                    )
                    await _mark_failed_validation(session, analysis, error2 or "invalid JSON after repair")
                    return
                try:
                    validated = GapAnalysisAIResult.model_validate(parsed2)
                    parsed = parsed2
                except ValidationError as exc2:
                    await _log_llm_run(
                        session=session,
                        gap_analysis_id=gap_analysis_id,
                        provider=provider.name,
                        model=provider.model,
                        request_hash=_hash_prompt(repaired_prompt),
                        response_json=parsed2 if isinstance(parsed2, dict) else {"raw": parsed2, "fallback_to": fallback_to},
                        status=LlmRunStatus.FAILED,
                        error_message=str(exc2),
                        duration_ms=duration_ms,
                    )
                    await _mark_failed_validation(session, analysis, str(exc2))
                    return
        await _log_llm_run(
            session=session,
            gap_analysis_id=gap_analysis_id,
            provider=provider.name,
            model=provider.model,
            request_hash=_hash_prompt(prompt),
            response_json=parsed,
            status=LlmRunStatus.SUCCESS,
            error_message=None,
            duration_ms=duration_ms,
        )

        try:
            await _persist_success(session, analysis, validated, provider)
        except Exception as exc:  # noqa: BLE001
            await session.refresh(analysis)
            if analysis.status == GapAnalysisStatus.DONE:
                return
            analysis.status = GapAnalysisStatus.FAILED_LLM
            analysis.error_message = str(exc)[:1000]
            analysis.last_error_at = datetime.now(timezone.utc)
            await session.commit()
            return
    except LlmCallError as exc:
        duration_ms = getattr(exc, "duration_ms", 0)
        await _log_llm_run(
            session=session,
            gap_analysis_id=gap_analysis_id,
            provider=provider.name,
            model=provider.model,
            request_hash=_hash_prompt(prompt),
            response_json={"error": str(exc) or "llm_failed", "fallback_to": fallback_to},
            status=LlmRunStatus.FAILED,
            error_message=str(exc) or "llm_failed",
            duration_ms=duration_ms,
        )
        if getattr(provider, "name", "") == "heuristic":
            await session.refresh(analysis)
            if analysis.status != GapAnalysisStatus.DONE:
                analysis.status = GapAnalysisStatus.FAILED_LLM
                analysis.error_message = str(exc) or "llm_failed"
                analysis.last_error_at = datetime.now(timezone.utc)
                await session.commit()
            return
        if "rate_limited" in str(exc):
            raise ValueError("rate_limited") from exc
        if getattr(provider, "name", "") == "local_llm":
            if "timeout" in str(exc).lower():
                raise ValueError("local_timeout") from exc
            raise ValueError("local_llm_failed") from exc
        if getattr(provider, "name", "") != "heuristic":
            raise ValueError("llm_failed") from exc
        if analysis.status == GapAnalysisStatus.DONE:
            return


async def _persist_success(
    session: AsyncSession,
    analysis: GapAnalysis,
    result: GapAnalysisAIResult,
    provider: LlmProvider,
) -> None:
    override = analysis.jd_skills_override if isinstance(analysis.jd_skills_override, list) else None
    matcher_missing, matcher_match_percent, matcher_match_reason, matcher_top = await match_skills(
        resume_text=analysis.resume_text,
        jd_text=analysis.jd_text,
        jd_skills_override=override,
    )
    use_matcher = getattr(provider, "name", "") == "heuristic"
    missing = _to_str_list(result.missing_skills)
    match_percent = result.match_percent
    match_reason = result.match_reason
    top = _to_str_list(result.top_priority_skills)
    # Score source:
    # - heuristic mode: use matcher directly
    # - non-heuristic: deterministic overlap guardrail below is source of truth
    if use_matcher and matcher_match_reason:
        match_percent = matcher_match_percent
        match_reason = matcher_match_reason
        top = matcher_top

    # Full refine: deterministic missing is source of truth
    seen = set()
    missing = [s for s in missing if s and not (s.lower() in seen or seen.add(s.lower()))]
    jd_detected, resume_detected = await detect_skills(analysis.resume_text, analysis.jd_text)
    jd_extracted = _dedupe_by_key(jd_detected)
    resume_extracted = _dedupe_by_key(resume_detected)
    jd_key_to_label = {_skill_key(s): s for s in jd_extracted if _skill_key(s)}
    resume_key_set = {_skill_key(s) for s in resume_extracted if _skill_key(s)}
    overlap_percent, overlap_matched, overlap_total = _compute_overlap_match(jd_extracted, resume_extracted)
    if overlap_total > 0:
        match_percent = overlap_percent
        match_reason = f"Deterministic overlap matched {overlap_matched} of {overlap_total} JD skills."
    llm_refined_missing = _refine_missing_skills(
        missing=missing,
        jd_text=analysis.jd_text,
        resume_text=analysis.resume_text,
        jd_extracted=jd_extracted,
        resume_extracted=resume_extracted,
    )
    matcher_refined_missing = _refine_missing_skills(
        missing=matcher_missing,
        jd_text=analysis.jd_text,
        resume_text=analysis.resume_text,
        jd_extracted=jd_extracted,
        resume_extracted=resume_extracted,
    )
    # FACT layer: missing skills come from deterministic matcher diff.
    if matcher_refined_missing:
        missing = list(matcher_refined_missing)
    elif llm_refined_missing:
        missing = list(llm_refined_missing)
    else:
        missing = list(_dedupe_by_key(matcher_missing))
    # Deterministic source of truth: missing = JD skills not present in resume skills.
    deterministic_missing = [
        jd_key_to_label[k]
        for k in jd_key_to_label.keys()
        if k not in resume_key_set
    ]
    deterministic_missing = _refine_missing_skills(
        missing=deterministic_missing,
        jd_text=analysis.jd_text,
        resume_text=analysis.resume_text,
        jd_extracted=jd_extracted,
        resume_extracted=resume_extracted,
    )
    if deterministic_missing:
        missing = _dedupe_by_key(deterministic_missing)
    else:
        missing = []
    # Final invariant: missing must be consistent with detect_skills output.
    # Keep only skills that are in JD and not present in resume.
    jd_key_set = set(jd_key_to_label.keys())
    missing = [
        s
        for s in _dedupe_by_key(missing)
        if _skill_key(s) in jd_key_set and _skill_key(s) not in resume_key_set
    ]
    original_missing = list(missing)
    provider_is_heuristic = getattr(provider, "name", "") == "heuristic"

    missing_changed = set(map(str.lower, original_missing)) != set(map(str.lower, missing))

    hybrid_randomize = False
    if settings.taxonomy_provider == "hybrid":
        onet_kind_map = await get_onet_skill_kind_map_db()
        onet_keys = set(onet_kind_map.keys())
        probe = _dedupe_by_key(jd_extracted + resume_extracted + matcher_top)
        hybrid_randomize = not any(_skill_key(s) in onet_keys for s in probe)

    growth_topics = _select_growth_topics(
        resume_extracted,
        jd_extracted,
        matcher_top,
        random_seed=str(analysis.id),
        randomize_unweighted=hybrid_randomize,
    )
    generation_topics = missing if missing else growth_topics
    skill_universe = _dedupe_by_key(jd_extracted + resume_extracted + generation_topics)

    interview_questions = result.interview_questions if not provider_is_heuristic else []
    priority_skills = result.top_priority_skills if not provider_is_heuristic else []

    if provider_is_heuristic:
        ranked = await _rank_missing_skills(session, missing, analysis.jd_text)
        missing_for_steps = ranked if ranked else generation_topics[:3]
        action_steps = _build_action_steps(missing_for_steps, analysis.jd_text)
    else:
        action_steps = result.action_steps if isinstance(result.action_steps, list) else []
        if not action_steps and generation_topics:
            action_steps = _build_action_steps(generation_topics[:3], analysis.jd_text)

    if not action_steps:
        action_steps = _fallback_action_steps(generation_topics)

    def _steps_to_dicts(steps: list[Any]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for step in steps:
            if isinstance(step, dict):
                out.append(
                    {
                        "title": str(step.get("title", "")).strip(),
                        "why": str(step.get("why", "")).strip(),
                        "deliverable": str(step.get("deliverable", "")).strip(),
                    }
                )
            elif hasattr(step, "model_dump"):
                data = step.model_dump()
                out.append(
                    {
                        "title": str(data.get("title", "")).strip(),
                        "why": str(data.get("why", "")).strip(),
                        "deliverable": str(data.get("deliverable", "")).strip(),
                    }
                )
        return out

    def _questions_to_dicts(questions: list[Any]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for q in questions:
            if isinstance(q, dict):
                out.append(
                    {
                        "question": str(q.get("question", "")).strip(),
                        "focus_gap": str(q.get("focus_gap", "")).strip(),
                        "what_good_looks_like": str(q.get("what_good_looks_like", "")).strip(),
                    }
                )
            elif hasattr(q, "model_dump"):
                data = q.model_dump()
                out.append(
                    {
                        "question": str(data.get("question", "")).strip(),
                        "focus_gap": str(data.get("focus_gap", "")).strip(),
                        "what_good_looks_like": str(data.get("what_good_looks_like", "")).strip(),
                    }
                )
        return out

    def _normalize_llm_questions(
        questions: list[dict[str, str]],
        target_skills: list[str],
    ) -> list[dict[str, str]]:
        if not questions or not target_skills:
            return []
        normalized: list[dict[str, str]] = []
        target_lower = {m.lower(): m for m in target_skills}
        for q in questions:
            question = str(q.get("question", "")).strip()
            focus_gap = str(q.get("focus_gap", "")).strip()
            what_good = str(q.get("what_good_looks_like", "")).strip()
            if not question or not what_good:
                continue
            focus_key = focus_gap.lower() if focus_gap else ""
            if focus_key not in target_lower:
                matched = None
                q_lower = question.lower()
                for token in target_skills:
                    if token.lower() in q_lower:
                        matched = token
                        break
                focus_gap = matched if matched is not None else target_skills[0]
            normalized.append(
                {
                    "question": question,
                    "focus_gap": focus_gap,
                    "what_good_looks_like": what_good,
                }
            )
        if not normalized:
            return []
        # Keep LLM content first; only pad to 3 when provider returns <3 items.
        if len(normalized) >= 3:
            return normalized[:3]
        idx = 0
        while len(normalized) < 3:
            base = normalized[idx % len(normalized)]
            next_gap = target_skills[len(normalized) % len(target_skills)]
            normalized.append(
                {
                    "question": base["question"],
                    "focus_gap": next_gap,
                    "what_good_looks_like": base["what_good_looks_like"],
                }
            )
            idx += 1
        return normalized[:3]

    action_steps = _steps_to_dicts(action_steps)
    if getattr(provider, "name", "") != "heuristic":
        action_steps = _sanitize_llm_action_steps(action_steps, generation_topics, skill_universe)
    interview_questions = _questions_to_dicts(interview_questions)
    if getattr(provider, "name", "") != "heuristic":
        interview_questions = _normalize_llm_questions(interview_questions, generation_topics)
        interview_questions = _sanitize_llm_questions(interview_questions, generation_topics, skill_universe)
    if not interview_questions:
        interview_questions = _build_interview_questions(generation_topics[:3], analysis.jd_text)

    if getattr(provider, "name", "") != "heuristic":
        priority_skills = _to_str_list(priority_skills)[:3] if isinstance(priority_skills, list) else []
    if not priority_skills:
        priority_skills = generation_topics[:3]
    # Priority sync rule: top must be subset of missing or weakly matched.
    jd_keys = {_skill_key(s): s for s in jd_extracted}
    resume_key_set = {_skill_key(s) for s in resume_extracted}
    missing_key_set = {_skill_key(s) for s in missing}
    weak_key_set = {k for k in jd_keys.keys() if k in resume_key_set and k not in missing_key_set}
    allowed_top = missing_key_set | weak_key_set
    top = [s for s in _dedupe_by_key(priority_skills) if _skill_key(s) in allowed_top]
    if not top and missing:
        top = missing[:3]
    if not top and not missing:
        top = growth_topics[:3]

    def _step_to_dict(step: Any) -> dict[str, str]:
        if isinstance(step, dict):
            return {
                "title": str(step.get("title", "")).strip(),
                "why": str(step.get("why", "")).strip(),
                "deliverable": str(step.get("deliverable", "")).strip(),
            }
        if hasattr(step, "title") and hasattr(step, "why") and hasattr(step, "deliverable"):
            return {
                "title": str(getattr(step, "title", "")).strip(),
                "why": str(getattr(step, "why", "")).strip(),
                "deliverable": str(getattr(step, "deliverable", "")).strip(),
            }
        return {"title": "", "why": "", "deliverable": ""}

    generated_roadmap = "\n".join(
        [
            f"{i+1}. **{_step_to_dict(step)['title']}**\n   - Why: {_step_to_dict(step)['why']}\n   - Deliverable: {_step_to_dict(step)['deliverable']}"
            for i, step in enumerate(action_steps)
        ]
    )
    roadmap_markdown = result.roadmap_markdown
    if not use_matcher and missing_changed:
        roadmap_markdown = _fallback_roadmap_markdown(missing, action_steps)
    if not roadmap_markdown:
        roadmap_markdown = _fallback_roadmap_markdown(generation_topics, action_steps)
    else:
        if len(action_steps) >= 1:
            roadmap_markdown = _inject_steps_into_roadmap(roadmap_markdown, action_steps)

    abstract_review_flags = await get_abstract_skill_review_flags(analysis.resume_text, jd_extracted)

    # Decision layer
    llm_missing_set = {s.lower() for s in llm_refined_missing}
    matcher_missing_set = {s.lower() for s in matcher_missing}
    jd_skills = jd_extracted
    resume_skills = resume_extracted
    jd_set = {s.lower() for s in jd_skills}
    resume_set = {s.lower() for s in resume_skills}

    rule_violation = False
    if not missing and not growth_topics:
        rule_violation = True
    if any(s.lower() not in jd_set for s in missing):
        rule_violation = True
    if any(s.lower() in resume_set for s in missing):
        rule_violation = True
    if len(action_steps) != 3 or len(interview_questions) != 3:
        rule_violation = True
    if roadmap_markdown and any(s.get("title", "").lower() not in roadmap_markdown.lower() for s in action_steps):
        rule_violation = True
    if roadmap_markdown and _has_placeholder_text(roadmap_markdown):
        rule_violation = True

    # model conflict checks
    model_conflict = False
    if matcher_match_percent is not None:
        if abs((match_percent or 0) - matcher_match_percent) >= 20:
            model_conflict = True
    if llm_missing_set and matcher_missing_set:
        overlap = len(llm_missing_set & matcher_missing_set) / max(len(llm_missing_set), 1)
        diff_ratio = 1 - overlap
        if overlap < 0.7 or diff_ratio >= 0.5:
            model_conflict = True

    # critical skills
    critical_skills = _extract_critical_skills(analysis.jd_text)
    critical_missing = [s for s in critical_skills if s.lower() not in resume_set]
    critical_skill_missing = bool(critical_missing)

    # Hybrid confidence: matcher score + model agreement penalties.
    base_conf = max(0.0, min((match_percent or 0) / 100.0, 1.0))
    agreement_penalty = 0.0
    if model_conflict:
        agreement_penalty += 0.2
    if rule_violation:
        agreement_penalty += 0.2
    if critical_skill_missing:
        agreement_penalty += 0.1
    if getattr(result, "llm_repaired", False):
        agreement_penalty += 0.1
    confidence_score = round(max(0.0, min(1.0, base_conf - agreement_penalty)), 4)
    review_reasons: list[str] = []
    if getattr(result, "llm_repaired", False):
        review_reasons.append("llm_repaired")
    if rule_violation:
        review_reasons.append("rule_violation")
    if model_conflict:
        review_reasons.append("model_conflict")
    if critical_skill_missing:
        review_reasons.append("critical_skill_missing")
    if confidence_score < 0.5:
        review_reasons.append("reject_confidence")
    elif confidence_score < 0.75:
        review_reasons.append("low_confidence")
    if abstract_review_flags:
        review_reasons.append("abstract_skill_review_band")

    review_required = bool(review_reasons)
    if confidence_score < 0.5:
        decision = "REJECT"
    elif review_required or confidence_score < 0.75:
        decision = "REVIEW"
    else:
        decision = "ACCEPT"

    gap_result = GapResult(
        gap_analysis_id=analysis.id,
        missing_skills=missing,
        action_steps=action_steps,
        interview_questions=interview_questions,
        roadmap_markdown=roadmap_markdown,
        match_percent=match_percent,
        match_reason=match_reason,
        top_priority_skills=top,
        confidence_score=confidence_score,
        decision=decision,
        review_required=review_required,
        review_reasons={"reasons": review_reasons, "critical_missing": critical_missing, "abstract_skill_reviews": abstract_review_flags},
    )
    await session.refresh(analysis)
    if analysis.status == GapAnalysisStatus.DONE and analysis.gap_result is not None:
        return
    analysis.status = GapAnalysisStatus.DONE
    analysis.error_message = None
    analysis.last_error_at = None
    session.add(gap_result)
    try:
        await session.commit()
    except Exception:  # noqa: BLE001
        await session.rollback()
        existing = (
            await session.execute(
                select(GapResult).where(GapResult.gap_analysis_id == analysis.id)
            )
        ).scalars().first()
        if existing is not None:
            await session.refresh(analysis)
            analysis.status = GapAnalysisStatus.DONE
            analysis.error_message = None
            analysis.last_error_at = None
            await session.commit()
            return
        raise


async def _mark_failed_validation(session: AsyncSession, analysis: GapAnalysis, error_message: str) -> None:
    await session.refresh(analysis)
    if analysis.status == GapAnalysisStatus.DONE:
        return
    analysis.status = GapAnalysisStatus.FAILED_VALIDATION
    original_length = len(error_message)
    truncated_message = error_message[:1000]
    if original_length > 1000:
        logger.warning(
            f"Error message truncated for gap_analysis {analysis.id}",
            extra={
                "gap_analysis_id": str(analysis.id),
                "original_length": original_length,
                "truncated_length": len(truncated_message),
            },
        )
    analysis.error_message = truncated_message
    analysis.last_error_at = datetime.now(timezone.utc)
    await session.commit()


async def _log_llm_run(
    *,
    session: AsyncSession,
    gap_analysis_id: UUID,
    provider: str,
    model: str,
    request_hash: str,
    response_json: dict[str, Any],
    status: LlmRunStatus,
    error_message: str | None,
    duration_ms: int,
) -> None:
    run = LlmRun(
        gap_analysis_id=gap_analysis_id,
        provider=provider,
        model=model,
        request_hash=request_hash,
        response_json=response_json,
        status=status,
        error_message=error_message,
        duration_ms=duration_ms,
    )
    session.add(run)
    await session.commit()
