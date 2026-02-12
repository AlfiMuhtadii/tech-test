from __future__ import annotations

import re
import logging
from typing import Iterable
import httpx
from sqlalchemy import select

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.models.gap import GapAnalysis, GapAnalysisStatus
from app.services.gap_analysis_ai import run_gap_analysis_ai, LlmProvider
from app.services.skill_matcher import match_skills, detect_skills


def _context_terms(jd_text: str, missing: list[str]) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9\+#\.\-]{3,}", jd_text.lower())
    stop = {
        "and", "the", "with", "for", "to", "in", "of", "that", "this", "from",
        "will", "have", "has", "are", "you", "your", "our", "role", "job",
        "candidate", "required", "requirements", "responsibilities", "experience",
    }
    missing_tokens = {t for m in missing for t in re.findall(r"[a-zA-Z0-9\+#\.\-]{2,}", m.lower())}
    out: list[str] = []
    for t in tokens:
        if t in stop or t in missing_tokens:
            continue
        if t not in out:
            out.append(t)
        if len(out) >= 6:
            break
    return out


def _rank_missing_skills(missing: list[str], jd_text: str) -> list[str]:
    if not missing:
        return []
    scored: list[tuple[float, int, str]] = []
    stopwords = {"and", "or", "the", "a", "an", "of", "to", "in", "on", "for", "with", "by", "at"}
    jd = jd_text.lower()
    for idx, skill in enumerate(missing):
        s = str(skill).strip()
        if not s:
            continue
        tokens = re.findall(r"[a-z0-9\+\#\-\.]+", s.lower())
        if not tokens:
            continue
        if len(tokens) == 1 and (tokens[0] in stopwords or len(tokens[0]) < 3):
            continue
        freq = len(re.findall(r"\b" + re.escape(tokens[0]) + r"\b", jd)) if tokens else 0
        length_bonus = min(len(s) / 10.0, 2.0)
        score = (freq * 2.0) + length_bonus
        scored.append((score, idx, s))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [s for _, _, s in scored][:3]


def _build_action_steps(missing: list[str], jd_text: str) -> list[dict[str, str]]:
    context_terms = _context_terms(jd_text, missing)
    contexts = [
        "real production workflow",
        "core role requirement",
        "end-to-end implementation",
    ]
    if context_terms:
        contexts = [f"{context_terms[i % len(context_terms)]} workflow" for i in range(3)]
    steps: list[dict[str, str]] = []
    source = missing[:3] if missing else ["target skill"]
    while len(source) < 3:
        source.append(source[-1])
    for i, skill in enumerate(source[:3]):
        steps.append(
            {
                "title": f"Implement {skill} in a {contexts[i]}",
                "why": f"Demonstrates practical competency with {skill} aligned to the JD.",
                "deliverable": f"A reviewable artifact that uses {skill} in a {contexts[i]} with tests and documentation.",
            }
        )
    return steps


def _build_interview_questions(missing: list[str], jd_text: str) -> list[dict[str, str]]:
    context_terms = _context_terms(jd_text, missing)
    role_context = context_terms[0] if context_terms else "the role scope"
    questions: list[dict[str, str]] = []
    source = missing[:3] if missing else ["target skill"]
    while len(source) < 3:
        source.append(source[-1])
    prompts = [
        "Walk through a recent decision where you applied",
        "What failure modes do you watch when implementing",
        "How would you design, test, and deploy",
    ]
    for i, skill in enumerate(source[:3]):
        questions.append(
            {
                "question": f"{prompts[i]} {skill} in {role_context}?",
                "focus_gap": skill,
                "what_good_looks_like": f"Concrete tradeoffs, implementation detail, and measurable impact with {skill}.",
            }
        )
    return questions


def _build_roadmap_markdown(missing: list[str], steps: list[dict[str, str]]) -> str:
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
                for i, step in enumerate(steps[:3])
            ]
        )
        if steps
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


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for openai provider")
        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict JSON generator. Output ONLY valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        timeout = httpx.Timeout(settings.llm_timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                body = ""
                if exc.response is not None:
                    try:
                        body = exc.response.text
                    except Exception:
                        body = ""
                if status == 429:
                    raise ValueError("rate_limited") from exc
                raise ValueError(f"llm_http_{status}: {body}") from exc
            except httpx.RequestError as exc:
                raise ValueError(f"llm_network_error: {exc}") from exc
            data = resp.json()
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            raise ValueError("LLM response missing choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not content:
            raise ValueError("LLM response missing content")
        return content


class LocalLLMProvider:
    name = "local_llm"

    def __init__(self, base_url: str, model: str):
        self.api_key = "local"
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def generate(self, prompt: str) -> str:
        url = f"{self.base_url}/api/chat"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict JSON generator. Output ONLY valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": "json",
        }
        timeout = httpx.Timeout(settings.local_llm_timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                body = ""
                if exc.response is not None:
                    try:
                        body = exc.response.text
                    except Exception:
                        body = ""
                raise ValueError(f"local_llm_http_{status}: {body}") from exc
            except httpx.RequestError as exc:
                raise ValueError(f"local_llm_network_error: {exc}") from exc
            data = resp.json()
        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not content:
            raise ValueError("Local LLM response missing content")
        return content


class HeuristicProvider:
    name = "heuristic"
    model = "heuristic-v1"

    async def generate(self, prompt: str) -> str:
        missing = _extract_missing_from_prompt(prompt)
        match_percent, match_reason = _extract_score_from_prompt(prompt)
        top_priority = missing[:3]
        _, jd_text = _extract_payload(prompt)

        if not missing:
            resume_text, jd_text = _extract_payload(prompt)
            override = _extract_override(prompt)
            (
                missing,
                match_percent,
                match_reason,
                top_priority,
            ) = await match_skills(resume_text, jd_text, override)

        if not missing:
            jd_detected, resume_detected = await detect_skills(resume_text, jd_text)
            jd_tokens = [s for s in jd_detected if str(s).strip()]
            resume_tokens = {str(s).strip().lower() for s in resume_detected if str(s).strip()}
            if not jd_tokens:
                match_percent = 0.0
                match_reason = "No skills extracted from JD; match percent not reliable."
            else:
                missing = [t for t in jd_tokens if str(t).strip().lower() not in resume_tokens]
                total = max(len(jd_tokens), 1)
                match_percent = round((1 - (len(missing) / total)) * 100, 2)
                match_reason = (
                    f"Heuristic match on {total} JD skills; {len(missing)} missing identified."
                )
        missing = _rank_missing_skills(missing, jd_text)

        steps = _build_action_steps(missing, jd_text)

        questions = _build_interview_questions(missing, jd_text)

        roadmap = _build_roadmap_markdown(missing, steps)

        return _to_json(
            {
                "missing_skills": missing,
                "top_priority_skills": top_priority,
                "action_steps": steps,
                "interview_questions": questions,
                "roadmap_markdown": roadmap.strip(),
                "match_percent": match_percent,
                "match_reason": match_reason,
            }
        )


def _extract_payload(prompt: str) -> tuple[str, str]:
    resume_match = re.search(r"RESUME_TEXT:\s*(.*?)\s*JD_TEXT:", prompt, re.S | re.I)
    jd_match = re.search(r"JD_TEXT:\s*(.*)$", prompt, re.S | re.I)
    resume = resume_match.group(1).strip() if resume_match else ""
    jd = jd_match.group(1).strip() if jd_match else ""
    return resume, jd


def _extract_override(prompt: str) -> list[str] | None:
    match = re.search(r"HR_CONFIRMED_JD_SKILLS:(.*)$", prompt, re.S | re.I)
    if not match:
        return None
    raw = match.group(1).strip()
    if not raw:
        return None
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _extract_missing_from_prompt(prompt: str) -> list[str]:
    match = re.search(r"MISSING_SKILLS:\s*(.*?)\s*(?:\n[A-Z_]+:|\Z)", prompt, re.S | re.I)
    if not match:
        return []
    block = match.group(1).strip()
    if not block:
        return []
    out: list[str] = []
    for line in block.splitlines():
        raw = line.strip().lstrip("-").strip()
        if raw:
            out.append(raw)
    seen: set[str] = set()
    dedup: list[str] = []
    for s in out:
        k = s.lower()
        if k in seen:
            continue
        seen.add(k)
        dedup.append(s)
    return dedup


def _extract_score_from_prompt(prompt: str) -> tuple[float, str]:
    pct = 0.0
    reason = "Deterministic overlap score."
    pct_match = re.search(r"MATCH_PERCENT:\s*([0-9]+(?:\.[0-9]+)?)", prompt, re.I)
    if pct_match:
        try:
            pct = float(pct_match.group(1))
        except Exception:
            pct = 0.0
    reason_match = re.search(r"MATCH_REASON:\s*(.*)$", prompt, re.I | re.M)
    if reason_match:
        reason = reason_match.group(1).strip() or reason
    return pct, reason


def _to_json(payload: dict) -> str:
    import json

    return json.dumps(payload, ensure_ascii=True)


def _build_prompt(
    missing_skills: list[str],
    match_percent: float,
    match_reason: str,
    jd_skills_override: list[str] | None = None,
    candidate_strengths: list[str] | None = None,
) -> str:
    """
    Deterministic, token-efficient, validator-friendly prompt.
    Designed to minimize retries and malformed JSON.
    """

    override_text = ""
    if jd_skills_override:
        override_text = "\n\nHR_CONFIRMED_JD_SKILLS:\n" + "\n".join(jd_skills_override)

    strengths = [str(s).strip() for s in (candidate_strengths or []) if str(s).strip()]
    growth_mode = len(missing_skills) == 0
    missing_rules = (
        "1. missing_skills must be an empty array [].\n"
        "2. action_steps and interview_questions must each contain exactly 3 items focused on CANDIDATE_STRENGTHS.\n"
        "3. Keep special characters exactly (examples: C#, C++, Node.js, English & French).\n"
        "4. roadmap_markdown must be a growth plan based on CANDIDATE_STRENGTHS and mirror action_steps.\n"
    ) if growth_mode else (
        "1. missing_skills must exactly mirror provided MISSING_SKILLS list (same items, no additions).\n"
        "2. Keep special characters exactly (examples: C#, C++, Node.js, English & French).\n"
        "3. action_steps and interview_questions must each contain exactly 3 items.\n"
        "4. Every action_step and interview question must target missing_skills.\n"
    )
    prompt = (
        "Return ONLY valid JSON for resume-vs-jd gap analysis.\n"
        "Do not include prose outside JSON.\n\n"
        "Schema:\n"
        "{"
        "\"missing_skills\": [\"...\"], "
        "\"action_steps\": [{\"title\":\"...\",\"why\":\"...\",\"deliverable\":\"...\"}], "
        "\"interview_questions\": [{\"question\":\"...\",\"focus_gap\":\"...\",\"what_good_looks_like\":\"...\"}], "
        "\"roadmap_markdown\":\"...\", "
        "\"match_percent\": 0, "
        "\"match_reason\":\"...\""
        "}\n\n"
        "Rules:\n"
        + missing_rules
        + "5. roadmap_markdown must include headings in this exact order:\n"
        "## Gap Summary\n"
        "## Priority Skills to Learn\n"
        "## Concrete Steps\n"
        "## Expected Outcomes / Readiness\n"
        "## Suggested Learning Order\n"
        "6. Concrete Steps section must mirror action_steps content.\n\n"
        "Input facts (deterministic source of truth):\n"
        "MISSING_SKILLS:\n"
        + ("\n".join(f"- {s}" for s in missing_skills) if missing_skills else "- none")
        + "\n\n"
        + "CANDIDATE_STRENGTHS:\n"
        + ("\n".join(f"- {s}" for s in strengths) if strengths else "- none")
        + "\n\n"
        f"MATCH_PERCENT: {round(float(match_percent), 2)}\n"
        f"MATCH_REASON: {match_reason}\n"
    )

    max_chars = settings.max_prompt_chars
    if max_chars > 0 and len(prompt) > max_chars:
        return prompt[:max_chars]
    return prompt


def get_provider() -> LlmProvider:
    provider = settings.llm_provider.lower()
    if provider in {"openai", "compatible", "openai_compatible"}:
        return OpenAICompatibleProvider(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
        )
    return HeuristicProvider()


async def process_gap_analysis(gap_analysis_id) -> None:
    async with AsyncSessionLocal() as session:
        analysis = (
            await session.execute(select(GapAnalysis).where(GapAnalysis.id == gap_analysis_id))
        ).scalars().first()
        if analysis is None:
            logger.warning("gap_analysis missing during background processing", extra={"gap_analysis_id": str(gap_analysis_id)})
            return
        provider = get_provider()
        resume_text = analysis.resume_text
        jd_text = analysis.jd_text
        override = analysis.jd_skills_override if isinstance(analysis.jd_skills_override, list) else None
        prompt = ""
        try:
            max_chars = settings.max_prompt_chars
            missing, match_percent, match_reason, matcher_top = await match_skills(
                resume_text=resume_text,
                jd_text=jd_text,
                jd_skills_override=override,
            )
            if len(jd_text) > max_chars:
                fallback = HeuristicProvider()
                await run_gap_analysis_ai(
                    session,
                    analysis.id,
                    fallback,
                    _build_prompt(
                        missing,
                        match_percent,
                        match_reason,
                        override,
                        matcher_top,
                    ),
                    fallback_to="heuristic",
                )
                return
            prompt = _build_prompt(
                missing,
                match_percent,
                match_reason,
                override,
                matcher_top,
            )
            await run_gap_analysis_ai(session, analysis.id, provider, prompt, fallback_to="local_llm")
        except ValueError as exc:
            if "input_too_long" in str(exc):
                fallback = HeuristicProvider()
                await run_gap_analysis_ai(session, analysis.id, fallback, prompt, fallback_to="heuristic")
                return
            logger.warning("llm_error_fallback", extra={"gap_analysis_id": str(gap_analysis_id), "error": str(exc)})
            # Primary -> local -> heuristic
            if getattr(provider, "name", "") != "local_llm":
                try:
                    local = LocalLLMProvider(
                        base_url=settings.local_llm_base_url,
                        model=settings.local_llm_model,
                    )
                    await run_gap_analysis_ai(session, analysis.id, local, prompt, fallback_to="heuristic")
                    return
                except Exception:  # noqa: BLE001
                    pass
            fallback = HeuristicProvider()
            await run_gap_analysis_ai(session, analysis.id, fallback, prompt, fallback_to="heuristic")
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("llm_error_fallback", extra={"gap_analysis_id": str(gap_analysis_id), "error": str(exc)})
            try:
                local = LocalLLMProvider(
                    base_url=settings.local_llm_base_url,
                    model=settings.local_llm_model,
                )
                await run_gap_analysis_ai(session, analysis.id, local, prompt, fallback_to="heuristic")
                return
            except Exception:  # noqa: BLE001
                fallback = HeuristicProvider()
                await run_gap_analysis_ai(session, analysis.id, fallback, prompt, fallback_to="heuristic")
                return
