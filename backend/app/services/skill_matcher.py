from __future__ import annotations

import math
import re
import logging
import time
from collections import defaultdict
from typing import Iterable
from uuid import UUID

from sqlalchemy import select

from app.core.config import settings
from app.services.embedding_provider import (
    get_embedding_provider,
    get_embedding_diagnostics,
    reset_embedding_diagnostics,
)
from app.services.skill_taxonomy import (
    extract_missing_skills,
    extract_skills,
    get_onet_skill_kind_map_db,
    get_skill_taxonomy,
    get_skill_taxonomy_map,
    get_skill_taxonomy_map_db,
    get_taxonomy_diagnostics,
    reset_taxonomy_diagnostics,
)
from app.services.skill_ontology import collapse_parent_child_skills
from app.db.session import AsyncSessionLocal
from app.models.skill_ontology import SkillAlias
from app.models.onet import OnetSkill
from app.models.gap import AbstractSkillReview


_WORD_RE = re.compile(r"[a-z0-9\+\#\-\.]+")
_SKILL_STOPWORDS = {"on", "of", "and", "the", "for", "to", "in", "with", "as", "at"}
_MAX_EMBEDDING_CANDIDATES = 500
_LOW_SIGNAL_SINGLE_MATCH = {
    "social",
    "communication",
    "design",
    "development",
    "management",
    "software",
}
_ABSTRACT_SOURCE_HINTS = (
    "onet_work_styles",
    "onet_abilities",
    "onet_knowledge",
)
_ABSTRACT_GROUNDING_SOURCE_HINTS = (
    "onet_work_styles",
    "onet_abilities",
    "onet_knowledge",
    "onet_work_activities",
    "onet_task_statements",
)
_ABSTRACT_CACHE: dict[str, object] = {"expires_at": 0.0, "profiles": {}}
_ABSTRACT_RESPONSIBILITY_EVIDENCE: dict[str, dict[str, tuple[str, ...]]] = {
    "leadership": {
        "verbs": (
            "guide",
            "guided",
            "guiding",
            "oversee",
            "oversees",
            "overseeing",
            "oversaw",
            "mentor",
            "mentored",
            "mentoring",
            "manage",
            "manages",
            "managed",
            "managing",
            "lead",
            "leads",
            "led",
            "leading",
            "coordinate",
            "coordinated",
            "coordinating",
            "direct",
            "directed",
            "directing",
            "drive",
            "drove",
            "driving",
            "own",
            "owned",
            "ownership",
            "responsible",
            "responsible for",
            "accountable",
            "act as main pic",
            "main pic",
            "memimpin",
            "mengelola",
            "membimbing",
            "mengkoordinasi",
            "koordinasi",
            "bertanggung jawab",
            "penanggung jawab",
        ),
        "scope": (
            "team",
            "teams",
            "tim",
            "junior",
            "member",
            "members",
            "anggota",
            "designer",
            "designers",
            "engineer",
            "engineers",
            "project",
            "projects",
            "campaign",
            "campaigns",
            "delivery",
            "deliveries",
            "project delivery",
            "execution",
            "eksekusi",
            "proyek",
        ),
    }
}
_ABSTRACT_ROLE_PROTOTYPES: dict[str, dict[str, tuple[str, ...]]] = {
    "leadership": {
        "positive": (
            "Led a cross functional team to deliver project outcomes.",
            "Managed junior team members and owned delivery execution.",
            "Responsible for guiding designers and coordinating campaign delivery.",
            "Acted as the primary owner for end-to-end campaign execution.",
            "Responsible for leading project delivery across stakeholders.",
            "Oversaw junior designers and coordinated delivery quality.",
            "Owned project delivery outcomes and guided junior team members.",
            "Entrusted with complete delivery ownership across stakeholders.",
            "Directed cross-functional alignment to unblock execution.",
            "Oversaw project delivery, quality, and timeline accountability.",
            "Mentored junior contributors and coordinated team priorities.",
            "Memimpin tim lintas fungsi untuk menyelesaikan proyek tepat waktu.",
            "Mengelola tim kecil dan besar serta bertanggung jawab atas hasil.",
            "Bertanggung jawab mengarahkan tim untuk eksekusi kampanye end-to-end.",
            "Menjadi PIC utama untuk eksekusi dan hasil proyek.",
            "Mengarahkan kolaborasi lintas tim untuk mencapai target.",
            "Mengawasi delivery proyek dari perencanaan hingga rilis.",
        ),
        "negative": (
            "Implemented assigned tasks as an individual contributor.",
            "Supported team initiatives under manager direction.",
            "Worked on visual assets based on provided briefs.",
            "Contributed to tasks with no ownership of delivery decisions.",
            "Executed tickets assigned by lead without team coordination responsibility.",
            "Mengerjakan tugas desain sesuai arahan atasan.",
            "Membantu eksekusi proyek sebagai kontributor individual.",
            "Fokus pada output individual tanpa tanggung jawab koordinasi tim.",
        ),
    }
}

_ABSTRACT_CONFLICT_PAIRS: tuple[tuple[str, str], ...] = (
    ("leadership", "ownership"),
)


logger = logging.getLogger("app.skill_matcher")


def _skill_key(value: str) -> str:
    return " ".join(_WORD_RE.findall(str(value or "").lower())).strip()


async def _combined_taxonomy_map() -> dict[str, str]:
    db_map = await get_skill_taxonomy_map_db()
    local_map = get_skill_taxonomy_map()
    if local_map:
        merged = dict(local_map)
        merged.update(db_map)
        return merged
    return db_map


async def _load_abstract_profiles() -> dict[str, dict[str, list[str] | set[str]]]:
    now = time.time()
    expires_at = float(_ABSTRACT_CACHE.get("expires_at") or 0.0)
    cached = _ABSTRACT_CACHE.get("profiles")
    if now < expires_at and isinstance(cached, dict):
        return cached  # type: ignore[return-value]

    profiles: dict[str, dict[str, list[str] | set[str]]] = {}
    grounding_corpus: list[str] = []
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(select(SkillAlias.source, SkillAlias.source_key, SkillAlias.source_label))).all()
        for source, source_key, source_label in rows:
            src = str(source or "").lower()
            if not any(src.startswith(h) for h in _ABSTRACT_SOURCE_HINTS):
                continue
            key = _skill_key(str(source_key or ""))
            if not key:
                continue
            prof = profiles.setdefault(key, {"aliases": set(), "grounding": []})
            aliases = prof["aliases"]
            if isinstance(aliases, set):
                aliases.add(key)
                label_key = _skill_key(str(source_label or ""))
                if label_key:
                    aliases.add(label_key)
            grounding = prof["grounding"]
            if isinstance(grounding, list):
                label = str(source_label or "").strip()
                if label and label not in grounding:
                    grounding.append(label)
        corpus_rows = (
            await session.execute(
                select(OnetSkill.source, OnetSkill.label).where(OnetSkill.source.in_(_ABSTRACT_GROUNDING_SOURCE_HINTS))
            )
        ).all()
        for source, label in corpus_rows:
            src = str(source or "").lower()
            if not any(src.startswith(h) for h in _ABSTRACT_GROUNDING_SOURCE_HINTS):
                continue
            txt = str(label or "").strip()
            if txt:
                grounding_corpus.append(txt)
        # Backward-compatibility path: older ontology sync wrote O*NET aliases with source="onet".
        # If no abstract profile found via SkillAlias source hints, load directly from OnetSkill by source.
        if not profiles:
            onet_rows = (
                await session.execute(
                    select(OnetSkill.source, OnetSkill.label_norm, OnetSkill.label).where(
                        OnetSkill.source.in_(_ABSTRACT_SOURCE_HINTS)
                    )
                )
            ).all()
            for _source, label_norm, label in onet_rows:
                key = _skill_key(str(label_norm or label or ""))
                if not key:
                    continue
                prof = profiles.setdefault(key, {"aliases": set(), "grounding": []})
                aliases = prof["aliases"]
                if isinstance(aliases, set):
                    aliases.add(key)
                    label_key = _skill_key(str(label or ""))
                    if label_key:
                        aliases.add(label_key)
                grounding = prof["grounding"]
                if isinstance(grounding, list):
                    norm_label = str(label or "").strip()
                    if norm_label and norm_label not in grounding:
                        grounding.append(norm_label)
            if onet_rows:
                logger.info(
                    "abstract_profiles_from_onet_skills",
                    extra={"profile_count": len(profiles), "rows": len(onet_rows)},
                )

    # Enrich each abstract skill with definition/task grounding lines from O*NET corpus.
    for key, prof in profiles.items():
        aliases_obj = prof.get("aliases", set())
        aliases = aliases_obj if isinstance(aliases_obj, set) else set()
        alias_tokens = [set(_tokens(a)) for a in aliases if a]
        alias_tokens = [t for t in alias_tokens if t]
        if not alias_tokens:
            continue
        grounding_obj = prof.get("grounding", [])
        grounding = grounding_obj if isinstance(grounding_obj, list) else []
        seen_grounding = {g.strip().lower() for g in grounding if str(g).strip()}
        for line in grounding_corpus:
            line_norm_tokens = set(_tokens(line))
            if not line_norm_tokens:
                continue
            hit = False
            for toks in alias_tokens:
                if toks <= line_norm_tokens:
                    hit = True
                    break
                overlap = len(toks & line_norm_tokens)
                if overlap >= 1 and len(toks) >= 1 and len(line_norm_tokens) >= 3:
                    hit = True
                    break
            if not hit:
                continue
            lk = line.strip().lower()
            if lk in seen_grounding:
                continue
            grounding.append(line)
            seen_grounding.add(lk)
            if len(grounding) >= 12:
                break

    ttl = max(30, int(settings.esco_cache_ttl_seconds))
    _ABSTRACT_CACHE["expires_at"] = now + ttl
    _ABSTRACT_CACHE["profiles"] = profiles
    return profiles


def _weight_general() -> float:
    return settings.onet_weight_general if settings.onet_weight_general > 0 else 1.0


def _weight_technology() -> float:
    return settings.onet_weight_technology if settings.onet_weight_technology > 0 else 1.25


def _short_tokens_from_terms(terms: Iterable[str]) -> set[str]:
    allowed: set[str] = set()
    for term in terms:
        for token in _WORD_RE.findall((term or "").lower()):
            if not token or token in _SKILL_STOPWORDS or token.isdigit():
                continue
            if len(token) < 3 or "#" in token or "+" in token:
                allowed.add(token)
    return allowed


def _short_tokens_from_mapping(mapping: dict[str, str]) -> set[str]:
    return _short_tokens_from_terms(mapping.keys())


def _tokens(text: str, allowed_short: set[str] | None = None) -> list[str]:
    raw = _WORD_RE.findall(text.lower())
    out: list[str] = []
    allowed_short = allowed_short or set()
    for t in raw:
        if not t or t in _SKILL_STOPWORDS:
            continue
        if t.isdigit():
            continue
        if len(t) >= 3:
            out.append(t)
            continue
        if t in allowed_short:
            out.append(t)
            continue
        # Preserve symbol-based short tech tokens like c++, c#, f#
        if ("#" in t or "+" in t) and len(t) >= 2:
            out.append(t)
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _centroid(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    if dim == 0:
        return []
    out = [0.0] * dim
    for vec in vectors:
        if len(vec) != dim:
            continue
        for i, value in enumerate(vec):
            out[i] += value
    count = float(len(vectors))
    return [v / count for v in out]


def _mean_top_k(values: list[float], k: int = 3) -> float:
    if not values:
        return 0.0
    n = max(1, min(k, len(values)))
    top = sorted(values, reverse=True)[:n]
    return sum(top) / float(n)


def _role_semantic_score(
    resume_vecs: list[list[float]],
    positive_vecs: list[list[float]],
    negative_vecs: list[list[float]],
) -> float:
    if not resume_vecs or not positive_vecs:
        return 0.0
    pos_center = _centroid(positive_vecs)
    neg_center = _centroid(negative_vecs) if negative_vecs else []
    pos_center_sim = max((_cosine(rv, pos_center) for rv in resume_vecs), default=0.0)
    neg_center_sim = max((_cosine(rv, neg_center) for rv in resume_vecs), default=0.0) if neg_center else 0.0
    pos_pair_sims = [_cosine(rv, pv) for rv in resume_vecs for pv in positive_vecs]
    neg_pair_sims = [_cosine(rv, nv) for rv in resume_vecs for nv in negative_vecs] if negative_vecs else []
    pos_sim = max(pos_center_sim, _mean_top_k(pos_pair_sims, k=3))
    neg_sim = max(neg_center_sim, _mean_top_k(neg_pair_sims, k=3))
    return pos_sim - neg_sim


def _abstract_role_decision(score: float) -> tuple[str, float, float]:
    low = float(settings.abstract_role_review_low)
    high = float(settings.abstract_role_review_high)
    if high < low:
        low, high = high, low
    if score >= high:
        return "ACCEPT", low, high
    if score < low:
        return "REJECT", low, high
    return "REVIEW", low, high


def score_abstract_skill_sync(resume_text: str, skill: str, embeddings: tuple[list[list[float]], list[float], list[list[float]], list[list[float]], list[list[float]]], abstract_profiles: dict[str, dict[str, list[str] | set[str]]]) -> float:
    resume_vecs, skill_vec, definition_vecs, pos_vecs, neg_vecs = embeddings
    key = _skill_key(skill)
    if not resume_vecs or not key:
        return -1.0
    skill_best = max((_cosine(rv, skill_vec) for rv in resume_vecs), default=0.0)
    grounding_best = max((_cosine(rv, gv) for rv in resume_vecs for gv in definition_vecs), default=0.0)
    role_score = _role_semantic_score(resume_vecs, pos_vecs, neg_vecs)
    semantic_score = max(skill_best, grounding_best)
    evidence_bonus = 0.05 if _rule_validate_abstract_skill(skill, resume_text, abstract_profiles) else 0.0
    return (0.7 * semantic_score) + (0.3 * role_score) + evidence_bonus


async def score_abstract_skill(resume_text: str, skill: str) -> float:
    text = str(resume_text or '').strip()
    key = _skill_key(skill)
    if not text or not key:
        return -1.0
    abstract_profiles = await _load_abstract_profiles()
    profile = abstract_profiles.get(key)
    if not profile:
        return -1.0
    provider = get_embedding_provider()
    if provider is None:
        return 1.0 if _rule_validate_abstract_skill(skill, text, abstract_profiles) else -1.0
    chunks = _resume_chunks(text)
    if not chunks:
        return -1.0
    grounding_obj = profile.get('grounding', [])
    grounding = grounding_obj if isinstance(grounding_obj, list) else []
    abstract_definition_items = [g.strip() for g in grounding[:8] if str(g).strip()]
    role_items: list[tuple[str, str]] = []
    for g in grounding[:6]:
        g_norm = str(g).strip()
        if g_norm:
            role_items.append(('pos', g_norm))
    proto = _ABSTRACT_ROLE_PROTOTYPES.get(key, {})
    for p in proto.get('positive', ())[:8]:
        txt = str(p).strip()
        if txt:
            role_items.append(('pos', txt))
    for n in proto.get('negative', ())[:8]:
        txt = str(n).strip()
        if txt:
            role_items.append(('neg', txt))
    texts = chunks + [str(skill).strip()] + abstract_definition_items + [t for _, t in role_items]
    try:
        vectors = await provider.embed_texts(texts)
    except Exception:
        return 1.0 if _rule_validate_abstract_skill(skill, text, abstract_profiles) else -1.0
    if not vectors or len(vectors) != len(texts):
        return 1.0 if _rule_validate_abstract_skill(skill, text, abstract_profiles) else -1.0
    resume_vecs = vectors[:len(chunks)]
    skill_vec = vectors[len(chunks)]
    definition_offset = len(chunks) + 1
    definition_vecs = vectors[definition_offset:definition_offset + len(abstract_definition_items)]
    role_vecs = vectors[definition_offset + len(abstract_definition_items):]
    pos_vecs: list[list[float]] = []
    neg_vecs: list[list[float]] = []
    for (kind, _), vec in zip(role_items, role_vecs):
        if kind == 'pos':
            pos_vecs.append(vec)
        else:
            neg_vecs.append(vec)
    return score_abstract_skill_sync(text, skill, (resume_vecs, skill_vec, definition_vecs, pos_vecs, neg_vecs), abstract_profiles)


def _weighted_match_percent(
    jd_skills: list[str],
    missing: list[str],
    kind_map: dict[str, str] | None = None,
) -> float:
    if not jd_skills:
        return 0.0
    kind_map = kind_map or {}
    missing_keys = {s.lower() for s in missing}
    total_weight = 0.0
    missing_weight = 0.0
    for s in jd_skills:
        kind = kind_map.get(s.lower(), "general")
        weight = _weight_technology() if kind == "technology" else _weight_general()
        total_weight += weight
        if s.lower() in missing_keys:
            missing_weight += weight
    if total_weight <= 0:
        return 0.0
    return round((1 - (missing_weight / total_weight)) * 100, 2)


async def match_skills(
    resume_text: str,
    jd_text: str,
    jd_skills_override: list[str] | None = None,
) -> tuple[list[str], float, str, list[str]]:
    use_onet_weight = settings.taxonomy_provider in {"onet", "hybrid"}
    onet_kind_map = await get_onet_skill_kind_map_db() if use_onet_weight else {}
    if jd_skills_override:
        jd_skills = await collapse_parent_child_skills([s.strip() for s in jd_skills_override if s.strip()])
        resume_detected = await collapse_parent_child_skills(extract_skills(resume_text))
        semantic_matched = await _semantic_resume_match(resume_text, jd_skills)
        abstract_profiles = await _load_abstract_profiles()
        rule_matched = _rule_based_resume_matches(jd_skills, resume_text, abstract_profiles)
        resume_skills = set(resume_detected) | set(semantic_matched) | set(rule_matched)
        matched = [s for s in jd_skills if s in resume_skills]
        missing = [s for s in jd_skills if s not in resume_skills]
        missing, removed = _filter_missing_by_resume_text(missing, resume_text)
        if use_onet_weight:
            match_percent = _weighted_match_percent(jd_skills, missing, onet_kind_map)
        else:
            total = max(len(jd_skills), 1)
            match_percent = round((1 - (len(missing) / total)) * 100, 2)
        reason = "HR override used for JD skills."
        if use_onet_weight:
            reason = f"{reason} Weighted by O*NET skill kind."
        if removed:
            reason = f"{reason} Resume text filter applied."
        top = _top_priority_from_matches(matched, jd_text, kind_map=onet_kind_map if use_onet_weight else None)
        return missing, match_percent, reason, top
    # Keep detect and match on a single deterministic source of truth.
    jd_skills, resume_skills = await detect_skills(resume_text, jd_text)
    if not jd_skills:
        return await _fallback_token_match(resume_text, jd_text)

    resume_keys = {_skill_key(s) for s in resume_skills if _skill_key(s)}
    matched = [s for s in jd_skills if _skill_key(s) in resume_keys]
    missing = [s for s in jd_skills if _skill_key(s) not in resume_keys]
    missing, removed_jd = _filter_missing_by_jd_text(missing, jd_text)
    missing, removed = _filter_missing_by_resume_text(missing, resume_text)

    total = max(len(jd_skills), 1)
    if use_onet_weight:
        match_percent = _weighted_match_percent(jd_skills, missing, onet_kind_map)
        reason = "Deterministic taxonomy overlap weighted by O*NET skill kind."
    else:
        match_percent = round((1 - (len(missing) / total)) * 100, 2)
        reason = f"Deterministic taxonomy overlap matched {total - len(missing)} of {total} JD skills."
    if removed or removed_jd:
        reason = f"{reason} Resume text filter applied."
    top = _top_priority_from_matches(matched, jd_text, kind_map=onet_kind_map if use_onet_weight else None)
    return missing, match_percent, reason, top


async def _fallback_token_match(
    resume_text: str, jd_text: str
) -> tuple[list[str], float, str, list[str]]:
    taxonomy_map = await _combined_taxonomy_map()
    if taxonomy_map:
        jd_skills = _extract_skills_from_map(jd_text, taxonomy_map)
        resume_skills = set(_extract_skills_from_map(resume_text, taxonomy_map))
    else:
        jd_skills = extract_skills(jd_text)
        resume_skills = set(extract_skills(resume_text))

    if not jd_skills:
        jd_skills = list(dict.fromkeys(_tokens(jd_text)))
    if not resume_skills:
        resume_skills = set(_tokens(resume_text))
    jd_skills = await collapse_parent_child_skills(jd_skills)
    resume_skills = set(await collapse_parent_child_skills(list(resume_skills)))

    resume_keys = {_skill_key(s) for s in resume_skills if _skill_key(s)}
    matched = [s for s in jd_skills if _skill_key(s) in resume_keys]
    missing = [s for s in jd_skills if _skill_key(s) not in resume_keys]
    missing, removed_jd = _filter_missing_by_jd_text(missing, jd_text)
    missing, removed = _filter_missing_by_resume_text(missing, resume_text)
    total = max(len(jd_skills), 1)
    match_percent = round((1 - (len(missing) / total)) * 100, 2)
    reason = f"Fallback token match on {total} JD skills; {len(missing)} missing identified."
    if removed or removed_jd:
        reason = f"{reason} Resume text filter applied."
    top = _top_priority_from_matches(matched, jd_text)
    return missing, match_percent, reason, top


def _skill_in_tokens(skill: str, tokens: set[str]) -> bool:
    parts = [p for p in _tokens(skill) if p not in _SKILL_STOPWORDS]
    if not parts:
        return False
    return all(p in tokens for p in parts)


def _contains_skill_phrase(text: str, skill: str) -> bool:
    parts = [p for p in _tokens(skill) if p not in _SKILL_STOPWORDS]
    if not parts:
        return False
    if len(parts) == 1:
        pattern = r"\b" + re.escape(parts[0]) + r"\b"
        return re.search(pattern, text) is not None
    phrase = r"\b" + r"\s+".join(re.escape(p) for p in parts) + r"\b"
    return re.search(phrase, text) is not None


def _filter_missing_by_resume_text(missing: list[str], resume_text: str) -> tuple[list[str], int]:
    if not missing:
        return missing, 0
    allowed_short = _short_tokens_from_terms(missing)
    resume_tokens = set(_tokens(resume_text, allowed_short=allowed_short))
    resume_text_norm = " ".join(_WORD_RE.findall(resume_text.lower()))
    filtered: list[str] = []
    removed = 0
    for s in missing:
        if _skill_in_tokens(s, resume_tokens) or _contains_skill_phrase(resume_text_norm, s):
            removed += 1
            continue
        filtered.append(s)
    return filtered, removed


def _filter_missing_by_jd_text(missing: list[str], jd_text: str) -> tuple[list[str], int]:
    if not missing:
        return missing, 0
    allowed_short = _short_tokens_from_terms(missing)
    jd_tokens = set(_tokens(jd_text, allowed_short=allowed_short))
    jd_text_norm = " ".join(_WORD_RE.findall(jd_text.lower()))
    filtered: list[str] = []
    removed = 0
    for s in missing:
        if not _skill_in_tokens(s, jd_tokens) and not _contains_skill_phrase(jd_text_norm, s):
            removed += 1
            continue
        filtered.append(s)
    return filtered, removed


async def _get_human_review_overrides(analysis_id: UUID | None) -> dict[str, str]:
    if analysis_id is None:
        return {}
    async with AsyncSessionLocal() as session:
        rows = (
            await session.execute(
                select(AbstractSkillReview.skill_key, AbstractSkillReview.human_decision).where(
                    AbstractSkillReview.gap_analysis_id == analysis_id
                )
            )
        ).all()
    out: dict[str, str] = {}
    for skill_key, human_decision in rows:
        key = _skill_key(str(skill_key or ""))
        if not key:
            continue
        dec = str(getattr(human_decision, "value", human_decision) or "").upper()
        if dec in {"ACCEPT", "REJECT", "SKIP"}:
            out[key] = dec
    return out


async def detect_skills_with_decisions(
    resume_text: str,
    jd_text: str,
    analysis_id: UUID | None = None,
) -> tuple[list[str], list[str], list[dict[str, object]]]:
    reset_taxonomy_diagnostics()
    reset_embedding_diagnostics()
    t_total = time.perf_counter()
    taxonomy_map = await _combined_taxonomy_map()
    if taxonomy_map:
        jd_skills = await collapse_parent_child_skills(_extract_skills_from_map(jd_text, taxonomy_map))
        resume_skills = await collapse_parent_child_skills(_extract_skills_from_map(resume_text, taxonomy_map))
    else:
        jd_skills = await collapse_parent_child_skills(extract_skills(jd_text))
        resume_skills = await collapse_parent_child_skills(extract_skills(resume_text))

    t_sem = time.perf_counter()
    semantic_resume_matches, semantic_audit = await _semantic_resume_match_with_audit(resume_text, jd_skills)
    semantic_match_ms = (time.perf_counter() - t_sem) * 1000
    semantic_keys = {_skill_key(str(a.get("skill_key") or a.get("skill") or "")) for a in semantic_audit}
    accepted_abstract = [str(a.get("skill")) for a in semantic_audit if str(a.get("decision", "")).upper() == "ACCEPT"]
    non_abstract_semantic = [s for s in semantic_resume_matches if _skill_key(s) not in semantic_keys]
    semantic_resume_matches = _dedupe(non_abstract_semantic + accepted_abstract)

    if semantic_resume_matches:
        resume_skills = _dedupe(resume_skills + semantic_resume_matches)
    abstract_profiles = await _load_abstract_profiles()
    rule_resume_matches = _rule_based_resume_matches(jd_skills, resume_text, abstract_profiles)
    if rule_resume_matches:
        resume_skills = _dedupe(resume_skills + rule_resume_matches)

    if not jd_skills:
        jd_skills = list(dict.fromkeys(_tokens(jd_text)))
    if not resume_skills:
        resume_skills = list(dict.fromkeys(_tokens(resume_text)))

    jd_skills = list(dict.fromkeys(jd_skills))
    resume_skills = list(dict.fromkeys(resume_skills))

    resume_key_set = {_skill_key(s) for s in resume_skills}
    audit_by_key = {
        _skill_key(str(a.get("skill_key") or a.get("skill") or "")): a
        for a in semantic_audit
        if _skill_key(str(a.get("skill_key") or a.get("skill") or ""))
    }
    human_overrides = await _get_human_review_overrides(analysis_id)

    decisions: list[dict[str, object]] = []
    for skill in jd_skills:
        key = _skill_key(skill)
        audit = audit_by_key.get(key)
        if audit is not None:
            decisions.append(
                {
                    "skill": skill,
                    "decision": str(audit.get("decision", "REJECT")).upper(),
                    "source": "abstract_semantic",
                    "role_score": audit.get("role_score"),
                    "role_low": audit.get("role_low"),
                    "role_high": audit.get("role_high"),
                    "conflict_with": audit.get("conflict_with"),
                    "conflict_reason": audit.get("conflict_reason"),
                }
            )
            continue
        decisions.append(
            {
                "skill": skill,
                "decision": "ACCEPT" if key in resume_key_set else "REJECT",
                "source": "deterministic",
                "role_score": None,
                "role_low": None,
                "role_high": None,
                "conflict_with": None,
                "conflict_reason": None,
            }
        )

    if human_overrides:
        decision_by_key = {
            _skill_key(str(d.get("skill", ""))): d
            for d in decisions
            if _skill_key(str(d.get("skill", "")))
        }
        resume_key_set = {_skill_key(s) for s in resume_skills}
        for key, human_decision in human_overrides.items():
            if human_decision == "SKIP":
                continue
            row = decision_by_key.get(key)
            if row is None:
                label = next((s for s in jd_skills if _skill_key(s) == key), key)
                row = {
                    "skill": label,
                    "decision": human_decision,
                    "source": "human_override",
                    "role_score": None,
                    "role_low": None,
                    "role_high": None,
                    "conflict_with": None,
                    "conflict_reason": "human_override",
                }
                decisions.append(row)
                decision_by_key[key] = row
            else:
                row["decision"] = human_decision
                row["source"] = "human_override"
                row["conflict_reason"] = "human_override"
            if human_decision == "ACCEPT":
                if key not in resume_key_set:
                    resume_skills.append(str(row.get("skill") or key))
                    resume_key_set.add(key)
            elif human_decision == "REJECT":
                resume_skills = [s for s in resume_skills if _skill_key(s) != key]
                resume_key_set = {_skill_key(s) for s in resume_skills}

    total_ms = (time.perf_counter() - t_total) * 1000
    tax_diag = get_taxonomy_diagnostics()
    emb_diag = get_embedding_diagnostics()
    logger.info(
        "detect_skills_runtime",
        extra={
            "total_ms": round(total_ms, 2),
            "semantic_match_ms": round(semantic_match_ms, 2),
            "resume_chunk_count": len(_resume_chunks(resume_text)),
            "embed_batch_size": int(emb_diag.get("embed_batch_size", 0) or 0),
            "embedding_cache_hit": bool(emb_diag.get("embedding_cache_hit", False)),
            "embedding_local_hits": int(emb_diag.get("embedding_local_hits", 0) or 0),
            "embedding_l2_hits": int(emb_diag.get("embedding_l2_hits", 0) or 0),
            "embedding_miss_count": int(emb_diag.get("embedding_miss_count", 0) or 0),
            "embedding_http_calls": int(emb_diag.get("embedding_http_calls", 0) or 0),
            "embedding_http_ms": float(emb_diag.get("embedding_http_ms", 0.0) or 0.0),
            "taxonomy_cache_hit": bool(tax_diag.get("taxonomy_cache_hit", False)),
            "taxonomy_load_ms": float(tax_diag.get("taxonomy_load_ms", 0.0) or 0.0),
            "taxonomy_map_size": int(tax_diag.get("taxonomy_map_size", 0) or 0),
            "taxonomy_provider": str(tax_diag.get("taxonomy_provider", "")),
            "onet_kind_cache_hit": bool(tax_diag.get("onet_kind_cache_hit", False)),
            "is_cold_start": bool(
                not emb_diag.get("embedding_cache_hit", False) or not tax_diag.get("taxonomy_cache_hit", False)
            ),
        },
    )
    return jd_skills, resume_skills, decisions


async def detect_skills(resume_text: str, jd_text: str) -> tuple[list[str], list[str]]:
    jd_skills, resume_skills, _ = await detect_skills_with_decisions(resume_text, jd_text, None)
    return jd_skills, resume_skills


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for s in items:
        k = str(s).strip().lower()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(str(s).strip())
    return out


def _resume_chunks(text: str) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    parts = re.split(r"[\n\r]+|[.!?;:]+", raw)
    chunks: list[str] = []
    for p in parts:
        item = p.strip()
        if not item:
            continue
        # Further split long clauses by comma to preserve responsibility phrases.
        if "," in item and len(item) > 24:
            for sub in item.split(","):
                sub_item = sub.strip()
                if sub_item:
                    chunks.append(sub_item)
            continue
        chunks.append(item)
    if not chunks:
        return [raw]
    return chunks[:60]


def _rule_validate_abstract_skill(
    skill: str,
    resume_text: str,
    abstract_profiles: dict[str, dict[str, list[str] | set[str]]] | None = None,
) -> bool:
    if abstract_profiles is None:
        # Non-abstract skills pass this gate; abstract checks are applied only when profiles are provided.
        return True
    key = " ".join(_WORD_RE.findall(str(skill).lower()))
    if not key:
        return False
    profile = abstract_profiles.get(key)
    if not profile:
        return True
    patterns_obj = profile.get("aliases", set())
    patterns = patterns_obj if isinstance(patterns_obj, set) else set()
    if not patterns:
        return False
    low = str(resume_text or "").lower()
    low_norm = " ".join(_WORD_RE.findall(low))
    for p in patterns:
        p_norm = _skill_key(str(p))
        if not p_norm:
            continue
        if p_norm in low_norm:
            return True
        # Strict token evidence for abstract skills: prevent semantic-only false positives.
        token_parts = [t for t in _tokens(p_norm) if t not in _SKILL_STOPWORDS]
        if token_parts and all(tp in low_norm.split() for tp in token_parts):
            return True
    # Responsibility-verb classifier for abstract skills to reduce false negatives.
    evidence = _ABSTRACT_RESPONSIBILITY_EVIDENCE.get(key)
    if evidence:
        verb_hits = any(v in low_norm for v in evidence.get("verbs", ()))
        scope_hits = any(s in low_norm for s in evidence.get("scope", ()))
        if verb_hits and scope_hits:
            return True
    return False


def _rule_based_resume_matches(
    jd_skills: list[str],
    resume_text: str,
    abstract_profiles: dict[str, dict[str, list[str] | set[str]]] | None = None,
) -> list[str]:
    # Abstract skill matching is gated by semantic + grounding + role score.
    # If embeddings are unavailable, do not emit abstract skills from heuristics.
    _ = jd_skills, resume_text, abstract_profiles
    return []


def _apply_abstract_conflicts(audit: list[dict[str, object]]) -> list[dict[str, object]]:
    if not audit:
        return audit
    margin = max(0.0, float(settings.abstract_conflict_margin))
    by_key: dict[str, dict[str, object]] = {}
    for item in audit:
        key = _skill_key(str(item.get("skill_key") or item.get("skill") or ""))
        if not key:
            continue
        by_key[key] = item
    for a_key, b_key in _ABSTRACT_CONFLICT_PAIRS:
        left = by_key.get(a_key)
        right = by_key.get(b_key)
        if not left or not right:
            continue
        left_dec = str(left.get("decision", "")).upper()
        right_dec = str(right.get("decision", "")).upper()
        if left_dec == "REJECT" or right_dec == "REJECT":
            continue
        left_score = float(left.get("role_score") or 0.0)
        right_score = float(right.get("role_score") or 0.0)
        diff = abs(left_score - right_score)
        if diff <= margin:
            left["decision"] = "REVIEW"
            right["decision"] = "REVIEW"
            left["conflict_with"] = b_key
            right["conflict_with"] = a_key
            left["conflict_reason"] = "abstract_conflict_ambiguous"
            right["conflict_reason"] = "abstract_conflict_ambiguous"
            continue
        if left_score > right_score:
            right["decision"] = "REVIEW"
            right["conflict_with"] = a_key
            right["conflict_reason"] = "abstract_conflict_demoted"
        else:
            left["decision"] = "REVIEW"
            left["conflict_with"] = b_key
            left["conflict_reason"] = "abstract_conflict_demoted"
    return audit


async def _semantic_resume_match_with_audit(
    resume_text: str,
    jd_skills: list[str],
) -> tuple[list[str], list[dict[str, object]]]:
    if not resume_text.strip() or not jd_skills:
        return [], []
    abstract_profiles = await _load_abstract_profiles()
    provider = get_embedding_provider()
    if provider is None:
        logger.info("embedding_disabled", extra={"embedding_provider": settings.embedding_provider})
        return _rule_based_resume_matches(jd_skills, resume_text, abstract_profiles), []
    skills = _dedupe([s for s in jd_skills if str(s).strip()])
    if not skills:
        return [], []
    chunks = _resume_chunks(resume_text)
    if not chunks:
        return [], []
    # Limit semantic workload while keeping multilingual rescue behavior.
    limit = min(max(settings.embedding_candidate_limit, 1), _MAX_EMBEDDING_CANDIDATES)
    probe_skills = skills[:limit]
    abstract_keys = {_skill_key(s) for s in probe_skills if _skill_key(s) in abstract_profiles}
    abstract_definition_items: list[tuple[str, str]] = []
    role_prototype_items: list[tuple[str, str, str]] = []
    for key in abstract_keys:
        profile = abstract_profiles.get(key, {})
        grounding_obj = profile.get("grounding", [])
        grounding = grounding_obj if isinstance(grounding_obj, list) else []
        for g in grounding[:8]:
            g_norm = str(g).strip()
            if g_norm:
                abstract_definition_items.append((key, g_norm))
        # Reuse ontology grounding lines as additional positive role prototypes.
        for g in grounding[:6]:
            g_norm = str(g).strip()
            if g_norm:
                role_prototype_items.append((key, "pos", g_norm))
        proto = _ABSTRACT_ROLE_PROTOTYPES.get(key, {})
        for p in proto.get("positive", ())[:8]:
            txt = str(p).strip()
            if txt:
                role_prototype_items.append((key, "pos", txt))
        for n in proto.get("negative", ())[:8]:
            txt = str(n).strip()
            if txt:
                role_prototype_items.append((key, "neg", txt))
    texts = (
        chunks
        + probe_skills
        + [d for _, d in abstract_definition_items]
        + [t for _, _, t in role_prototype_items]
    )
    try:
        embeddings = await provider.embed_texts(texts)
    except Exception:  # noqa: BLE001
        logger.warning(
            "embedding_match_failed",
            extra={
                "embedding_provider": getattr(provider, "name", "unknown"),
                "embedding_model": getattr(provider, "model", ""),
            },
            exc_info=True,
        )
        return _rule_based_resume_matches(probe_skills, resume_text, abstract_profiles), []
    if not embeddings or len(embeddings) != len(texts):
        logger.warning(
            "embedding_match_invalid_response",
            extra={
                "embedding_provider": getattr(provider, "name", "unknown"),
                "expected_vectors": len(texts),
                "actual_vectors": len(embeddings) if embeddings else 0,
            },
        )
        return _rule_based_resume_matches(probe_skills, resume_text, abstract_profiles), []
    resume_vecs = embeddings[: len(chunks)]
    skills_offset = len(chunks)
    skill_vecs = embeddings[skills_offset : skills_offset + len(probe_skills)]
    definition_offset = skills_offset + len(probe_skills)
    definition_vecs = embeddings[definition_offset : definition_offset + len(abstract_definition_items)]
    role_vecs = embeddings[definition_offset + len(abstract_definition_items) :]
    definition_map: dict[str, list[list[float]]] = defaultdict(list)
    for (key, _), vec in zip(abstract_definition_items, definition_vecs):
        definition_map[key].append(vec)
    role_map: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: {"pos": [], "neg": []})
    for (key, kind, _), vec in zip(role_prototype_items, role_vecs):
        role_map[key][kind].append(vec)
    # Chunk-level matching tends to need a slightly lower threshold than whole-document vectors.
    threshold = max(0.4, settings.embedding_similarity_threshold - 0.1)
    grounding_threshold = max(0.3, min(settings.abstract_grounding_threshold, 0.95))
    matched: list[str] = []
    abstract_audit: list[dict[str, object]] = []
    for skill, vec in zip(probe_skills, skill_vecs):
        best = max((_cosine(rv, vec) for rv in resume_vecs), default=0.0)
        # Stage 1: semantic candidate.
        if best < threshold:
            continue
        key = _skill_key(skill)
        # Stage 2: ontology grounding for abstract skills.
        if key in abstract_profiles:
            grounding_vecs = definition_map.get(key, [])
            grounding_best = max(
                (_cosine(rv, gv) for rv in resume_vecs for gv in grounding_vecs),
                default=0.0,
            )
            semantic_score = max(best, grounding_best)
            grounding_pass = semantic_score >= grounding_threshold
            role_sem_score = _role_semantic_score(
                resume_vecs,
                role_map.get(key, {}).get("pos", []),
                role_map.get(key, {}).get("neg", []),
            )
            role_decision, role_low, role_high = _abstract_role_decision(role_sem_score)
            role_pass = role_decision == "ACCEPT"
            evidence_pass = _rule_validate_abstract_skill(skill, resume_text, abstract_profiles)
            if grounding_pass and evidence_pass:
                abstract_audit.append(
                    {
                        "skill": skill,
                        "skill_key": key,
                        "decision": role_decision,
                        "role_score": round(role_sem_score, 4),
                        "role_low": round(role_low, 4),
                        "role_high": round(role_high, 4),
                        "semantic_score": round(semantic_score, 4),
                        "grounding_pass": grounding_pass,
                        "evidence_pass": evidence_pass,
                    }
                )
            if not (grounding_pass and role_pass and evidence_pass):
                logger.info(
                    "abstract_gate_reject",
                    extra={
                        "skill": skill,
                        "semantic_pass": True,
                        "grounding_pass": grounding_pass,
                        "role_score": round(role_sem_score, 4),
                        "role_threshold": settings.abstract_role_semantic_threshold,
                        "role_decision": role_decision,
                        "role_low": role_low,
                        "role_high": role_high,
                        "role_pass": role_pass,
                        "evidence_pass": evidence_pass,
                    },
                )
                continue
        matched.append(skill)
    abstract_audit = _apply_abstract_conflicts(abstract_audit)
    abstract_decision_by_key = {
        _skill_key(str(item.get("skill_key") or item.get("skill") or "")): str(item.get("decision", "")).upper()
        for item in abstract_audit
    }
    abstract_skill_label_by_key = {
        _skill_key(str(item.get("skill_key") or item.get("skill") or "")): str(item.get("skill") or "")
        for item in abstract_audit
    }
    non_abstract = [s for s in matched if _skill_key(s) not in abstract_keys]
    accepted_abstract = [
        abstract_skill_label_by_key[k]
        for k, d in abstract_decision_by_key.items()
        if d == "ACCEPT" and abstract_skill_label_by_key.get(k)
    ]
    matched = _dedupe(non_abstract + accepted_abstract)
    return matched, abstract_audit


async def _semantic_resume_match(resume_text: str, jd_skills: list[str]) -> list[str]:
    matched, _ = await _semantic_resume_match_with_audit(resume_text, jd_skills)
    return matched


async def get_abstract_skill_review_flags(resume_text: str, jd_skills: list[str]) -> list[dict[str, object]]:
    _, audit = await _semantic_resume_match_with_audit(resume_text, jd_skills)
    return [a for a in audit if str(a.get("decision", "")) == "REVIEW"]



def suggest_occupations(jd_text: str, occupations: list[tuple[str, str]]) -> list[tuple[str, str, float]]:
    jd_tokens = set(_tokens(jd_text))
    if not jd_tokens:
        return []
    scored: list[tuple[str, str, float]] = []
    for concept_uri, label in occupations:
        if not label:
            continue
        label_tokens = set(_tokens(label))
        if not label_tokens:
            continue
        overlap = len(jd_tokens & label_tokens)
        score = overlap / max(len(label_tokens), 1)
        if score > 0:
            scored.append((concept_uri, label, round(score, 3)))
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:3]


async def suggest_occupations_semantic(
    resume_text: str,
    occupations: list[tuple[str, str]],
    candidate_limit: int = 200,
    top_k: int = 3,
) -> list[tuple[str, str, float]]:
    provider = get_embedding_provider()
    if provider is None:
        return suggest_occupations(resume_text, occupations)
    candidate_limit = max(0, min(candidate_limit, _MAX_EMBEDDING_CANDIDATES))

    resume_tokens = set(_tokens(resume_text))
    candidates: list[tuple[str, str]] = []
    if resume_tokens:
        for concept_uri, label in occupations:
            if not label:
                continue
            label_tokens = set(_tokens(label))
            if label_tokens & resume_tokens:
                candidates.append((concept_uri, label))
            if len(candidates) >= candidate_limit:
                break
    else:
        candidates = occupations[:candidate_limit]

    if not candidates:
        return []

    texts = [resume_text] + [label for _, label in candidates]
    embeddings = await provider.embed_texts(texts)
    if not embeddings or len(embeddings) != len(texts):
        return suggest_occupations(resume_text, occupations)
    resume_vec = embeddings[0]
    scores: list[tuple[str, str, float]] = []
    for (concept_uri, label), vec in zip(candidates, embeddings[1:]):
        score = _cosine(resume_vec, vec)
        scores.append((concept_uri, label, round(score, 4)))
    scores.sort(key=lambda x: x[2], reverse=True)
    return scores[:top_k]


def _candidate_skills(jd_text: str) -> list[str]:
    taxonomy = get_skill_taxonomy()
    if not taxonomy:
        return []
    jd_tokens = set(_tokens(jd_text))
    if not jd_tokens:
        return []
    limit = min(settings.embedding_candidate_limit, _MAX_EMBEDDING_CANDIDATES)
    candidates: list[str] = []
    for skill in taxonomy:
        skill_tokens = set(_tokens(skill))
        if skill_tokens & jd_tokens:
            candidates.append(skill)
        if len(candidates) >= limit:
            break
    return candidates


def _extract_skills_from_map(text: str, mapping: dict[str, str]) -> list[str]:
    short_tokens = _short_tokens_from_mapping(mapping)
    tokens = _tokens(text, allowed_short=short_tokens)
    if not tokens:
        return []
    max_n = 6
    found: list[str] = []
    seen = set()
    words = list(tokens)
    for i in range(len(words)):
        for n in range(max_n, 0, -1):
            if i + n > len(words):
                continue
            phrase = " ".join(words[i : i + n])
            if phrase in mapping and phrase not in seen:
                # Avoid leaking generic singleton tokens (e.g., "social") when they are part of a longer phrase.
                if n == 1 and phrase in _LOW_SIGNAL_SINGLE_MATCH and (i + 1) < len(words):
                    continue
                found.append(mapping[phrase])
                seen.add(phrase)
                # Keep the longest match at this position; avoid adding shorter token-level duplicates.
                break
    return found


def _top_priority_from_matches(
    matched_skills: list[str],
    jd_text: str,
    limit: int = 5,
    kind_map: dict[str, str] | None = None,
) -> list[str]:
    if not matched_skills:
        return []
    kind_map = kind_map or {}
    lower = jd_text.lower()
    scores: list[tuple[str, float]] = []
    for s in matched_skills:
        count = lower.count(s.lower())
        kind = kind_map.get(s.lower(), "general")
        kind_weight = _weight_technology() if kind == "technology" else _weight_general()
        scores.append((s, count * kind_weight))
    scores.sort(key=lambda x: x[1], reverse=True)
    top = [s for s, c in scores if c > 0]
    return top[:limit] if top else matched_skills[:limit]





def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            ins = prev[j] + 1
            delete = curr[j - 1] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(ins, delete, sub))
        prev = curr
    return prev[-1]


def _fuzzy_contains(text: str, label: str) -> bool:
    t_tokens = text.split()
    l_tokens = label.split()
    if not l_tokens:
        return False
    if len(l_tokens) == 1:
        target = l_tokens[0]
        for token in t_tokens:
            if abs(len(token) - len(target)) <= 1 and _levenshtein(token, target) <= 1:
                return True
        return False
    for lt in l_tokens:
        matched = False
        for token in t_tokens:
            if abs(len(token) - len(lt)) <= 1 and _levenshtein(token, lt) <= 1:
                matched = True
                break
        if not matched:
            return False
    return True
