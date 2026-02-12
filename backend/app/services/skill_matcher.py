from __future__ import annotations

import math
import re
from typing import Iterable

from app.core.config import settings
from app.services.embedding_provider import get_embedding_provider
from app.services.skill_taxonomy import (
    extract_missing_skills,
    extract_skills,
    get_onet_skill_kind_map_db,
    get_skill_taxonomy,
    get_skill_taxonomy_map,
    get_skill_taxonomy_map_db,
)
from app.services.skill_ontology import collapse_parent_child_skills


_WORD_RE = re.compile(r"[a-z0-9\+\#\-\.]+")
_SKILL_STOPWORDS = {"on", "of", "and", "the", "for", "to", "in", "with", "as", "at"}
_MAX_EMBEDDING_CANDIDATES = 500
_ABSTRACT_SKILL_RULES: dict[str, tuple[str, ...]] = {
    "leadership": (
        "leadership",
        "lead team",
        "leading team",
        "team lead",
        "memimpin tim",
        "kepemimpinan",
    ),
    "communication": (
        "communication",
        "stakeholder communication",
        "komunikasi",
        "berkomunikasi",
    ),
    "problem solving": (
        "problem solving",
        "solve problems",
        "pemecahan masalah",
        "menyelesaikan masalah",
    ),
    "collaboration": (
        "collaboration",
        "cross functional",
        "teamwork",
        "kolaborasi",
        "kerja sama",
    ),
}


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
        rule_matched = _rule_based_resume_matches(jd_skills, resume_text)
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


async def detect_skills(resume_text: str, jd_text: str) -> tuple[list[str], list[str]]:
    taxonomy_map = await _combined_taxonomy_map()
    if taxonomy_map:
        jd_skills = await collapse_parent_child_skills(_extract_skills_from_map(jd_text, taxonomy_map))
        resume_skills = await collapse_parent_child_skills(_extract_skills_from_map(resume_text, taxonomy_map))
    else:
        jd_skills = await collapse_parent_child_skills(extract_skills(jd_text))
        resume_skills = await collapse_parent_child_skills(extract_skills(resume_text))

    semantic_resume_matches = await _semantic_resume_match(resume_text, jd_skills)
    if semantic_resume_matches:
        resume_skills = _dedupe(resume_skills + semantic_resume_matches)
    rule_resume_matches = _rule_based_resume_matches(jd_skills, resume_text)
    if rule_resume_matches:
        resume_skills = _dedupe(resume_skills + rule_resume_matches)

    if not jd_skills:
        jd_skills = list(dict.fromkeys(_tokens(jd_text)))
    if not resume_skills:
        resume_skills = list(dict.fromkeys(_tokens(resume_text)))

    jd_skills = list(dict.fromkeys(jd_skills))
    resume_skills = list(dict.fromkeys(resume_skills))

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
    chunks = [p.strip() for p in parts if p and p.strip()]
    if not chunks:
        return [raw]
    return chunks[:40]


def _rule_validate_abstract_skill(skill: str, resume_text: str) -> bool:
    key = " ".join(_WORD_RE.findall(str(skill).lower()))
    if not key:
        return False
    patterns = _ABSTRACT_SKILL_RULES.get(key)
    if not patterns:
        return True
    low = str(resume_text or "").lower()
    return any(p in low for p in patterns)


def _rule_based_resume_matches(jd_skills: list[str], resume_text: str) -> list[str]:
    matched: list[str] = []
    for skill in jd_skills:
        if _rule_validate_abstract_skill(skill, resume_text):
            matched.append(skill)
    return _dedupe(matched)


async def _semantic_resume_match(resume_text: str, jd_skills: list[str]) -> list[str]:
    if not resume_text.strip() or not jd_skills:
        return []
    provider = get_embedding_provider()
    if provider is None:
        return []
    skills = _dedupe([s for s in jd_skills if str(s).strip()])
    if not skills:
        return []
    chunks = _resume_chunks(resume_text)
    if not chunks:
        return []
    # Limit semantic workload while keeping multilingual rescue behavior.
    limit = min(max(settings.embedding_candidate_limit, 1), _MAX_EMBEDDING_CANDIDATES)
    probe_skills = skills[:limit]
    texts = chunks + probe_skills
    try:
        embeddings = await provider.embed_texts(texts)
    except Exception:  # noqa: BLE001
        return []
    if not embeddings or len(embeddings) != len(texts):
        return []
    resume_vecs = embeddings[: len(chunks)]
    skill_vecs = embeddings[len(chunks) :]
    # Chunk-level matching tends to need a slightly lower threshold than whole-document vectors.
    threshold = max(0.4, settings.embedding_similarity_threshold - 0.1)
    matched: list[str] = []
    for skill, vec in zip(probe_skills, skill_vecs):
        best = max((_cosine(rv, vec) for rv in resume_vecs), default=0.0)
        # Stage 1: semantic candidate.
        if best < threshold:
            continue
        # Stage 2: rule validation for abstract skills.
        if _rule_validate_abstract_skill(skill, resume_text):
            matched.append(skill)
    return matched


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
