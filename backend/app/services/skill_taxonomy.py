from __future__ import annotations

import csv
import logging
import os
import re
import time
import contextvars
from functools import lru_cache
from typing import Iterable

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from sqlalchemy import select
from app.models.esco import EscoSkill
from app.models.onet import OnetSkill
from app.models.onet_concept import OnetConcept, OnetConceptAlias

logger = logging.getLogger("app.skill_taxonomy")


_DB_TAXONOMY_CACHE: dict[str, object] = {"expires_at": 0.0, "provider": "", "mapping": {}, "kind_map": {}}

_TAXONOMY_DIAG: contextvars.ContextVar[dict[str, object]] = contextvars.ContextVar("taxonomy_diag", default={})


def reset_taxonomy_diagnostics() -> None:
    _TAXONOMY_DIAG.set(
        {
            "taxonomy_cache_hit": False,
            "taxonomy_cache_miss": False,
            "taxonomy_load_ms": 0.0,
            "taxonomy_map_size": 0,
            "taxonomy_provider": str(settings.taxonomy_provider),
            "onet_kind_cache_hit": False,
            "onet_kind_cache_miss": False,
        }
    )


def _taxonomy_diag_update(**kwargs: object) -> None:
    current = dict(_TAXONOMY_DIAG.get({}))
    current.update(kwargs)
    _TAXONOMY_DIAG.set(current)


def get_taxonomy_diagnostics() -> dict[str, object]:
    return dict(_TAXONOMY_DIAG.get({}))


_WORD_RE = re.compile(r"[a-z0-9\+\#\-\.]+")
_STOPWORDS = {
    "and",
    "the",
    "with",
    "for",
    "to",
    "in",
    "of",
    "a",
    "on",
    "is",
    "are",
    "be",
    "as",
    "or",
    "we",
    "you",
    "our",
    "looking",
    "seeking",
    "hire",
    "hiring",
    "need",
    "needs",
    "require",
    "required",
    "requirements",
    "role",
    "position",
    "candidate",
    "candidates",
    "responsibilities",
    "responsibility",
    "about",
    "team",
    "company",
    "job",
    "description",
    "purpose",
    "maintain",
    "supporting",
    "environment",
    "key",
}

# Generic task words that should not be treated as standalone skills.
_LOW_SIGNAL_SINGLE_TOKEN = {
    "design",
    "develop",
    "development",
    "build",
    "building",
    "implement",
    "implementation",
    "maintain",
    "maintenance",
    "optimize",
    "optimization",
    "manage",
    "management",
    "support",
    "planning",
    "analysis",
    "analyze",
    "testing",
    "test",
    "documentation",
    "document",
    "deployment",
    "deploy",
}


_ONET_ALLOWED_CONCEPT_TYPES = {"skill", "technology", "ability", "knowledge", "work_style", "general"}
_ONET_GENERIC_NOISE_PHRASES = {
    "desktop publishing software",
    "graphical user interface development software",
    "graphics or photo imaging software",
}


def _is_onet_noise_label(label_norm: str, concept_type: str) -> bool:
    ln = str(label_norm or "").strip().lower()
    ct = str(concept_type or "").strip().lower()
    if not ln:
        return True
    if ct and ct not in _ONET_ALLOWED_CONCEPT_TYPES:
        return True
    if ln in _ONET_GENERIC_NOISE_PHRASES:
        return True
    if ln.endswith(" software") and len(ln.split()) >= 3:
        return True
    return False


def _normalize(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _tokenize(text: str) -> list[str]:
    return _normalize(text).split()


def _is_low_signal_norm(norm: str) -> bool:
    if not norm:
        return True
    parts = norm.split()
    if len(parts) == 1 and parts[0] in _LOW_SIGNAL_SINGLE_TOKEN:
        return True
    return False


def _load_esco_skills(csv_path: str) -> list[str]:
    skills: list[str] = []
    if not csv_path:
        return skills
    if not os.path.exists(csv_path):
        return skills
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lower = {k.lower(): v for k, v in row.items() if k}
            skill_type = (lower.get("skilltype") or "").lower()
            status = (lower.get("status") or "").lower()
            if skill_type and "skill" not in skill_type:
                continue
            if status and status not in {"released", "published", "active"}:
                continue
            label = (
                lower.get("preferredlabel")
                or lower.get("skilllabel")
                or lower.get("label")
                or lower.get("preferred_label")
                or lower.get("preferredlabel@en")
                or ""
            )
            label = label.strip()
            if not label:
                continue
            norm = _normalize(label)
            if not norm:
                continue
            if len(norm) < 3:
                continue
            if norm in _STOPWORDS:
                continue
            if _is_low_signal_norm(norm):
                continue
            if len(norm.split()) == 1 and norm in _STOPWORDS:
                continue
            skills.append(label)

            alt_labels = (lower.get("altlabels") or "").strip()
            if alt_labels:
                for alt in re.split(r"[\n;|,]+", alt_labels):
                    alt = alt.strip()
                    if alt:
                        skills.append(alt)

            hidden_labels = (lower.get("hiddenlabels") or "").strip()
            if hidden_labels:
                for alt in re.split(r"[\n;|,]+", hidden_labels):
                    alt = alt.strip()
                    if alt:
                        skills.append(alt)
    return skills


def _load_canonical_skills(path: str) -> list[str]:
    skills: list[str] = []
    if not path:
        return skills
    if not os.path.exists(path):
        return skills
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            norm = _normalize(line)
            if not norm:
                continue
            if len(norm) < 3:
                continue
            if norm in _STOPWORDS:
                continue
            if _is_low_signal_norm(norm):
                continue
            skills.append(line)
    return skills


def _load_onet_skills(skills_path: str, tech_path: str, additional_paths: list[str] | None = None) -> list[str]:
    skills: list[str] = []
    additional_paths = additional_paths or []
    paths = [p for p in [skills_path, tech_path, *additional_paths] if p and os.path.exists(p)]
    candidate_keys = {
        "element name",
        "title",
        "name",
        "commodity title",
        "example",
        "task",
        "task statement",
        "description",
    }
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                lower = {k.lower(): v for k, v in row.items() if k}
                candidates = [lower.get(k) for k in candidate_keys if k in lower]
                for label in candidates:
                    if not label:
                        continue
                    label = str(label).strip()
                    if not label:
                        continue
                    norm = _normalize(label)
                    if not norm or len(norm) < 3:
                        continue
                    if norm in _STOPWORDS:
                        continue
                    if _is_low_signal_norm(norm):
                        continue
                    skills.append(label)
    return skills


@lru_cache(maxsize=1)
def get_skill_taxonomy() -> list[str]:
    provider = settings.taxonomy_provider
    if provider == "esco":
        return _load_esco_skills(settings.esco_skills_csv)
    if provider == "onet":
        return _load_onet_skills(
            settings.onet_skills_path,
            settings.onet_technology_skills_path,
            settings.onet_additional_paths,
        )
    if provider == "hybrid":
        skills = []
        skills.extend(_load_esco_skills(settings.esco_skills_csv))
        skills.extend(
            _load_onet_skills(
                settings.onet_skills_path,
                settings.onet_technology_skills_path,
                settings.onet_additional_paths,
            )
        )
        skills.extend(_load_canonical_skills(settings.canonical_skills_path))
        return skills
    return _load_canonical_skills(settings.canonical_skills_path)


async def get_skill_taxonomy_db() -> list[str]:
    if settings.taxonomy_provider not in {"esco", "onet", "hybrid"}:
        return []
    async with AsyncSessionLocal() as session:
        labels: list[str] = []
        if settings.taxonomy_provider in {"esco", "hybrid"}:
            res = await session.execute(select(EscoSkill.preferred_label))
            labels.extend([r[0] for r in res.fetchall() if r[0]])
        if settings.taxonomy_provider in {"onet", "hybrid"}:
            try:
                res = await session.execute(select(OnetConcept.label))
                labels.extend([r[0] for r in res.fetchall() if r[0]])
                res_alias = await session.execute(select(OnetConceptAlias.alias_text))
                labels.extend([r[0] for r in res_alias.fetchall() if r[0]])
            except Exception:
                res = await session.execute(select(OnetSkill.label))
                labels.extend([r[0] for r in res.fetchall() if r[0]])
        return labels


@lru_cache(maxsize=1)
def get_skill_taxonomy_map() -> dict[str, str]:
    skills = get_skill_taxonomy()
    mapping: dict[str, str] = {}
    for s in skills:
        norm = _normalize(s)
        if norm and not _is_low_signal_norm(norm):
            mapping[norm] = s
    return mapping


async def get_skill_taxonomy_map_db() -> dict[str, str]:
    provider = settings.taxonomy_provider
    if provider not in {"esco", "onet", "hybrid"}:
        return {}
    now = time.time()
    expires_at = float(_DB_TAXONOMY_CACHE.get("expires_at") or 0.0)
    cached_provider = str(_DB_TAXONOMY_CACHE.get("provider") or "")
    cached_map = _DB_TAXONOMY_CACHE.get("mapping")
    if now < expires_at and cached_provider == provider and isinstance(cached_map, dict):
        _taxonomy_diag_update(taxonomy_cache_hit=True, taxonomy_map_size=len(cached_map), taxonomy_provider=provider)
        return dict(cached_map)

    mapping: dict[str, str] = {}
    t_db = time.perf_counter()
    async with AsyncSessionLocal() as session:
        if provider in {"esco", "hybrid"}:
            res = await session.execute(select(EscoSkill.preferred_label, EscoSkill.preferred_label_norm))
            for pref, pref_norm in res.fetchall():
                if pref and pref_norm and pref_norm not in mapping and not _is_low_signal_norm(str(pref_norm)):
                    mapping[pref_norm] = pref
            res2 = await session.execute(select(EscoSkill.alt_labels, EscoSkill.alt_labels_norm))
            for alt, alt_norm in res2.fetchall():
                if isinstance(alt, list) and isinstance(alt_norm, list):
                    if len(alt) != len(alt_norm):
                        logger.warning(
                            f"Mismatched alt_labels lengths: alt={len(alt)}, alt_norm={len(alt_norm)}",
                            extra={"alt_length": len(alt), "alt_norm_length": len(alt_norm)},
                        )
                        min_len = min(len(alt), len(alt_norm))
                        alt = alt[:min_len]
                        alt_norm = alt_norm[:min_len]
                    for a, n in zip(alt, alt_norm):
                        if a and n and n not in mapping and not _is_low_signal_norm(str(n)):
                            mapping[n] = a
        if provider in {"onet", "hybrid"}:
            try:
                res = await session.execute(select(OnetConcept.id, OnetConcept.label, OnetConcept.label_norm, OnetConcept.concept_type, OnetConcept.source))
                concept_label_by_id: dict[int, str] = {}
                concept_type_by_id: dict[int, str] = {}
                for cid, label, label_norm, concept_type, _source in res.fetchall():
                    if not cid or not label or not label_norm:
                        continue
                    norm = str(label_norm)
                    ctype = str(concept_type or "").lower()
                    if _is_onet_noise_label(norm, ctype):
                        continue
                    if norm not in mapping and not _is_low_signal_norm(norm):
                        mapping[norm] = label
                    concept_label_by_id[int(cid)] = str(label)
                    concept_type_by_id[int(cid)] = ctype

                res_alias = await session.execute(select(OnetConceptAlias.concept_id, OnetConceptAlias.alias_text, OnetConceptAlias.alias_norm))
                for concept_id, alias_text, alias_norm in res_alias.fetchall():
                    if not concept_id or not alias_norm:
                        continue
                    ctype = concept_type_by_id.get(int(concept_id), "")
                    norm = str(alias_norm)
                    if _is_onet_noise_label(norm, ctype):
                        continue
                    canonical = concept_label_by_id.get(int(concept_id)) or str(alias_text or "")
                    if canonical and norm not in mapping and not _is_low_signal_norm(norm):
                        mapping[norm] = canonical
            except Exception:
                res = await session.execute(select(OnetSkill.label, OnetSkill.label_norm))
                for label, label_norm in res.fetchall():
                    if label and label_norm and label_norm not in mapping and not _is_low_signal_norm(str(label_norm)):
                        mapping[label_norm] = label

    load_ms = (time.perf_counter() - t_db) * 1000
    _taxonomy_diag_update(
        taxonomy_cache_miss=True,
        taxonomy_load_ms=round(load_ms, 2),
        taxonomy_map_size=len(mapping),
        taxonomy_provider=provider,
    )
    ttl = max(30, int(settings.esco_cache_ttl_seconds))
    _DB_TAXONOMY_CACHE["expires_at"] = now + ttl
    _DB_TAXONOMY_CACHE["provider"] = provider
    _DB_TAXONOMY_CACHE["mapping"] = dict(mapping)
    return mapping


async def get_onet_skill_kind_map_db() -> dict[str, str]:
    provider = settings.taxonomy_provider
    if provider not in {"onet", "hybrid"}:
        return {}
    now = time.time()
    expires_at = float(_DB_TAXONOMY_CACHE.get("expires_at") or 0.0)
    cached_provider = str(_DB_TAXONOMY_CACHE.get("provider") or "")
    cached_kind = _DB_TAXONOMY_CACHE.get("kind_map")
    if now < expires_at and cached_provider == provider and isinstance(cached_kind, dict) and cached_kind:
        _taxonomy_diag_update(onet_kind_cache_hit=True)
        return dict(cached_kind)

    mapping: dict[str, str] = {}
    async with AsyncSessionLocal() as session:
        res = await session.execute(select(OnetSkill.label_norm, OnetSkill.skill_kind))
        for label_norm, skill_kind in res.fetchall():
            if not label_norm:
                continue
            mapping[str(label_norm)] = str(skill_kind or "general")

    _taxonomy_diag_update(onet_kind_cache_miss=True)
    ttl = max(30, int(settings.esco_cache_ttl_seconds))
    _DB_TAXONOMY_CACHE["expires_at"] = now + ttl
    _DB_TAXONOMY_CACHE["provider"] = provider
    _DB_TAXONOMY_CACHE["kind_map"] = dict(mapping)
    return mapping


def extract_skills(text: str) -> list[str]:
    mapping = get_skill_taxonomy_map()
    if not mapping:
        return []

    tokens = _tokenize(text)
    if not tokens:
        return []
    token_set = set(tokens)

    max_n = 4
    skill_set = set(mapping.keys())
    found: list[str] = []
    seen = set()

    for i in range(len(tokens)):
        for n in range(max_n, 0, -1):
            if i + n > len(tokens):
                continue
            phrase = " ".join(tokens[i : i + n])
            if phrase in skill_set and phrase not in seen:
                found.append(mapping[phrase])
                seen.add(phrase)

    # Non-contiguous match for multi-word skills (improves recall)
    for phrase in skill_set:
        if phrase in seen:
            continue
        parts = phrase.split()
        if len(parts) < 2:
            continue
        if all(p in token_set for p in parts):
            found.append(mapping[phrase])
            seen.add(phrase)
    # Runtime guard in case legacy DB rows still include generic single-word entries.
    return [s for s in found if not _is_low_signal_norm(_normalize(s))]


def extract_missing_skills(resume_text: str, jd_text: str) -> list[str]:
    resume_skills = set(extract_skills(resume_text))
    jd_skills = extract_skills(jd_text)
    return [s for s in jd_skills if s not in resume_skills]
