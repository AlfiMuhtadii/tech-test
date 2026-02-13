from __future__ import annotations

import re
import time
from typing import Iterable

from sqlalchemy import select

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.models.skill_ontology import SkillAlias, SkillRelation


_WORD_RE = re.compile(r"[a-z0-9\+\#\.\-]+")
_CACHE: dict[str, object] = {"expires_at": 0.0, "parent_by_child": {}}


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _tokens(text: str) -> list[str]:
    return _norm(text).split()


async def _load_parent_by_child() -> dict[str, set[str]]:
    now = time.time()
    expires_at = float(_CACHE.get("expires_at") or 0.0)
    if now < expires_at and isinstance(_CACHE.get("parent_by_child"), dict):
        return _CACHE["parent_by_child"]  # type: ignore[return-value]

    parent_by_child: dict[str, set[str]] = {}
    async with AsyncSessionLocal() as session:
        alias_rows = (
            await session.execute(select(SkillAlias.canonical_id, SkillAlias.source_key))
        ).all()
        alias_by_canonical: dict[int, set[str]] = {}
        for canonical_id, source_key in alias_rows:
            key = _norm(str(source_key or ""))
            if not key:
                continue
            alias_by_canonical.setdefault(int(canonical_id), set()).add(key)

        relation_rows = (
            await session.execute(
                select(
                    SkillRelation.parent_canonical_id,
                    SkillRelation.child_canonical_id,
                    SkillRelation.relation_type,
                )
            )
        ).all()
        for parent_id, child_id, relation_type in relation_rows:
            rel_raw = str(relation_type or "")
            rel = rel_raw.lower()
            is_parent_child = rel in {"narrower_than", "broader_than", "child_of", "parent_of", "broader", "narrower"}
            is_equivalent = rel in {"equivalent_to", "related", "related_to"}
            if not is_parent_child and not is_equivalent:
                continue
            parents = alias_by_canonical.get(int(parent_id), set())
            children = alias_by_canonical.get(int(child_id), set())
            for child in children:
                target_parents = parent_by_child.setdefault(child, set())
                target_parents.update(parents)
            if is_equivalent:
                for parent in parents:
                    target_parents = parent_by_child.setdefault(parent, set())
                    target_parents.update(children)

    ttl = max(30, int(settings.esco_cache_ttl_seconds))
    _CACHE["expires_at"] = now + ttl
    _CACHE["parent_by_child"] = parent_by_child
    return parent_by_child


def _collapse_lexical(skills: list[str]) -> list[str]:
    keys = [_norm(s) for s in skills]
    drop: set[str] = set()
    for i, a in enumerate(keys):
        if not a:
            continue
        at = set(_tokens(a))
        for j, b in enumerate(keys):
            if i == j or not b:
                continue
            bt = set(_tokens(b))
            if not at or not bt:
                continue
            if at < bt:
                drop.add(a)
    out: list[str] = []
    seen: set[str] = set()
    for s in skills:
        k = _norm(s)
        if not k or k in drop or k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out


async def collapse_parent_child_skills(skills: Iterable[str]) -> list[str]:
    raw = [str(s).strip() for s in skills if str(s).strip()]
    if not raw:
        return []
    collapsed = _collapse_lexical(raw)
    parent_by_child = await _load_parent_by_child()
    present = {_norm(s): s for s in collapsed}
    drop: set[str] = set()
    for child_key in list(present.keys()):
        for parent_key in parent_by_child.get(child_key, set()):
            if parent_key in present:
                drop.add(parent_key)
    out: list[str] = []
    seen: set[str] = set()
    for s in collapsed:
        k = _norm(s)
        if not k or k in drop or k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out

