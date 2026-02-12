from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.esco import EscoOccupation


@lru_cache(maxsize=1)
def _load_onet_occupations() -> list[tuple[str, str]]:
    path = settings.onet_occupations_path
    if not path or not Path(path).exists():
        return []
    items: list[tuple[str, str]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            code = str(row.get("O*NET-SOC Code", "")).strip()
            title = str(row.get("Title", "")).strip()
            if not code or not title:
                continue
            items.append((f"onet:{code}", title))
    return items


async def get_occupation_candidates(session: AsyncSession) -> list[tuple[str, str]]:
    provider = settings.taxonomy_provider
    out: list[tuple[str, str]] = []

    if provider in {"esco", "hybrid"}:
        rows = await session.execute(select(EscoOccupation.concept_uri, EscoOccupation.preferred_label))
        out.extend([(uri, label) for uri, label in rows.fetchall() if uri and label])

    if provider in {"onet", "hybrid"}:
        out.extend(_load_onet_occupations())

    # Stable dedupe by normalized label
    seen: set[str] = set()
    deduped: list[tuple[str, str]] = []
    for uri, label in out:
        key = label.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append((uri, label))
    return deduped
