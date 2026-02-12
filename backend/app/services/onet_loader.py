from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Iterable

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.onet import OnetSkill, OnetGeneralSkill, OnetTechnologySkill
from app.services.skill_taxonomy import _normalize
from app.core.config import settings

logger = logging.getLogger("app.onet_loader")


def _resolve_path(path: str) -> str:
    p = Path(path)
    if p.exists():
        return str(p)
    candidates = [
        settings._base_dir / path,
        settings._base_dir.parent / path,
        settings._base_dir / "datasets" / "onet" / p.name,
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return path


def _iter_onet_rows(path: str, source: str) -> Iterable[dict[str, str]]:
    resolved = _resolve_path(path)
    if not resolved or not os.path.exists(resolved):
        logger.warning("O*NET source file not found", extra={"source": source, "path": path, "resolved": resolved})
        return []
    with open(resolved, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if not row:
                continue
            lower = {k.lower(): v for k, v in row.items() if k}
            yield {"source": source, **lower}


def _iter_source_file_specs(skills_path: str, tech_path: str, additional_paths: list[str] | None = None) -> list[tuple[str, str, str]]:
    additional_paths = additional_paths or []
    specs: list[tuple[str, str, str]] = [
        ("skills", skills_path, "general"),
        ("technology", tech_path, "technology"),
    ]
    for path in additional_paths:
        name = Path(path).name.lower().replace(".txt", "")
        source = f"onet_{name.replace(' ', '_')}"
        specs.append((source, path, "general"))
    return specs


def _row_label_candidates(row: dict[str, str]) -> list[str]:
    keys = (
        "element name",
        "title",
        "name",
        "commodity title",
        "example",
        "task",
        "task statement",
        "description",
    )
    out: list[str] = []
    for k in keys:
        val = row.get(k)
        if val:
            out.append(str(val).strip())
    return out


async def load_onet_skills(
    session: AsyncSession,
    skills_path: str,
    tech_path: str,
    additional_paths: list[str] | None = None,
    truncate: bool = False,
) -> int:
    if truncate:
        await session.execute(delete(OnetSkill))
        await session.commit()

    count = 0
    batch: list[OnetGeneralSkill | OnetTechnologySkill] = []

    for source, path, kind in _iter_source_file_specs(skills_path, tech_path, additional_paths):
        for row in _iter_onet_rows(path, source):
            labels = _row_label_candidates(row)
            for label in labels:
                norm = _normalize(label)
                if not norm or len(norm) < 2:
                    continue
                if kind == "technology":
                    batch.append(
                        OnetTechnologySkill(
                            label=label,
                            label_norm=norm,
                            skill_kind="technology",
                            source=source,
                            onet_soc_code=row.get("o*net-soc code") or None,
                            element_id=row.get("element id") or None,
                            scale_id=row.get("scale id") or None,
                            data_value=row.get("data value") or None,
                        )
                    )
                else:
                    batch.append(
                        OnetGeneralSkill(
                            label=label,
                            label_norm=norm,
                            skill_kind="general",
                            source=source,
                            onet_soc_code=row.get("o*net-soc code") or None,
                            element_id=row.get("element id") or None,
                            scale_id=row.get("scale id") or None,
                            data_value=row.get("data value") or None,
                        )
                    )
                count += 1
                if len(batch) >= 5000:
                    session.add_all(batch)
                    await session.commit()
                    batch.clear()

    if batch:
        session.add_all(batch)
        await session.commit()

    logger.info("Loaded O*NET skills", extra={"count": count})
    return count
