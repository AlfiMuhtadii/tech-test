from __future__ import annotations

import csv
import hashlib
import logging
import os
from pathlib import Path
from typing import Iterable

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.onet import OnetSkill, OnetGeneralSkill, OnetTechnologySkill
from app.models.onet_concept import OnetConcept, OnetConceptAlias, OnetConceptRelation, OnetRelationType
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


def _concept_type_from_source(source: str, kind: str) -> str:
    src = str(source).lower()
    if src == "skills":
        return "skill"
    if src == "technology":
        return "technology"
    if "knowledge" in src:
        return "knowledge"
    if "abilities" in src:
        return "ability"
    if "work_styles" in src:
        return "work_style"
    if "work_activities" in src:
        return "work_activity"
    if "task" in src:
        return "task"
    if kind == "technology":
        return "technology"
    return "general"


def _build_concept_key(source: str, element_id: str | None, soc_code: str | None, primary_norm: str) -> str:
    # Keep deterministic key length under VARCHAR(255) for long task labels.
    digest = hashlib.sha1(primary_norm.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"{source}|{element_id or ''}|{soc_code or ''}|{digest}"


def _extract_relation_targets(row: dict[str, str]) -> list[tuple[OnetRelationType, str]]:
    targets: list[tuple[OnetRelationType, str]] = []
    iwa_id = (row.get("iwa id") or "").strip()
    dwa_id = (row.get("dwa id") or "").strip()
    related_element = (row.get("related element id") or row.get("element id 2") or "").strip()
    if iwa_id:
        targets.append((OnetRelationType.REQUIRES, iwa_id))
    if dwa_id:
        targets.append((OnetRelationType.REQUIRES, dwa_id))
    if related_element:
        targets.append((OnetRelationType.RELATED, related_element))
    return targets


def _row_identifier_values(row: dict[str, str], element_id: str | None) -> list[str]:
    out: list[str] = []
    for key in (
        "element id",
        "iwa id",
        "dwa id",
        "task id",
        "related element id",
        "element id 2",
    ):
        val = (row.get(key) or "").strip()
        if val and val not in out:
            out.append(val)
    if element_id and element_id not in out:
        out.insert(0, element_id)
    return out


async def load_onet_skills(
    session: AsyncSession,
    skills_path: str,
    tech_path: str,
    additional_paths: list[str] | None = None,
    truncate: bool = False,
) -> int:
    if truncate:
        await session.execute(delete(OnetConceptRelation))
        await session.execute(delete(OnetConceptAlias))
        await session.execute(delete(OnetConcept))
        await session.execute(delete(OnetSkill))
        await session.commit()

    count = 0
    index_batch: list[OnetGeneralSkill | OnetTechnologySkill] = []
    concept_cache: dict[str, OnetConcept] = {}
    alias_seen: set[tuple[str, str]] = set()
    pending_edges: list[tuple[str, OnetRelationType, str, str]] = []
    concept_by_identifier: dict[str, int] = {}

    for source, path, kind in _iter_source_file_specs(skills_path, tech_path, additional_paths):
        for row in _iter_onet_rows(path, source):
            labels = [l for l in _row_label_candidates(row) if l]
            if not labels:
                continue
            norms = [_normalize(l) for l in labels]
            paired = [(l, n) for l, n in zip(labels, norms) if n and len(n) >= 2]
            if not paired:
                continue

            primary_label, primary_norm = paired[0]
            element_id = row.get("element id") or None
            soc_code = row.get("o*net-soc code") or None
            scale_id = row.get("scale id") or None
            data_value = row.get("data value") or None
            concept_key = _build_concept_key(source, element_id, soc_code, primary_norm)

            concept = concept_cache.get(concept_key)
            if concept is None:
                concept = OnetConcept(
                    concept_key=concept_key,
                    concept_type=_concept_type_from_source(source, kind),
                    label=primary_label,
                    label_norm=primary_norm,
                    description=(row.get("description") or "").strip() or None,
                    source=source,
                    onet_soc_code=soc_code,
                    element_id=element_id,
                    scale_id=scale_id,
                    data_value=data_value,
                )
                session.add(concept)
                await session.flush()
                concept_cache[concept_key] = concept

            identifiers = _row_identifier_values(row, element_id)
            if concept.id:
                for ident in identifiers:
                    concept_by_identifier.setdefault(ident, int(concept.id))

            for label, norm in paired:
                edge = (concept_key, norm)
                if edge in alias_seen:
                    continue
                alias_seen.add(edge)
                session.add(OnetConceptAlias(concept_id=concept.id, alias_text=label, alias_norm=norm))

                if kind == "technology":
                    index_batch.append(
                        OnetTechnologySkill(
                            label=label,
                            label_norm=norm,
                            skill_kind="technology",
                            source=source,
                            onet_soc_code=soc_code,
                            element_id=element_id,
                            scale_id=scale_id,
                            data_value=data_value,
                        )
                    )
                else:
                    index_batch.append(
                        OnetGeneralSkill(
                            label=label,
                            label_norm=norm,
                            skill_kind="general",
                            source=source,
                            onet_soc_code=soc_code,
                            element_id=element_id,
                            scale_id=scale_id,
                            data_value=data_value,
                        )
                    )
                count += 1

            source_ids = identifiers or ([element_id] if element_id else [])
            for source_id in source_ids:
                for predicate, target_id in _extract_relation_targets(row):
                    pending_edges.append((source_id, predicate, target_id, source))

            if len(index_batch) >= 5000:
                await session.flush()
                session.add_all(index_batch)
                await session.commit()
                index_batch.clear()

    await session.flush()

    relation_batch: list[OnetConceptRelation] = []
    relation_seen: set[tuple[int, OnetRelationType, int, str]] = set()
    for src_element, relation_type, dst_element, source in pending_edges:
        src_id = concept_by_identifier.get(src_element)
        dst_id = concept_by_identifier.get(dst_element)
        if not src_id or not dst_id or src_id == dst_id:
            continue
        edge = (src_id, relation_type, dst_id, source)
        if edge in relation_seen:
            continue
        relation_seen.add(edge)
        relation_batch.append(
            OnetConceptRelation(
                subject_concept_id=src_id,
                relation_type=relation_type,
                object_concept_id=dst_id,
                source=source,
            )
        )

    if relation_batch:
        session.add_all(relation_batch)
    if index_batch:
        session.add_all(index_batch)
    await session.commit()

    logger.info(
        "Loaded O*NET ontology and index",
        extra={
            "index_rows": count,
            "concept_rows": len(concept_cache),
            "relation_rows": len(relation_batch),
        },
    )
    return count
