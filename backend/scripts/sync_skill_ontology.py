from __future__ import annotations

import argparse
import asyncio
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select, update

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.core.config import settings  # noqa: E402
from app.db.session import AsyncSessionLocal  # noqa: E402
from app.models.esco import EscoSkill  # noqa: E402
from app.models.onet_concept import OnetConcept, OnetConceptAlias  # noqa: E402
from app.models.skill_ontology import (  # noqa: E402
    CanonicalSkillOverride,
    ExternalSkillProvider,
    MappingDecisionSource,
    OntologySnapshot,
    SkillAlias,
    SkillCanonical,
    SkillExternalMapping,
)


def _norm(text: str) -> str:
    import re

    return " ".join(re.findall(r"[a-z0-9\+\#\.\-]+", (text or "").lower()))


def _provider_rank(provider: ExternalSkillProvider) -> int:
    if provider == ExternalSkillProvider.ESCO:
        return 2
    if provider == ExternalSkillProvider.ONET:
        return 1
    return 0


async def _run(ontology_version: str, note: str | None) -> None:
    async with AsyncSessionLocal() as session:
        canonicals = (await session.execute(select(SkillCanonical.id, SkillCanonical.canonical_key))).all()
        canonical_by_key = {str(k): int(i) for i, k in canonicals}

        aliases = (await session.execute(select(SkillAlias.source, SkillAlias.source_key))).all()
        alias_keys = {(str(src), str(key)) for src, key in aliases}

        mapping_rows = (await session.execute(select(SkillExternalMapping))).scalars().all()
        mapping_by_provider_key = {(m.provider, m.external_key): m for m in mapping_rows}
        mappings_by_canonical: dict[int, list[SkillExternalMapping]] = defaultdict(list)
        for m in mapping_rows:
            mappings_by_canonical[int(m.canonical_id)].append(m)

        override_rows = (await session.execute(select(CanonicalSkillOverride).where(CanonicalSkillOverride.is_active.is_(True)))).scalars().all()
        override_by_canonical = {int(o.canonical_id): o for o in override_rows}

        async def ensure_canonical(label: str, key: str) -> int:
            existing = canonical_by_key.get(key)
            if existing is not None:
                return existing
            c = SkillCanonical(canonical_key=key, canonical_label=label)
            session.add(c)
            await session.flush()
            canonical_by_key[key] = int(c.id)
            return int(c.id)

        def upsert_mapping(
            canonical_id: int,
            provider: ExternalSkillProvider,
            external_key: str,
            external_label: str,
            external_type: str | None,
            confidence: float,
            decision_source: MappingDecisionSource,
            is_primary: bool,
        ) -> SkillExternalMapping:
            obj = mapping_by_provider_key.get((provider, external_key))
            if obj is None:
                obj = SkillExternalMapping(
                    canonical_id=canonical_id,
                    provider=provider,
                    external_key=external_key,
                    external_label=external_label,
                    external_type=external_type,
                    confidence=confidence,
                    decision_source=decision_source,
                    is_primary=is_primary,
                    ontology_version=ontology_version,
                )
                session.add(obj)
                mapping_by_provider_key[(provider, external_key)] = obj
                mappings_by_canonical[canonical_id].append(obj)
            else:
                old_canonical = int(obj.canonical_id)
                if old_canonical != canonical_id:
                    mappings_by_canonical[old_canonical] = [m for m in mappings_by_canonical[old_canonical] if m is not obj]
                    mappings_by_canonical[canonical_id].append(obj)
                obj.canonical_id = canonical_id
                obj.external_label = external_label
                obj.external_type = external_type
                obj.confidence = confidence
                obj.decision_source = decision_source
                obj.is_primary = is_primary
                obj.ontology_version = ontology_version
            return obj

        inserted_aliases = 0
        upserted_mappings = 0

        esco_rows = (
            await session.execute(
                select(EscoSkill.concept_uri, EscoSkill.preferred_label, EscoSkill.preferred_label_norm, EscoSkill.alt_labels, EscoSkill.alt_labels_norm)
            )
        ).all()
        for esco_concept_uri, pref, pref_norm, alt, alt_norm in esco_rows:
            key = _norm(str(pref_norm or pref or ""))
            label = str(pref or pref_norm or "").strip()
            if not key or not label:
                continue
            canonical_id = await ensure_canonical(label, key)

            alias_id = ("esco", key)
            if alias_id not in alias_keys:
                session.add(SkillAlias(canonical_id=canonical_id, source="esco", source_key=key, source_label=label))
                alias_keys.add(alias_id)
                inserted_aliases += 1

            ext_key = f"esco:{esco_concept_uri}"
            upsert_mapping(
                canonical_id=canonical_id,
                provider=ExternalSkillProvider.ESCO,
                external_key=ext_key,
                external_label=label,
                external_type="skill",
                confidence=1.0,
                decision_source=MappingDecisionSource.AUTO,
                is_primary=False,
            )
            upserted_mappings += 1

            if isinstance(alt, list) and isinstance(alt_norm, list):
                for a, n in zip(alt, alt_norm):
                    ak = _norm(str(n or a or ""))
                    al = str(a or n or "").strip()
                    if not ak or not al:
                        continue
                    aid = ("esco", ak)
                    if aid in alias_keys:
                        continue
                    session.add(SkillAlias(canonical_id=canonical_id, source="esco", source_key=ak, source_label=al))
                    alias_keys.add(aid)
                    inserted_aliases += 1

        concept_rows = (
            await session.execute(select(OnetConcept.id, OnetConcept.label, OnetConcept.label_norm, OnetConcept.concept_type))
        ).all()
        for concept_id, label, label_norm, concept_type in concept_rows:
            key = _norm(str(label_norm or label or ""))
            lbl = str(label or label_norm or "").strip()
            if not key or not lbl:
                continue
            canonical_id = await ensure_canonical(lbl, key)

            aid = ("onet", key)
            if aid not in alias_keys:
                session.add(SkillAlias(canonical_id=canonical_id, source="onet", source_key=key, source_label=lbl))
                alias_keys.add(aid)
                inserted_aliases += 1

            ext_key = f"onet:{concept_id}"
            upsert_mapping(
                canonical_id=canonical_id,
                provider=ExternalSkillProvider.ONET,
                external_key=ext_key,
                external_label=lbl,
                external_type=str(concept_type or "general"),
                confidence=1.0,
                decision_source=MappingDecisionSource.AUTO,
                is_primary=False,
            )
            upserted_mappings += 1

        alias_rows = (
            await session.execute(select(OnetConceptAlias.concept_id, OnetConceptAlias.alias_text, OnetConceptAlias.alias_norm))
        ).all()
        concept_norm_by_id = {int(cid): _norm(str(norm or "")) for cid, _lbl, norm, _t in concept_rows if cid}
        canonical_id_by_norm = {k: v for k, v in canonical_by_key.items() if k}

        for concept_id, alias_text, alias_norm in alias_rows:
            alias_key = _norm(str(alias_norm or alias_text or ""))
            if not concept_id or not alias_key:
                continue
            concept_norm = concept_norm_by_id.get(int(concept_id), "")
            canonical_id = canonical_id_by_norm.get(concept_norm)
            if not canonical_id:
                continue
            aid = ("onet", alias_key)
            if aid in alias_keys:
                continue
            session.add(
                SkillAlias(
                    canonical_id=int(canonical_id),
                    source="onet",
                    source_key=alias_key,
                    source_label=str(alias_text or alias_norm or "").strip() or alias_key,
                )
            )
            alias_keys.add(aid)
            inserted_aliases += 1

        # Governance resolver: one primary per canonical with override precedence.
        for canonical_id, mappings in mappings_by_canonical.items():
            override = override_by_canonical.get(int(canonical_id))
            if override:
                locked_provider = override.locked_primary_provider
                locked_key = str(override.locked_external_key)
                chosen = mapping_by_provider_key.get((locked_provider, locked_key))
                if chosen is None:
                    chosen = upsert_mapping(
                        canonical_id=int(canonical_id),
                        provider=locked_provider,
                        external_key=locked_key,
                        external_label=locked_key,
                        external_type="override",
                        confidence=1.0,
                        decision_source=MappingDecisionSource.OVERRIDE,
                        is_primary=True,
                    )
                    upserted_mappings += 1
                for m in mappings_by_canonical.get(int(canonical_id), []):
                    m.is_primary = m is chosen
                    if m is chosen:
                        m.decision_source = MappingDecisionSource.OVERRIDE
                        m.confidence = 1.0
                        m.ontology_version = ontology_version
                continue

            if not mappings:
                continue
            scored = sorted(
                mappings,
                key=lambda m: (
                    float(m.confidence or 0.0),
                    _provider_rank(m.provider),
                    -len(str(m.external_key or "")),
                ),
                reverse=True,
            )
            chosen = scored[0]
            for m in mappings:
                m.is_primary = m is chosen
                m.decision_source = MappingDecisionSource.AUTO
                m.ontology_version = ontology_version

        # Snapshot versioning (single active snapshot).
        await session.execute(update(OntologySnapshot).values(is_active=False))
        snapshot = OntologySnapshot(
            version_tag=ontology_version,
            taxonomy_provider=settings.taxonomy_provider,
            note=note,
            is_active=True,
            created_at=datetime.now(timezone.utc),
        )
        session.add(snapshot)

        await session.commit()
        print(f"Canonical entries: {len(canonical_by_key)}")
        print(f"Inserted aliases: {inserted_aliases}")
        print(f"Upserted external mappings: {upserted_mappings}")
        print(f"Applied active overrides: {len(override_by_canonical)}")
        print(f"Ontology version: {ontology_version}")


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sync canonical skills with external ontology mappings")
    p.add_argument("--ontology-version", default=datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"))
    p.add_argument("--note", default="")
    return p.parse_args()


if __name__ == "__main__":
    args = _args()
    asyncio.run(_run(ontology_version=str(args.ontology_version), note=str(args.note or "") or None))
