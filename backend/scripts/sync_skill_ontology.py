from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from sqlalchemy import select

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.db.session import AsyncSessionLocal  # noqa: E402
from app.models.esco import EscoSkill  # noqa: E402
from app.models.onet import OnetSkill  # noqa: E402
from app.models.skill_ontology import SkillAlias, SkillCanonical  # noqa: E402


def _norm(text: str) -> str:
    import re

    return " ".join(re.findall(r"[a-z0-9\+\#\.\-]+", (text or "").lower()))


async def _run() -> None:
    async with AsyncSessionLocal() as session:
        canonicals = (
            await session.execute(select(SkillCanonical.id, SkillCanonical.canonical_key))
        ).all()
        canonical_by_key = {str(k): int(i) for i, k in canonicals}

        aliases = (
            await session.execute(select(SkillAlias.source, SkillAlias.source_key))
        ).all()
        alias_keys = {(str(src), str(key)) for src, key in aliases}

        async def ensure_canonical(label: str, key: str) -> int:
            existing = canonical_by_key.get(key)
            if existing is not None:
                return existing
            c = SkillCanonical(canonical_key=key, canonical_label=label)
            session.add(c)
            await session.flush()
            canonical_by_key[key] = int(c.id)
            return int(c.id)

        inserted_aliases = 0

        esco_rows = (
            await session.execute(
                select(EscoSkill.preferred_label, EscoSkill.preferred_label_norm, EscoSkill.alt_labels, EscoSkill.alt_labels_norm)
            )
        ).all()
        for pref, pref_norm, alt, alt_norm in esco_rows:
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

        onet_rows = (
            await session.execute(select(OnetSkill.label, OnetSkill.label_norm))
        ).all()
        for label, label_norm in onet_rows:
            key = _norm(str(label_norm or label or ""))
            lbl = str(label or label_norm or "").strip()
            if not key or not lbl:
                continue
            canonical_id = await ensure_canonical(lbl, key)
            aid = ("onet", key)
            if aid in alias_keys:
                continue
            session.add(SkillAlias(canonical_id=canonical_id, source="onet", source_key=key, source_label=lbl))
            alias_keys.add(aid)
            inserted_aliases += 1

        await session.commit()
        print(f"Canonical entries: {len(canonical_by_key)}")
        print(f"Inserted aliases: {inserted_aliases}")


if __name__ == "__main__":
    asyncio.run(_run())
