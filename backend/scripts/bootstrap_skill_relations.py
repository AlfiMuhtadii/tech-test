from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

from sqlalchemy import delete, select

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.db.session import AsyncSessionLocal  # noqa: E402
from app.models.skill_ontology import SkillAlias, SkillCanonical, SkillRelation  # noqa: E402


_WORD_RE = re.compile(r"[a-z0-9\+\#\.\-]+")


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _tokens(text: str) -> set[str]:
    return set(_norm(text).split())


def _is_parent_child(parent_label: str, child_label: str) -> bool:
    parent_tokens = _tokens(parent_label)
    child_tokens = _tokens(child_label)
    if not parent_tokens or not child_tokens:
        return False
    if len(parent_tokens) >= len(child_tokens):
        return False
    # Parent tokens must be fully contained in child tokens.
    if not parent_tokens.issubset(child_tokens):
        return False
    # Require at least one non-trivial token in parent (avoid noise).
    if all(len(t) <= 2 for t in parent_tokens):
        return False
    return True


async def _run(replace: bool) -> None:
    async with AsyncSessionLocal() as session:
        if replace:
            await session.execute(delete(SkillRelation))
            await session.commit()

        canonical_rows = (
            await session.execute(select(SkillCanonical.id, SkillCanonical.canonical_label))
        ).all()
        canonical_labels = {int(cid): str(label or "") for cid, label in canonical_rows}

        alias_rows = (
            await session.execute(select(SkillAlias.canonical_id, SkillAlias.source_label, SkillAlias.source_key))
        ).all()
        labels_by_canonical: dict[int, set[str]] = {}
        for canonical_id, source_label, source_key in alias_rows:
            cid = int(canonical_id)
            labels_by_canonical.setdefault(cid, set())
            label = str(source_label or "").strip()
            key = str(source_key or "").strip()
            if label:
                labels_by_canonical[cid].add(label)
            if key:
                labels_by_canonical[cid].add(key)
        for cid, label in canonical_labels.items():
            if label:
                labels_by_canonical.setdefault(cid, set()).add(label)

        existing_rows = (
            await session.execute(
                select(
                    SkillRelation.parent_canonical_id,
                    SkillRelation.child_canonical_id,
                    SkillRelation.relation_type,
                )
            )
        ).all()
        existing = {
            (int(parent_id), int(child_id), str(rel or "narrower_than"))
            for parent_id, child_id, rel in existing_rows
        }

        canonical_ids = sorted(labels_by_canonical.keys())
        inserts = 0
        for i, parent_id in enumerate(canonical_ids):
            parent_labels = labels_by_canonical.get(parent_id, set())
            if not parent_labels:
                continue
            for child_id in canonical_ids:
                if parent_id == child_id:
                    continue
                child_labels = labels_by_canonical.get(child_id, set())
                if not child_labels:
                    continue
                match = False
                for pl in parent_labels:
                    for cl in child_labels:
                        if _is_parent_child(pl, cl):
                            match = True
                            break
                    if match:
                        break
                if not match:
                    continue
                key = (parent_id, child_id, "narrower_than")
                if key in existing:
                    continue
                session.add(
                    SkillRelation(
                        parent_canonical_id=parent_id,
                        child_canonical_id=child_id,
                        relation_type="narrower_than",
                    )
                )
                existing.add(key)
                inserts += 1
            if i % 500 == 0 and i > 0:
                await session.flush()

        await session.commit()
        print(f"Inserted skill_relations: {inserts}")
        print(f"Total canonicals scanned: {len(canonical_ids)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap skill_relations from canonical/alias labels")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete existing skill_relations before generating",
    )
    args = parser.parse_args()
    asyncio.run(_run(replace=args.replace))


if __name__ == "__main__":
    main()

