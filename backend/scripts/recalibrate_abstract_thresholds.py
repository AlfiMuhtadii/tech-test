from __future__ import annotations

import argparse
import asyncio
import json

from app.db.session import AsyncSessionLocal
from app.services.review_learning import calibrate_abstract_thresholds


async def _run(skill: str | None) -> dict:
    async with AsyncSessionLocal() as session:
        return await calibrate_abstract_thresholds(session=session, skill_key=skill)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recalibrate abstract-skill role score thresholds from human reviews")
    parser.add_argument("--skill", default=None, help="Optional skill key/label to calibrate (default: global)")
    args = parser.parse_args()
    result = asyncio.run(_run(skill=args.skill))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
