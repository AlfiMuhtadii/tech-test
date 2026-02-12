from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.services.onet_loader import load_onet_skills


async def _run(truncate: bool) -> None:
    async with AsyncSessionLocal() as session:
        count = await load_onet_skills(
            session,
            settings.onet_skills_path,
            settings.onet_technology_skills_path,
            settings.onet_additional_paths,
            truncate=truncate,
        )
        print(f"Loaded O*NET rows: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load O*NET skills into DB")
    parser.add_argument("--truncate", action="store_true", help="Truncate onet_skills before loading")
    args = parser.parse_args()
    asyncio.run(_run(truncate=args.truncate))


if __name__ == "__main__":
    main()
