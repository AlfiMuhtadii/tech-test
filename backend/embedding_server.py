from __future__ import annotations

import asyncio
import os
import sys
import site
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


_HERE = os.path.dirname(os.path.abspath(__file__))
# Prevent local `backend/datasets` directory from shadowing HuggingFace `datasets` package.
# Keep this sanitized for the entire process, because SentenceTransformer imports `datasets`
# lazily during model initialization/runtime.
# 1) Put venv site-packages first.
for sp in reversed(site.getsitepackages()):
    if sp not in sys.path:
        sys.path.insert(0, sp)
# 2) Remove local project paths that can shadow `datasets`.
project_root = os.path.dirname(_HERE)
cleaned: list[str] = []
for p in sys.path:
    ap = os.path.abspath(p or ".")
    if ap == _HERE or ap == project_root:
        continue
    cleaned.append(p)
sys.path = cleaned
if "datasets" in sys.modules:
    del sys.modules["datasets"]

from sentence_transformers import SentenceTransformer


MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "64"))
MAX_WAIT_MS = int(os.getenv("MAX_WAIT_MS", "20"))
NORMALIZE = os.getenv("NORMALIZE_EMBEDDINGS", "true").lower() == "true"

app = FastAPI(title="Gap Architect Embedding Server", version="1.0.0")
model = SentenceTransformer(MODEL_NAME)


@dataclass
class BatchItem:
    texts: list[str]
    future: asyncio.Future


queue: asyncio.Queue[BatchItem] = asyncio.Queue()


class EmbReq(BaseModel):
    model: str
    input: list[str] | str


async def _batch_worker() -> None:
    loop = asyncio.get_running_loop()
    while True:
        first = await queue.get()
        items = [first]
        total = len(first.texts)

        start = loop.time()
        while total < MAX_BATCH_SIZE and (loop.time() - start) * 1000 < MAX_WAIT_MS:
            try:
                nxt = queue.get_nowait()
                items.append(nxt)
                total += len(nxt.texts)
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.001)

        flat: list[str] = []
        spans: list[tuple[int, int]] = []
        cursor = 0
        for item in items:
            n = len(item.texts)
            flat.extend(item.texts)
            spans.append((cursor, cursor + n))
            cursor += n

        try:
            vectors = await loop.run_in_executor(
                None,
                lambda: model.encode(flat, normalize_embeddings=NORMALIZE).tolist(),
            )
            for item, (s, e) in zip(items, spans):
                if not item.future.done():
                    item.future.set_result(vectors[s:e])
        except Exception as exc:  # noqa: BLE001
            for item in items:
                if not item.future.done():
                    item.future.set_exception(exc)
        finally:
            for _ in items:
                queue.task_done()


@app.on_event("startup")
async def _startup() -> None:
    asyncio.create_task(_batch_worker())


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"ok": True, "model": MODEL_NAME}


@app.post("/v1/embeddings")
async def embeddings(req: EmbReq) -> dict[str, Any]:
    texts = req.input if isinstance(req.input, list) else [req.input]
    texts = [str(t) for t in texts if str(t).strip()]
    if not texts:
        raise HTTPException(status_code=400, detail="input must not be empty")

    loop = asyncio.get_running_loop()
    future: asyncio.Future = loop.create_future()
    await queue.put(BatchItem(texts=texts, future=future))
    vectors: list[list[float]] = await future

    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": vec}
            for i, vec in enumerate(vectors)
        ],
        "model": req.model or MODEL_NAME,
    }
