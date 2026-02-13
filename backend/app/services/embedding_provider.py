from __future__ import annotations

from typing import Protocol
import hashlib
import json
import time
import contextvars
import re

import httpx

from app.core.config import settings

try:
    from redis.asyncio import Redis  # type: ignore
except Exception:  # noqa: BLE001
    Redis = None  # type: ignore


class EmbeddingProvider(Protocol):
    name: str
    model: str

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


# L1 in-process cache (per text)
_EMBEDDING_TEXT_CACHE: dict[str, tuple[float, list[float]]] = {}

# Lazy L2 redis client
_REDIS_CLIENT: "Redis | None" = None
_REDIS_INIT_DONE = False


_EMBEDDING_DIAG: contextvars.ContextVar[dict[str, object]] = contextvars.ContextVar(
    "embedding_diag", default={}
)


def reset_embedding_diagnostics() -> None:
    _EMBEDDING_DIAG.set(
        {
            "embedding_http_calls": 0,
            "embedding_cache_hit": False,
            "embedding_cache_miss": False,
            "embedding_http_ms": 0.0,
            "embed_batch_size": 0,
            "embedding_local_hits": 0,
            "embedding_l2_hits": 0,
            "embedding_miss_count": 0,
        }
    )


def _embedding_diag_update(**kwargs: object) -> None:
    current = dict(_EMBEDDING_DIAG.get({}))
    current.update(kwargs)
    _EMBEDDING_DIAG.set(current)


def get_embedding_diagnostics() -> dict[str, object]:
    return dict(_EMBEDDING_DIAG.get({}))


def _normalize_text_for_cache(text: str) -> str:
    low = str(text or "").lower().strip()
    # Normalize whitespace and punctuation noise so tiny surface differences reuse vectors.
    low = re.sub(r"\s+", " ", low)
    return low


def _text_cache_key(model: str, text: str) -> str:
    payload = json.dumps({"model": model, "text": text}, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _local_cache_get(key: str) -> list[float] | None:
    item = _EMBEDDING_TEXT_CACHE.get(key)
    if not item:
        return None
    expires_at, vec = item
    if time.time() >= expires_at:
        _EMBEDDING_TEXT_CACHE.pop(key, None)
        return None
    return list(vec)


def _local_cache_put(key: str, vec: list[float]) -> None:
    ttl = max(1, int(settings.embedding_cache_ttl_seconds))
    max_items = max(1, int(settings.embedding_cache_max_items))
    _EMBEDDING_TEXT_CACHE[key] = (time.time() + ttl, list(vec))
    if len(_EMBEDDING_TEXT_CACHE) <= max_items:
        return
    overflow = len(_EMBEDDING_TEXT_CACHE) - max_items
    for old_key, _ in sorted(_EMBEDDING_TEXT_CACHE.items(), key=lambda kv: kv[1][0])[:overflow]:
        _EMBEDDING_TEXT_CACHE.pop(old_key, None)


async def _get_redis_client() -> "Redis | None":
    global _REDIS_CLIENT, _REDIS_INIT_DONE
    if _REDIS_INIT_DONE:
        return _REDIS_CLIENT
    _REDIS_INIT_DONE = True
    if not settings.embedding_l2_redis_enabled or not settings.embedding_redis_url or Redis is None:
        _REDIS_CLIENT = None
        return None
    try:
        _REDIS_CLIENT = Redis.from_url(settings.embedding_redis_url, decode_responses=True)
    except Exception:  # noqa: BLE001
        _REDIS_CLIENT = None
    return _REDIS_CLIENT


def _l2_key(key: str) -> str:
    prefix = str(settings.embedding_l2_cache_prefix or "emb").strip() or "emb"
    return f"{prefix}:{key}"


async def _l2_get_many(keys: list[str]) -> dict[str, list[float]]:
    client = await _get_redis_client()
    if client is None or not keys:
        return {}
    redis_keys = [_l2_key(k) for k in keys]
    try:
        vals = await client.mget(redis_keys)
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, list[float]] = {}
    for raw_key, raw_val in zip(keys, vals):
        if not raw_val:
            continue
        try:
            arr = json.loads(raw_val)
            if isinstance(arr, list) and arr:
                out[raw_key] = [float(x) for x in arr]
        except Exception:  # noqa: BLE001
            continue
    return out


async def _l2_set_many(items: dict[str, list[float]]) -> None:
    client = await _get_redis_client()
    if client is None or not items:
        return
    ttl = max(1, int(settings.embedding_cache_ttl_seconds))
    try:
        pipe = client.pipeline(transaction=False)
        for key, vec in items.items():
            pipe.setex(_l2_key(key), ttl, json.dumps(vec, separators=(",", ":")))
        await pipe.execute()
    except Exception:  # noqa: BLE001
        return


class OpenAIEmbeddingProvider:
    name = "openai_compatible"

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for openai embedding provider")

        original = [str(t) for t in texts]
        normalized = [_normalize_text_for_cache(t) for t in original]
        vectors: list[list[float] | None] = [None] * len(original)
        keys = [_text_cache_key(self.model, t) for t in normalized]

        local_hits = 0
        l2_hits = 0

        missing_indices: list[int] = []
        missing_keys: list[str] = []
        for i, key in enumerate(keys):
            cached_vec = _local_cache_get(key)
            if cached_vec is not None:
                vectors[i] = cached_vec
                local_hits += 1
            else:
                missing_indices.append(i)
                missing_keys.append(key)

        if missing_indices:
            l2_map = await _l2_get_many(missing_keys)
            if l2_map:
                still_missing_idx: list[int] = []
                still_missing_keys: list[str] = []
                for i, key in zip(missing_indices, missing_keys):
                    vec = l2_map.get(key)
                    if vec is None:
                        still_missing_idx.append(i)
                        still_missing_keys.append(key)
                        continue
                    vectors[i] = vec
                    _local_cache_put(key, vec)
                    l2_hits += 1
                missing_indices = still_missing_idx
                missing_keys = still_missing_keys

        if missing_indices:
            miss_texts = [original[i] for i in missing_indices]
            url = f"{self.base_url}/v1/embeddings"
            headers = {"Authorization": f"Bearer {self.api_key}"}
            payload = {
                "model": self.model,
                "input": miss_texts,
            }
            timeout = httpx.Timeout(settings.llm_timeout_seconds)
            t_http = time.perf_counter()
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            http_ms = (time.perf_counter() - t_http) * 1000

            if not isinstance(data, dict) or "data" not in data:
                raise ValueError("Embedding response missing data")
            embeddings_data = data.get("data")
            if not isinstance(embeddings_data, list) or not embeddings_data:
                raise ValueError("Embedding response data empty")
            if len(embeddings_data) != len(miss_texts):
                raise ValueError(f"Expected {len(miss_texts)} embeddings, got {len(embeddings_data)}")

            l2_put: dict[str, list[float]] = {}
            for i, item in zip(missing_indices, embeddings_data):
                if not isinstance(item, dict) or "embedding" not in item:
                    raise ValueError("Embedding item missing 'embedding'")
                vec = [float(x) for x in item["embedding"]]
                vectors[i] = vec
                k = keys[i]
                _local_cache_put(k, vec)
                l2_put[k] = vec

            await _l2_set_many(l2_put)

            diag_now = get_embedding_diagnostics()
            _embedding_diag_update(
                embedding_http_calls=int(diag_now.get("embedding_http_calls", 0)) + 1,
                embedding_cache_miss=True,
                embedding_http_ms=round(float(diag_now.get("embedding_http_ms", 0.0)) + http_ms, 2),
                embed_batch_size=len(miss_texts),
            )

        final_vectors: list[list[float]] = []
        for vec in vectors:
            if vec is None:
                raise ValueError("Embedding vector missing after cache/fetch resolution")
            final_vectors.append(vec)

        _embedding_diag_update(
            embedding_cache_hit=(len(missing_indices) == 0),
            embedding_local_hits=local_hits,
            embedding_l2_hits=l2_hits,
            embedding_miss_count=max(0, len(original) - local_hits - l2_hits),
            embed_batch_size=int(get_embedding_diagnostics().get("embed_batch_size", 0) or 0),
        )
        return final_vectors


def get_embedding_provider() -> EmbeddingProvider | None:
    provider = settings.embedding_provider.lower()
    if provider in {"openai", "compatible", "openai_compatible"}:
        return OpenAIEmbeddingProvider(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
        )
    return None


reset_embedding_diagnostics()
