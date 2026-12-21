"""Alibaba Cloud text embeddings for the product-manual index."""
from __future__ import annotations

import math
from os import getenv
import re
from urllib.parse import urlsplit

import httpx


QWEN_FLASH = "qwen3.7-text-embedding-flash"


class DashScopeManualEmbedding:
    dimension = 1024
    index_tag = "qwen37-flash-1024"

    def __init__(self, base_url: str, api_key: str):
        url = urlsplit(base_url.strip().rstrip("/"))
        host = url.hostname or ""
        official_host = host in {"maas.qianwenaiapi.com", "maas.qwencloudapi.com"} or re.fullmatch(
            r"[a-z0-9-]+\.[a-z0-9-]+\.maas\.aliyuncs\.com", host)
        if (url.scheme != "https" or url.netloc != url.hostname
                or not official_host
                or url.path != "/compatible-mode/v1" or url.query or url.fragment):
            raise ValueError("DASHSCOPE_BASE_URL must be an official Qwen URL ending in /compatible-mode/v1")
        if not api_key.strip():
            raise ValueError("DASHSCOPE_API_KEY is required for Qwen manual embeddings")
        self.endpoint = f"{url.geturl()}/embeddings"
        self._api_key = api_key.strip()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        with httpx.Client(timeout=30.0, headers={"Authorization": f"Bearer {self._api_key}"}) as client:
            for start in range(0, len(texts), 20):
                batch = texts[start:start + 20]
                try:
                    response = client.post(self.endpoint, json={
                        "model": QWEN_FLASH, "input": batch,
                        "dimensions": self.dimension, "encoding_format": "float",
                    })
                    response.raise_for_status()
                except httpx.HTTPStatusError as error:
                    raise RuntimeError(f"Qwen embedding API returned HTTP {error.response.status_code}") from None
                except httpx.RequestError as error:
                    raise RuntimeError(f"Qwen embedding request failed: {type(error).__name__}") from None

                try:
                    rows = sorted(response.json()["data"], key=lambda row: row["index"])
                    batch_vectors = [row["embedding"] for row in rows]
                    valid = ([row["index"] for row in rows] == list(range(len(batch)))
                             and all(isinstance(v, list) and len(v) == self.dimension
                                     and all(type(x) in (int, float) and math.isfinite(x) for x in v)
                                     and any(v) for v in batch_vectors))
                except (KeyError, TypeError, ValueError):
                    valid = False
                if not valid:
                    raise RuntimeError("Qwen embedding API returned invalid vectors")
                vectors.extend(batch_vectors)
        return vectors


def manual_embedding_from_env() -> DashScopeManualEmbedding | None:
    model = getenv("RETAIL_MANUAL_EMBEDDING_MODEL", "minilm").strip().lower()
    if model == "minilm":
        return None
    if model != QWEN_FLASH:
        raise ValueError(f"RETAIL_MANUAL_EMBEDDING_MODEL must be minilm or {QWEN_FLASH}")
    return DashScopeManualEmbedding(getenv("DASHSCOPE_BASE_URL", ""), getenv("DASHSCOPE_API_KEY", ""))
