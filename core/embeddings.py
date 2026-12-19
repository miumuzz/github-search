"""OpenAI 兼容的 /embeddings 客户端（可选语义召回）。

没有配置 EMBEDDING_* 时完全不启用；配置后只用于查询-仓库的语义相似度，
向量缓存在 SQLite（按 model + 文本哈希），不重复计费。
"""
from __future__ import annotations

import hashlib
import json
import math
import urllib.error
import urllib.request
from urllib.parse import urlparse

from .cache import Cache
from .config import Config


class EmbeddingError(RuntimeError):
    pass


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("向量维度不一致")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingClient:
    def __init__(self, config: Config, cache: Cache | None = None):
        self.base_url = config.embedding_base_url.strip()
        self.api_key = config.embedding_api_key.strip()
        self.model = config.embedding_model.strip()
        self.timeout = config.embedding_timeout
        self.batch = max(1, config.embedding_batch)
        self.cache = cache

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def _endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        path = urlparse(base).path.rstrip("/")
        if path.endswith("/embeddings"):
            return base
        if path:
            return base + "/embeddings"
        return base + "/v1/embeddings"

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode("utf-8")).hexdigest()

    def _request(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts}
        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "github-search-local/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            raise EmbeddingError(f"embedding 接口返回 HTTP {error.code}：{detail}") from error
        except Exception as error:
            raise EmbeddingError(f"调用 embedding 接口失败：{error}") from error
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except ValueError as error:
            raise EmbeddingError("embedding 接口返回的不是 JSON") from error
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or len(items) != len(texts):
            raise EmbeddingError("embedding 接口返回的 data 数量不对")
        if all(isinstance(item, dict) and "index" in item for item in items):
            try:
                items = sorted(items, key=lambda item: int(item["index"]))
            except (TypeError, ValueError) as error:
                raise EmbeddingError("embedding 返回的 index 非法") from error
        vectors: list[list[float]] = []
        for item in items:
            vector = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(vector, list) or not vector:
                raise EmbeddingError("embedding 返回缺少向量")
            vectors.append([float(value) for value in vector])
        if len({len(vector) for vector in vectors}) != 1:
            raise EmbeddingError("embedding 返回的向量维度不一致")
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.configured:
            raise EmbeddingError("未配置 embedding（需要 EMBEDDING_BASE_URL / KEY / MODEL）")
        texts = [str(text) for text in texts]
        results: list[list[float] | None] = [None] * len(texts)
        pending: dict[str, dict] = {}
        for index, text in enumerate(texts):
            key = self._cache_key(text)
            cached = self.cache.get_embedding(key) if self.cache else None
            if cached:
                results[index] = cached
                continue
            entry = pending.setdefault(key, {"text": text, "indices": []})
            entry["indices"].append(index)

        items = list(pending.items())
        for start in range(0, len(items), self.batch):
            chunk = items[start : start + self.batch]
            vectors = self._request([entry["text"] for _, entry in chunk])
            for (key, entry), vector in zip(chunk, vectors):
                for index in entry["indices"]:
                    results[index] = vector
                if self.cache:
                    self.cache.set_embedding(key, self.model, vector)

        if any(result is None for result in results):
            raise EmbeddingError("embedding 结果不完整")
        return [result for result in results if result is not None]
