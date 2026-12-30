from __future__ import annotations

import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import Protocol, Sequence

import httpx
import numpy as np

from .config import QUERY_INSTRUCTION, Settings
from .text import estimate_tokens, tokenize


class EmbeddingError(Exception):
    """The embedding model could not be loaded or an embedding request failed."""


class Embedder(Protocol):
    name: str
    default_refuse_similarity: float
    tokens_embedded: int

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    """Zero-dependency stand-in: hashed word/bigram counts, so similarity tracks keyword overlap."""

    name = "hash-bigram-v1"
    default_refuse_similarity = 0.10

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.tokens_embedded = 0

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            self.tokens_embedded += estimate_tokens(text)
            for token, count in Counter(tokenize(text)).items():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                vectors[row, index] += (1.0 if digest[4] & 1 else -1.0) * (1.0 + math.log(count))
        return _normalized(vectors)


class LocalEmbedder:
    """A small ONNX model that runs on this machine; nothing leaves it."""

    default_refuse_similarity = 0.42

    def __init__(self, model_name: str, cache_dir: Path):
        try:
            from fastembed import TextEmbedding  # imported late so HF_ENDPOINT from .env is already set

            self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
            self.dim = int(self._model.embedding_size)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"本地 embedding 模型 {model_name} 加载失败（{exc.__class__.__name__}: {str(exc)[:160]}）。"
                "首次使用需要联网下载模型；国内网络请确认 .env 里设置了 HF_ENDPOINT 镜像，"
                "或改用 EMBEDDINGS=hash 离线运行。"
            ) from exc
        self.name = f"fastembed:{model_name}"
        self.tokens_embedded = 0
        self._instruct_queries = "bge" in model_name.lower() and "-zh" in model_name.lower()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self.tokens_embedded += sum(estimate_tokens(text) for text in texts)
        return _normalized(np.asarray(list(self._model.embed(list(texts), batch_size=32))))

    def embed_query(self, text: str) -> np.ndarray:
        self.tokens_embedded += estimate_tokens(text)
        if self._instruct_queries:
            text = QUERY_INSTRUCTION + text
        return _normalized(np.asarray(list(self._model.query_embed([text]))))[0]


class ApiEmbedder:
    """Any OpenAI-compatible /embeddings endpoint: base URL, key and model name come from .env."""

    default_refuse_similarity = 0.35

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 30.0):
        if not (base_url and model):
            raise EmbeddingError("EMBEDDINGS=api 需要在 .env 里设置 EMBEDDING_API_BASE_URL 和 EMBEDDING_API_MODEL")
        self.name = f"api:{base_url}|{model}"
        self.base_url, self.model = base_url, model
        self.tokens_embedded = 0
        self._dim: int | None = None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(timeout=timeout_s, headers=headers)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._request(["dimension"])
        return self._dim or 0

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        batches = [self._request(texts[i : i + 64]) for i in range(0, len(texts), 64)]
        return np.vstack(batches) if batches else np.zeros((0, self.dim), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._request([text])[0]

    def _request(self, texts: Sequence[str]) -> np.ndarray:
        self.tokens_embedded += sum(estimate_tokens(text) for text in texts)
        try:
            response = self._client.post(
                f"{self.base_url}/embeddings", json={"model": self.model, "input": list(texts)}
            )
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"请求 embedding 接口失败（{exc.__class__.__name__}），请检查 EMBEDDING_API_BASE_URL 和网络") from exc
        if response.status_code != 200:
            raise EmbeddingError(f"embedding 接口返回 HTTP {response.status_code}，请检查 EMBEDDING_API_KEY 和 EMBEDDING_API_MODEL")
        try:
            items = sorted(response.json()["data"], key=lambda item: item.get("index", 0))
            vectors = np.asarray([item["embedding"] for item in items], dtype=np.float32)
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError("embedding 接口返回的数据格式不符合预期") from exc
        if len(vectors) != len(texts):
            raise EmbeddingError("embedding 接口返回的向量数量与输入不一致")
        self._dim = vectors.shape[1]
        return _normalized(vectors)


def create_embedder(settings: Settings) -> Embedder:
    if settings.embeddings == "local":
        return LocalEmbedder(settings.local_embedding_model, settings.embedding_cache_dir)
    if settings.embeddings == "api":
        return ApiEmbedder(settings.embedding_api_base_url, settings.embedding_api_key, settings.embedding_api_model)
    return HashEmbedder()


def _normalized(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)
