from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import TypeVar

import anyio

from .config import Settings
from .embeddings import Embedder, create_embedder
from .llm import ClaudeLLM, LLMReranker, Usage
from .retrieval import Retriever
from .store import Index

logger = logging.getLogger(__name__)
T = TypeVar("T")

HINTS = {
    "embedder": "请检查 .env 里的 EMBEDDINGS 配置和网络；离线环境可以改用 EMBEDDINGS=hash。",
    "llm": "请检查 .env 里的 ANTHROPIC_AUTH_TOKEN（或 ANTHROPIC_API_KEY）、ANTHROPIC_BASE_URL 和 LLM_MODEL。",
}


@dataclass(frozen=True)
class Problem:
    source: str  # embedder | llm
    message: str

    def as_dict(self) -> dict:
        return {"source": self.source, "message": self.message}


@dataclass
class Deps:
    settings: Settings
    index: Index
    embedder: Embedder | None
    retriever: Retriever | None
    llm: ClaudeLLM | None
    problems: list[Problem] = field(default_factory=list)

    def usage(self) -> Usage:
        return self.llm.usage if self.llm else Usage()


async def build_deps(settings: Settings, index: Index) -> Deps:
    """Load the model client and the embedding model; a failure becomes a readable problem instead of a crash."""
    problems: list[Problem] = []

    llm = None
    if settings.uses_llm:
        llm = await _load("llm", ClaudeLLM.from_settings, settings, problems)

    embedder = await _load("embedder", create_embedder, settings, problems)
    reranker = LLMReranker(llm) if llm and settings.rerank == "llm" else None
    retriever = Retriever(index, embedder, settings, reranker) if embedder else None
    return Deps(settings, index, embedder, retriever, llm, problems)


async def _load(source: str, factory: Callable[[Settings], T], settings: Settings, problems: list[Problem]) -> T | None:
    try:
        return await anyio.to_thread.run_sync(partial(factory, settings))
    except Exception as exc:
        logger.error("%s failed to initialise", source, exc_info=exc)
        detail = str(exc) or exc.__class__.__name__
        problems.append(Problem(source, f"{detail[:300]}。{HINTS[source]}"))
        return None
