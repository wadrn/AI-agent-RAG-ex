from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DEFAULT_LLM_MODEL = "claude-opus-5-6"
EMBEDDING_PROVIDERS = ("local", "api", "hash")
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def _raw(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    return int(_raw(name) or default)


def _float(name: str, default: float) -> float:
    return float(_raw(name) or default)


def _optional_float(name: str) -> float | None:
    raw = _raw(name)
    return float(raw) if raw else None


def _choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = _raw(name, default).lower()
    if value not in allowed:
        raise ValueError(f"{name} 只能是 {', '.join(allowed)}，当前是 {value!r}")
    return value


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    embeddings: str
    local_embedding_model: str
    embedding_cache_dir: Path
    embedding_api_base_url: str
    embedding_api_key: str
    embedding_api_model: str
    chunk_target_tokens: int
    chunk_max_tokens: int
    chunk_overlap: float
    chunk_min_section_tokens: int
    candidates_per_channel: int
    top_k: int
    refuse_min_similarity: float | None
    rerank: str
    rerank_candidates: int
    answer_mode: str
    llm_model: str
    llm_effort: str
    llm_max_tokens: int
    llm_timeout_s: float
    llm_refusal_fallback: bool | None
    history_turns: int

    @property
    def docs_dir(self) -> Path:
        return self.data_dir / "docs"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "index" / "rag.sqlite"

    @property
    def uses_llm(self) -> bool:
        if self.answer_mode == "llm":
            return True
        if self.answer_mode == "offline":
            return False
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(_raw("RAG_DATA_DIR") or ROOT / "data").expanduser().resolve()
        cache_dir = Path(_raw("EMBEDDING_CACHE_DIR") or data_dir / "models").expanduser().resolve()
        return cls(
            data_dir=data_dir,
            embeddings=_choice("EMBEDDINGS", "local", EMBEDDING_PROVIDERS),
            local_embedding_model=_raw("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
            embedding_cache_dir=cache_dir,
            embedding_api_base_url=_raw("EMBEDDING_API_BASE_URL").rstrip("/"),
            embedding_api_key=_raw("EMBEDDING_API_KEY"),
            embedding_api_model=_raw("EMBEDDING_API_MODEL"),
            chunk_target_tokens=_int("CHUNK_TARGET_TOKENS", 500),
            chunk_max_tokens=_int("CHUNK_MAX_TOKENS", 800),
            chunk_overlap=_float("CHUNK_OVERLAP", 0.15),
            chunk_min_section_tokens=_int("CHUNK_MIN_SECTION_TOKENS", 80),
            candidates_per_channel=_int("RETRIEVAL_CANDIDATES", 20),
            top_k=_int("RETRIEVAL_TOP_K", 5),
            refuse_min_similarity=_optional_float("REFUSE_MIN_SIMILARITY"),
            rerank=_choice("RERANK", "none", ("none", "llm")),
            rerank_candidates=_int("RERANK_CANDIDATES", 12),
            answer_mode=_choice("RAG_ANSWER_MODE", "auto", ("auto", "llm", "offline")),
            llm_model=_raw("LLM_MODEL", DEFAULT_LLM_MODEL),
            llm_effort=_choice("LLM_EFFORT", "", ("", "low", "medium", "high", "xhigh", "max")),
            llm_max_tokens=_int("LLM_MAX_TOKENS", 4096),
            llm_timeout_s=_float("LLM_TIMEOUT_S", 60.0),
            llm_refusal_fallback=_tristate("LLM_REFUSAL_FALLBACK"),
            history_turns=_int("HISTORY_TURNS", 6),
        )


def _tristate(name: str) -> bool | None:
    value = _raw(name).lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return None
