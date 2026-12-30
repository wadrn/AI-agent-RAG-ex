from __future__ import annotations

import json
from typing import AsyncIterator, Literal

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .chat import answer_stream
from .deps import Deps
from .store import IndexEmpty, IndexMismatch

router = APIRouter(prefix="/api")

MAX_QUESTION_CHARS = 2000
MAX_TURN_CHARS = 8000


class Turn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_TURN_CHARS)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=40)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("问题不能为空")
        return value


def _deps(request: Request) -> Deps:
    return request.app.state.deps


def _problem(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


@router.get("/health")
def health(request: Request) -> dict:
    deps = _deps(request)
    documents, chunks = deps.index.counts()
    return {
        "answer_mode": "llm" if deps.llm else "offline",
        "configured_for_llm": deps.settings.uses_llm,
        "model": deps.llm.model if deps.llm else None,
        "embedder": deps.embedder.name if deps.embedder else None,
        "documents": documents,
        "chunks": chunks,
        "ready": deps.retriever is not None and chunks > 0,
        "problems": [problem.as_dict() for problem in deps.problems],
        "next_step": _next_step(deps, chunks),
    }


def _next_step(deps: Deps, chunks: int) -> str | None:
    if deps.problems:
        return None
    if chunks == 0:
        return "知识库是空的：把文档放进 data/docs 后运行 make ingest"
    if not deps.settings.uses_llm:
        return "离线模式：在 .env 里配置模型后重启，回答才会由模型生成"
    return None


@router.post("/chat")
async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
    deps = _deps(request)
    if deps.retriever is None:
        raise _problem(503, "not_ready", "检索服务没有就绪，请查看 /api/health 里的 problems。")
    try:
        await anyio.to_thread.run_sync(deps.retriever.snapshot)
    except IndexMismatch as exc:
        raise _problem(409, "index_mismatch", f"{exc}。") from exc
    except IndexEmpty as exc:
        raise _problem(409, "index_empty", f"{exc}。") from exc

    history = [{"role": turn.role, "content": turn.content} for turn in body.history]
    return StreamingResponse(
        _ndjson(answer_stream(body.question, history, deps)),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _ndjson(events: AsyncIterator[dict]) -> AsyncIterator[bytes]:
    async for item in events:
        yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")


@router.get("/documents")
def documents(request: Request) -> list[dict]:
    return [
        {
            "doc_id": row.doc_id,
            "title": row.title,
            "rel_path": row.rel_path,
            "kind": row.kind,
            "page_count": row.page_count,
            "chunk_count": row.chunk_count,
        }
        for row in _deps(request).index.documents()
    ]


@router.get("/documents/{doc_id}/pages/{ordinal}")
def page(doc_id: str, ordinal: int, request: Request) -> dict:
    index = _deps(request).index
    text, document = index.page_text(doc_id, ordinal), index.document(doc_id)
    if text is None or document is None:
        raise _problem(404, "not_found", "没有找到这个页面。")
    return {"doc_id": doc_id, "title": document.title, "page_count": document.page_count, "ordinal": ordinal, "text": text}


@router.get("/chunks/{chunk_id}")
def chunk(chunk_id: int, request: Request) -> dict:
    row = _deps(request).index.chunk(chunk_id)
    if row is None:
        raise _problem(404, "not_found", "这条引用指向的片段已经不存在，可能需要重新运行 make ingest。")
    return {
        "chunk_id": row.chunk_id,
        "doc_id": row.doc_id,
        "title": row.doc_title,
        "page": row.page_no,
        "page_ordinal": row.page_ordinal,
        "section": list(row.section),
        "start": row.start,
        "end": row.end,
        "text": row.text,
    }
