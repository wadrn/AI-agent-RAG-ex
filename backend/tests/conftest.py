"""Shared helpers: settings isolated from the environment, a tiny corpus, and a fake model API."""

import dataclasses
import json
from pathlib import Path

import httpx2
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

from app.deps import Deps
from app.embeddings import HashEmbedder
from app.ingest import ingest_directory
from app.llm import ClaudeLLM
from app.retrieval import Retriever
from app.store import Index

DOCS = {
    "earbuds.md": "# 星岚耳机 X3\n\n## 续航\n\n单次续航 8 小时，型号 XN-X3。\n\n## 防水\n\n防护等级 IPX5。\n",
    "refund.md": "# 退款政策\n\n## 时限\n\n一般商品 30 天内可退，生鲜食品 48 小时内可退。\n",
    "notes.txt": "值班按小组轮值，每人一周。\n\n发布窗口是周二和周四。\n",
}


def make_settings(tmp_path: Path, **overrides):
    """Settings that never touch the real data directory, the real model or ambient credentials."""
    base = dataclasses.replace(
        _base_settings(),
        data_dir=tmp_path / "data",
        embeddings="hash",
        embedding_cache_dir=tmp_path / "models",
        embedding_api_base_url="",
        embedding_api_key="",
        embedding_api_model="",
        answer_mode="offline",
    )
    return dataclasses.replace(base, **overrides)


def _base_settings():
    from app.config import Settings

    return Settings.from_env()


def write_docs(docs_dir: Path, docs: dict[str, str] | None = None) -> None:
    for name, content in (docs or DOCS).items():
        docs_dir.joinpath(name).parent.mkdir(parents=True, exist_ok=True)
        docs_dir.joinpath(name).write_text(content, encoding="utf-8")


def built_deps(settings, index: Index, embedder=None, llm=None) -> Deps:
    embedder = embedder or HashEmbedder()
    return Deps(settings, index, embedder, Retriever(index, embedder, settings), llm)


def corpus(tmp_path: Path, **overrides) -> tuple[object, Index, object]:
    """Ingests DOCS with the hash embedder and returns (settings, index, deps)."""
    settings = make_settings(tmp_path, **overrides)
    write_docs(settings.docs_dir)
    index = Index(settings.index_path)
    ingest_directory(index, HashEmbedder(), settings, settings.docs_dir)
    return settings, index, built_deps(settings, index)


class FakeAPI:
    """Serves canned Messages API responses and records every request that reaches it."""

    def __init__(self, respond=None):
        self.requests: list[httpx2.Request] = []
        self._respond = respond
        self.client = AsyncAnthropic(
            api_key="test-key-not-real",
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(self.handle)),
        )

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        request.read()
        self.requests.append(request)
        response = self._respond(request) if self._respond else stream_response(["好的。"])
        return response

    def bodies(self) -> list[dict]:
        return [json.loads(request.content) for request in self.requests]

    def llm(self, **options) -> ClaudeLLM:
        return ClaudeLLM(self.client, model="test-model", max_tokens=1024, **options)


def stream_response(pieces: list[str], stop_reason: str = "end_turn") -> httpx2.Response:
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "test-model",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ]
    events += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": piece}} for piece in pieces]
    events += [
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": 7}},
        {"type": "message_stop"},
    ]
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def json_response(text: str, status: int = 200) -> httpx2.Response:
    payload = {
        "id": "msg_2",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }
    return httpx2.Response(status, headers={"content-type": "application/json"}, json=payload)


def error_response(status: int, error_type: str) -> httpx2.Response:
    return httpx2.Response(
        status,
        headers={"content-type": "application/json", "request-id": "req_1"},
        json={"type": "error", "error": {"type": error_type, "message": "simulated failure"}},
    )


def stream_cut_short(text: str) -> httpx2.Response:
    """A stream that sends some text and then fails with an error event."""
    events = [
        {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "test-model",
            "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    ]
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
