from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import AsyncIterator, TypeVar
from urllib.parse import urlparse

import anthropic
from anthropic import AsyncAnthropic
from pydantic import BaseModel, ValidationError

from .config import Settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Only Anthropic's own API honours server-side refusal fallbacks; a gateway would reject the header.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
RETRYABLE = {"bad_request", "upstream", "interrupted"}


class LLMError(Exception):
    def __init__(self, code: str, message: str):
        self.code, self.message = code, message
        super().__init__(message)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, usage) -> None:
        self.input_tokens += usage.input_tokens or 0
        self.output_tokens += usage.output_tokens or 0

    def since(self, earlier: "Usage") -> dict[str, int]:
        """Tokens used since an earlier snapshot: the counter runs for the server's lifetime, a request is a slice of it."""
        return {
            "input_tokens": self.input_tokens - earlier.input_tokens,
            "output_tokens": self.output_tokens - earlier.output_tokens,
        }


@dataclass(frozen=True)
class StreamOutcome:
    stop_reason: str | None
    model: str | None


class SearchQuery(BaseModel):
    query: str


class RerankScores(BaseModel):
    scores: list[int]


def classify(exc: anthropic.APIError) -> LLMError:
    """Turn an SDK error into something a user can read and act on."""
    if isinstance(exc, anthropic.AuthenticationError):
        return LLMError("auth", "模型服务鉴权失败，请检查 .env 里的 ANTHROPIC_API_KEY 或 ANTHROPIC_AUTH_TOKEN")
    if isinstance(exc, anthropic.PermissionDeniedError):
        return LLMError("forbidden", "当前的模型凭据没有权限调用这个模型")
    if isinstance(exc, anthropic.NotFoundError):
        return LLMError("model", "模型不存在或当前接口不支持，请检查 .env 里的 LLM_MODEL")
    if isinstance(exc, anthropic.RateLimitError):
        return LLMError("rate_limit", "模型服务限流了，请稍后再试")
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMError("unreachable", "连接模型服务失败或超时，请检查网络和 .env 里的 ANTHROPIC_BASE_URL")
    if isinstance(exc, anthropic.BadRequestError):
        return LLMError("bad_request", "模型服务拒绝了请求，当前接口可能不支持某个参数")
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code == 200:  # an error event inside an open stream
            return LLMError("interrupted", "模型在输出途中中断了")
        return LLMError("upstream", f"模型服务返回了 HTTP {exc.status_code}")
    return LLMError("unknown", "模型调用失败")


def _sends_to_anthropic(client: AsyncAnthropic) -> bool:
    host = (urlparse(str(client.base_url)).hostname or "").lower()
    return host == "anthropic.com" or host.endswith(".anthropic.com")


class ClaudeLLM:
    """The one place that talks to the model, through the official Anthropic SDK."""

    def __init__(
        self,
        client: AsyncAnthropic,
        *,
        model: str,
        max_tokens: int,
        effort: str = "",
        refusal_fallback: bool = False,
    ):
        self.client, self.model, self.max_tokens, self.effort = client, model, max_tokens, effort
        self.refusal_fallback = refusal_fallback
        self.usage = Usage()

    @classmethod
    def from_settings(cls, settings: Settings) -> "ClaudeLLM":
        client = AsyncAnthropic(timeout=settings.llm_timeout_s, max_retries=1)
        refusal_fallback = (
            _sends_to_anthropic(client)
            if settings.llm_refusal_fallback is None
            else settings.llm_refusal_fallback
        )
        return cls(
            client,
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            effort=settings.llm_effort,
            refusal_fallback=refusal_fallback,
        )

    async def stream(self, system: str, messages: list[dict]) -> AsyncIterator[tuple[str, object]]:
        """Yield ("delta", text) as the answer arrives, then ("done", StreamOutcome)."""
        request = {"model": self.model, "max_tokens": self.max_tokens, "system": system, "messages": messages}
        if self.effort:
            request["output_config"] = {"effort": self.effort}
        try:
            if self.refusal_fallback:
                manager = self.client.beta.messages.stream(
                    **request, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                manager = self.client.messages.stream(**request)
            async with manager as stream:
                async for text in stream.text_stream:
                    if text:
                        yield ("delta", text)
                final = await stream.get_final_message()
        except anthropic.APIError as exc:
            logger.warning("model stream failed: %s: %s", type(exc).__name__, exc)
            raise classify(exc) from exc
        self.usage.add(final.usage)
        yield ("done", StreamOutcome(final.stop_reason, final.model))

    async def structured(self, output_type: type[T], system: str, user: str) -> T | None:
        """Ask for JSON matching `output_type`. One retry in plain-prompt mode if schema mode is not available."""
        messages = [{"role": "user", "content": user}]
        for schema_mode in (True, False):
            try:
                if schema_mode:
                    response = await self.client.messages.parse(
                        model=self.model,
                        max_tokens=self.max_tokens,
                        system=system,
                        messages=messages,
                        output_format=output_type,
                    )
                    parsed = response.parsed_output
                else:
                    response = await self.client.messages.create(
                        model=self.model,
                        max_tokens=self.max_tokens,
                        system=f"{system}\n只输出一个 JSON 对象，不要输出解释或代码块标记。",
                        messages=messages,
                    )
                    parsed = output_type.model_validate_json(_json_object(_text(response)))
                if response.stop_reason != "end_turn":
                    raise ValueError(f"stop_reason={response.stop_reason}")
            except (ValidationError, ValueError) as exc:
                logger.warning("structured output rejected (%s mode): %s", "schema" if schema_mode else "prompt", exc)
                continue
            except anthropic.APIError as exc:
                error = classify(exc)
                logger.warning("structured call failed: %s", error.message)
                if error.code not in RETRYABLE:
                    return None
                continue
            self.usage.add(response.usage)
            return parsed
        return None


class LLMReranker:
    """Scores each candidate passage 0-3 for how useful it is for answering the question."""

    SYSTEM = (
        "你是检索结果重排器。给定用户的问题和若干编号的候选片段，逐个判断该片段对回答问题的有用程度：\n"
        "3 = 直接包含回答所需的信息；2 = 提供相关背景；1 = 话题相关但基本无用；0 = 无关。"
    )

    def __init__(self, llm: ClaudeLLM):
        self.llm = llm

    async def score(self, query: str, passages: list[str]) -> list[float] | None:
        listing = "\n\n".join(f"[{n}] {passage}" for n, passage in enumerate(passages, start=1))
        result = await self.llm.structured(
            RerankScores, self.SYSTEM, f"问题：{query}\n\n候选片段：\n{listing}\n\n按编号顺序给出每个片段的分数。"
        )
        if result is None or len(result.scores) != len(passages):
            return None
        return [float(min(3, max(0, score))) for score in result.scores]


async def rewrite_query(llm: ClaudeLLM, history: list[dict], question: str) -> str | None:
    """Turn a follow-up that depends on earlier turns into a standalone search query."""
    transcript = "\n".join(
        f"{'用户' if turn['role'] == 'user' else '助手'}：{turn['content'][:500]}" for turn in history[-4:]
    )
    result = await llm.structured(
        SearchQuery,
        "你把用户的追问改写成一个脱离对话历史也能独立理解的检索查询。保留追问里的关键名词、型号和数字；不要回答问题。",
        f"最近的对话：\n{transcript}\n\n用户的追问：{question}\n\n" + '输出 {"query": "检索查询"}。',
    )
    if result is None or not result.query.strip():
        return None
    return result.query.strip()[:300]


def _text(response) -> str:
    return "".join(block.text for block in response.content if block.type == "text")


def _json_object(text: str) -> str:
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    return stripped[stripped.find("{") : stripped.rfind("}") + 1] if "{" in stripped and "}" in stripped else ""
