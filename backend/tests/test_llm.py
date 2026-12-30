import asyncio

import httpx2
import pytest

from app.llm import FALLBACK_BETA, LLMError, LLMReranker, RerankScores, SearchQuery, rewrite_query

from conftest import FakeAPI, error_response, json_response, stream_response


def collect(stream):
    return asyncio.run(_drain(stream))


async def _drain(stream):
    return [item async for item in stream]


def answer(api, **options):
    return collect(api.llm(**options).stream("system", [{"role": "user", "content": "问题"}]))


def test_stream_yields_text_as_it_arrives_then_the_outcome():
    api = FakeAPI(lambda request: stream_response(["防护等级是 ", "IPX5", "。"]))

    result = answer(api)

    assert [payload for kind, payload in result if kind == "delta"] == ["防护等级是 ", "IPX5", "。"]
    kind, outcome = result[-1]
    assert kind == "done" and outcome.stop_reason == "end_turn" and outcome.model == "test-model"


def test_request_carries_model_system_messages_and_optional_effort():
    api = FakeAPI()

    answer(api, effort="low")

    request = api.requests[0]
    body = api.bodies()[0]
    assert request.headers["anthropic-version"] and "anthropic-beta" not in request.headers
    assert body["model"] == "test-model" and body["system"] == "system" and body["max_tokens"] == 1024
    assert body["output_config"] == {"effort": "low"} and "temperature" not in body
    assert body["messages"] == [{"role": "user", "content": "问题"}]


def test_server_side_refusal_fallback_is_sent_only_when_enabled():
    plain, fallback = FakeAPI(), FakeAPI()

    answer(plain)
    answer(fallback, refusal_fallback=True)

    assert "fallbacks" not in plain.bodies()[0]
    assert fallback.requests[0].headers["anthropic-beta"] == FALLBACK_BETA
    assert fallback.bodies()[0]["fallbacks"] == "default"


@pytest.mark.parametrize(
    "status, error_type, code",
    [
        (401, "authentication_error", "auth"),
        (403, "permission_error", "forbidden"),
        (404, "not_found_error", "model"),
        (429, "rate_limit_error", "rate_limit"),
        (529, "overloaded_error", "upstream"),
        (400, "invalid_request_error", "bad_request"),
    ],
)
def test_api_errors_become_readable_llm_errors_without_leaking_upstream_text(status, error_type, code):
    api = FakeAPI(lambda request: error_response(status, error_type))

    with pytest.raises(LLMError) as info:
        answer(api)

    assert info.value.code == code and "simulated failure" not in info.value.message


def test_a_network_failure_becomes_unreachable():
    def disconnect(request):
        raise httpx2.ConnectError("connection refused", request=request)

    with pytest.raises(LLMError) as info:
        answer(FakeAPI(disconnect))

    assert info.value.code == "unreachable"


def test_structured_output_uses_schema_mode_first():
    api = FakeAPI(lambda request: json_response('{"query": "耳机防护等级"}'))

    result = asyncio.run(api.llm().structured(SearchQuery, "system", "user"))

    assert result == SearchQuery(query="耳机防护等级")
    assert api.bodies()[0]["output_config"]["format"]["type"] == "json_schema"


def test_structured_output_falls_back_to_a_plain_prompt_when_the_api_rejects_schemas():
    def respond(request):
        return error_response(400, "invalid_request_error") if b"output_config" in request.content else json_response('```json\n{"scores": [3, 0]}\n```')

    api = FakeAPI(respond)

    result = asyncio.run(api.llm().structured(RerankScores, "system", "user"))

    assert result == RerankScores(scores=[3, 0]) and len(api.requests) == 2
    assert "只输出一个 JSON 对象" in api.bodies()[1]["system"]


def test_structured_output_gives_up_after_invalid_output():
    api = FakeAPI(lambda request: json_response("这不是 JSON"))

    assert asyncio.run(api.llm().structured(SearchQuery, "system", "user")) is None
    assert len(api.requests) == 2


def test_structured_output_does_not_retry_when_credentials_are_wrong():
    api = FakeAPI(lambda request: error_response(401, "authentication_error"))

    assert asyncio.run(api.llm().structured(SearchQuery, "system", "user")) is None
    assert len(api.requests) == 1


def test_reranker_returns_clamped_scores_in_order_or_nothing():
    api = FakeAPI(lambda request: json_response('{"scores": [0, 3, 9, -1]}'))
    assert asyncio.run(LLMReranker(api.llm()).score("q", ["a", "b", "c", "d"])) == [0.0, 3.0, 3.0, 0.0]

    api = FakeAPI(lambda request: json_response('{"scores": [1]}'))
    assert asyncio.run(LLMReranker(api.llm()).score("q", ["a", "b"])) is None


def test_rewrite_turns_a_follow_up_into_a_standalone_query():
    api = FakeAPI(lambda request: json_response('{"query": " 星岚 X3 的防护等级 "}'))
    history = [{"role": "user", "content": "星岚 X3 耳机怎么样"}, {"role": "assistant", "content": "续航 8 小时。"}]

    assert asyncio.run(rewrite_query(api.llm(), history, "那它防水吗")) == "星岚 X3 的防护等级"
    assert "那它防水吗" in api.bodies()[0]["messages"][0]["content"]
