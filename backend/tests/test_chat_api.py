import asyncio
import json
import re

from fastapi.testclient import TestClient

from app.chat import context_message, extractive_answer
from app.deps import Problem
from app.embeddings import HashEmbedder
from app.ingest import ingest_directory
from app.main import create_app
from app.store import Index
from app.text import tokenize

from conftest import (
    FakeAPI,
    built_deps,
    corpus,
    error_response,
    json_response,
    make_settings,
    stream_cut_short,
    stream_response,
    write_docs,
)

QUESTION = "耳机的防护等级是多少"


def client_for(tmp_path, llm=None, **overrides):
    settings, index, _ = corpus(tmp_path, **overrides)
    app = create_app(settings)
    app.state.deps = built_deps(settings, index, llm=llm)
    return TestClient(app), index, app.state.deps


def ask(client, question=QUESTION, **payload):
    response = client.post("/api/chat", json={"question": question, **payload})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def answer_text(events):
    return "".join(event["text"] for event in events if event["type"] == "delta")


def first(events, kind):
    return next(event for event in events if event["type"] == kind)


def kinds(events):
    return [event["type"] for event in events]


# --------------------------------------------------------------------------- offline


def test_offline_chat_streams_status_sources_answer_and_done(tmp_path):
    client, _, _ = client_for(tmp_path)

    events = ask(client)

    assert kinds(events) == ["status", "sources", "delta", "done"]
    sources = first(events, "sources")["items"]
    assert sources[0]["title"] == "星岚耳机 X3" and sources[0]["section"] == ["星岚耳机 X3", "续航"]
    assert "IPX5" in answer_text(events) and "[[1]]" in answer_text(events)
    done = events[-1]
    assert done["mode"] == "offline" and done["cited"] == [1] and done["invalid_citations"] == []
    assert done["first_token_ms"] is not None and done["latency_ms"] >= done["first_token_ms"]


def test_every_source_traces_back_to_the_exact_text_on_its_page(tmp_path):
    client, _, _ = client_for(tmp_path)

    for question in (QUESTION, "生鲜食品多久能退", "发布窗口是哪几天"):
        sources = first(ask(client, question), "sources")["items"]
        assert 1 <= len(sources) <= 5
        for source in sources:
            page = client.get(f"/api/documents/{source['doc_id']}/pages/{source['page_ordinal']}").json()
            chunk = client.get(f"/api/chunks/{source['chunk_id']}").json()
            assert page["text"][source["start"] : source["end"]] == chunk["text"]
            assert (chunk["start"], chunk["page_ordinal"], chunk["title"]) == (source["start"], source["page_ordinal"], source["title"])
            flat = re.sub(r"\s+", " ", chunk["text"]).strip()
            assert flat.startswith(source["snippet"].rstrip("…"))


def test_an_off_topic_question_is_refused_with_the_nearest_chunks(tmp_path):
    client, _, _ = client_for(tmp_path)

    events = ask(client, "帮我写一首关于秋天的诗")

    assert kinds(events) == ["status", "refuse"]
    assert "没有找到" in events[1]["message"] and events[1]["nearest"] == []


def test_an_empty_index_is_reported_before_the_stream_starts(tmp_path):
    settings = make_settings(tmp_path)
    write_docs(settings.docs_dir)
    app = create_app(settings)
    app.state.deps = built_deps(settings, Index(settings.index_path))
    client = TestClient(app)

    health = client.get("/api/health").json()
    refused = client.post("/api/chat", json={"question": "任意问题"})

    assert health["ready"] is False and "make ingest" in health["next_step"]
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "index_empty"


def test_an_index_built_with_another_embedder_is_reported(tmp_path):
    client, index, _ = client_for(tmp_path)
    index.set_meta({"embedder_name": "fastembed:other", "generation": "99"})

    response = client.post("/api/chat", json={"question": QUESTION})

    assert response.status_code == 409 and response.json()["detail"]["code"] == "index_mismatch"


def test_malformed_requests_are_rejected_with_422(tmp_path):
    client, _, _ = client_for(tmp_path)

    assert client.post("/api/chat", json={"question": "   "}).status_code == 422
    assert client.post("/api/chat", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/api/chat", json={"question": "有效", "history": [{"role": "user", "content": "x"}] * 41}).status_code == 422
    assert client.post("/api/chat", json={"question": "有效", "history": [{"role": "system", "content": "x"}]}).status_code == 422


def test_document_endpoints_list_pages_and_report_missing_resources(tmp_path):
    client, _, _ = client_for(tmp_path)

    documents = client.get("/api/documents").json()
    first_doc = documents[0]
    page = client.get(f"/api/documents/{first_doc['doc_id']}/pages/0").json()

    assert [document["rel_path"] for document in documents] == ["earbuds.md", "notes.txt", "refund.md"]
    assert page["title"] == first_doc["title"] and page["text"].startswith("# 星岚耳机 X3")
    assert client.get("/api/documents/missing/pages/0").status_code == 404
    assert client.get(f"/api/documents/{first_doc['doc_id']}/pages/7").status_code == 404
    assert client.get("/api/chunks/999999").status_code == 404


def test_health_reports_offline_mode_and_the_embedding_model(tmp_path):
    client, _, _ = client_for(tmp_path)

    health = client.get("/api/health").json()

    assert health["answer_mode"] == "offline" and health["ready"] is True
    assert health["embedder"] == "hash-bigram-v1" and health["documents"] == 3 and health["chunks"] > 0
    assert health["problems"] == [] and "离线模式" in health["next_step"]


# --------------------------------------------------------------------------- with a model


def test_model_output_is_streamed_with_canonical_validated_citations(tmp_path):
    api = FakeAPI(lambda request: stream_response(["防护等级是 IPX5 [", "1]，另见 [[7]]。"]))
    client, _, _ = client_for(tmp_path, llm=api.llm(), answer_mode="llm")

    events = ask(client)

    assert answer_text(events) == "防护等级是 IPX5 [[1]]，另见 [[7]]。"
    assert events[-1]["mode"] == "llm" and events[-1]["model"] == "test-model"
    assert events[-1]["cited"] == [1] and events[-1]["invalid_citations"] == [7]
    assert events[-1]["usage"] == {"input_tokens": 12, "output_tokens": 7}
    body = api.bodies()[0]
    assert "只能依据" in body["system"] and "IPX5" in body["messages"][-1]["content"]
    assert body["messages"][-1]["content"].endswith(f"用户的问题：{QUESTION}")


def test_each_answer_reports_only_its_own_token_usage(tmp_path):
    api = FakeAPI(lambda request: stream_response(["IPX5 [[1]]。"]))
    client, _, _ = client_for(tmp_path, llm=api.llm(), answer_mode="llm")

    first = ask(client)[-1]["usage"]
    second = ask(client)[-1]["usage"]

    assert first == second == {"input_tokens": 12, "output_tokens": 7}


def test_a_model_failure_before_any_text_degrades_to_extracted_sentences(tmp_path):
    api = FakeAPI(lambda request: error_response(500, "api_error"))
    client, _, _ = client_for(tmp_path, llm=api.llm(), answer_mode="llm")

    events = ask(client)

    assert kinds(events)[-1] == "done" and events[-1]["mode"] == "degraded"
    notice = first(events, "degraded")
    assert notice["code"] == "upstream" and "片段摘录" in notice["message"]
    assert "IPX5" in answer_text(events) and "[[1]]" in answer_text(events)


def test_a_model_failure_mid_answer_keeps_the_partial_text_and_flags_it(tmp_path):
    api = FakeAPI(lambda request: stream_cut_short("防护等级是 IPX5。但续航"))
    client, _, _ = client_for(tmp_path, llm=api.llm(), answer_mode="llm")

    events = ask(client)

    assert answer_text(events) == "防护等级是 IPX5。但续航"
    assert events[-1] == {"type": "error", "code": "interrupted", "message": "模型在输出途中中断了。以上回答不完整。", "partial": True}


def test_a_safety_refusal_from_the_model_is_reported_not_shown_as_an_answer(tmp_path):
    api = FakeAPI(lambda request: stream_response([], stop_reason="refusal"))
    client, _, _ = client_for(tmp_path, llm=api.llm(), answer_mode="llm")

    events = ask(client)

    assert answer_text(events) == ""
    assert events[-1]["type"] == "error" and events[-1]["code"] == "model_refusal"


def test_a_follow_up_is_rewritten_into_a_standalone_search_query(tmp_path):
    def respond(request):
        if b"format" in request.content:
            return json_response('{"query": "生鲜食品退货时限"}')
        return stream_response(["48 小时 [[1]]。"])

    api = FakeAPI(respond)
    client, _, _ = client_for(tmp_path, llm=api.llm(), answer_mode="llm")
    history = [{"role": "user", "content": "星岚 X3 耳机怎么样"}, {"role": "assistant", "content": "续航不错。"}]

    events = ask(client, "那食物呢", history=history)

    assert events[0] == {"type": "status", "stage": "rewrite"}
    sources = first(events, "sources")
    assert sources["query"] == "生鲜食品退货时限"
    refund_doc = next(doc for doc in client.get("/api/documents").json() if doc["rel_path"] == "refund.md")
    assert sources["items"][0]["doc_id"] == refund_doc["doc_id"]
    assert answer_text(events) == "48 小时 [[1]]。"
    answer_request = api.bodies()[-1]
    assert [message["content"] for message in answer_request["messages"][:2]] == ["星岚 X3 耳机怎么样", "续航不错。"]
    assert "48 小时" in answer_request["messages"][-1]["content"]


def test_when_the_model_client_could_not_start_the_user_is_told_and_gets_extracted_sentences(tmp_path):
    settings, index, _ = corpus(tmp_path, answer_mode="llm")
    app = create_app(settings)
    app.state.deps = built_deps(settings, index, llm=None)
    app.state.deps.problems.append(Problem("llm", "缺少可用的凭据"))
    client = TestClient(app)

    events = ask(client)

    notice = first(events, "degraded")
    assert notice["code"] == "llm_unavailable" and "缺少可用的凭据" in notice["message"]
    assert events[-1]["mode"] == "degraded" and "IPX5" in answer_text(events)
    assert client.get("/api/health").json()["configured_for_llm"] is True


# --------------------------------------------------------------------------- pure helpers


def test_context_message_numbers_each_passage_with_its_location(tmp_path):
    _, _, deps = corpus(tmp_path)
    hits = asyncio.run(deps.retriever.search(QUESTION)).hits

    message = context_message(hits, QUESTION)

    assert message.startswith("以下是检索到的资料片段：\n\n[1] 《星岚耳机 X3》· 无分页 · 章节：星岚耳机 X3 > 续航\n")
    assert f"\n\n用户的问题：{QUESTION}" in message
    assert f"\n\n[{len(hits)}] 《" in message and f"[{len(hits) + 1}] 《" not in message


def quoted(question, deps) -> str:
    hits = asyncio.run(deps.retriever.search(question)).hits
    return extractive_answer(question, hits, deps.retriever.token_rarity(set(tokenize(question))))


def test_extractive_answer_quotes_the_sentence_that_answers_the_question(tmp_path):
    _, _, deps = corpus(tmp_path)

    assert quoted("耳机的防护等级是多少", deps) == "防护等级 IPX5。 [[1]]"


def test_a_rare_shared_word_outranks_sentences_that_merely_mention_the_topic(tmp_path):
    _, _, deps = corpus(tmp_path)

    assert quoted("耳机的型号 XN-X3 是什么", deps) == "单次续航 8 小时，型号 XN-X3。 [[1]]"


def test_sentences_that_merely_touch_the_topic_are_left_out(tmp_path):
    settings = make_settings(tmp_path)
    write_docs(
        settings.docs_dir,
        {
            "specs.md": "# 星岚 X3 耳机说明\n\n星岚 X3 耳机是一款真无线耳机。防护等级 IPX5，支持快充。\n",
            "charging.md": "# 星岚耳机 X3 充电说明\n\n星岚耳机 X3 的充电仓使用 USB-C 接口。\n",
            "warranty.md": "# 星岚耳机 X3 保修说明\n\n星岚耳机 X3 整机保修 12 个月。\n",
        },
    )
    index = Index(settings.index_path)
    ingest_directory(index, HashEmbedder(), settings, settings.docs_dir)
    deps = built_deps(settings, index)

    assert quoted("X3 耳机的防护等级是多少", deps) == "防护等级 IPX5，支持快充。 [[1]]"


def test_extractive_answer_quotes_the_top_chunk_when_no_sentence_shares_a_keyword(tmp_path):
    _, _, deps = corpus(tmp_path)

    text = quoted("它防水吗", deps)

    assert text.endswith("IPX5。 [[1]]")


def test_extractive_answer_says_so_when_nothing_was_retrieved():
    assert "没有能直接回答" in extractive_answer("无关问题", [], {})
