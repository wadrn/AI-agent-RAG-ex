import asyncio
import dataclasses

import pytest

from app.embeddings import HashEmbedder
from app.ingest import ingest_directory
from app.retrieval import BM25, Retriever
from app.store import Index, IndexEmpty
from app.text import tokenize

from conftest import corpus, make_settings, write_docs


def run(coro):
    return asyncio.run(coro)


def test_bm25_ranks_keyword_matches_and_ignores_unknown_terms():
    bm25 = BM25([tokenize(text) for text in ("星岚耳机续航八小时", "退款政策三十天", "值班轮值一周")])

    assert bm25.search({"退款"}, limit=5)[0][0] == 1
    assert bm25.search({"退货"}, limit=5) == []


def test_hybrid_search_returns_the_right_document_with_its_anchor(tmp_path):
    _, _, deps = corpus(tmp_path)

    result = run(deps.retriever.search("耳机的防护等级是多少"))
    top = result.hits[0]

    assert top.row.rel_path == "earbuds.md" and "IPX5" in top.row.text
    assert top.via and top.similarity > 0 and not result.refused
    assert result.timings["retrieval_ms"] >= 0


def test_an_off_topic_question_is_refused(tmp_path):
    _, _, deps = corpus(tmp_path)

    result = run(deps.retriever.search("帮我写一首关于秋天的诗"))

    assert result.refused and result.hits == []


def test_an_exact_identifier_outweighs_a_low_similarity_score(tmp_path):
    settings, index, _ = corpus(tmp_path)
    strict = Retriever(index, HashEmbedder(), dataclasses.replace(settings, refuse_min_similarity=0.99))

    assert run(strict.search("防护等级")).refused
    assert not run(strict.search("型号 XN-X3 是多少")).refused


def test_near_duplicate_chunks_do_not_crowd_out_other_documents(tmp_path):
    settings = make_settings(tmp_path)
    write_docs(settings.docs_dir, {"a.md": "退款政策说明。", "a-copy.md": "退款政策说明。", "b.md": "退款需要三天。"})
    index = Index(settings.index_path)
    ingest_directory(index, HashEmbedder(), settings, settings.docs_dir)

    found = [hit.row.rel_path for hit in run(Retriever(index, HashEmbedder(), settings).search("退款")).hits]

    assert len({"a.md", "a-copy.md"} & set(found)) == 1 and "b.md" in found


def test_an_empty_index_raises_a_readable_error(tmp_path):
    settings = make_settings(tmp_path)

    with pytest.raises(IndexEmpty, match="make ingest"):
        Retriever(Index(settings.index_path), HashEmbedder(), settings).snapshot()
