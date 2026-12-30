import asyncio
import dataclasses
import io

import pymupdf
import pytest

from app.embeddings import HashEmbedder
from app.ingest import ingest_directory, supported_files
from app.retrieval import Retriever
from app.store import Index, IndexMismatch

from conftest import DOCS, make_settings, write_docs
from pdf_factory import two_page_pdf


def ingest(settings, index):
    return ingest_directory(index, HashEmbedder(), settings, settings.docs_dir)


def indexed(tmp_path):
    settings = make_settings(tmp_path)
    write_docs(settings.docs_dir)
    index = Index(settings.index_path)
    ingest(settings, index)
    return settings, index


def search(settings, index, question):
    return asyncio.run(Retriever(index, HashEmbedder(), settings).search(question))


def test_every_chunk_is_an_exact_slice_of_its_page(tmp_path):
    settings = make_settings(tmp_path)
    write_docs(settings.docs_dir)
    two_page_pdf(settings.docs_dir / "specs.pdf")
    index = Index(settings.index_path)

    report = ingest(settings, index)

    assert report.failed() == [] and report.total_chunks > 0
    rows, matrix = index.all_chunks()
    assert matrix.shape == (len(rows), HashEmbedder().dim)
    for row in rows:
        assert index.page_text(row.doc_id, row.page_ordinal)[row.start : row.end] == row.text
        assert row.doc_title
    assert any(row.section == ("星岚耳机 X3", "续航") for row in rows)  # a Markdown heading path
    assert all(row.page_no in (1, 2) for row in rows if row.rel_path == "specs.pdf")  # PDF pages


def test_unchanged_files_are_skipped_and_changed_files_are_replaced(tmp_path):
    settings = make_settings(tmp_path)
    write_docs(settings.docs_dir)
    index = Index(settings.index_path)

    first = ingest(settings, index)
    second = ingest(settings, index)
    (settings.docs_dir / "refund.md").write_text("# 退款政策\n\n一般商品 14 天内可退。\n", encoding="utf-8")
    third = ingest(settings, index)
    rows, _ = index.all_chunks()

    assert first.count("added") == len(DOCS)
    assert second.count("unchanged") == len(DOCS) and second.embedding_tokens == 0
    assert third.count("updated") == 1 and third.count("unchanged") == len(DOCS) - 1
    assert not any("30 天" in row.text for row in rows)
    assert any("14 天" in row.text for row in rows)


def test_after_reindexing_an_edited_document_the_old_content_is_no_longer_retrieved(tmp_path):
    settings, index = indexed(tmp_path)

    before = search(settings, index, "生鲜食品多久能退")
    (settings.docs_dir / "refund.md").write_text("# 退款政策\n\n生鲜食品已经不支持退货。\n", encoding="utf-8")
    ingest(settings, index)
    after = search(settings, index, "生鲜食品多久能退")

    assert any("48 小时" in hit.row.text for hit in before.hits)
    assert not any("48 小时" in hit.row.text for hit in after.hits)


def test_files_that_disappear_are_dropped_from_the_index(tmp_path):
    settings, index = indexed(tmp_path)

    (settings.docs_dir / "notes.txt").unlink()
    report = ingest(settings, index)

    assert report.removed == ["notes.txt"]
    assert [row.rel_path for row in index.documents()] == ["earbuds.md", "refund.md"]


def test_a_broken_file_is_reported_and_does_not_stop_the_others(tmp_path):
    settings = make_settings(tmp_path)
    write_docs(settings.docs_dir)
    (settings.docs_dir / "broken.pdf").write_bytes(b"%PDF-1.7 this is not a real pdf")
    (settings.docs_dir / "scan.pdf").write_bytes(_blank_pdf())
    (settings.docs_dir / "image.png").write_bytes(b"not a document")
    index = Index(settings.index_path)

    report = ingest(settings, index)

    assert sorted(entry.rel_path for entry in report.failed()) == ["broken.pdf", "scan.pdf"]
    assert all(entry.error for entry in report.failed())
    assert report.count("added") == len(DOCS)
    assert len(supported_files(settings.docs_dir)) == len(DOCS) + 2


def test_hidden_and_unsupported_files_are_ignored(tmp_path):
    settings = make_settings(tmp_path)
    write_docs(settings.docs_dir, {".secret.md": "# 隐藏", "visible.md": "# 可见", "nested/photo.png": "x"})

    names = [path.relative_to(settings.docs_dir).as_posix() for path in supported_files(settings.docs_dir)]

    assert names == ["visible.md"]


def test_changing_chunking_rebuilds_the_whole_index(tmp_path):
    settings, index = indexed(tmp_path)

    report = ingest(dataclasses.replace(settings, chunk_max_tokens=40), index)

    assert report.rebuilt and report.count("added") == len(DOCS)


def test_index_metadata_records_what_it_was_built_with(tmp_path):
    settings, index = indexed(tmp_path)

    meta = index.meta()

    assert meta["embedder_name"] == "hash-bigram-v1"
    assert meta["chunk_max_tokens"] == str(settings.chunk_max_tokens)
    assert meta["generation"] == "1"


def test_an_index_built_with_another_embedder_is_refused_with_a_readable_error(tmp_path):
    settings, index = indexed(tmp_path)
    index.set_meta({"embedder_name": "fastembed:some-other-model", "generation": "99"})

    with pytest.raises(IndexMismatch, match="重新运行 make ingest"):
        Retriever(index, HashEmbedder(), settings).snapshot()


def _blank_pdf() -> bytes:
    document = pymupdf.open()
    document.new_page()
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
