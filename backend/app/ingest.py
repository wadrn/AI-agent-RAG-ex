from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunk import Chunk, build_chunks
from .config import Settings
from .embeddings import Embedder, EmbeddingError
from .parse import PARSER_VERSION, SUPPORTED_SUFFIXES, ParseError, parse_file
from .store import SCHEMA_VERSION, DocumentRow, Index

logger = logging.getLogger(__name__)


class IngestError(Exception):
    """Ingestion could not be carried out: bad directory, incompatible index, model failure."""


@dataclass
class FileReport:
    rel_path: str
    status: str  # added | updated | unchanged | failed
    pages: int = 0
    chunks: int = 0
    seconds: float = 0.0
    error: str = ""


@dataclass
class IngestReport:
    files: list[FileReport] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    total_chunks: int = 0
    embedding_tokens: int = 0
    seconds: float = 0.0
    rebuilt: bool = False

    def count(self, status: str) -> int:
        return sum(1 for report in self.files if report.status == status)

    def failed(self) -> list[FileReport]:
        return [report for report in self.files if report.status == "failed"]


def doc_id_for(rel_path: str) -> str:
    return hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:12]


def index_signature(settings: Settings, embedder: Embedder) -> dict[str, str]:
    """Everything that must match for an existing index to be reused."""
    return {
        "schema_version": str(SCHEMA_VERSION),
        "embedder_name": embedder.name,
        "parser_version": PARSER_VERSION,
        "chunk_target_tokens": str(settings.chunk_target_tokens),
        "chunk_max_tokens": str(settings.chunk_max_tokens),
        "chunk_overlap": str(settings.chunk_overlap),
        "chunk_min_section_tokens": str(settings.chunk_min_section_tokens),
        "embedding_input": EMBEDDING_INPUT_VERSION,
    }


def ingest_directory(index: Index, embedder: Embedder, settings: Settings, docs_dir: Path | None = None) -> IngestReport:
    """Make the index mirror `docs_dir`: add changed files, re-embed changed ones, drop files that are gone."""
    started = time.perf_counter()
    docs_dir = Path(docs_dir or settings.docs_dir)
    if not docs_dir.is_dir():
        raise IngestError(f"文档目录不存在：{docs_dir}")

    signature = index_signature(settings, embedder)
    report = IngestReport()
    tokens_before = embedder.tokens_embedded
    embedded_width = ""
    with index.transaction():
        meta = index.meta()
        if meta and any(meta.get(key) != value for key, value in signature.items()):
            index.clear()
            meta = {}
            report.rebuilt = True
        known = {row.rel_path: row for row in index.documents()}

        for path in supported_files(docs_dir):
            rel_path = path.relative_to(docs_dir).as_posix()
            file_report, width = _ingest_file(index, embedder, settings, path, rel_path, known.get(rel_path))
            report.files.append(file_report)
            embedded_width = width or embedded_width
            if file_report.status == "failed":
                logger.warning("索引失败 %s: %s", rel_path, file_report.error)

        report.removed = index.delete_missing({entry.rel_path for entry in report.files})
        _, report.total_chunks = index.counts()
        index.set_meta(
            {
                **signature,
                "embedder_dim": embedded_width or meta.get("embedder_dim") or _known_width(embedder, settings),
                "generation": str(int(meta.get("generation", "0")) + 1),
            }
        )

    report.seconds = time.perf_counter() - started
    report.embedding_tokens = embedder.tokens_embedded - tokens_before
    return report


def supported_files(docs_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_SUFFIXES
        and not any(part.startswith(".") for part in path.relative_to(docs_dir).parts)
    )


def _ingest_file(
    index: Index,
    embedder: Embedder,
    settings: Settings,
    path: Path,
    rel_path: str,
    known: DocumentRow | None,
) -> tuple[FileReport, int]:
    started = time.perf_counter()
    try:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if known and known.sha256 == digest:
            return FileReport(rel_path, "unchanged", known.page_count, known.chunk_count), 0
        document = parse_file(path, data, settings.chunk_max_tokens)
        chunks = build_chunks(
            document,
            target=settings.chunk_target_tokens,
            max_tokens=settings.chunk_max_tokens,
            overlap=settings.chunk_overlap,
            min_section=settings.chunk_min_section_tokens,
        )
        if not chunks:
            raise ParseError("没有找到可以索引的文字")
        vectors = embedder.embed_documents([_embedding_input(chunk, document.title) for chunk in chunks])
        if len(vectors) != len(chunks):
            raise IngestError("embedding 返回的向量数量与切片数量不一致")
        index.replace_document(doc_id_for(rel_path), document, rel_path, digest, chunks, vectors)
        status = "updated" if known else "added"
        seconds = time.perf_counter() - started
        return FileReport(rel_path, status, len(document.pages), len(chunks), seconds), vectors.shape[1]
    except (ParseError, EmbeddingError, IngestError, OSError) as exc:
        message = str(exc) or exc.__class__.__name__
        return FileReport(rel_path, "failed", seconds=time.perf_counter() - started, error=message), 0


def _known_width(embedder: Embedder, settings: Settings) -> str:
    """The embedder's vector width, without sending a probe request to an embedding API."""
    return "" if settings.embeddings == "api" else str(embedder.dim)


EMBEDDING_INPUT_VERSION = "section-prefix-v1"


def _embedding_input(chunk: Chunk, title: str) -> str:
    """A chunk is embedded behind its heading path, so a table or a one-line section still embeds as what it is."""
    return f"{' > '.join(chunk.section) or title}\n{chunk.text}"
