from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .chunk import Chunk
from .parse import ParsedDoc

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    rel_path TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    indexed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pages (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    page_no INTEGER,
    text TEXT NOT NULL,
    PRIMARY KEY (doc_id, ordinal)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ord INTEGER NOT NULL,
    page_no INTEGER,
    page_ordinal INTEGER NOT NULL,
    section TEXT NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    kind TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    UNIQUE (doc_id, ord)
);
"""

_SELECT_COLUMNS = "chunk_id, doc_id, ord, page_no, page_ordinal, section, start, end, kind, tokens, text"
_INSERT_COLUMNS = _SELECT_COLUMNS.replace("chunk_id, ", "", 1)


class IndexMismatch(Exception):
    """The index was built with a different embedder than the one configured now."""

    def __init__(self, indexed_with: str, current: str):
        self.indexed_with, self.current = indexed_with, current
        super().__init__(f"索引是用「{indexed_with}」建的，当前配置是「{current}」，请重新运行 make ingest")


class IndexEmpty(Exception):
    """No document has been indexed yet."""


@dataclass(frozen=True)
class DocumentRow:
    doc_id: str
    title: str
    rel_path: str
    kind: str
    sha256: str
    page_count: int
    chunk_count: int
    indexed_at: str


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: int
    doc_id: str
    doc_title: str
    rel_path: str
    ord: int
    page_no: int | None
    page_ordinal: int
    section: tuple[str, ...]
    start: int
    end: int
    kind: str
    tokens: int
    text: str


def _chunk_row(record: sqlite3.Row) -> ChunkRow:
    return ChunkRow(
        chunk_id=record["chunk_id"],
        doc_id=record["doc_id"],
        doc_title=record["doc_title"],
        rel_path=record["rel_path"],
        ord=record["ord"],
        page_no=record["page_no"],
        page_ordinal=record["page_ordinal"],
        section=tuple(json.loads(record["section"])),
        start=record["start"],
        end=record["end"],
        kind=record["kind"],
        tokens=record["tokens"],
        text=record["text"],
    )


class Index:
    """SQLite-backed index: metadata, documents, page texts and one vector per chunk."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=15)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)
        self._db.commit()

    def meta(self) -> dict[str, str]:
        return {row["key"]: row["value"] for row in self._db.execute("SELECT key, value FROM meta")}

    def documents(self) -> list[DocumentRow]:
        return [DocumentRow(**dict(row)) for row in self._db.execute("SELECT * FROM documents ORDER BY rel_path")]

    def document(self, doc_id: str) -> DocumentRow | None:
        row = self._db.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return DocumentRow(**dict(row)) if row else None

    def counts(self) -> tuple[int, int]:
        documents = self._db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        return documents, self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def page_text(self, doc_id: str, ordinal: int) -> str | None:
        row = self._db.execute(
            "SELECT text FROM pages WHERE doc_id = ? AND ordinal = ?", (doc_id, ordinal)
        ).fetchone()
        return row["text"] if row else None

    def chunk(self, chunk_id: int) -> ChunkRow | None:
        record = self._db.execute(_chunk_query("c.chunk_id = ?"), (chunk_id,)).fetchone()
        return _chunk_row(record) if record else None

    def all_chunks(self) -> tuple[list[ChunkRow], np.ndarray]:
        records = self._db.execute(_chunk_query(extra="c.embedding")).fetchall()
        blobs = [record["embedding"] for record in records]
        width = len(blobs[0]) // 4 if blobs else 0
        matrix = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(records), width).copy()
        return [_chunk_row(record) for record in records], matrix

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._db:
            yield

    def clear(self) -> None:
        self._db.execute("DELETE FROM documents")

    def set_meta(self, values: dict[str, str]) -> None:
        self._db.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            list(values.items()),
        )

    def replace_document(
        self, doc_id: str, doc: ParsedDoc, rel_path: str, sha256: str, chunks: list[Chunk], vectors: np.ndarray
    ) -> None:
        self._db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self._db.execute(
            "INSERT INTO documents (doc_id, title, rel_path, kind, sha256, page_count, chunk_count, indexed_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))",
            (doc_id, doc.title, rel_path, doc.kind, sha256, len(doc.pages), len(chunks)),
        )
        self._db.executemany(
            "INSERT INTO pages (doc_id, ordinal, page_no, text) VALUES (?, ?, ?, ?)",
            [(doc_id, ordinal, page.number, page.text) for ordinal, page in enumerate(doc.pages)],
        )
        self._db.executemany(
            "INSERT INTO chunks (" + _INSERT_COLUMNS + ", embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    doc_id,
                    chunk.ord,
                    chunk.page_no,
                    chunk.page_ordinal,
                    json.dumps(chunk.section, ensure_ascii=False),
                    chunk.start,
                    chunk.end,
                    chunk.kind,
                    chunk.tokens,
                    chunk.text,
                    vector.astype(np.float32).tobytes(),
                )
                for chunk, vector in zip(chunks, vectors)
            ],
        )

    def delete_missing(self, keep: set[str]) -> list[str]:
        stale = [row["rel_path"] for row in self._db.execute("SELECT rel_path FROM documents") if row["rel_path"] not in keep]
        self._db.executemany("DELETE FROM documents WHERE rel_path = ?", [(path,) for path in stale])
        return stale


def _chunk_query(where: str = "", extra: str = "") -> str:
    columns = [f"c.{name.strip()}" for name in _SELECT_COLUMNS.split(",")]
    columns += ["d.title AS doc_title", "d.rel_path AS rel_path"] + ([extra] if extra else [])
    where_sql = f" WHERE {where}" if where else ""
    return (
        f"SELECT {', '.join(columns)} FROM chunks c JOIN documents d ON d.doc_id = c.doc_id{where_sql}"
        " ORDER BY c.chunk_id"
    )
