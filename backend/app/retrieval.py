from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import anyio
import numpy as np

from .config import Settings
from .embeddings import Embedder
from .store import ChunkRow, Index, IndexEmpty, IndexMismatch
from .text import collapse, tokenize

RRF_K = 60
DUPLICATE_JACCARD = 0.8


class BM25:
    """Keyword scoring over word/bigram tokens; built in memory when the index is loaded."""

    def __init__(self, token_lists: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_count = len(token_lists)
        self.lengths = [len(tokens) for tokens in token_lists]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths))
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for position, tokens in enumerate(token_lists):
            for token, count in Counter(tokens).items():
                self.postings.setdefault(token, []).append((position, count))

    def search(self, query_tokens: set[str], limit: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for token in query_tokens:
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = math.log(1 + (self.doc_count - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, count in postings:
                norm = 1 - self.b + self.b * self.lengths[position] / self.avg_length
                scores[position] = scores.get(position, 0.0) + idf * count * (self.k1 + 1) / (count + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:limit]


@dataclass(frozen=True)
class Candidate:
    position: int
    row: ChunkRow
    similarity: float
    keyword_score: float
    fused_score: float
    via: tuple[str, ...]


@dataclass(frozen=True)
class SearchResult:
    hits: list[Candidate]
    refused: bool
    threshold: float
    timings: dict[str, float]


class Reranker(Protocol):
    async def score(self, query: str, passages: list[str]) -> list[float] | None: ...


@dataclass
class _Snapshot:
    generation: str
    rows: list[ChunkRow]
    matrix: np.ndarray
    bm25: BM25
    token_sets: list[frozenset[str]]
    texts: list[str]


class Retriever:
    def __init__(self, index: Index, embedder: Embedder, settings: Settings, reranker: Reranker | None = None):
        self.index, self.embedder, self.settings, self.reranker = index, embedder, settings, reranker
        self._snapshot: _Snapshot | None = None

    def snapshot(self) -> _Snapshot:
        meta = self.index.meta()
        if self._snapshot is None or self._snapshot.generation != meta.get("generation", ""):
            rows, matrix = self.index.all_chunks()
            indexed_with = meta.get("embedder_name", "")
            if rows and indexed_with != self.embedder.name:
                raise IndexMismatch(indexed_with, self.embedder.name)
            token_lists = [tokenize(row.text) for row in rows]
            self._snapshot = _Snapshot(
                meta.get("generation", ""), rows, matrix, BM25(token_lists),
                [frozenset(tokens) for tokens in token_lists], [row.text for row in rows],
            )
        if not self._snapshot.rows:
            raise IndexEmpty("还没有索引任何文档，请先运行 make ingest")
        return self._snapshot

    async def search(self, query: str) -> SearchResult:
        started = time.perf_counter()
        snapshot = await anyio.to_thread.run_sync(self.snapshot)
        query_vector = await anyio.to_thread.run_sync(self.embedder.embed_query, query)
        candidates = await anyio.to_thread.run_sync(self._candidates, snapshot, query, query_vector)
        timings = {"retrieval_ms": _milliseconds(started)}

        if self.reranker and len(candidates) > 1:
            started = time.perf_counter()
            pool = candidates[: self.settings.rerank_candidates]
            passages = [collapse(candidate.row.text, 240) for candidate in pool]
            scores = await self.reranker.score(query, passages)
            if scores and len(scores) == len(pool):
                order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
                candidates = [pool[i] for i in order] + candidates[len(pool) :]
            timings["rerank_ms"] = _milliseconds(started)

        hits = candidates[: self.settings.top_k]
        threshold = (
            self.embedder.default_refuse_similarity
            if self.settings.refuse_min_similarity is None
            else self.settings.refuse_min_similarity
        )
        best = max((hit.similarity for hit in hits), default=0.0)
        refused = best < threshold and not _has_exact_identifier(query, hits, snapshot)
        return SearchResult(hits, refused, threshold, timings)

    def token_rarity(self, tokens: Iterable[str]) -> dict[str, float]:
        """How rare each token is across the index: quoting a sentence weighs a rare match above a ubiquitous one."""
        bm25 = self.snapshot().bm25
        return {
            token: math.log(1 + (bm25.doc_count - seen + 0.5) / (seen + 0.5))
            for token in tokens
            if (seen := len(bm25.postings.get(token, ())))
        }

    def _candidates(self, snapshot: _Snapshot, query: str, query_vector: np.ndarray) -> list[Candidate]:
        limit = self.settings.candidates_per_channel
        similarities = snapshot.matrix @ query_vector
        vector_top = _top(similarities, limit)
        keyword_top = snapshot.bm25.search(set(tokenize(query)), limit)

        fused: dict[int, list] = {}
        for channel, column, ranked in (("vector", 0, vector_top), ("keyword", 1, keyword_top)):
            for rank, (position, score) in enumerate(ranked):
                entry = fused.setdefault(position, [0.0, 0.0, 0.0, set()])
                entry[column] = float(score)
                entry[2] += 1 / (RRF_K + rank + 1)
                entry[3].add(channel)
        candidates = [
            Candidate(position, snapshot.rows[position], entry[0], entry[1], entry[2], tuple(sorted(entry[3])))
            for position, entry in fused.items()
        ]
        candidates.sort(key=lambda candidate: (-candidate.fused_score, candidate.row.chunk_id))
        return _drop_near_duplicates(candidates, snapshot.token_sets)


def _top(similarities: np.ndarray, limit: int) -> list[tuple[int, float]]:
    matching = np.flatnonzero(similarities > 0)
    if len(matching) > limit:
        matching = matching[np.argpartition(-similarities[matching], limit - 1)[:limit]]
    ordered = matching[np.argsort(-similarities[matching], kind="stable")]
    return [(int(position), float(similarities[position])) for position in ordered]


def _drop_near_duplicates(candidates: list[Candidate], token_sets: list[frozenset[str]]) -> list[Candidate]:
    kept: list[Candidate] = []
    for candidate in candidates:
        tokens = token_sets[candidate.position]
        if any(_jaccard(tokens, token_sets[previous.position]) >= DUPLICATE_JACCARD for previous in kept):
            continue
        kept.append(candidate)
    return kept


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def _has_exact_identifier(query: str, hits: list[Candidate], snapshot: _Snapshot) -> bool:
    """A model number or other identifier present verbatim in a hit outweighs a low similarity score."""
    identifiers = [token for token in tokenize(query) if any(char.isdigit() for char in token)]
    if not identifiers:
        return False
    return any(all(token in snapshot.token_sets[hit.position] for token in identifiers) for hit in hits)


def _milliseconds(since: float) -> int:
    return int((time.perf_counter() - since) * 1000)
