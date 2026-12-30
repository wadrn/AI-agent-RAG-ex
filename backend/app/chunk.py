from __future__ import annotations

from dataclasses import dataclass

from .parse import Page, ParsedDoc, Unit
from .text import estimate_tokens


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of one page: `page.text[start:end]` is exactly `text`."""

    page_no: int | None
    page_ordinal: int
    ord: int
    section: tuple[str, ...]
    start: int
    end: int
    kind: str
    text: str
    tokens: int


def build_chunks(
    doc: ParsedDoc, *, target: int, max_tokens: int, overlap: float, min_section: int = 80
) -> list[Chunk]:
    """A section of at least `min_section` tokens gets chunks of its own; thin sections are packed with their thin neighbours."""
    chunks: list[Chunk] = []
    for page_ordinal, page in enumerate(doc.pages):
        for group in _groups(page, min_section=min_section, target=target):
            chunks.extend(
                _chunks_of_group(group, page, page_ordinal, start=len(chunks), max_tokens=max_tokens, overlap_tokens=int(overlap * target))
            )
    return chunks


def _sections(units: list[Unit]) -> list[list[Unit]]:
    """Split a page's units into sections at heading boundaries; a heading with no content belongs to no section."""
    sections: list[list[Unit]] = [[]]
    for unit in units:
        if unit.kind == "heading" and sections[-1]:
            sections.append([])
        sections[-1].append(unit)
    return [section for section in sections if any(unit.kind != "heading" for unit in section)]


def _groups(page: Page, *, min_section: int, target: int) -> list[list[Unit]]:
    groups: list[list[Unit]] = []
    thin: list[Unit] = []
    thin_tokens = 0
    for section in _sections(page.units):
        tokens = _tokens(page.text, section[0].start, section[-1].end)
        if tokens >= min_section:
            if thin:
                groups.append(thin)
                thin, thin_tokens = [], 0
            groups.append(section)
            continue
        if thin and thin_tokens + tokens > target:
            groups.append(thin)
            thin, thin_tokens = [], 0
        thin.extend(section)
        thin_tokens += tokens
    if thin:
        groups.append(thin)
    return groups


def _chunks_of_group(
    group: list[Unit], page: Page, page_ordinal: int, *, start: int, max_tokens: int, overlap_tokens: int
) -> list[Chunk]:
    """Pack a group into chunks of at most `max_tokens`, replaying the tail of one chunk at the start of the next."""
    text = page.text
    current: list[Unit] = []
    chunks: list[Chunk] = []
    for unit in group:
        if current and _tokens(text, current[0].start, unit.end) > max_tokens:
            chunks.extend(_chunks_with_content(current, page, page_ordinal, start + len(chunks)))
            current = _overlap_tail(text, current, overlap_tokens)
            if current and _tokens(text, current[0].start, unit.end) > max_tokens:
                current = []
        current.append(unit)
    chunks.extend(_chunks_with_content(current, page, page_ordinal, start + len(chunks)))
    return chunks


def _chunks_with_content(units: list[Unit], page: Page, page_ordinal: int, ord: int) -> list[Chunk]:
    """A run of units without any content (a heading that could not fit before a large unit) yields nothing."""
    if not any(unit.kind != "heading" for unit in units):
        return []
    return [_chunk(units, page, page_ordinal, ord)]


def _chunk(units: list[Unit], page: Page, page_ordinal: int, ord: int) -> Chunk:
    start, end = units[0].start, units[-1].end
    text = page.text[start:end]
    content = [unit for unit in units if unit.kind != "heading"]
    kinds = {unit.kind for unit in content}
    kind = next((name for name in ("table", "code", "text") if name in kinds), "text")
    return Chunk(page.number, page_ordinal, ord, content[0].section, start, end, kind, text, estimate_tokens(text))


def _overlap_tail(page_text: str, units: list[Unit], budget: int) -> list[Unit]:
    """The closing sentences of a chunk, replayed at the start of the next one."""
    content = [unit for unit in units if unit.kind != "heading"]
    tail: list[Unit] = []
    used = 0
    for unit in reversed(content):
        if unit.kind != "text" or unit.section != content[-1].section:
            break
        used += estimate_tokens(page_text[unit.start : unit.end])
        tail.insert(0, unit)
        if used >= budget:
            break
    return tail if len(tail) < len(content) else []


def _tokens(page_text: str, start: int, end: int) -> int:
    return estimate_tokens(page_text[start:end])
