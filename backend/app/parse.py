from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from .text import estimate_tokens, sentence_spans

if hasattr(pymupdf, "no_recommend_layout"):
    pymupdf.no_recommend_layout()

PARSER_VERSION = "4"
SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


class ParseError(Exception):
    """The file could not be turned into text: encrypted, scanned or malformed."""


@dataclass(frozen=True)
class Unit:
    """The smallest packable piece of a page. `page.text[start:end]` is its exact text."""

    start: int
    end: int
    kind: str  # heading | text | table | code
    section: tuple[str, ...]


@dataclass
class Page:
    number: int | None  # 1-based for PDFs, None when the document has no pages
    text: str
    units: list[Unit] = field(default_factory=list)


@dataclass
class ParsedDoc:
    title: str
    kind: str
    pages: list[Page]


# --------------------------------------------------------------------------- shared helpers


def _line_units(text: str, start: int, end: int, kind: str, section: tuple[str, ...], max_tokens: int) -> list[Unit]:
    """Split an oversized block into pieces of at most `max_tokens` tokens, cut at line ends."""
    units: list[Unit] = []
    piece_start, line_start = start, start
    for line in text[start:end].split("\n"):
        line_end = line_start + len(line)
        if line_start > piece_start and estimate_tokens(text[piece_start:line_end]) > max_tokens:
            units.append(Unit(piece_start, line_start - 1, kind, section))
            piece_start = line_start
        line_start = line_end + 1
    units.append(Unit(piece_start, max(piece_start, end), kind, section))
    return [unit for unit in units if text[unit.start : unit.end].strip()]


def _table_units(text: str, start: int, end: int, section: tuple[str, ...], max_tokens: int) -> list[Unit]:
    return _line_units(text, start, end, "table", section, max_tokens)


def _push(stack: list[tuple[int, str]], level: int, name: str) -> None:
    """Enter a heading: same-level and deeper headings are siblings or children, never parents."""
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, name))


def _path(stack: list[tuple[int, str]]) -> tuple[str, ...]:
    return tuple(name for _, name in stack)


# --------------------------------------------------------------------------- Markdown / text

_ATX = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_ROW = re.compile(r"^\s*\|.*\|\s*$")
_ROW_SEPARATOR = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_FENCES = ("```", "~~~")
_MARKUP = re.compile(r"[*_`]+")


def parse_markdown(text: str, fallback_title: str, max_tokens: int) -> ParsedDoc:
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)

    def line_end(index: int) -> int:
        return starts[index] + len(lines[index].rstrip())

    stack: list[tuple[int, str]] = []
    units: list[Unit] = []
    title, title_is_h1 = "", False
    paragraph: list[int] = []
    table: list[int] = []
    fence_from: int | None = None
    fence_marker = ""
    html_table_from: int | None = None

    def section() -> tuple[str, ...]:
        return _path(stack)

    def close_paragraph() -> None:
        if not paragraph:
            return
        start, end = starts[paragraph[0]], line_end(paragraph[-1])
        for a, b in sentence_spans(text[start:end]):
            if text[start + a : start + b].strip():
                units.append(Unit(start + a, start + b, "text", section()))
        paragraph.clear()

    def close_table() -> None:
        if table:
            units.extend(_table_units(text, starts[table[0]], line_end(table[-1]), section(), max_tokens))
            table.clear()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if fence_from is not None:
            if stripped.startswith(fence_marker):
                units.extend(_line_units(text, starts[fence_from], line_end(index), "code", section(), max_tokens))
                fence_from = None
            continue
        if html_table_from is not None:
            if "</table>" in line.lower():
                units.extend(_table_units(text, starts[html_table_from], line_end(index), section(), max_tokens))
                html_table_from = None
            continue
        fence_marker = next((mark for mark in _FENCES if stripped.startswith(mark)), "")
        if fence_marker:
            close_paragraph()
            close_table()
            fence_from = index
            continue
        heading = _ATX.match(line)
        if heading:
            close_paragraph()
            close_table()
            level = len(heading.group(1))
            name = _MARKUP.sub("", heading.group(2)).strip()
            _push(stack, level, name)
            if not title or (level == 1 and not title_is_h1):
                title, title_is_h1 = name, level == 1
            units.append(Unit(starts[index], line_end(index), "heading", section()))
            continue
        if _ROW.match(line) and (table or (index + 1 < len(lines) and _ROW_SEPARATOR.match(lines[index + 1]))):
            close_paragraph()
            table.append(index)
            continue
        if stripped.lower().startswith("<table"):
            close_paragraph()
            close_table()
            html_table_from = index
            continue
        close_table()
        if stripped:
            paragraph.append(index)
        else:
            close_paragraph()

    close_paragraph()
    close_table()
    if fence_from is not None:
        units.extend(_line_units(text, starts[fence_from], len(text), "code", section(), max_tokens))
    elif html_table_from is not None:
        units.extend(_table_units(text, starts[html_table_from], len(text), section(), max_tokens))

    page = Page(None, text, units)
    return ParsedDoc(title or fallback_title, "markdown", [page])


def parse_text(text: str, fallback_title: str) -> ParsedDoc:
    text = text.replace("\r\n", "\n")
    units = [Unit(a, b, "text", ()) for a, b in sentence_spans(text) if text[a:b].strip()]
    return ParsedDoc(fallback_title, "text", [Page(None, text, units)])


# --------------------------------------------------------------------------- PDF


@dataclass
class _Line:
    y: float
    x: float
    text: str
    size: float
    bold: float


@dataclass
class _Table:
    y: float
    x: float
    text: str


_PAGE_NUMBER = re.compile(r"[\divxlcIVXLC]{1,5}")
_LETTERS = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\w]")
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\x00]")
_CJK_SIDE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]")


def parse_pdf(data: bytes, fallback_title: str, max_tokens: int) -> ParsedDoc:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ParseError("无法打开 PDF，文件可能已损坏") from exc
    with document:
        if document.needs_pass:
            raise ParseError("PDF 已加密，无法解析")
        raw_pages = [_page_elements(page) for page in document]

    lines = [line for page_lines, _ in raw_pages for line in page_lines]
    if not any(line.text.strip() for line in lines) and not any(tables for _, tables in raw_pages):
        raise ParseError("PDF 没有可提取的文字层（可能是扫描件），需要先做 OCR")
    body_size = _body_size(lines)
    heading_sizes = sorted({_size_key(line.size) for line in lines if _is_heading(line, body_size)}, reverse=True)

    title, title_is_h1 = "", False
    stack: list[tuple[int, str]] = []
    pages: list[Page] = []
    for number, (page_lines, tables) in enumerate(raw_pages, start=1):
        ordered = sorted([*page_lines, *tables], key=lambda element: (round(element.y / 3), element.x))
        elements = _merge_wrapped_headings(ordered, body_size)
        text = "\n".join(element.text for element in elements)
        page = Page(number, text)
        offset = 0
        for element in elements:
            start, end = offset, offset + len(element.text)
            offset = end + 1
            if isinstance(element, _Table):
                page.units.extend(_table_units(text, start, end, _path(stack), max_tokens))
            elif _is_heading(element, body_size):
                level = (
                    heading_sizes.index(_size_key(element.size)) + 1
                    if element.size >= body_size + 1
                    else len(heading_sizes) + 1
                )
                _push(stack, level, element.text)
                if not title or (level == 1 and not title_is_h1):
                    title, title_is_h1 = element.text, level == 1
                page.units.append(Unit(start, end, "heading", _path(stack)))
            else:
                for a, b in sentence_spans(element.text):
                    if element.text[a:b].strip():
                        page.units.append(Unit(start + a, start + b, "text", _path(stack)))
        pages.append(page)
    return ParsedDoc(title or fallback_title, "pdf", pages)


def _page_elements(page: pymupdf.Page) -> tuple[list[_Line], list[_Table]]:
    try:
        tables = _real_tables(page)
    except Exception:
        tables = []
    boxes = [table.bbox for table in tables]
    found: list[_Table] = []
    for table in tables:
        rows = [" | ".join(_clean(cell or "").replace("\n", " ") for cell in row) for row in table.extract()]
        found.append(_Table(table.bbox[1], table.bbox[0], "\n".join(rows)))

    height = page.rect.height
    lines: list[_Line] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            spans = [span for span in line["spans"] if span["text"].strip()]
            if not spans:
                continue
            x0, y0, x1, y1 = line["bbox"]
            if any(x0 >= box[0] - 1 and x1 <= box[2] + 1 and y0 >= box[1] - 1 and y1 <= box[3] + 1 for box in boxes):
                continue
            text = _clean("".join(span["text"] for span in spans)).strip()
            if not _LETTERS.search(text) or _is_page_number(text, y0, y1, height):
                continue
            length = sum(len(span["text"]) for span in spans)
            bold = sum(len(span["text"]) for span in spans if "bold" in span["font"].lower())
            size = sum(len(span["text"]) * span["size"] for span in spans) / length
            lines.append(_Line(y0, x0, text, size, bold / length))
    return lines, found


def _real_tables(page: pymupdf.Page):
    """Grid tables only: no one-column boxes, and no page frame that merely surrounds a real table."""
    candidates = [table for table in page.find_tables(strategy="lines_strict").tables if table.col_count > 1]
    kept = []
    for table in candidates:
        swallowed = any(other is not table and _contains(table.bbox, other.bbox) for other in candidates)
        if not swallowed:
            kept.append(table)
    return kept


def _contains(outer, inner) -> bool:
    """True when `inner` lies strictly inside `outer`; two boxes with the same outline don't contain each other."""
    same_outline = all(abs(a - b) <= 2 for a, b in zip(outer, inner))
    return (
        not same_outline
        and outer[0] <= inner[0] + 2
        and outer[1] <= inner[1] + 2
        and outer[2] >= inner[2] - 2
        and outer[3] >= inner[3] - 2
    )


def _clean(text: str) -> str:
    return _INVISIBLE.sub("", text)


def _is_page_number(text: str, y0: float, y1: float, height: float) -> bool:
    if not (y0 < height * 0.06 or y1 > height * 0.94):
        return False
    value = text.strip()
    return len(value) <= 5 and bool(_PAGE_NUMBER.fullmatch(value))


def _body_size(lines: list[_Line]) -> float:
    weighted: dict[float, int] = {}
    for line in lines:
        weighted[_size_key(line.size)] = weighted.get(_size_key(line.size), 0) + len(line.text)
    return max(weighted, key=weighted.get) if weighted else 10.5


def _size_key(size: float) -> float:
    return round(size * 2) / 2


def _is_heading(line: _Line, body_size: float) -> bool:
    if len(line.text) > 60 or len(_LETTERS.findall(line.text)) < 2:
        return False
    if line.text.endswith(("。", "，", "；", "！", "？", "：", ",", ";")):
        return False
    return line.size >= body_size + 1 or (line.bold >= 0.8 and len(line.text) <= 24)


def _merge_wrapped_headings(elements: list, body_size: float) -> list:
    """A heading that wraps onto the next line at the same size is one heading."""
    merged: list = []
    for element in elements:
        previous = merged[-1] if merged else None
        if (
            isinstance(element, _Line)
            and isinstance(previous, _Line)
            and _is_heading(previous, body_size)
            and _is_heading(element, body_size)
            and _size_key(previous.size) == _size_key(element.size)
            and 0 < element.y - previous.y <= previous.size * 2
        ):
            joined = previous.text if _CJK_SIDE.search(previous.text[-1] + element.text[0]) else f"{previous.text} "
            merged[-1] = _Line(previous.y, previous.x, joined + element.text, previous.size, previous.bold)
        else:
            merged.append(element)
    return merged


# --------------------------------------------------------------------------- entry point


def parse_file(path: Path, data: bytes, max_tokens: int) -> ParsedDoc:
    suffix = path.suffix.lower()
    title = path.stem
    if suffix == ".pdf":
        return parse_pdf(data, title, max_tokens)
    text = _decode(data)
    if suffix in {".md", ".markdown"}:
        return parse_markdown(text, title, max_tokens)
    if suffix == ".txt":
        return parse_text(text, title)
    raise ParseError(f"不支持的文件类型：{suffix}")


def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ParseError("无法识别文本编码")
