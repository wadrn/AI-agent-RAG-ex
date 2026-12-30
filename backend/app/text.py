from __future__ import annotations

import re

_CJK_RANGES = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_CJK_RUN = re.compile(f"[{_CJK_RANGES}]+")
_CJK_ANY = re.compile(f"[{_CJK_RANGES}]")
_WORD = re.compile(r"[a-z0-9]+(?:[._+\-/:@][a-z0-9]+)*")
_SENTENCE_END = re.compile(r"[。！？；]+|[.!?;]+(?=\s|$)|\n")
_WHITESPACE = re.compile(r"\s+")


def tokenize(text: str) -> list[str]:
    """Lowercased words for Latin text and character bigrams for CJK text."""
    tokens: list[str] = []
    pos = 0
    for run in _CJK_RUN.finditer(text):
        tokens.extend(_WORD.findall(text[pos : run.start()].lower()))
        chars = run.group()
        bigrams = [chars[i : i + 2] for i in range(len(chars) - 1)]
        tokens.extend(bigrams or [chars])
        pos = run.end()
    tokens.extend(_WORD.findall(text[pos:].lower()))
    return tokens


def estimate_tokens(text: str) -> int:
    """Rough token count: about one token per CJK character, one per four other characters."""
    cjk = len(_CJK_ANY.findall(text))
    return cjk + (len(text) - cjk + 3) // 4


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Consecutive [start, end) spans, one per sentence or line, that together cover `text`."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        while end < len(text) and text[end] in " \t":
            end += 1
        if end > start:
            spans.append((start, end))
        start = end
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def collapse(text: str, limit: int = 160) -> str:
    flat = _WHITESPACE.sub(" ", text).strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"
