from __future__ import annotations

import re

CITED = re.compile(r"\[\[(\d{1,3})\]\]")
# `[3]` is a citation unless it is glued to an identifier (`arr[1]`) or a link target (`[1](url)`);
# the classes are ASCII on purpose, so a CJK character next to the bracket still counts as a boundary.
SHORTCUT = re.compile(r"(?<![A-Za-z0-9_\]\)\[])\[([1-9]\d?)\](?![A-Za-z0-9_(\]])")
UNCLOSED = re.compile(r"\[\[(\d{1,3})\](?!\])")
UNFINISHED = re.compile(r"\[{1,2}\d{0,3}\]?$")


def normalize_citations(text: str, limit: int) -> str:
    """Rewrite the `[3]` and `[[3]` a model sometimes emits to the canonical `[[3]]`, but only for numbers that exist."""
    text = SHORTCUT.sub(lambda match: f"[[{match.group(1)}]]" if int(match.group(1)) <= limit else match.group(0), text)
    return UNCLOSED.sub(lambda match: f"[[{match.group(1)}]]" if int(match.group(1)) <= limit else match.group(0), text)


def cited_numbers(text: str, limit: int) -> tuple[list[int], list[int]]:
    """Return the citation numbers that point at a real source and those that do not."""
    numbers = sorted({int(number) for number in CITED.findall(text)})
    return [number for number in numbers if 1 <= number <= limit], [number for number in numbers if number > limit]


class CitationStream:
    """Feeds streamed text through `normalize_citations` without ever emitting half of a marker."""

    def __init__(self, limit: int):
        self.limit = limit
        self.buffer = ""
        self._sent = 0

    @property
    def normalized(self) -> str:
        """Everything received so far, with its markers rewritten."""
        return normalize_citations(self.buffer, self.limit)

    def push(self, delta: str) -> str:
        self.buffer += delta
        normalized = normalize_citations(self.buffer, self.limit)
        unfinished = UNFINISHED.search(normalized[-8:])
        cut = len(normalized) - len(unfinished.group(0)) if unfinished else len(normalized)
        return self._take(normalized, cut)

    def flush(self) -> str:
        normalized = normalize_citations(self.buffer, self.limit)
        return self._take(normalized, len(normalized))

    def _take(self, normalized: str, cut: int) -> str:
        outgoing = normalized[self._sent : cut]
        self._sent += len(outgoing)
        return outgoing
