import re

import pytest

from app.citations import CitationStream, cited_numbers, normalize_citations

UNFINISHED = re.compile(r"\[{1,2}\d{0,3}\]?$")


def test_short_and_unclosed_markers_become_canonical_only_when_the_number_exists():
    assert normalize_citations("见[3]。", limit=5) == "见[[3]]。"
    assert normalize_citations("见[9]。", limit=5) == "见[9]。"
    assert normalize_citations("见[[3]。", limit=5) == "见[[3]]。"
    assert normalize_citations("arr[1] 和 [1](http://x)", limit=5) == "arr[1] 和 [1](http://x)"
    assert normalize_citations("已经[[2]]，接着是[[3]]。", limit=5) == "已经[[2]]，接着是[[3]]。"


@pytest.mark.parametrize(
    "pieces, expected",
    [
        (["见[", "2]", "。"], "见[[2]]。"),
        (["见[[", "12]", "。"], "见[[12]]。"),
        (["见[1", "2]", "。"], "见[[12]]。"),
        (["见[", "9]", "。"], "见[[9]]。"),
    ],
)
def test_a_marker_split_across_deltas_is_emitted_whole(pieces, expected):
    stream = CitationStream(limit=12)
    seen = ""

    emitted = []
    for piece in pieces:
        emitted.append(stream.push(piece))
        seen += emitted[-1]
        assert not UNFINISHED.search(seen), "a partly received marker went out"

    assert "".join(emitted) + stream.flush() == expected


def test_text_that_only_looks_like_a_marker_is_released_unchanged():
    stream = CitationStream(limit=5)

    assert stream.push("数组下标 a[") == "数组下标 a"
    assert stream.push("1] 结束[") == "[1] 结束"
    assert stream.flush() == "["


@pytest.mark.parametrize(
    "answer",
    [
        "结论一[1]。结论二[2]，另见 [3]。",
        "数组 a[1] 不是引用，[[4]] 本来就是。结尾 [",
        "",
        "[[[1]]]",
        "[5][6]",
        "见[[2]。",
    ],
)
def test_streamed_text_equals_normalizing_the_whole_answer(answer):
    stream = CitationStream(limit=4)

    emitted = "".join(stream.push(character) for character in answer) + stream.flush()

    assert emitted == normalize_citations(answer, limit=4)


def test_cited_numbers_split_valid_from_invented_ones():
    assert cited_numbers("a[[2]] b[[1]] a[[2]] c[[9]] d[[0]]", limit=5) == ([1, 2], [9])
