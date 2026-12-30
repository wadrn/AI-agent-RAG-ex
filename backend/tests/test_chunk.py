from app.chunk import build_chunks
from app.parse import Page, ParsedDoc, Unit, parse_markdown, parse_pdf
from app.text import sentence_spans
from pdf_factory import two_page_pdf

LONG_SENTENCES = "".join(f"这是第{i:02d}句用于验证切分逻辑的测试内容。" for i in range(40))


def chunks_of(markdown: str, *, target: int, max_tokens: int):
    doc = parse_markdown(markdown, "t", max_tokens)
    return doc.pages[0], build_chunks(doc, target=target, max_tokens=max_tokens, overlap=0.15)


def assert_anchors(page, chunks) -> None:
    for chunk in chunks:
        assert page.text[chunk.start : chunk.end] == chunk.text


def test_a_long_section_is_split_with_overlap_and_stays_under_the_limit():
    page, chunks = chunks_of("# 标题\n\n## 很长的一节\n\n" + LONG_SENTENCES, target=60, max_tokens=100)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.tokens <= 100
        assert chunk.section == ("标题", "很长的一节")
    assert_anchors(page, chunks)
    for previous, current in zip(chunks, chunks[1:]):
        first_sentence = current.text[: current.text.index("。") + 1]
        assert first_sentence in previous.text
        assert previous.end > current.start


def test_chunks_follow_heading_boundaries_once_a_section_is_substantial():
    page, chunks = chunks_of(
        "# 文档\n\n## 甲\n\n" + LONG_SENTENCES + "\n\n## 乙\n\n乙的内容很短。\n", target=60, max_tokens=100
    )

    assert chunks[-1].text.startswith("## 乙")
    assert all("## 乙" not in chunk.text for chunk in chunks[:-1])
    assert all(previous.end > current.start for previous, current in zip(chunks[:-2], chunks[1:-1]))
    assert chunks[-2].end <= chunks[-1].start
    assert_anchors(page, chunks)


def test_small_sections_are_merged_into_one_chunk():
    page, chunks = chunks_of("## 甲\n\n甲只有一句话。\n\n## 乙\n\n乙也只有一句话。\n", target=500, max_tokens=800)

    assert len(chunks) == 1
    assert chunks[0].text == page.text.strip() and chunks[0].section == ("甲",)


def test_a_thin_section_between_substantial_ones_stands_alone():
    filler = lambda name: " ".join(f"{name}说明第{i:02d}句内容。" for i in range(14))  # noqa: E731
    page, chunks = chunks_of(
        f"## 配对\n\n{filler('配对步骤')}\n\n## 防水\n\n防护等级 IPX5。\n\n## 触控\n\n{filler('触控操作')}", target=500, max_tokens=800
    )

    waterproof = next(chunk for chunk in chunks if "IPX5" in chunk.text)
    assert len(chunks) == 3
    assert waterproof.text == page.text[waterproof.start : waterproof.end]
    assert waterproof.text.strip() == "## 防水\n\n防护等级 IPX5。"
    assert waterproof.section == ("防水",) and chunks.index(waterproof) == 1


def test_thin_sections_are_packed_together_but_never_into_a_substantial_one():
    page, chunks = chunks_of(
        "## 短一\n\n短一的内容。\n\n## 短二\n\n短二的内容。\n\n## 长节\n\n" + LONG_SENTENCES, target=500, max_tokens=800
    )

    assert chunks[0].text == page.text[: page.text.index("## 长节")].rstrip()
    assert chunks[0].section == ("短一",)
    assert chunks[1].text.startswith("## 长节") and chunks[1].section == ("长节",)


def test_tables_are_cut_only_between_whole_rows():
    rows = "".join(f"| 第{i:02d}项 | 数值{i:02d} |\n" for i in range(20))
    page, chunks = chunks_of("# 文档\n\n## 参数\n\n| 项目 | 数值 |\n| --- | --- |\n" + rows, target=40, max_tokens=80)

    table_chunks = [chunk for chunk in chunks if "| 数值" in chunk.text]
    assert len(table_chunks) > 1 and all(chunk.kind == "table" for chunk in table_chunks)
    assert "第00项" in table_chunks[0].text and "第19项" in table_chunks[-1].text
    for chunk in table_chunks:
        assert all(line.startswith("|") for line in chunk.text.split("\n") if "|" in line)
    assert_anchors(page, chunks)


def test_a_heading_with_no_content_leaves_no_chunk_behind():
    text = "".join(f"这是第{i:02d}句测试内容。" for i in range(10))
    pages = [
        Page(1, text, [Unit(a, b, "text", ("甲",)) for a, b in sentence_spans(text)]),
        Page(2, "下一节标题", [Unit(0, 6, "heading", ("下一节标题",))]),
    ]

    chunks = build_chunks(ParsedDoc("t", "pdf", pages), target=500, max_tokens=800, overlap=0.15)

    assert [(chunk.page_no, chunk.section) for chunk in chunks] == [(1, ("甲",))]


def test_chunks_never_span_two_pages():
    pages = [
        Page(1, "第一节第一句。第一节第二句。", [Unit(0, 7, "text", ("甲",)), Unit(7, 14, "text", ("甲",))]),
        Page(2, "第二节第一句。", [Unit(0, 7, "text", ("乙",))]),
    ]

    chunks = build_chunks(ParsedDoc("t", "pdf", pages), target=500, max_tokens=800, overlap=0.15)

    assert [(chunk.page_no, chunk.page_ordinal) for chunk in chunks] == [(1, 0), (2, 1)]
    assert [chunk.text for chunk in chunks] == ["第一节第一句。第一节第二句。", "第二节第一句。"]


def test_pdf_chunks_carry_their_page_and_section(tmp_path):
    path = tmp_path / "specs.pdf"
    two_page_pdf(path)
    doc = parse_pdf(path.read_bytes(), "specs", 800)

    chunks = build_chunks(doc, target=500, max_tokens=800, overlap=0.15)

    assert [(chunk.page_no, chunk.kind, chunk.section) for chunk in chunks] == [
        (1, "table", ("产品参数表", "概述")),
        (2, "text", ("产品参数表", "质保")),
    ]
    assert_anchors(doc.pages[0], chunks[:1])
    assert_anchors(doc.pages[1], chunks[1:])
