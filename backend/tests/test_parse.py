import pymupdf
import pytest

from app.parse import ParseError, _clean, _contains, parse_file, parse_markdown, parse_pdf, parse_text
from pdf_factory import raw_pdf, ruled_table, two_page_pdf, write_pdf

MANUAL = """# 星岚耳机 X3 用户手册

## 规格表

| 项目 | 参数 |
| --- | --- |
| 单次续航 | 8 小时 |
| 防护等级 | IPX5 |

## 首次配对

打开充电仓。按住配对键 3 秒。

```python
print("hello")
```

## 保修

整机保修 12 个月。
"""


def assert_anchors_are_exact(page) -> None:
    """Every unit is a real slice of the page text, and no visible character is left out."""
    covered = set()
    for unit in page.units:
        text = page.text[unit.start : unit.end]
        assert text.strip(), unit
        covered.update(range(unit.start, unit.end))
    dropped = [ch for i, ch in enumerate(page.text) if not ch.isspace() and i not in covered]
    assert dropped == []


# --------------------------------------------------------------------------- Markdown / text


def test_markdown_builds_heading_paths_and_keeps_tables_whole():
    doc = parse_markdown(MANUAL, "fallback", max_tokens=800)

    assert doc.title == "星岚耳机 X3 用户手册"
    assert doc.kind == "markdown" and [page.number for page in doc.pages] == [None]
    page = doc.pages[0]
    assert_anchors_are_exact(page)

    tables = [unit for unit in page.units if unit.kind == "table"]
    assert len(tables) == 1
    table_text = page.text[tables[0].start : tables[0].end]
    assert table_text == "| 项目 | 参数 |\n| --- | --- |\n| 单次续航 | 8 小时 |\n| 防护等级 | IPX5 |"
    assert tables[0].section == ("星岚耳机 X3 用户手册", "规格表")

    headings = [(unit.kind, page.text[unit.start : unit.end], unit.section) for unit in page.units if unit.kind == "heading"]
    assert headings[:2] == [
        ("heading", "# 星岚耳机 X3 用户手册", ("星岚耳机 X3 用户手册",)),
        ("heading", "## 规格表", ("星岚耳机 X3 用户手册", "规格表")),
    ]

    code = [unit for unit in page.units if unit.kind == "code"]
    assert len(code) == 1 and 'print("hello")' in page.text[code[0].start : code[0].end]


def test_sibling_headings_are_siblings_even_without_a_parent():
    markdown = "## 甲\n\n### 甲一\n\n甲一的内容。\n\n## 乙\n\n### 乙一\n\n乙一的内容。\n\n## 丙\n\n丙的内容。\n"

    doc = parse_markdown(markdown, "t", 800)

    sections = [unit.section for unit in doc.pages[0].units if unit.kind == "text"]
    assert sections == [("甲", "甲一"), ("乙", "乙一"), ("丙",)]
    assert doc.title == "甲"


def test_oversized_markdown_table_is_cut_into_whole_rows():
    rows = "".join(f"| 第{i:02d}项 | 数值{i:02d} |\n" for i in range(20))

    doc = parse_markdown("| 项目 | 数值 |\n| --- | --- |\n" + rows, "t", max_tokens=40)

    table_units = [unit for unit in doc.pages[0].units if unit.kind == "table"]
    assert len(table_units) > 1
    for unit in table_units:
        rows_in_unit = doc.pages[0].text[unit.start : unit.end].strip().split("\n")
        assert all(row.startswith("|") for row in rows_in_unit)


def test_plain_text_is_split_by_sentence_and_line():
    doc = parse_text("第一句话。\n\n第二句话！第三句", "笔记")

    page = doc.pages[0]
    assert doc.title == "笔记" and page.number is None
    assert_anchors_are_exact(page)
    assert [page.text[u.start : u.end].strip() for u in page.units] == ["第一句话。", "第二句话！", "第三句"]


# --------------------------------------------------------------------------- PDF


def test_pdf_keeps_page_numbers_heading_paths_and_tables(tmp_path):
    path = tmp_path / "specs.pdf"
    two_page_pdf(path)

    doc = parse_pdf(path.read_bytes(), "fallback", max_tokens=800)

    assert doc.title == "产品参数表" and [page.number for page in doc.pages] == [1, 2]
    for page in doc.pages:
        assert_anchors_are_exact(page)

    first, second = doc.pages
    table_units = [unit for unit in first.units if unit.kind == "table"]
    assert len(table_units) == 1
    table_text = first.text[table_units[0].start : table_units[0].end]
    assert "X100 | 4180 mAh | 6.1 英寸" in table_text and "X300 | 5160 mAh | 6.7 英寸" in table_text
    assert table_units[0].section == ("产品参数表", "概述")

    warranty = [unit for unit in second.units if "36 个月" in second.text[unit.start : unit.end]]
    assert warranty[0].section == ("产品参数表", "质保")
    assert {second.text[u.start : u.end].strip() for u in second.units} == {"质保", "所有型号均提供 36 个月质保。"}


def test_pdf_survives_wrapped_titles_bullets_page_frames_and_invisible_characters(tmp_path):
    path = tmp_path / "quirks.pdf"

    def draw(page, put):
        page.draw_rect(pymupdf.Rect(29, 28, 568, 814))
        put(72, 97, "大标题的第一行比较长", 25.5)
        put(72, 138, "所以折到了第二行", 25.5)
        put(72, 190, "这是一段正文，用来确定正文的字号大小。", 12)
        put(72, 232, "第二节", 16.5)
        put(60, 250, "•", 16.5)
        put(72, 250, "零宽\u200b空格应该被清掉，项目符号也不是标题。", 12)
        ruled_table(page, put, 300, [["型号", "容量"], ["X100", "4180"]])

    raw_pdf(path, draw)

    doc = parse_pdf(path.read_bytes(), "quirks", 800)

    page = doc.pages[0]
    assert doc.title == "大标题的第一行比较长所以折到了第二行"
    headings = [(page.text[unit.start : unit.end], unit.section) for unit in page.units if unit.kind == "heading"]
    assert headings == [
        ("大标题的第一行比较长所以折到了第二行", ("大标题的第一行比较长所以折到了第二行",)),
        ("第二节", ("大标题的第一行比较长所以折到了第二行", "第二节")),
    ]
    assert "\u200b" not in page.text and "\x00" not in page.text and "零宽空格应该被清掉" in page.text
    assert all("•" != page.text[unit.start : unit.end].strip() for unit in page.units)
    assert sum(unit.kind == "table" for unit in page.units) == 1
    assert_anchors_are_exact(page)


def test_invisible_characters_are_removed_from_pdf_text():
    assert _clean("零宽\u200b空格\u200c格\x00式\ufeff") == "零宽空格格式"


def test_a_page_frame_around_a_table_does_not_swallow_it():
    frame, table, below = (29, 28, 568, 814), (29, 73, 556, 374), (29, 495, 556, 814)

    assert _contains(frame, table) and _contains(frame, below)
    assert not _contains(table, frame) and not _contains(table, table) and not _contains(below, table)


def test_oversized_pdf_table_is_cut_at_row_boundaries(tmp_path):
    path = tmp_path / "big.pdf"
    rows = [["型号", "说明"]] + [[f"X{n:03d}", f"第{n:02d}号型号的说明"] for n in range(12)]

    write_pdf(path, [{"title": "大表", "sections": [], "table": rows}])

    doc = parse_pdf(path.read_bytes(), "big", max_tokens=20)

    page = doc.pages[0]
    assert_anchors_are_exact(page)
    table_units = [unit for unit in page.units if unit.kind == "table"]
    assert len(table_units) > 1
    assert all(page.text[unit.start : unit.end].strip() for unit in table_units)


def test_pdf_without_a_text_layer_is_reported_as_scanned(tmp_path):
    blank = tmp_path / "blank.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(blank)

    with pytest.raises(ParseError, match="扫描件"):
        parse_pdf(blank.read_bytes(), "scan", 800)


def test_encrypted_and_unsupported_files_raise_parse_error(tmp_path):
    source, encrypted = tmp_path / "source.pdf", tmp_path / "locked.pdf"
    write_pdf(source, [{"title": "标题", "sections": []}])
    pymupdf.open(source).save(encrypted, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")

    with pytest.raises(ParseError, match="加密"):
        parse_file(encrypted, encrypted.read_bytes(), 800)
    with pytest.raises(ParseError, match="不支持的文件类型"):
        parse_file(tmp_path / "archive.zip", b"PK", 800)
