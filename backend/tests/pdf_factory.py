"""Builds small Chinese-language PDFs for tests: headings, body text and ruled tables."""

import pymupdf

FONT = pymupdf.Font("cjk")
COLS = [72, 212, 352, 492]


def raw_pdf(path, draw) -> None:
    """Create a one-page PDF and let `draw(page, put)` place content; `put(x, y, text, size)` writes a line."""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_font(fontname="cjk", fontbuffer=FONT.buffer)

    def put(x: float, y: float, text: str, size: float) -> None:
        page.insert_text((x, y), text, fontsize=size, fontname="cjk")

    draw(page, put)
    document.save(path)


def ruled_table(page, put, top: float, rows: list[list[str]]) -> float:
    """Draw a grid table and return the y coordinate of its bottom edge."""
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            put(COLS[c] + 6, top + r * 26 + 17, cell, 10.5)
    bottom = top + len(rows) * 26
    for x in COLS:
        page.draw_line((x, top), (x, bottom))
    for r in range(len(rows) + 1):
        page.draw_line((COLS[0], top + r * 26), (COLS[-1], top + r * 26))
    return bottom


def write_pdf(path, pages: list[dict]) -> None:
    """Each page: {"title", "sections": [(heading, [paragraphs])], "table": [[cells]] | None}."""
    document = pymupdf.open()
    for spec in pages:
        page = document.new_page(width=595, height=842)
        page.insert_font(fontname="cjk", fontbuffer=FONT.buffer)

        def put(x: float, y: float, text: str, size: float) -> None:
            page.insert_text((x, y), text, fontsize=size, fontname="cjk")

        y = 90
        put(72, y, spec["title"], 18)
        for heading, paragraphs in spec["sections"]:
            y += 32
            put(72, y, heading, 14)
            for paragraph in paragraphs:
                y += 20
                put(72, y, paragraph, 10.5)
        if spec.get("table"):
            ruled_table(page, put, y + 20, spec["table"])
        put(290, 815, str(len(document)), 10)
    document.save(path)


def two_page_pdf(path) -> None:
    write_pdf(
        path,
        [
            {
                "title": "产品参数表",
                "sections": [("概述", ["本手册列出三款型号的关键参数。"])],
                "table": [["型号", "电池容量", "屏幕"], ["X100", "4180 mAh", "6.1 英寸"], ["X300", "5160 mAh", "6.7 英寸"]],
            },
            {"title": "", "sections": [("质保", ["所有型号均提供 36 个月质保。"])]},
        ],
    )
