"""Regenerates data/docs/product-specs.pdf, the sample ruled-table PDF used by the eval set.

Usage: backend/.venv/bin/python scripts/make_sample_pdf.py
"""

from pathlib import Path

import pymupdf

TARGET = Path(__file__).resolve().parents[1] / "data" / "docs" / "product-specs.pdf"
FONT = pymupdf.Font("cjk")
COLS = [72, 182, 302, 422, 542]

PAGES = [
    {
        "title": "青云手机产品参数表",
        "sections": [
            ("概述", ["青云手机目前有三个在售型号，本表列出它们的关键参数。", "所有数据均来自实验室测试，实际使用体验可能有所不同。"])
        ],
    },
    {
        "title": "",
        "sections": [("型号对比", ["三个型号使用相同的充电器和保护壳。"])],
        "table": [
            ["型号", "屏幕", "电池容量", "处理器"],
            ["青云 X100", "6.1 英寸", "4180 mAh", "麒麟 Q7"],
            ["青云 X200", "6.4 英寸", "4760 mAh", "麒麟 Q8"],
            ["青云 X300", "6.7 英寸", "5160 mAh", "麒麟 Q9"],
        ],
    },
    {
        "title": "",
        "sections": [
            ("质保与售后", ["青云全系列手机提供 36 个月整机质保，电池提供 24 个月质保。", "意外保障服务青云 Care 需要在购机后 30 天内购买。"])
        ],
    },
]


def put(page, x, y, text, size):
    page.insert_text((x, y), text, fontsize=size, fontname="cjk")


def draw_table(page, top, rows):
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            put(page, COLS[c] + 6, top + r * 26 + 17, cell, 10.5)
    bottom = top + len(rows) * 26
    for x in COLS:
        page.draw_line((x, top), (x, bottom))
    for r in range(len(rows) + 1):
        page.draw_line((COLS[0], top + r * 26), (COLS[-1], top + r * 26))


def build(path=TARGET):
    document = pymupdf.open()
    for number, spec in enumerate(PAGES, start=1):
        page = document.new_page(width=595, height=842)
        page.insert_font(fontname="cjk", fontbuffer=FONT.buffer)
        y = 90
        if spec["title"]:
            put(page, 72, y, spec["title"], 18)
        for heading, paragraphs in spec["sections"]:
            y += 34
            put(page, 72, y, heading, 14)
            for paragraph in paragraphs:
                y += 22
                put(page, 72, y, paragraph, 10.5)
        if spec.get("table"):
            draw_table(page, y + 24, spec["table"])
        put(page, 290, 815, str(number), 10)
    document.subset_fonts()
    document.save(path, garbage=4, deflate=True)
    return path


if __name__ == "__main__":
    print(f"written: {build()}")
