"""Draws the synthetic test pages (English, Korean, table, formula, one mixed page). Dev-only.

usage: python make_pages.py OUT_DIR
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

KO_FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
EN_FONT = "/System/Library/Fonts/Helvetica.ttc"
MATH_FONT = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"

EN = [
    "Reliable inference on a laptop depends on memory bandwidth more than on raw compute.",
    "Each generated token has to read the whole set of active weights once, so a smaller",
    "format means faster answers. The cache of past keys and values grows with the length of",
    "the conversation and is kept in pages that can be moved to disk when memory runs short.",
]
KO = [
    "문서 인식 모델은 한 장의 이미지에서 글자와 표, 수식을 읽어 낸다.",
    "먼저 페이지의 영역을 나누고, 각 영역을 읽는 순서대로 하나씩 인식한다.",
    "마지막으로 결과를 모아 마크다운 문서로 만든다.",
]


def font(path, size, index=0):
    return ImageFont.truetype(path, size, index=index)


def paragraph(lines, f, width, pad=24, gap=10, color=0):
    h = pad * 2 + sum(f.size + gap for _ in lines)
    im = Image.new("RGB", (width, h), "white")
    d = ImageDraw.Draw(im)
    y = pad
    for line in lines:
        d.text((pad, y), line, font=f, fill=color)
        y += f.size + gap
    return im


def table(f, pad=20):
    rows = [["Model", "Bits", "Speed"], ["Small", "4", "62 tok/s"], ["Large", "8", "31 tok/s"], ["Mixed", "6", "44 tok/s"]]
    cw, ch = [220, 120, 220], f.size + 24
    im = Image.new("RGB", (sum(cw) + 2 * pad, ch * len(rows) + 2 * pad), "white")
    d = ImageDraw.Draw(im)
    y = pad
    for r in rows:
        x = pad
        for c, w in zip(r, cw):
            d.rectangle([x, y, x + w, y + ch], outline=0, width=2)
            d.text((x + 12, y + 12), c, font=f, fill=0)
            x += w
        y += ch
    return im


def formula(size=44):
    f = font(MATH_FONT, size)
    fs = font(MATH_FONT, int(size * 0.6))
    im = Image.new("RGB", (620, 140), "white")
    d = ImageDraw.Draw(im)
    d.text((20, 40), "E = mc", font=f, fill=0)
    d.text((20 + d.textlength("E = mc", font=f), 30), "2", font=fs, fill=0)
    x = 300
    d.text((x, 40), "a", font=f, fill=0)
    d.text((x + 28, 62), "n", font=fs, fill=0)
    d.text((x + 55, 40), "= a", font=f, fill=0)
    d.text((x + 125, 62), "n-1", font=fs, fill=0)
    d.text((x + 175, 40), "+ 2", font=f, fill=0)
    return im


def main(out):
    os.makedirs(out, exist_ok=True)
    en, ko = font(EN_FONT, 30), font(KO_FONT, 30)
    pages = {
        "english": paragraph(EN, en, 1300),
        "korean": paragraph(KO, ko, 1200),
        "table": table(en),
        "formula": formula(),
    }
    page = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(page)
    d.text((60, 60), "Document Parsing on a Laptop", font=font(EN_FONT, 52, 1), fill=0)
    y = 160
    for im in (paragraph(EN, font(EN_FONT, 25), 1120), table(en), formula(), paragraph(KO, ko, 1120)):
        page.paste(im, (60, y))
        y += im.height + 40
    pages["page"] = page
    for k, im in pages.items():
        im.save(os.path.join(out, k + ".png"))
        print(k, im.size)


main(sys.argv[1])
