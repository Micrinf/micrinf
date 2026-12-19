"""Draws three denser synthetic A4 pages at 150 dpi (1240 x 1754) and writes the text of every block next to them
(`<name>.txt`, blocks separated by a blank line) for an eyeball comparison. Dev-only.

usage: python make_dense_pages.py OUT_DIR
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

EN = "/System/Library/Fonts/Helvetica.ttc"
KO = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
SERIF = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
W, H, M = 1240, 1754, 90


def font(path, size, index=0):
    return ImageFont.truetype(path, size, index=index)


def wrap(d, text, f, width):
    lines, cur = [], ""
    for word in text.split(" "):
        t = (cur + " " + word).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


class Page:
    def __init__(self):
        self.im = Image.new("RGB", (W, H), "white")
        self.d = ImageDraw.Draw(self.im)
        self.blocks = []

    def para(self, x, y, width, text, f, gap=8):
        for line in wrap(self.d, text, f, width):
            self.d.text((x, y), line, font=f, fill=0)
            y += f.size + gap
        self.blocks.append(text)
        return y + 24

    def title(self, x, y, text, f):
        self.d.text((x, y), text, font=f, fill=0)
        self.blocks.append(text)
        return y + f.size + 30

    def table(self, x, y, rows, widths, f):
        ch = f.size + 20
        for r in rows:
            cx = x
            for c, w in zip(r, widths):
                self.d.rectangle([cx, y, cx + w, y + ch], outline=0, width=2)
                self.d.text((cx + 10, y + 10), c, font=f, fill=0)
                cx += w
            y += ch
        self.blocks.append("TABLE: " + " / ".join(" | ".join(r) for r in rows))
        return y + 30

    def save(self, out, name):
        self.im.save(os.path.join(out, name + ".png"))
        open(os.path.join(out, name + ".txt"), "w").write("\n\n".join(self.blocks) + "\n")


def lorem_en(n):
    s = [
        "The scheduler keeps every request in a queue and admits a new one only when the cache has room for its prompt.",
        "Decoding reads each weight once per step, so the speed of a step is set by memory bandwidth and not by arithmetic.",
        "A prompt that was seen before is not computed again: its keys and values are found in the prefix cache.",
        "When the conversation grows past the memory that is free, old pages of the cache are written to disk and read back on demand.",
        "Quantisation trades a little accuracy for a smaller model; the loss is measured against the original weights.",
        "Speculative decoding drafts several tokens at once and keeps those that the full model would have chosen itself.",
    ]
    return " ".join(s[i % len(s)] for i in range(n))


def page1(out):
    p = Page()
    t = font(EN, 54, 1)
    h = font(EN, 34, 1)
    b = font(EN, 25)
    y = p.title(M, 80, "Running Language Models on a Laptop", t)
    y = p.para(M, y, W - 2 * M, "A short technical note on memory, caching and speed", font(EN, 28), 8)
    colw = (W - 2 * M - 50) // 2
    y0 = y
    ya = p.title(M, y0, "1 Introduction", h)
    ya = p.para(M, ya, colw, lorem_en(3), b)
    ya = p.para(M, ya, colw, lorem_en(4), b)
    ya = p.title(M, ya, "2 Method", h)
    ya = p.para(M, ya, colw, lorem_en(5), b)
    yb = p.title(M + colw + 50, y0, "3 Results", h)
    yb = p.para(M + colw + 50, yb, colw, lorem_en(4), b)
    yb = p.para(M + colw + 50, yb, colw, lorem_en(3), b)
    yb = p.para(M + colw + 50, yb, colw, lorem_en(5), b)
    y = max(ya, yb) + 10
    p.table(M, y, [["Format", "Size", "Speed", "Quality"], ["Original", "70 GB", "9 tok/s", "100 %"], ["Medium", "46 GB", "58 tok/s", "99 %"], ["Small", "25 GB", "71 tok/s", "96 %"]], [300, 220, 260, 260], font(EN, 26))
    p.save(out, "dense1")


def page2(out):
    p = Page()
    t = font(KO, 50, 6)
    h = font(KO, 34, 6)
    k = font(KO, 27)
    e = font(EN, 26)
    y = p.title(M, 80, "문서 인식 시스템 개요", t)
    y = p.title(M, y, "1. 구성", h)
    y = p.para(M, y, W - 2 * M, "이 시스템은 두 개의 모델로 이루어져 있다. 첫 번째 모델은 페이지에서 제목, 본문, 표, 수식의 위치를 찾고 읽는 순서를 정한다. 두 번째 모델은 찾은 영역을 하나씩 잘라서 글자로 바꾼다.", k)
    y = p.para(M, y, W - 2 * M, "Both models run on the same laptop without a network connection, so the documents never leave the machine. The layout model is small and fast; the recognition model does most of the work.", e)
    y = p.title(M, y, "2. 속도", h)
    y = p.para(M, y, W - 2 * M, "한 페이지를 읽는 데 걸리는 시간은 영역의 수와 글자의 양에 따라 달라진다. 영역을 한꺼번에 처리하면 모델의 가중치를 한 번만 읽으면 되므로 훨씬 빠르다.", k)
    y = p.table(M, y, [["항목", "Item", "시간 (s)"], ["레이아웃", "Layout", "0.4"], ["인식", "Recognition", "6.1"], ["조립", "Assembly", "0.01"]], [300, 300, 260], font(KO, 26))
    sf = font(SERIF, 46)
    p.d.text((M + 40, y + 10), "x = (-b +- sqrt(b2 - 4ac)) / 2a", font=sf, fill=0)
    p.blocks.append("FORMULA: x = (-b +- sqrt(b^2 - 4ac)) / 2a")
    y += 110
    y = p.title(M, y, "3. 결론", h)
    y = p.para(M, y, W - 2 * M, "작은 모델 두 개로도 표와 수식이 섞인 문서를 충분히 읽을 수 있다. The result is a Markdown file in reading order.", k)
    p.save(out, "dense2")


def page3(out):
    p = Page()
    t = font(EN, 48, 1)
    h = font(EN, 32, 1)
    b = font(EN, 24)
    y = p.title(M, 80, "Quarterly Report", t)
    y = p.para(M, y, W - 2 * M, lorem_en(5), b)
    y = p.title(M, y, "Revenue by region", h)
    y = p.table(M, y, [["Region", "Q1", "Q2", "Q3", "Q4"], ["North", "120", "135", "150", "162"], ["South", "98", "101", "117", "125"], ["East", "143", "139", "160", "171"], ["West", "76", "88", "93", "104"]], [260, 190, 190, 190, 190], font(EN, 26))
    y = p.title(M, y, "Notes", h)
    for i in range(3):
        y = p.para(M, y, W - 2 * M, lorem_en(4 + i), b)
    p.save(out, "dense3")


out = sys.argv[1]
os.makedirs(out, exist_ok=True)
page1(out)
page2(out)
page3(out)
