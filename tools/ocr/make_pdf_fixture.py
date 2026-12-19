#!/usr/bin/env python3
"""Writes crates/micrinf-ocr/tests/fixtures/pages.pdf: a small synthetic PDF with no private content, for the PDF
renderer's tests. Hand-written PDF 1.4 (standard Helvetica, no embedded fonts), four pages:
  1. US Letter (612 x 792 pt), black text "Page one" and a filled black square at the lower left;
  2. A5 landscape-shaped media box (400 x 200 pt), text "Page two";
  3. US Letter with /Rotate 90, text "Page three" and the same square (turned to the upper left);
  4. media box 612 x 792 with a CropBox of 300 x 100 at (50, 600), text inside the crop box "Page four".
Usage: tools/ocr/make_pdf_fixture.py [OUT]
"""
import sys
from pathlib import Path

PAGES = [
    dict(box=(0, 0, 612, 792), text="Page one", at=(72, 700), square=True),
    dict(box=(0, 0, 400, 200), text="Page two", at=(40, 100)),
    dict(box=(0, 0, 612, 792), text="Page three", at=(72, 700), rotate=90, square=True),
    dict(box=(0, 0, 612, 792), crop=(50, 600, 350, 700), text="Page four", at=(60, 650)),
]


def build() -> bytes:
    objs = {}  # number -> bytes
    n_font = 3
    objs[n_font] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    kids = []
    num = 4
    for p in PAGES:
        content = "BT /F1 36 Tf %d %d Td (%s) Tj ET\n" % (*p["at"], p["text"])
        if p.get("square"):
            content += "0 g 36 36 72 72 re f\n"
        c = content.encode()
        n_content, n_page = num, num + 1
        num += 2
        objs[n_content] = b"<< /Length %d >>\nstream\n" % len(c) + c + b"endstream"
        extra = ""
        if "crop" in p:
            extra += " /CropBox [%d %d %d %d]" % p["crop"]
        if "rotate" in p:
            extra += " /Rotate %d" % p["rotate"]
        objs[n_page] = (
            "<< /Type /Page /Parent 2 0 R /MediaBox [%d %d %d %d]%s /Contents %d 0 R "
            "/Resources << /Font << /F1 %d 0 R >> >> >>" % (*p["box"], extra, n_content, n_font)
        ).encode()
        kids.append("%d 0 R" % n_page)
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[2] = ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(kids), len(PAGES))).encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for n in sorted(objs):
        offsets[n] = len(out)
        out += b"%d 0 obj\n" % n + objs[n] + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for n in sorted(objs):
        out += b"%010d 00000 n \n" % offsets[n]
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "crates/micrinf-ocr/tests/fixtures/pages.pdf"
    dest.write_bytes(build())
    print(dest)
