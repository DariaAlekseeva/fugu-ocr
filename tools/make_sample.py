#!/usr/bin/env python3
"""Write the sample statement that `fugu-ocr demo` reads: src/fugu_ocr/sample/statement.pdf.

A one-page income statement of a company that does not exist, with invented figures. Standard library only.
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "src" / "fugu_ocr" / "sample" / "statement.pdf"
WIDTHS = {**{c: 556 for c in "0123456789"}, ",": 278, ".": 278, "(": 333, ")": 333, "-": 333, " ": 278, "%": 889}  # Helvetica

ROWS = [  # label, 2025, 2024, bold
    ("Revenue", "48,216.4", "44,903.7", False),
    ("Cost of sales", "(29,871.0)", "(28,140.2)", False),
    ("Gross profit", "18,345.4", "16,763.5", True),
    None,
    ("Distribution costs", "(4,612.8)", "(4,377.1)", False),
    ("Administrative expenses", "(6,095.3)", "(5,842.6)", False),
    ("Other operating income", "318.5", "276.0", False),
    ("Operating profit", "7,955.8", "6,819.8", True),
    None,
    ("Finance income", "142.6", "97.3", False),
    ("Finance costs", "(1,208.9)", "(1,311.4)", False),
    ("Profit before tax", "6,889.5", "5,605.7", True),
    ("Income tax expense", "(1,653.5)", "(1,373.4)", False),
    ("Profit for the year", "5,236.0", "4,232.3", True),
    None,
    ("Basic earnings per share (pence)", "41.9", "33.9", False),
    ("Operating margin", "16.5%", "15.2%", False),
]


def text(x, y, s, size=10, bold=False, right=False):
    if right:
        x -= sum(WIDTHS.get(c, 556) for c in s) * size / 1000
    s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /F{2 if bold else 1} {size} Tf {x:.2f} {y:.2f} Td ({s}) Tj ET"


def rule(y, x0=72, x1=540, w=0.5):
    return f"{w} w {x0} {y} m {x1} {y} l S"


def page():
    ops = [text(72, 730, "Larkspur & Vane Holdings plc", 16, bold=True),
           text(72, 708, "Consolidated income statement", 12, bold=True),
           text(72, 692, "For the year ended 31 December 2025. In thousands of pounds, except per share amounts."),
           text(440, 660, "2025", bold=True, right=True), text(540, 660, "2024", bold=True, right=True), rule(654, w=1)]
    y = 636
    for row in ROWS:
        if row is None:
            y -= 8; continue
        label, a, b, bold = row
        if bold:
            ops.append(rule(y + 12, 360))
        ops += [text(72, y, label, bold=bold), text(440, y, a, bold=bold, right=True), text(540, y, b, bold=bold, right=True)]
        y -= 18
    ops += [rule(y + 8, w=1),
            text(72, y - 14, "Revenue grew by 7.4% and profit for the year by 23.7%. The directors propose a final dividend of", 9),
            text(72, y - 26, "12.5 pence per share. This statement is a sample made for Fugu OCR; the company and its figures are invented.", 9)]
    return "\n".join(ops)


def pdf(stream):
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>",
            f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out)); out += f"{i} 0 obj\n{o}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(pdf(page()))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
