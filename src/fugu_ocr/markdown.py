"""--format markdown: Markdown built from the blocks the layout model finds (--layout, full reader only).

Headings and paragraphs come from the block labels. A table block becomes a pipe table: its lines are grouped into rows
by height on the page and into columns by the gaps that run through the whole table, so a cell that spans columns lands
in the first of them and a table without clear gaps comes out with too few columns. Check tables against the page.
"""
HEADINGS = {"Title": "# ", "Section-header": "## "}
GAP = 6.0  # points of white between two columns


def table(cells):
    """cells: [{"text", "box"}] of one table block -> lines of a pipe table."""
    spans = []  # x-ranges covered by some cell, merged: the columns
    for x0, x1 in sorted((c["box"][0], c["box"][2]) for c in cells):
        if spans and x0 - spans[-1][1] < GAP:
            spans[-1][1] = max(spans[-1][1], x1)
        else:
            spans.append([x0, x1])
    rows = []  # cells whose vertical middles fall inside each other's height
    for c in sorted(cells, key=lambda c: (c["box"][1] + c["box"][3]) / 2):
        mid = (c["box"][1] + c["box"][3]) / 2
        if rows and rows[-1]["y0"] <= mid <= rows[-1]["y1"]:
            rows[-1]["cells"].append(c)
        else:
            rows.append({"y0": c["box"][1], "y1": c["box"][3], "cells": [c]})
    out = []
    for row in rows:
        texts = [""] * len(spans)
        for c in sorted(row["cells"], key=lambda c: c["box"][0]):
            col = next(i for i, (x0, x1) in enumerate(spans) if x0 <= c["box"][0] <= x1)
            texts[col] = (texts[col] + " " + c["text"]).strip().replace("|", "\\|")
        out.append("| " + " | ".join(texts) + " |")
        if len(out) == 1:
            out.append("|" + " --- |" * len(spans))
    return out


def page(record):
    """One page record with "blocks" -> its Markdown."""
    lines, parts = record.get("lines") or [], []
    for block in record.get("blocks") or []:
        cells = [lines[i] for i in block["lines"] if isinstance(i, int) and i < len(lines) and lines[i].get("text")]
        if not cells:
            continue
        if block["label"] == "Table":
            parts.append("\n".join(table(cells)))
        elif block["label"] == "List-item":
            parts.append("- " + " ".join(c["text"] for c in cells))
        else:
            parts.append(HEADINGS.get(block["label"], "") + " ".join(c["text"] for c in cells))
    return "\n\n".join(parts) if parts else record.get("text", "")
