"""--format markdown: Markdown built from the blocks the layout model finds (--layout, full reader only).

Headings and paragraphs come from the block labels. A table block becomes a pipe table:
- cells: each reader line is cut, using its character boxes, at gaps wider than 0.8 of its height and between two figures
  (or a figure and a sign), so a typewritten row read as one line still gives one cell per figure;
- rows: cells whose vertical middles fall inside each other's height;
- value columns: figures are right-aligned, so figures whose right edges line up (within one line height) on two or more
  rows make a column; a figure read as one line with its label is cut off when it ends on such an edge. A lone $, € or £
  joins the figure after it, and so does a lone + or - within two line heights of it that is not itself on a column's
  right edge (there it stands for nothing, like --);
- everything else goes by its middle. Each value column has a band, from the right edge of the column before it to its
  own; the first column's band reaches left to its leftmost figure or sign, and as far as the second column's band is
  wide unless that would reach the labels on rows with figures. A cell whose middle is left of that is a label, and labels get columns from the white gaps that run
  through all of them; any other cell (headers, dates, stray figures) goes to the value column whose band holds its middle.
  A header spanning several columns lands in the one under its middle; a table with no value column keeps the gap rule.
Check tables against the page.
"""
import re

HEADINGS = {"Title": "# ", "Section-header": "## "}
GAP = 6.0  # points of white between two label columns
FIGURE = re.compile(r"[-+−]?[$€£]?[-+−]?\(?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?\)?%?")
NIL = re.compile(r"[-–—]{1,3}")  # a dash that stands for nothing
SIGNS, CURRENCY = {"$", "€", "£", "+", "-", "−"}, {"$", "€", "£"}


def is_figure(text):
    return bool(FIGURE.fullmatch(text))


def is_mark(word):  # a figure, a nil dash or a sign: never part of a label
    return is_figure(word) or bool(NIL.fullmatch(word)) or word in SIGNS


def cut(line, chars):
    """One reader line and its character boxes -> its cells."""
    words, (_, y0, _, y1) = line["text"].split(), line["box"]
    if len(words) < 2 or len(chars) != sum(map(len, words)):
        return [{"text": line["text"], "box": list(line["box"])}]
    out, k = [], 0
    for w in words:
        x0, x1 = chars[k]["box"][0], chars[k + len(w) - 1]["box"][2]; k += len(w)
        if out and x0 - out[-1]["box"][2] <= 0.8 * (y1 - y0) and not (is_mark(out[-1]["text"].split()[-1]) and is_mark(w)):
            out[-1]["text"] += " " + w; out[-1]["box"][2] = x1; out[-1]["words"].append((x0, x1))
        else:
            out.append({"text": w, "box": [x0, y0, x1, y1], "words": [(x0, x1)]})
    return out


def gap_columns(cells):
    """x-ranges covered by some cell, merged where less than GAP apart."""
    spans = []
    for x0, x1 in sorted((c["box"][0], c["box"][2]) for c in cells):
        if spans and x0 - spans[-1][1] < GAP:
            spans[-1][1] = max(spans[-1][1], x1)
        else:
            spans.append([x0, x1])
    return spans


def table(cells):
    """cells: [{"text", "box"}] of one table block -> lines of a pipe table."""
    rows = []  # cells whose vertical middles fall inside each other's height
    for c in sorted(cells, key=lambda c: (c["box"][1] + c["box"][3]) / 2):
        mid = (c["box"][1] + c["box"][3]) / 2
        if rows and rows[-1]["y0"] <= mid <= rows[-1]["y1"]:
            rows[-1]["cells"].append(c)
        else:
            rows.append({"y0": c["box"][1], "y1": c["box"][3], "cells": [c]})
    tol = sorted(c["box"][3] - c["box"][1] for c in cells)[len(cells) // 2]
    figures = sorted(((c["box"][2], n, c) for n, r in enumerate(rows) for c in r["cells"] if is_figure(c["text"])), key=lambda t: t[0])
    groups = []  # figures whose right edges line up
    for x1, n, c in figures:
        if groups and x1 - groups[-1][-1][0] <= tol:
            groups[-1].append((x1, n, c))
        else:
            groups.append([(x1, n, c)])
    need = min(2, len({n for _, n, _ in figures}))
    edges = []
    for g in (g for g in groups if len({n for _, n, _ in g}) >= need > 0):
        for _, _, c in g:
            c["col"] = len(edges)
        edges.append(max(x1 for x1, _, _ in g))
    for r in rows:  # a label's last word that is a figure ending on a column's right edge belongs to that column
        for c in list(r["cells"]):
            words = c["text"].split()
            on = [i for i, e in enumerate(edges) if abs(c["box"][2] - e) <= tol]
            if "col" not in c and len(c.get("words", ())) > 1 and is_figure(words[-1]) and on:
                (a, b), (_, end) = c["words"][-1], c["words"][-2]
                r["cells"].append({"text": words[-1], "box": [a, c["box"][1], b, c["box"][3]], "col": on[0]})
                c["text"], c["box"], c["words"] = " ".join(words[:-1]), [c["box"][0], c["box"][1], end, c["box"][3]], c["words"][:-1]
    for r in rows:  # a lone sign joins the figure after it
        line = sorted(r["cells"], key=lambda c: c["box"][0])
        for a, b in zip(line, line[1:]):
            sign = a["text"] in CURRENCY or (b["box"][0] - a["box"][2] <= 2 * tol and all(abs(a["box"][2] - e) > tol for e in edges))
            if a["text"] in SIGNS and is_figure(b["text"]) and sign:
                b["text"], b["box"] = a["text"] + b["text"], [a["box"][0], *b["box"][1:]]; a["text"] = ""
        r["cells"] = [c for c in line if c["text"]]
    left = min((c["box"][0] for r in rows for c in r["cells"] if "col" in c), default=float("inf"))
    if len(edges) > 1:  # the first column's band is at least as wide as the second's, short of the labels beside figures
        labels = max((c["box"][2] for r in rows if any("col" in c for c in r["cells"]) for c in r["cells"] if "col" not in c and not is_mark(c["text"]) and c["box"][0] < left), default=-1e9)
        left = max(labels, min(left, 2 * edges[0] - edges[1]))
    mid = lambda c: (c["box"][0] + c["box"][2]) / 2
    spans = gap_columns([c for r in rows for c in r["cells"] if "col" not in c and mid(c) < left])

    def column(c):
        if "col" in c:
            return len(spans) + c["col"]
        if mid(c) < left:
            return next(i for i, (x0, x1) in enumerate(spans) if x0 <= c["box"][0] <= x1)
        return len(spans) + next((i for i, e in enumerate(edges) if mid(c) <= e), len(edges) - 1)

    out = []
    for row in rows:
        texts = [""] * (len(spans) + len(edges))
        for c in row["cells"]:
            i = column(c)
            texts[i] = (texts[i] + " " + c["text"]).strip().replace("|", "\\|")
        out.append("| " + " | ".join(texts) + " |")
        if len(out) == 1:
            out.append("|" + " --- |" * len(texts))
    return out


def page(record):
    """One page record with "blocks" -> its Markdown."""
    lines, parts = record.get("lines") or [], []
    chars = {}
    for c in record.get("chars") or []:
        if "line" in c and not c.get("dropped"):
            chars.setdefault(c["line"], []).append(c)
    for block in record.get("blocks") or []:
        ids = [i for i in block["lines"] if isinstance(i, int) and i < len(lines) and lines[i].get("text")]
        if not ids:
            continue
        if block["label"] == "Table":
            parts.append("\n".join(table([c for i in ids for c in cut(lines[i], chars.get(i, []))])))
        elif block["label"] == "List-item":
            parts.append("- " + " ".join(lines[i]["text"] for i in ids))
        else:
            parts.append(HEADINGS.get(block["label"], "") + " ".join(lines[i]["text"] for i in ids))
    return "\n\n".join(parts) if parts else record.get("text", "")
