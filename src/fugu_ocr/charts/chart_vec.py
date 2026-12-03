# Copied from the research chart reader (chart_vec.py, 3 Dec 2026) into fugu-ocr; changes: package-relative import, no PyMuPDF.
"""Vector chart reader: the numbers of a chart from a PDF page's drawing paths and its text layer. No learning.

    python -m fugu_ocr.charts.chart_vec file.pdf [page]   one JSON line per chart it can read (pages count from 0)
    charts(page) -> [(region, reading)]         every readable chart on a page: pdfgeom.page(path, i) (see pdfgeom.py)
    read(page, box) -> {"bars": [...], "lines": [...], "pie": [...], "scale": ..., "check": [agree, of], "notes": [...]}
                    or {"refused": why}

Every value carries the box of the mark it was read from. "measured" is always what the geometry says, an
estimate; "printed" is the number printed beside the mark, if any, and "agrees" says whether the two match.
"scale" is the bars' when there are bars; "lines_scale" is given too when the lines were read on another.
"value" is the measured one when the scale came from the axis ticks. When there is no axis and the scale was
fitted from the printed numbers themselves, "value" is the printed number where it fits and the measured one
where it does not. "notes" are warnings and should be shown with the values. It refuses rather than guess;
on public reports it reads between a third and a half of the charts (see NOTES.md, 23 Nov).
Licence: the page is read through pdfgeom.py on pypdfium2 (BSD-3 / Apache-2.0), a clean-room layer
(research_notes/charts_cleanroom.md); no AGPL library is imported. Needs pypdfium2 only."""
import bisect, math, os, re, statistics, sys, json
from . import pdfgeom
from .pdfgeom import Rect, Point

NUM = re.compile(r"[-+]?(\d[\d.,]*|[.,]\d+)")
SIGNS = ("-", "+", "−", "–")


def parse(s, dot_thousands=False):
    """A printed number -> (value, half of its last printed digit), or None.
    Handles − (9,015) $(50) 1,234 1.234.567 61 510 (a plain, no-break, thin or narrow no-break space) 3,5 12%.
    347.375 is 347 and a bit unless dot_thousands says this page writes thousands with a dot; 0.050 and 0,050 are always
    decimals."""
    t = s.strip().replace("−", "-").replace("–", "-")
    t = re.sub(r"(?<=\d)[ \u00a0\u2009\u202f](?=\d{3}(?!\d))", "", t).strip("%$€£¥ ")       # 61 510: plain, no-break, thin or narrow no-break space, three digits after each
    neg = t.startswith("(") and t.endswith(")")
    t = re.sub(r"^([-+]?)[$€£¥ ]+", r"\1", t.strip("()")).strip("%$€£¥ ").rstrip(".,")
    if not NUM.fullmatch(t): return None
    body = t.lstrip("-+"); dec = 0
    if "," in body and "." in body:
        k = max(body.rfind(","), body.rfind(".")); dec = len(body) - k - 1; body = re.sub(r"[.,]", "", body[:k]) + "." + body[k + 1:]
    elif body.count(".") > 1 or body.count(",") > 1:
        if not re.fullmatch(r"\d{1,3}([.,]\d{3})+", body): return None       # 31.12.2021 is a date
        body = re.sub(r"[.,]", "", body)
    elif re.fullmatch(r"[1-9]\d{0,2},\d{3}", body) or dot_thousands and re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", body): body = re.sub(r"[.,]", "", body)
    else: body = body.replace(",", "."); dec = len(body.split(".")[1]) if "." in body else 0; body = "0" + body if body.startswith(".") else body
    try: v = float(body)
    except ValueError: return None
    if not math.isfinite(v): return None       # a word of 310 digits is not a number we can use
    return (-v if neg or t.startswith("-") else v), 0.5 * 10 ** -dec


def fit(pts, tol=0.01, need=3, share=0.6, ticks=False, slack=0.0):
    """value = a + b·pos over (pos, value, half unit) triples, outliers thrown out; linear first, then log10.
    A point fits if it is within tol of the range, or within the rounding of its own printed digits.
    -> (f, inlier indices, log) or None"""
    best = None
    if ticks and len(pts) > 1:      # tick labels may be rounded only a little: by at most a quarter of the step between ticks
        vs = [v for _, v, _ in sorted(pts)]; step = statistics.median(abs(b - a) for a, b in zip(vs, vs[1:]))
        pts = [(p, v, u if u <= 0.25 * step else 0) for p, v, u in pts]
    for lg in (False, True):
        P = [(i, p, math.log10(v) if lg else v, 0 if lg else u) for i, (p, v, u) in enumerate(pts) if not lg or v > 0][:60]
        if len(P) < need: continue
        t = tol * (max(q[2] for q in P) - min(q[2] for q in P)) or 1e-9; top = []
        for x in range(len(P)):
            for y in range(x + 1, len(P)):
                if abs(P[x][1] - P[y][1]) < 2: continue
                b = (P[y][2] - P[x][2]) / (P[y][1] - P[x][1]); a = P[x][2] - b * P[x][1]
                inl = [q for q in P if abs(a + b * q[1] - q[2]) <= max(t, 1.01 * q[3], abs(b) * slack)]       # slack: points of position a mark's end may be off by
                if len(inl) > len(top): top = inl
        if len(top) < need or len(top) < share * len(pts) or len({round(q[1]) for q in top}) < need: continue
        n = len(top); mp = sum(q[1] for q in top) / n; mv = sum(q[2] for q in top) / n
        b = sum((q[1] - mp) * (q[2] - mv) for q in top) / sum((q[1] - mp) ** 2 for q in top); a = mv - b * mp
        if ticks and not lg and 3 <= n <= 16 and max(q[3] for q in top) > 0:       # rounded labels: each is within half its last digit of the truth, so take the line
            best_m = None       # with the smallest worst miss (through three labels, misses alternating), if that miss is within the rounding
            for i in range(n):
                for j in range(i + 1, n):
                    for k in range(j + 1, n):
                        P3 = sorted((top[i], top[j], top[k]), key=lambda q: q[1])
                        if P3[2][1] - P3[0][1] < 2: continue
                        b2 = (P3[2][2] - P3[0][2]) / (P3[2][1] - P3[0][1]); a2 = ((P3[0][2] - b2 * P3[0][1]) + (P3[1][2] - b2 * P3[1][1])) / 2
                        m = max(abs(a2 + b2 * q[1] - q[2]) for q in top)
                        if best_m is None or m < best_m[0]: best_m = (m, a2, b2)
            if best_m and all(abs(best_m[1] + best_m[2] * q[1] - q[2]) <= 1.01 * q[3] + 1e-9 for q in top) and max(abs(a + b * q[1] - q[2]) for q in top) > 0.2 * max(q[3] for q in top): a, b = best_m[1], best_m[2]
        if b and (best is None or n > len(best[1])):
            best = ((lambda p, a=a, b=b: 10 ** (a + b * p)) if lg else (lambda p, a=a, b=b: a + b * p), [q[0] for q in top], lg)
    return best


def words(page, box):
    """Words in the box as dicts {t, box, v, u}: v the number or None, u half its last digit. Also notes about the numbers."""
    W, notes = words_from(page.words(box), page.text())
    for l in page.lines(box):       # a 10 with a raised exponent becomes one power word
        if abs(l["dir"][1]) > 0.1 and abs(l["dir"][0]) > 0.1:       # text set at an angle: its box says little about where it is anchored
            r = Rect(l["bbox"]); txt = "".join(sp["text"] for sp in l["spans"])
            for w in W:
                if r.contains(Rect(w["box"])) and w["t"] in txt: w["slant"] = True
        for s0, s1 in zip(l["spans"], l["spans"][1:]):
            e = parse(s1["text"])
            if s0["text"].strip() == "10" and e is not None and abs(e[0]) <= 300 and s1["size"] < 0.85 * s0["size"]:
                r = Rect(s0["bbox"]) | Rect(s1["bbox"])
                W = [w for w in W if not r.contains(Rect(w["box"]).tl + (1, 1))] + [{"t": f"10^{e[0]:g}", "box": tuple(r), "v": 10 ** e[0], "u": 0}]
    return W, notes


def words_from(raw, text):
    """The same from any source of words: raw is (x0, y0, x1, y1, text, block, line, word) tuples, text the whole page's text.
    The text layer is one source; a reading of the page's picture is another."""
    notes = []; text = re.sub(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}", " ", text)     # dates are not evidence
    # how this page writes numbers: 3,5 and 1.234.567 mean the dot marks thousands; 3.5 and 1,234,567 the comma
    dot_th = len(re.findall(r"\d,\d{1,2}(?!\d)|\d\.\d{3}\.\d{3}", text)) > len(re.findall(r"\d\.\d{1,2}(?!\d)|\d,\d{3},\d{3}", text))
    rawin = raw; raw = []
    for w in sorted(rawin, key=lambda w: w[5:8]):
        p = raw[-1] if raw else None; tight = p is not None and p[5:7] == w[5:7] and -0.5 <= w[0] - p[2] <= 0.4 * (p[3] - p[1])
        if tight and re.fullmatch(r"[-+(−]?\d{1,3}([ \u00a0\u2009\u202f]\d{3})*", p[4]) and re.fullmatch(r"\d{3}([.,]\d+)?[)%]?", w[4]):       # "61 510" arrives as two words
            raw[-1] = (p[0], min(p[1], w[1]), w[2], max(p[3], w[3]), p[4] + " " + w[4]) + tuple(p[5:8])
        elif p is not None and p[5:7] == w[5:7] and -0.5 <= w[0] - p[2] <= 1.2 * (p[3] - p[1]) and p[4] in SIGNS and re.match(r"[\d$€£¥(]", w[4]):       # a minus sign set apart from its number
            raw[-1] = (p[0], min(p[1], w[1]), w[2], max(p[3], w[3]), p[4] + w[4]) + tuple(p[5:8])
        else: raw.append(tuple(w))
    here = [w[4].strip("()%") for w in raw]
    if (len({t.lstrip("-+−").split(".")[0] for t in here if re.fullmatch(r"[-+−]?[1-9]\d{0,2}\.\d{3}", t)}) >= 3
            and not any(re.fullmatch(r"[-+−]?\d+\.\d{1,2}", t) or re.fullmatch(r"[-+−]?0\.\d+", t) for t in here)): dot_th = True     # the chart's own numbers: 5.000 10.000 25.000
    W = []
    for w in raw:
        pv = parse(w[4], dot_th); W.append({"t": w[4], "box": w[:4], "v": pv and pv[0], "u": pv[1] if pv else 0})
    if not dot_th and not re.search(r"\d\.\d{1,2}(?!\d)|\d,\d{3},\d{3}", text) and any(re.fullmatch(r"[-+(]?[1-9]\d{0,2}\.\d{3}\)?%?", w["t"]) for w in W):
        notes.append("numbers like 347.375 may be thousands written with a dot; nothing else on the page settles it")
    if any(re.fullmatch(r"[+x×]?\s*1e[+-]?\d+|[x×]\s*10(\^?\d+)?|[x×]\s?1[,. ]?0{3}([,. ]?0{3})*", w["t"]) for w in W) or re.search(r"[x×] 1[,. ]?000", " ".join(w["t"] for w in W)):
        notes.append("an axis multiplier or offset (like 1e6) is printed and was not applied")
    return W, notes


def marks(page, box, foreign=None):
    """Filled and stroked paths whose visible part has its middle in the box, each with the rectangle it is clipped to
    ("clip") and whether some clip on the way is not a plain rectangle ("oddclip"). foreign(middle) -> True leaves a path out."""
    out = []
    for d in page.drawings(clips=True):
        vis = d["rect"] & d["clip"]; m = Point(cx(vis), cy(vis))
        if box.contains(m) and not (foreign and foreign(m)): out.append(d)
    return out


def white(c): return c is None or min(c) > 0.97
def cx(b): return (b[0] + b[2]) / 2
def cy(b): return (b[1] + b[3]) / 2
def flip(b): return (b[1], b[0], b[3], b[2])


def rects(M):
    """Filled, coloured, axis-aligned rectangles (x0, y0, x1, y1, colour, the same before clipping)."""
    out = []
    def boxy(P):       # all four corners of an upright rectangle, every drawn side level or upright: a triangle or a slanted quad also has two xs and two ys
        C = {(round(p.x, 1), round(p.y, 1)) for p in P}
        return len(C) == 4 and len({x for x, _ in C}) == 2 and len({y for _, y in C}) == 2 and all(round(a.x, 1) == round(b.x, 1) or round(a.y, 1) == round(b.y, 1) for a, b in zip(P, P[1:]))
    for d in M:
        if "f" not in d["type"] or white(d.get("fill")): continue
        rs = [Rect(it[1]) if it[0] == "re" else it[1].rect for it in d["items"] if it[0] == "re" or it[0] == "qu" and boxy([it[1].ul, it[1].ur, it[1].lr, it[1].ll, it[1].ul])]
        if not rs and all(it[0] == "l" for it in d["items"]):
            subs = []
            for it in d["items"]:       # a new outline starts where a piece does not continue the last one
                if subs and abs(subs[-1][-1] - it[1]) < 0.05: subs[-1].append(it[2])
                else: subs.append([it[1], it[2]])
            for P in subs:       # rounded to 0.1 pt only to judge the shape; the rectangle is the points' exact extent, as for "re"
                if boxy(P): rs.append(Rect(min(p.x for p in P), min(p.y for p in P), max(p.x for p in P), max(p.y for p in P)))
                elif len(subs) > 1: rs = []; break      # mixed shapes: not a set of bars
        for r in rs:
            o = r.normalize(); cl = d["clip"]; x0, y0, x1, y1 = max(o.x0, cl.x0), max(o.y0, cl.y0), min(o.x1, cl.x1), min(o.y1, cl.y1)
            if x1 >= x0 and y1 >= y0: out.append((x0, y0, x1, y1, tuple(round(c, 3) for c in d["fill"]), tuple(o)))       # nothing if it lies outside its clip
    return out


def bars(R, tol_edge=0.7, low=True):
    """Bars standing on a common base line among upright rectangles R. -> (segments, base) or None.
    A segment is (rect, its column, whether the column is stacked)."""
    R = [r for r in R if r[2] - r[0] >= 1.5 and r[3] - r[1] >= 0.5]       # hairlines are rules, not bars (a bar under half a point high is lost with them)
    if len(R) > 2500: return None       # thousands of filled rectangles of some size: a pattern or a dense table, and too slow to sort out
    ctr = sorted((cx(q), cy(q), id(q)) for q in R); xs = [t[0] for t in ctr]
    def holds(r):       # how many other rectangles have their middle inside this one
        return sum(1 for t in ctr[bisect.bisect_right(xs, r[0]):bisect.bisect_left(xs, r[2])] if r[1] < t[1] < r[3] and t[2] != id(r))
    R = [r for r in R if r[2] - r[0] >= 1.5 and holds(r) < 2]
    best = None
    for w0 in {round(r[2] - r[0], 1) for r in R}:
        G = [r for r in R if abs((r[2] - r[0]) - w0) <= max(0.5, 0.06 * w0)]; seen = {r[4] for r in G}
        ge = sorted({e for r in G for e in (r[1], r[3])}); on = lambda e: any(abs(e - q) <= 0.7 for q in ge[max(0, bisect.bisect_left(ge, e - 0.7) - 1):bisect.bisect_right(ge, e + 0.7) + 1])
        G += [r for r in R if r not in G and r[4] in seen and abs((r[2] - r[0]) - w0) <= 0.25 * w0 and (on(r[1]) or on(r[3]))]      # cut narrower at the plot edge: same colour, standing on the same line (not another chart's bars)
        cols = {}
        for r in G: cols.setdefault(round(r[0], 0), []).append(r)
        if len(cols) < 2: continue
        edges = sorted({e for c in cols.values() for r in c for e in (r[1], r[3])})       # each distinct edge once
        base, n = max(((e, sum(any(abs(r[1] - e) <= tol_edge or abs(r[3] - e) <= tol_edge for r in c) for c in cols.values())) for e in edges), key=lambda t: (t[1], t[0] if low else -t[0]))       # on a tie, the lower edge for upright bars, the left for sideways (a 100% stack touches both)
        if n < 2 or n < 0.8 * len(cols): continue
        segs = []
        for k, c in cols.items():
            keep = [r for r in c if abs(r[1] - base) <= tol_edge or abs(r[3] - base) <= tol_edge]; grew = True
            while grew:      # stacked parts must touch a part already kept
                grew = False
                for r in c:
                    if r not in keep and any(abs(r[3] - q[1]) <= tol_edge or abs(r[1] - q[3]) <= tol_edge for q in keep): keep.append(r); grew = True
            segs += [(r, k, len(keep) > 1) for r in keep]
        if best is None or n > best[2]: best = (segs, base, n)
    if not best: return None
    segs = best[0]; L = [r[3] - r[1] for r, _, _ in segs]
    if max(L) - min(L) < 0.02 * max(L): return None        # all the same length: table rules or shading, not bars
    if len(R) - len(segs) > max(30, 5 * len(segs)): return None        # hundreds of other small filled shapes: a pattern fill
    return best[:2]


def read_bars(R, W, used, low=True):
    """Upright bars with the printed number that belongs to each. W words (dicts), used: indices of words that are axis labels."""
    got = bars(R, low=low)
    if not got: return None
    segs, base = got; free = [(i, w) for i, w in enumerate(W) if i not in used and w["v"] is not None]; out = []
    for r, col, stacked in segs:
        up = base - r[1] >= r[3] - base; far, near = (r[1], r[3]) if up else (r[3], r[1])      # the end farther from the base line is the value end
        inside = [t for t in free if r[0] - 1 <= cx(t[1]["box"]) <= r[2] + 1 and r[1] <= cy(t[1]["box"]) <= r[3]]
        beyond = [] if stacked else [t for t in free if r[0] - 1 <= cx(t[1]["box"]) <= r[2] + 1 and 0 <= (far - cy(t[1]["box"]) if up else cy(t[1]["box"]) - far) <= 16]
        pool = inside or beyond
        loss = [t for t in pool if t[1]["t"].startswith("(")] if up != low and not any(t[1]["v"] < 0 and not t[1]["t"].startswith("(") for t in pool) else []       # on a bar that points down or left a bracketed number is a loss, the bar's own value: it goes before a plain number beside it, unless that one is itself below nought (-20% over a count)
        lab = min(loss or pool, key=lambda t: abs(cy(t[1]["box"]) - (cy(r) if inside else far)), default=None)
        if lab and lab[1]["t"].startswith("(") and up == low:       # "25%" with "(51)" beneath it on the page: the bracketed number is the secondary figure (on a bar that points up or right)
            lb = lab[1]["box"]
            if low: hgt = lb[3] - lb[1]; over = [t for t in pool if not t[1]["t"].startswith("(") and 0 < cy(lb) - cy(t[1]["box"]) <= 1.6 * hgt and abs(cx(t[1]["box"]) - cx(lb)) <= 0.6 * (r[2] - r[0]) + 4]
            else: hgt = lb[2] - lb[0]; over = [t for t in pool if not t[1]["t"].startswith("(") and 0 < cx(lb) - cx(t[1]["box"]) <= 1.6 * hgt and abs(cy(t[1]["box"]) - cy(lb)) <= 0.6 * (lb[3] - lb[1]) + 4]       # sideways bars arrive transposed: up the page is towards smaller x here
            if over: lab = min(over, key=lambda t: abs(cy(t[1]["box"]) - cy(lb)) + abs(cx(t[1]["box"]) - cx(lb)))
        out.append({"r": r, "col": col, "stacked": stacked, "far": far, "near": near, "len": abs(far - near), "touch": abs(near - base) <= 0.7, "up": up,
                    "lab": lab and lab[1], "lab_i": lab and lab[0], "cut": abs((r[5][1] if up else r[5][3]) - far) > 0.05, "cutbase": abs((r[5][3] if up else r[5][1]) - near) > 0.05})
    return out, base


def lines(M, box, short=None, cut=None):
    """Stroked paths that run left to right with at least four points: [(colour, [(x, y, visible)...])]."""
    chains = {}
    def vis(x, y, cl): return cl.x0 - 0.05 <= x <= cl.x1 + 0.05 and cl.y0 - 0.05 <= y <= cl.y1 + 0.05      # 1 if it shows, 2 if it shows but outside the asked-for box
    def where(x, y, cl): return 0 if not vis(x, y, cl) else 1 if box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1 else 2
    panels = [d["rect"] for d in M if "f" in d["type"] and not white(d.get("fill")) and d["rect"].width * d["rect"].height >= 0.2 * box.width * box.height]
    for d in M:
        if "s" not in d["type"] or d.get("color") is None: continue
        if white(d["color"]) and not any(r.contains(d["rect"]) for r in panels): continue       # white is paper, unless the line is drawn on a tinted panel
        key = (tuple(round(c, 3) for c in d["color"]), round(d.get("width") or 0, 2), str(d.get("dashes") or "")); cur = None
        for it in d["items"]:
            if it[0] not in ("l", "c"): cur = None; continue
            a, b = it[1], it[-1]
            if cur is not None and abs(cur[-1][0] - a.x) < 0.3 and abs(cur[-1][1] - a.y) < 0.3: cur.append((b.x, b.y, d["clip"]))
            else: cur = [(a.x, a.y, d["clip"]), (b.x, b.y, d["clip"])]; chains.setdefault(key, []).append(cur)
    out = []
    for key, C in chains.items():
        starts = {}; ends = {}      # join pieces drawn as separate paths end to end, where exactly one ends and one begins
        for i, c in enumerate(C):
            starts.setdefault((round(c[0][0] * 2), round(c[0][1] * 2)), []).append(i); ends.setdefault((round(c[-1][0] * 2), round(c[-1][1] * 2)), []).append(i)
        def around(table, x, y): return [j for dx in (0, -1, 1) for dy in (0, -1, 1) for j in table.get((round(x * 2) + dx, round(y * 2) + dy), [])]
        nxt = {}; has_prev = set()
        for i, c in enumerate(C):
            x, y = c[-1][0], c[-1][1]
            S = [j for j in around(starts, x, y) if j != i and abs(x - C[j][0][0]) < 0.3 and abs(y - C[j][0][1]) < 0.3]
            E = [j for j in around(ends, x, y) if abs(x - C[j][-1][0]) < 0.3 and abs(y - C[j][-1][1]) < 0.3]
            if len(S) == 1 and len(E) == 1 and S[0] not in has_prev: nxt[i] = S[0]; has_prev.add(S[0])
        joined = []
        for i in range(len(C)):
            if i in has_prev: continue
            c = list(C[i]); k = i; seen = {i}
            while k in nxt and nxt[k] not in seen: k = nxt[k]; seen.add(k); c += C[k][1:]
            joined.append(c)
        C = joined
        for c in C:
            if c[0][0] > c[-1][0]: c = c[::-1]
            xs = [p[0] for p in c]; ys = [p[1] for p in c]; inside = [where(*p) for p in c]
            stub = len(c) == 2 and sum(v > 0 for v in inside) == 1       # the end of a line that leaves the plot area
            if len(c) == 2 and key[2] and abs(xs[1] - xs[0]) > 0.3: out.append((key, [(x, y, v) for (x, y, _), v in zip(c, inside)])); continue      # kept only to be joined to a solid line it continues
            if not stub and (len(c) < 3 or sum(x1 < x0 - 0.3 for x0, x1 in zip(xs, xs[1:])) > 0.02 * len(xs) or any(x1 < x0 - 3 for x0, x1 in zip(xs, xs[1:])) or max(ys) - min(ys) < 1): continue
            flat = sum(abs(x1 - x0) <= max(0.5, 0.06 * abs(y1 - y0)) or abs(y1 - y0) <= max(0.5, 0.06 * abs(x1 - x0)) for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]))
            if not stub and (flat == len(c) - 1 and len(c) <= 5 or len(c) <= 7 and flat >= 0.6 * (len(c) - 1) and flat < len(c) - 1): continue   # axes, frames, leaders: a few level or upright pieces (a staircase has many)
            out.append((key, [(x, y, v) for (x, y, _), v in zip(c, inside)]))
    out.sort(key=lambda t: t[1][0][0]); k = 0 if any(key[2] not in ("", "[] 0") for key, _ in out) and len(out) <= 2000 else len(out)
    while k < len(out):       # a dashed piece that starts where a solid line of the same colour and width ends continues it (a forecast)
        J = [j for j in range(len(out)) if j != k and out[j][0][:2] == out[k][0][:2] and out[j][0][2] != out[k][0][2]
             and abs(out[j][1][0][0] - out[k][1][-1][0]) < 0.5 and abs(out[j][1][0][1] - out[k][1][-1][1]) < 0.5]
        if len(J) != 1: k += 1; continue       # none, or two scenarios branching from one point: not joined
        j = J[0]
        out[k] = (out[k][0], out[k][1] + out[j][1][1:]); del out[j]; k = 0
    series = []; bykey = {}
    for key, P in out:       # a piece that follows another of the same style left to right, across a cut by the plot area, is the same series
        prev = next((s for s in bykey.get(key, []) if s[1][-1][0] <= P[0][0] + 0.3 and not (s[1][-1][2] and P[0][2])), None)
        if prev: prev[1].extend(P)
        else: series.append((key, P)); bykey.setdefault(key, []).append(series[-1])
    if cut is not None: cut.extend(k for k, P in series if any(p[2] == 2 for p in P) and sum(p[2] == 1 for p in P) >= 4)
    series = [(k, P) for k, P in series if not any(p[2] == 2 for p in P)]       # a line that runs on, visibly, out of the asked-for box belongs to something else
    if short is not None: short.extend(k for k, P in series if sum(p[2] == 1 for p in P) == 3 and P[-1][0] - P[0][0] >= 30 and max(p[1] for p in P) - min(p[1] for p in P) >= 3)
    return [(k[0], [(x, y, v == 1) for x, y, v in P]) for k, P in series if sum(p[2] == 1 for p in P) >= 4 and P[-1][0] - P[0][0] >= 30]


def outline(d, n=12):
    """A path as a polygon, curves sampled."""
    P = []
    for it in d["items"]:
        if it[0] == "l": P += [it[1], it[2]]
        elif it[0] == "c":
            a, b, c, e = it[1:5]
            P += [a * (1 - t) ** 3 + b * 3 * t * (1 - t) ** 2 + c * 3 * t * t * (1 - t) + e * t ** 3 for t in (k / n for k in range(n + 1))]
        elif it[0] == "re": r = it[1]; P += [r.tl, r.tr, r.br, r.bl]
        elif it[0] == "qu": q = it[1]; P += [q.ul, q.ur, q.lr, q.ll]
    return P


def area(P): return abs(sum(a.x * b.y - b.x * a.y for a, b in zip(P, P[1:] + P[:1]))) / 2


def circle(C):
    """Centre of the least-squares circle through points."""
    if not C: return None
    n = len(C); mx = sum(p.x for p in C) / n; my = sum(p.y for p in C) / n
    u = [p.x - mx for p in C]; v = [p.y - my for p in C]; z = [a * a + b * b for a, b in zip(u, v)]
    suu = sum(a * a for a in u); svv = sum(b * b for b in v); suv = sum(a * b for a, b in zip(u, v)); det = suu * svv - suv * suv
    if abs(det) < 1e-9: return None
    su = sum(a * w for a, w in zip(u, z)) / 2; sv = sum(b * w for b, w in zip(v, z)) / 2
    return Point(mx + (su * svv - sv * suv) / det, my + (sv * suu - su * suv) / det)


def pie(M, W, coloured=False):
    """Wedges of one pie or ring: share of each from its area, checked against the disc they should fill. -> (wedges, check, notes)"""
    curved = lambda d: any(it[0] == "c" for it in d["items"]) or len(d["items"]) >= 8 and all(it[0] == "l" for it in d["items"])       # arcs, or an arc drawn as many short straight pieces
    maybe = [d for d in M if "f" in d["type"] and d.get("fill") is not None and not (coloured and white(d["fill"])) and (curved(d) or len(d["items"]) >= 3 and all(it[0] == "l" for it in d["items"]))]
    if not any(curved(d) for d in maybe): return None
    S = [(d, outline(d)) for d in maybe if curved(d) or any(curved(e) and tuple(e["fill"]) != tuple(d["fill"]) and (e["rect"] + (-2, -2, 2, 2)).intersects(d["rect"]) for e in maybe)]       # a thin wedge of few pieces beside a round one
    S = [(d, P) for d, P in S if max(d["rect"].width, d["rect"].height) >= 3]
    if len(S) < 2: return None
    big = max(max(d["rect"].width, d["rect"].height) for d, _ in S); small = [(d, P) for d, P in S if max(d["rect"].width, d["rect"].height) < 0.25 * big]
    S = [(d, P) for d, P in S if max(d["rect"].width, d["rect"].height) >= 0.25 * big]
    C = [p for d, P in S for p in ([q for it in d["items"] if it[0] == "c" for q in outline({"items": [it]}, 4)] or P)]      # points on the arcs (for a many-sided wedge: its corners)
    c = circle(C)
    if c is None: return None
    D = [abs(p - c) for p in C]; mid = (max(D) + min(D)) / 2
    if max(D) - min(D) > 0.05 * max(D): c = circle([p for p, d in zip(C, D) if d >= mid]) or c      # a ring has two circles; fit the outer one alone
    R = max(abs(p - c) for p in C)
    S += [(d, P) for d, P in small if 0.98 * R <= max(abs(p - c) for p in P) <= 1.01 * R]     # thin wedges
    rim = [max(abs(p - c) for p in P) for _, P in S]; hole = [min(abs(p - c) for p in P) for _, P in S]; inner = min(hole); A = [area(P) for _, P in S]
    if abs(sum(A) - math.pi * (R * R - inner * inner)) > 0.03 * math.pi * (R * R - inner * inner) or max(rim) > 1.03 * R: return None
    if min(rim) < 0.97 * R or max(hole) - inner > 0.03 * R: return None       # wedges in more than one ring: several series, not read
    if sum(A) <= 0: return None
    for (d, P), a in zip(S, A):       # a wedge's share by area must equal the share of the rim it covers: area charts and map shapes do not pass
        ang = sorted(math.atan2(p.y - c.y, p.x - c.x) for p in P if abs(p - c) >= 0.9 * R)
        span = 2 * math.pi - max([b2 - a2 for a2, b2 in zip(ang, ang[1:])] + [ang[0] + 2 * math.pi - ang[-1]]) if len(ang) >= 2 else 0.0
        if abs(span / (2 * math.pi) - a / sum(A)) > 0.03: return None
    out = [{"share": a / sum(A), "box": [round(v, 1) for v in d["rect"]], "colour": tuple(round(x, 3) for x in d["fill"])} for (d, _), a in zip(S, A)]
    U = Rect(c.x - 1.5 * R, c.y - 1.5 * R, c.x + 1.5 * R, c.y + 1.5 * R)
    labs = [w for w in W if w["v"] is not None and w["v"] > 0 and U.contains(Point(cx(w["box"]), cy(w["box"])))]
    check = None; notes = ["a clipping shape that is not a rectangle was ignored"] if any(d.get("oddclip") for d, _ in S) else []
    ang = lambda x, y: math.atan2(y - c.y, x - c.x); wa = [ang(sum(p.x for p in P) / len(P), sum(p.y for p in P) / len(P)) for _, P in S]
    def toward(L):       # each number goes to the wedge lying in its direction from the centre, largest number first
        free = list(range(len(out))); pairs = []
        for w in sorted(L, key=lambda w: -w["v"])[:len(out)]:
            la = ang(cx(w["box"]), cy(w["box"])); k = min(free, key=lambda k: abs((wa[k] - la + math.pi) % (2 * math.pi) - math.pi)); free.remove(k); pairs.append((out[k], w))
        return pairs
    signs = [q["box"] for q in W if q["t"].strip() in ("%", "％")]       # "61 %": the sign set apart arrives as a word of its own
    def percent(w):
        b = w["box"]; h = b[3] - b[1]
        return "%" in w["t"] or any(abs(cy(q) - cy(b)) <= 0.3 * h and -0.5 <= q[0] - b[2] <= 0.6 * h for q in signs)
    pct = [w for w in labs if w["v"] <= 100 and percent(w)]       # printed as percentages: each is one part's share as it stands
    if len(labs) != len(out) and len(pct) == len(out): labs = pct       # one percentage per part, beside other numbers (a total, a year): those are the labels
    if len(labs) == len(out):       # printed numbers, as shares of their own total, against the areas
        tot = sum(w["v"] for w in labs); pairs = toward(labs)
        ok = sum(abs(o["share"] - w["v"] / tot) <= 0.01 for o, w in pairs)
        if ok == len(out):
            check = [ok, ok]
            for o, w in pairs: o["printed"] = w["t"]
        else:       # not by direction (labels in a list at the side): do they match as a set?
            a = sorted(out, key=lambda o: o["share"]); b = sorted(labs, key=lambda w: w["v"]); ok2 = sum(abs(o["share"] - w["v"] / tot) <= 0.01 for o, w in zip(a, b)); check = [ok2, len(out)]
            notes.append("the printed numbers match the shares as a set, but which number belongs to which part was not established" if ok2 == len(out)
                         else f"the numbers printed by the pie do not match its shares on {len(out) - ok2} of {len(out)} parts")
    elif pct:       # more or fewer percentages than parts: each must still be some part's share (not a share of their own total: some parts carry none)
        pairs = toward(pct); ok = sum(abs(o["share"] - w["v"] / 100) <= 0.01 for o, w in pairs)
        if ok == len(pct):
            check = [ok, ok]
            for o, w in pairs: o["printed"] = w["t"]
        else:       # not by direction: each percentage against the closest share not yet taken
            free = sorted(out, key=lambda o: -o["share"]); ok = 0
            for w in sorted(pct, key=lambda w: -w["v"]):
                o = min(free, key=lambda o: abs(o["share"] - w["v"] / 100), default=None)
                if o is not None and abs(o["share"] - w["v"] / 100) <= 0.01: ok += 1; free.remove(o)
            check = [ok, len(pct)]
            notes.append(f"{len(pct)} printed percentage{'s' if len(pct) > 1 else ''} for {len(out)} parts: each matches a part's share, but which belongs to which was not established" if ok == len(pct)
                         else f"the printed labels do not match the parts: {len(pct)} percentage{'s' if len(pct) > 1 else ''} for {len(out)} parts, {len(pct) - ok} of them match{'es' if len(pct) - ok == 1 else ''} no part's share")
    if not (check and check[0] == check[1]) and max(o["share"] for o in out) - min(o["share"] for o in out) < 0.01: return None    # equal parts, unconfirmed: a diagram
    return out, check, notes


def read(page, box=None, words_fn=None, rects_fn=None, dual=False, nopie=False, foreign=None):
    """foreign(point) -> True: a drawing whose visible middle is there belongs to another chart and is not one of this one's marks.
    words_fn(page, box) -> (words, notes) replaces the text layer as the source of the printed numbers (see words_from).
    rects_fn(page, box) -> rectangles as rects() gives them replaces the drawing paths (bars found in the page's picture); only bars are read then.
    page: a pypdfium2 PdfPage or a pdfgeom page; the callbacks are given the pdfgeom page."""
    page = pdfgeom.wrap(page); box = Rect(box) if box else Rect(page.rect)
    M = [] if rects_fn else marks(page, box, foreign); W, notes = (words_fn or words)(page, box); notes = list(notes)
    W = [w if w["v"] is None or math.isfinite(w["v"]) else dict(w, v=None) for w in W]       # a caller's words may carry NaN or infinity: not numbers
    got = None if nopie else pie(M, W) or pie(M, W, True)
    if got: return {"pie": got[0], "check": got[1], "notes": notes + got[2]}
    R = [r for r in (rects_fn(page, box) if rects_fn else rects(M)) if box.contains(Point(cx(r), cy(r)))]; res = None
    for side in (False, True):      # upright bars, then sideways bars read as upright ones with x and y swapped
        Rs = [flip(r) + (r[4], flip(r[5])) for r in R] if side else R
        b = bars(Rs, low=not side)
        if b and (res is None or len({s[1] for s in b[0]}) > res[2]): res = (side, Rs, len({s[1] for s in b[0]}), b)
    side, Rs, _, b0 = res if res else (False, R, 0, None)
    Ws = [dict(w, box=flip(w["box"])) for w in W] if side else W
    short = []; cut = []; L = [] if side else lines(M, box, short, cut)
    if short: notes.append(f"{len(short)} line(s) of only three points were not read")
    if cut: notes.append(f"{len(cut)} line(s) running on beyond the region were left out")
    # value axis: number words in one column (aligned left, right or centre), value linear or log in position
    # where a label's tick is: a short tick mark within the label's own extent, else the label's middle.
    # End labels are often pushed inwards, and a label's middle is not exactly its tick.
    def across(d): r = d["rect"]; return (cx(r), r.y0, r.y1, r.height) if side else (cy(r), r.x0, r.x1, r.width)       # position along the value axis; extent across it; length
    one = [across(d) for d in M if "s" in d["type"] and len(d["items"]) == 1 and d["items"][0][0] == "l" and (d["rect"].width < 0.3 if side else d["rect"].height < 0.3)]
    ticks_s = [t for t in one if 2 <= t[3] <= 10]; grid = [t for t in one if t[3] > 10]
    for w in Ws:
        m = cy(w["box"]); ext = w["box"][3] - w["box"][1]; a0, a1 = w["box"][0], w["box"][2]
        near = [t for t in ticks_s if abs(t[0] - m) <= 0.6 * ext + 1 and t[1] <= a1 + 14 and t[2] >= a0 - 14]       # a short tick mark beside the label
        if near: top = max(t[3] for t in near); near = [t for t in near if t[3] >= 0.8 * top]       # the longer ones are the labelled (major) ticks
        else: near = [t for t in grid if abs(t[0] - m) <= 0.25 * ext + 0.5]       # else a grid line, only if close: a frame line beside the end label is not its tick
        w["p"] = min(near, key=lambda t: abs(t[0] - m))[0] if near else m; w["snapped"] = bool(near)
    N = [(i, w) for i, w in enumerate(Ws) if w["v"] is not None]; axes = []
    def years(grp, f):       # 2021 2022 2023 2024 are categories, not a value scale
        v = sorted(grp[k][1]["v"] for k in f[1]); return all(x == int(x) and 1900 <= x <= 2100 for x in v) and statistics.median(b - a for a, b in zip(v, v[1:])) <= 5
    def cand(grp, f): return {"f": f[0], "ids": {grp[k][0] for k in f[1]}, "log": f[2], "x": cx(grp[0][1]["box"]), "ys": [grp[k][1]["p"] for k in f[1]],
                              "out": [t[1]["p"] for k, t in enumerate(grp) if k not in f[1]]}
    for key in (lambda b: b[0], lambda b: b[2], cx):
        N.sort(key=lambda t: key(t[1]["box"])); grp = []
        for t in N + [None]:
            if t and grp and key(t[1]["box"]) - key(grp[-1][1]["box"]) <= 2.5: grp.append(t); continue
            if len(grp) >= 3:
                P = [(w["p"], w["v"], w["u"]) for _, w in grp]; f = fit(P, share=0.8, ticks=True)
                if f:
                    if not years(grp, f): axes.append(cand(grp, f))
                else:       # two sets of tick labels in one column (one chart drawn over another): both become candidates, and then disagree
                    f = fit(P, share=0.4, need=4, ticks=True); rest = [t2 for k, t2 in enumerate(grp) if f and k not in f[1]]
                    f2 = f and fit([(w["p"], w["v"], w["u"]) for _, w in rest], share=0.8, need=4, ticks=True)
                    if f2 and not years(grp, f) and not years(rest, f2): axes += [cand(grp, f), cand(rest, f2)]
            grp = [t] if t else []
    axes = list({frozenset(a["ids"]): a for a in axes}.values())       # the same labels found by left, right and centre alignment are one axis
    thin = bool(b0) and max(r[3] - r[1] for r, _, _ in b0[0]) < 10       # rules across a page head, or the little bars of an icon: not bars, and they do not say where the chart is
    mx = [v for r, _, _ in (b0[0] if b0 and not thin else []) for v in (r[0], r[2])] + [p[0] for _, P in L for p in P if p[2]]
    far = lambda a: max(min(mx) - a["x"], a["x"] - max(mx), 0) if mx else 0       # how far a column of numbers is from the marks
    inner = [a for a in axes if mx and far(a) == 0 and len(a["ids"]) >= 3]       # number columns standing among the marks: a table column, or the axis of a second panel
    axes = [a for a in axes if not mx or far(a) > 0]        # an axis stands beside the marks; a number column among them is a table column
    axes.sort(key=lambda a: (-len(a["ids"]), a["x"])); ax = axes[0] if axes else None
    everything = None
    def neighbours(a, give=0):       # does this column of numbers have marks of its own on its far side? then it is another chart's axis
        nonlocal everything
        if not mx: return False
        if everything is None:
            everything = [] if rects_fn else [flip(d["rect"]) if side else tuple(d["rect"]) for d in marks(page, page.rect) if not (white(d.get("fill")) and white(d.get("color")))]
        right = a["x"] > max(mx)
        tall = 0.5 * (max(a["ys"]) - min(a["ys"]))
        return any((r[2] - r[0] >= 50 or r[3] - r[1] >= tall and r[2] - r[0] < 3) and r[1] < max(a["ys"]) + give and r[3] > min(a["ys"]) - give and not (r[0] <= min(mx) and r[2] >= max(mx))
                   and (a["x"] + 3 < r[0] < a["x"] + 45 if right else a["x"] - 45 < r[2] < a["x"] - 3) for r in everything)
    def away(a):       # labels set flush against an axis line on their far side (flush right, ragged left, to the right of the marks), with marks of their own beyond: another chart's axis
        if side or not mx: return False
        B = [Ws[i]["box"] for i in a["ids"]]; L0 = [b[0] for b in B]; R1 = [b[2] for b in B]; flush = lambda v: max(v) - min(v) <= 0.5; ragged = lambda v: max(v) - min(v) >= 2
        return (flush(R1) and ragged(L0) and a["x"] > max(mx) or flush(L0) and ragged(R1) and a["x"] < min(mx)) and neighbours(a, 1)       # (a base line level with the lowest label counts)
    gone = [a for a in axes if away(a)]
    if gone:
        axes = [a for a in axes if not any(a["ids"] <= g["ids"] for g in gone)]; ax = axes[0] if axes else None
        notes.append("a column of numbers set flush against an axis on its far side, with marks of its own beyond it, was taken to belong to a neighbouring chart")
    other = []; ax2 = None
    while ax:
        span = abs(ax["f"](max(ax["ys"])) - ax["f"](min(ax["ys"])))
        other = [a for a in axes if a is not ax and not a["ids"] & ax["ids"] and any(abs(a["f"](y) - ax["f"](y)) > 0.02 * span for y in ax["ys"] + a["ys"])]
        mine = [a for a in other if not (far(a) > 1.5 * far(ax) + 10 and neighbours(a))]       # a neighbour's axis stands clearly farther off than ours
        if not mine: break
        if neighbours(ax) and len(mine) == 1 and far(ax) > 1.5 * far(mine[0]) + 10 and not neighbours(mine[0]): axes.remove(ax); ax = mine[0]; continue     # ours was the neighbour's
        if dual and mine:       # the same axis found twice (with and without a narrower label) is one axis
            m0 = max(mine, key=lambda a: len(a["ids"])); sp = abs(m0["f"](max(m0["ys"])) - m0["f"](min(m0["ys"]))) or 1
            if all(a is m0 or all(abs(a["f"](y) - m0["f"](y)) <= 0.02 * sp for y in m0["ys"]) for a in mine): mine = [m0]
        if dual and len(mine) == 1 and b0 and L and not side and mx and min(ax["x"], mine[0]["x"]) < min(mx) and max(ax["x"], mine[0]["x"]) > max(mx):
            ax, ax2 = sorted((ax, mine[0]), key=lambda a: a["x"]); other = []       # one axis on each side, bars and lines both present: by the usual convention the bars belong to the left axis and the lines to the right
            notes.append("two value axes: the bars were read on the left one and the lines on the right one, as is usual; the file does not say which belongs to which"); break
        return {"refused": "two different value axes"}
    if ax and other: notes.append("a second value axis farther from the marks, with marks of its own beyond it, was taken to belong to a neighbouring chart")
    if ax and mx and not ax2:       # a second axis may have only two labels: two aligned numbers on the other side of the marks that the main axis does not explain
        side_of = lambda x: -1 if x < min(mx) else 1 if x > max(mx) else 0; mine = side_of(ax["x"]); span = abs(ax["f"](max(ax["ys"])) - ax["f"](min(ax["ys"]))) or 1
        opp = sorted((t for t in N if t[0] not in ax["ids"] and side_of(cx(t[1]["box"])) == -mine and mine and min(ax["ys"]) - 4 <= cy(t[1]["box"]) <= max(ax["ys"]) + 4), key=lambda t: t[1]["box"][2])
        for k, t in enumerate(opp):
            col = [u for u in opp if abs(u[1]["box"][2] - t[1]["box"][2]) <= 2.5 or abs(u[1]["box"][0] - t[1]["box"][0]) <= 2.5]
            col = [u for u in col if any(abs(u[1]["p"] - y) <= 1.5 for y in ax["ys"])]       # second-axis labels sit at the heights of the main axis's ticks; numbers in running text do not
            if len(col) >= 2 and len({round(cy(u[1]["box"])) for u in col}) >= 2 and any(abs(ax["f"](u[1]["p"]) - u[1]["v"]) > max(0.03 * span, 1.01 * u[1]["u"]) for u in col):
                far_col = max(min(mx) - cx(t[1]["box"]), cx(t[1]["box"]) - max(mx))
                if far_col <= 60 and not neighbours({"x": cx(t[1]["box"]), "ys": [cy(u[1]["box"]) for u in col]}): return {"refused": "two different value axes"}
    if ax and mx and far(ax) > 80 + 0.5 * (max(mx) - min(mx)): return {"refused": "the only value axis found stands far from the marks"}
    if ax:       # a column among the marks, at this axis's heights, that fits as an axis on another scale: two panels side by side
        lo, hi = min(ax["ys"]), max(ax["ys"]); span = abs(ax["f"](hi) - ax["f"](lo)) or 1
        if any(min(a["ys"]) < hi and max(a["ys"]) > lo and not a["ids"] & ax["ids"] and any(abs(a["f"](y) - ax["f"](y)) > 0.02 * span for y in a["ys"]) for a in inner): return {"refused": "two different value axes"}
    if ax and any(Ws[i].get("slant") and not Ws[i].get("snapped") for i in ax["ids"]): return {"refused": "the axis labels are set at an angle and there are no tick marks to place them by"}
    f, ticks, log = (ax["f"], set(ax["ids"]), ax["log"]) if ax else (None, set(), False); used = set(ticks)
    if ax2: ticks |= ax2["ids"]; used |= ax2["ids"]
    def chron(V): return len(V) >= 3 and all(v == int(v) and 1900 <= v <= 2100 for v in V) and (all(a < b for a, b in zip(V, V[1:])) or all(a > b for a, b in zip(V, V[1:])))       # years in order, with gaps or without: 2010 2012 2014
    N.sort(key=lambda t: cy(t[1]["box"])); grp = []
    for t in N + [None]:        # a row of numbers that runs evenly along the other axis (years, 0 1 2 3) is that axis
        if t and grp and cy(t[1]["box"]) - cy(grp[-1][1]["box"]) <= 1.5: grp.append(t); continue
        if len(grp) >= 3:
            gy = cy(grp[0][1]["box"]); among = sum(1 for r, _, _ in (b0[0] if b0 else []) if r[1] + 1 < gy < r[3] - 1 and any(r[0] <= cx(w["box"]) <= r[2] for _, w in grp))
            yrs = chron([w["v"] for _, w in sorted(grp, key=lambda t: cx(t[1]["box"]))])
            fx = None if among >= 3 and not yrs else fit([(cx(w["box"]), w["v"], w["u"]) for _, w in grp], share=0.8)       # numbers sitting inside the bars are their values, not an axis
            if fx and not fx[2]: used |= {grp[k][0] for k in fx[1]}
        grp = [t] if t else []
    out = {"notes": notes}
    def within(pos, give=0.25, a=None):       # is this position inside the span of the tick labels, give or take a quarter?
        a = a or ax; lo, hi = min(a["ys"]), max(a["ys"]); pad = (5 if a["log"] else give) * (hi - lo); return lo - pad <= pos <= hi + pad
    def broken(positions, a=None):      # a tick label that did not fit the axis, lying in the range the marks cover
        a = a or ax; return a and positions and any(min(positions) - 2 <= y <= max(positions) + 2 for y in a["out"])
    def settle(g, pos, m, lab, sizes=False):       # the measured value against the printed one -> (printed text, agrees): within the rounding of the printed digits, or a point and a half of position
        if lab is None: return None, None       # a stacked part (sizes) is measured by its length, so its size is compared, and its sign too: a number printed without one is positive, and a printed nought agrees either way
        return lab["t"], bool(abs(abs(m) - abs(lab["v"]) if sizes else m - lab["v"]) <= max(1.01 * lab["u"], abs(g(pos + 0.75) - g(pos - 0.75))) and not (sizes and lab["v"] and (m < 0) != (lab["v"] < 0)))

    got = None if thin else read_bars(Rs, Ws, used, low=not side); bar_labels = set()
    if got and ax and sum(within(b["far"]) for b in got[0]) < 0.8 * len(got[0]): got = None        # legend squares, not bars
    if got:
        B, base = got; stacked = any(b["stacked"] for b in B)
        if f is not None and broken([v for b in B for v in (b["far"], b["near"])]): return {"refused": "a tick label within the bars' range does not fit the axis (a broken axis?)"}
        if any(b["cutbase"] for b in B): notes.append("bars are cut off at their base by the plot area; values are measured from the cut")
        elif f is not None and not log and any(Ws[i]["v"] == 0 for i in ticks):       # the axis has a nought and the bars stand close to it: they stand on it
            z = f(base); f0 = f
            if abs(z) <= 0.04 * abs(f(max(ax["ys"])) - f(min(ax["ys"]))): f = lambda p, f0=f0, z=z: f0(p) - z
        def by_printed():       # no usable axis: fit the printed values against the value ends (or the lengths, for stacked parts)
            lab = [b for b in B if b["lab"]]
            if chron([b["lab"]["v"] for b in sorted(lab, key=lambda b: (b["r"][0], b["r"][1]))]): return None       # years running along the bars name them, however well they happen to fit (2018 to 2021 fit any rising bars within their rounding)
            ft = fit([(b["len"], abs(b["lab"]["v"]), b["lab"]["u"]) if stacked else (b["far"], b["lab"]["v"], b["lab"]["u"]) for b in lab], tol=0.015, share=0.8, need=4)
            if not ft and len(lab) >= 5: ft = fit([(b["len"], abs(b["lab"]["v"]), b["lab"]["u"]) if stacked else (b["far"], b["lab"]["v"], b["lab"]["u"]) for b in lab], tol=0.015, share=1.0, need=5, slack=0.75)       # values close together: allow three quarters of a point of position, but then every label must fit
            p0, p1 = (min(b["len" if stacked else "far"] for b in lab), max(b["len" if stacked else "far"] for b in lab)) if lab else (0, 1)       # compared within the labels' own range: a steep log fit overflows far outside it
            if ft and (ft[0](p1) > ft[0](p0) if stacked else (ft[0](p1) < ft[0](p0)) != side): return ft       # printed values must grow with the bar
            pos = [b for b in lab if b["len"] > 3 and b["touch"] and b["lab"]["v"] > 0 and b["up"] != side]
            if not stacked and len(pos) >= 5 and len(pos) == len(lab) and len({round(2 * b["len"]) for b in pos}) >= 4 and not all(b["lab"]["v"] == int(b["lab"]["v"]) and 1900 <= b["lab"]["v"] <= 2100 for b in pos):       # bars standing on nought whose values lie close together: value in proportion to length
                k = statistics.median(b["lab"]["v"] / b["len"] for b in pos); top = max(b["lab"]["v"] for b in pos)
                span = [min(b["len"] for b in pos) - 0.75, max(b["len"] for b in pos) + 0.75]       # nought at the base is assumed here, not shown (values close together fit a cut axis as well): so no bar without a number may be shorter or longer than those with one
                if all(abs(k * b["len"] - b["lab"]["v"]) <= max(0.015 * top, 1.01 * b["lab"]["u"], 0.75 * k) for b in pos) and all(span[0] <= b["len"] <= span[1] for b in B if not b["lab"]):
                    return ((lambda p, k=k: k * (p - base)) if side else (lambda p, k=k: k * (base - p)), list(range(len(lab))), False)
            return None
        def measure(g, src, lg):
            zero = g(base) if src == "ticks" else 0; cutaxis = src == "ticks" and not lg and abs(zero) > 0.02 * abs(g(min(b["far"] for b in B)) - g(max(b["far"] for b in B))); res = []
            for b in B:
                sizes = src != "ticks" and stacked
                if g is None: m = b["lab"]["v"]; printed, ok = b["lab"]["t"], None        # printed only: each bar's own number, never one looked up by position (two bars may end at one height)
                elif sizes: m = g(b["len"]) * (1 if b["up"] != side else -1)        # a stacked part by its own length; up, or to the right, is positive
                elif b["touch"] and (lg or not stacked): m = g(b["far"])
                else: m = g(b["far"]) - g(b["near"]) + (zero if b["touch"] and cutaxis else 0)
                if g is not None: printed, ok = settle(g, b["len"] if sizes else b["far"], m, b["lab"], sizes)
                turned = bool(sizes and b["lab"] and not ok and settle(g, b["len"], math.copysign(m, b["lab"]["v"]), b["lab"], True)[1])       # its size agrees, only its sign does not
                r = b["r"]
                res.append({"value": (abs(b["lab"]["v"]) * (1 if m >= 0 else -1) if sizes else b["lab"]["v"]) if src != "ticks" and ok else m, "measured": m, "printed": printed, "agrees": ok, "cut": b["cut"], "colour": r[4],
                            "at": round(cx(r), 1), "box": [round(x, 1) for x in (flip(r[:4]) if side else r[:4])], "_r": r, "_turned": turned})
            return res, cutaxis
        bars_out = None; src = "ticks"
        if f is not None:
            bars_out, cutaxis = measure(f, "ticks", log); seen = [b["agrees"] for b in bars_out if b["agrees"] is not None]
            if len(seen) >= 4 and sum(seen) < 0.5 * len(seen):       # the axis disagrees with the numbers printed on the bars: do those numbers fit the bars by themselves?
                ft = by_printed()
                if ft: bars_out, cutaxis = measure(ft[0], "printed values", ft[2]); src = "printed values"; log = ft[2]; f = None; notes.append("the axis labels disagree with the numbers printed on the bars; the printed numbers fit the bars and were used")
        else:
            ft = by_printed()
            if ft: bars_out, cutaxis = measure(ft[0], "printed values", ft[2]); src = "printed values"; log = ft[2]
            elif (not stacked and len(B) >= 4 and all(b["lab"] and b["touch"] and b["lab"]["v"] > 0 and b["up"] != side for b in B) and len({b["lab"]["v"] for b in B}) >= 3 and len({b["lab_i"] for b in B}) == len(B)       # (one printed number may not serve two bars)
                  and max(b["len"] for b in B) >= 1.15 * min(b["len"] for b in B)
                  and all(min(lw, lh) > 0 and (b["r"][2] - b["r"][0]) * (b["r"][3] - b["r"][1]) >= 4 * lw * lh for b in B for lw, lh in [(b["lab"]["box"][2] - b["lab"]["box"][0], b["lab"]["box"][3] - b["lab"]["box"][1])])):       # four bars or more, of different lengths, each much larger than its number (not a badge round a number); a word with no extent is not a printed number
                seq = [b["lab"]["v"] for b in sorted(B, key=lambda b: b["r"][0])]; st = [p == int(p) and abs(abs(q - p) - 1) < 1e-9 for p, q in zip(seq, seq[1:])]; run = 2 * any(a and b for a, b in zip(st, st[1:]))       # two steps of one in a row (18 19 20), not any two (4 5 19 20)
                col = any(max(k(b["lab"]["box"]) for b in B) - min(k(b["lab"]["box"]) for b in B) <= 1.5 for k in (lambda q: q[1], cy, lambda q: q[3]))       # numbers set in one line across fills of different lengths are a table's column or a list's: not placed by the bars' ends
                if col or all(v == int(v) and 1900 <= v <= 2100 for v in seq): run = 2       # nor are years, with gaps or without (a timeline)
                if any(i != b["lab_i"] and b["r"][0] - 1 <= cx(w["box"]) <= b["r"][2] + 1 and (b["far"] - 24 <= cy(w["box"]) <= b["near"] if b["up"] else b["near"] <= cy(w["box"]) <= b["far"] + 24) for b in B for i, w in N): run = 2       # a second number in a bar or just beyond its end (a rating beside its vote count, a percentage beside a progress bar): which one is the value is not ours to choose
                S = [flip(q) if side else tuple(q) for d in M for it in d["items"] if it[0] == "re" or it[0] == "l" and "s" in d["type"] for q in [Rect(it[1]) if it[0] == "re" else Rect(it[1], it[2]).normalize()]]
                def track(b):       # a drawn slot the fill sits in: an outline or shading of the bar's own width that runs on past its end, or a rule along each of its sides that does (a progress bar, a shaded cell of a ruled table)
                    r = b["r"]; Q = [q for q in S if q[1] <= r[1] + 1 and q[3] >= r[3] - 1 and (q[1] < b["far"] - 2 if b["up"] else q[3] > b["far"] + 2)]
                    return any(abs(q[0] - r[0]) <= 3 and abs(q[2] - r[2]) <= 3 for q in Q) or all(any(q[2] - q[0] < 1 and abs(q[0] - e) <= 1.5 for q in Q) for e in (r[0], r[2]))
                if sum(track(b) for b in B) >= 0.5 * len(B): run = 2
                o = [] if run >= 2 else sorted(B, key=lambda b: b["len"])       # numbers that count up by one along the bars are years or ranks, not values. Otherwise: not drawn to any scale we can fit: accept the printed numbers alone if a longer bar never carries a smaller number
                if o and all(q["lab"]["v"] >= p["lab"]["v"] or q["len"] - p["len"] <= 0.7 for k, q in enumerate(o) for p in o[:k]):       # against every shorter bar, not only the next one (60, 60.5, 61 points long)
                    bars_out, cutaxis = measure(None, "printed only", False); src = "printed only"
                    notes.append("the bars do not follow a scale that fits their printed numbers; the values are the printed numbers alone, checked only for order against bar length")
        if bars_out is not None:
            if cutaxis: notes.append("value axis does not start at nought")
            if any(b["cut"] for b in B): notes.append("a bar is cut off by the plot area; its true value lies beyond what is shown")
            if src != "ticks" and any(b["lab"] is None for b in B): notes.append("some bars carry no printed number; their values are worked out from the scale of the others")
            turned = False; bar_labels = {b["lab_i"] for b in B if b["lab_i"] is not None}; taken = ticks | bar_labels; lo = min(min(b["r"][1] for b in B), base); hi = max(max(b["r"][3] for b in B), base)
            for b in bars_out:      # category text in the bar's own column: under upright bars, left of sideways ones
                r = b.pop("_r"); turned = b.pop("_turned") or turned
                cat = [w for i, w in enumerate(Ws) if i not in taken and r[0] - 2 <= cx(w["box"]) <= r[2] + 2 and (-200 <= w["box"][3] - lo <= 6 if side else -6 <= w["box"][1] - hi <= 40)]
                b["label"] = " ".join(w["t"] for w in sorted(cat, key=lambda w: (w["box"][1], w["box"][0]))) or None
            ms = [b["measured"] for b in bars_out]; span = (max(ms) - min(ms)) or 1
            if len({round((m - min(ms)) / span, 2) for m in ms}) > (2 if len(ms) >= 8 else 1):       # many bars of only one or two different values are table cells
                if turned:       # a stacked part the size of its printed number but of the other sign. With no axis a part's sign comes from the base line, the edge most bars touch, and an inner boundary of a stack can win that count (a waterfall's floating bar standing on it)
                    return {"refused": "the stacked bars' signs contradict their printed numbers: the base line is uncertain"}
                out["bars"] = sorted(bars_out, key=lambda b: (b["at"], b["box"][1])); out["sideways"] = side; out["scale"] = src
                if src == "printed only":
                    for b in out["bars"]: b["measured"] = None; b["agrees"] = None
    def straight(P):
        (x0, y0, _), (x1, y1, _) = P[0], P[-1]; d = math.hypot(x1 - x0, y1 - y0) or 1; return len(P) >= 8 and all(abs((x1 - x0) * (y0 - p[1]) - (x0 - p[0]) * (y1 - y0)) / d <= 0.5 for p in P)
    if any(straight(P) for _, P in L): L = [(c, P) for c, P in L if not straight(P)]; notes.append("a straight line (a trend or reference line) was not read")
    axl = ax2 or ax; fl = ax2["f"] if ax2 else f       # the axis the lines are read on
    if L and fl is not None:
        n0 = len(L); L = [(c, P) for c, P in L if all(within(p[1], 0.5, axl) for p in P if p[2])]       # a curve that leaves the axis span is not this chart's line
        if len(L) < n0: notes.append(f"{n0 - len(L)} line(s) running outside the axis's span were left out")
        if broken([p[1] for _, P in L for p in P if p[2]], axl): return {"refused": "a tick label within the lines' range does not fit the axis (a broken axis?)"}
    if L:
        used |= {i for i in (b0i for b0i in bar_labels)}       # a number already taken as a bar's label is not also a line's
        g = fl; src = "ticks"; near = {}
        lx = [p[0] for _, P in L for p in P if p[2]]
        free = [w for i, w in enumerate(W) if i not in used and w["v"] is not None and min(lx) - 8 <= cx(w["box"]) <= max(lx) + 8]       # a label centred on an end point counts
        for w in free:      # each printed number goes with its nearest point
            d, k, j = min(((math.hypot(cx(w["box"]) - p[0], cy(w["box"]) - p[1]), k, j) for k, (_, P) in enumerate(L) for j, p in enumerate(P)), default=(99, 0, 0))
            if d <= 18 and (k, j) not in near: near[(k, j)] = w
        if g is None:
            keys = list(near); ft = fit([(L[k][1][j][1], near[(k, j)]["v"], near[(k, j)]["u"]) for k, j in keys], tol=0.015, share=0.6, need=4)
            if ft and ft[0](max(L[k][1][j][1] for k, j in keys)) < ft[0](min(L[k][1][j][1] for k, j in keys)): g, log, src = ft[0], ft[2], "printed values"       # (within the labels' range, as for bars)
        if g is not None and L:
            lo = []
            for k, (col, P) in enumerate(L):
                pts = []
                for j, (x, y, inside) in enumerate(P):
                    if not inside: continue
                    m = g(y); printed, ok = settle(g, y, m, near.get((k, j)))
                    pts.append({"x": round(x, 1), "y": round(y, 1), "value": near[(k, j)]["v"] if src != "ticks" and ok else m, "measured": m, "printed": printed, "agrees": ok})
                if len(pts) < len(P): notes.append("a line leaves the plot area; points outside are left out")
                if len(P) >= 20:       # a smoothed curve (a spline through a few data points): hardly a corner anywhere
                    A = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(P, P[1:]) if abs(b[0] - a[0]) + abs(b[1] - a[1]) > 1e-6]
                    turns = sorted(abs((y - x + math.pi) % (2 * math.pi) - math.pi) for x, y in zip(A, A[1:]))
                    if len(turns) >= 15 and turns[int(0.9 * len(turns))] < math.radians(20) and turns[int(0.5 * len(turns))] > math.radians(0.5) and "a smooth curve" not in " ".join(notes):
                        notes.append("a smooth curve: the values are points along the curve, not the data points it was drawn through")
                lo.append({"colour": col, "points": pts})
            out["lines"] = lo
            if out.setdefault("scale", src) != src:       # "scale" is the bars'; the lines' own is given apart, so that a fitted line does not pass for bars checked, or bars' printed numbers for a line measured
                out["lines_scale"] = src; notes.append(f"the lines were read on a scale of their own ({src}, see lines_scale), not the bars' ({out['scale']}); the check counts only marks that were measured")
    if "bars" not in out and "lines" not in out:
        return {"refused": "bars or lines found, but no value axis and no printed values to fit" if got or L else "no bars, lines or pie found"}
    seen = [Rect(b["box"]) for b in out.get("bars", [])]
    for d in M:
        if "f" in d["type"] and not white(d.get("fill")) and d["rect"].width >= 0.3 * box.width and len(d["items"]) > 8 and d["rect"].height > 3 and not any(d["rect"].contains(r) for r in seen):
            notes.append("a large filled shape was not read (an area, or a line drawn as an outline)"); break
    if any(d["oddclip"] for d in M): notes.append("a clipping shape that is not a rectangle was treated as its bounding box")
    recs = [r["agrees"] for r in out.get("bars", []) + [p for l in out.get("lines", []) for p in l["points"]] if r["agrees"] is not None]       # counted from what is returned
    pts = [(q["x"], q["y"]) for l in out.get("lines", []) for q in l["points"]]
    loose = [d for d in M if "f" in d["type"] and not white(d.get("fill")) and max(d["rect"].width, d["rect"].height) <= 8 and any(it[0] == "c" for it in d["items"])]
    loose = [d for d in loose if not any(abs(cx(d["rect"]) - x) <= 3 and abs(cy(d["rect"]) - y) <= 3 for x, y in pts)]
    rows = {}       # dots of a dotted grid line share a height with many others; scatter points mostly do not
    for d in loose: rows[round(cy(d["rect"]) / 2)] = rows.get(round(cy(d["rect"]) / 2), 0) + 1
    if len(loose) >= 8 and sum(1 for d in loose if rows[round(cy(d["rect"]) / 2)] >= 5) < 0.5 * len(loose): notes.append("many small round marks were not read (a scatter?)")       # dots of a dotted grid line share a height; scatter points do not
    agree = [sum(recs), len(recs)]; out["check"] = agree if recs else None; out["log"] = log
    if ax and out.get("scale") == "ticks": out["axis"] = [{"text": Ws[i]["t"], "box": [round(v, 1) for v in (flip(Ws[i]["box"]) if side else Ws[i]["box"])]} for i in sorted(ticks)]       # the labels the scale was fitted to, so a caller can check they are visible
    if agree[1] >= 2 and agree[0] < 0.5 * agree[1]: return {"refused": f"printed numbers disagree with the geometry on {agree[1] - agree[0]} of {agree[1]} marks (a table, or the wrong axis)"}
    if agree[0] < agree[1]: notes.append(f"printed and measured values differ on {agree[1] - agree[0]} of {agree[1]} marks")
    return out


def leftover(page, box, g):
    """Share of the region's solid ink (not text, not thin lines) that the reading does not account for: 0 to 1.
    The page is drawn small and what was read is painted out; a patterned or pale series that the paths did not give up shows as ink left over."""
    marks_ = [b["box"] for b in g.get("bars", [])] + [o["box"] for o in g.get("pie", [])]
    if not marks_ and not g.get("lines"): return 0.0
    E = Rect(min(m[0] for m in marks_), min(m[1] for m in marks_), max(m[2] for m in marks_), max(m[3] for m in marks_)) if marks_ else Rect()
    for l in g.get("lines", []):
        for q in l["points"]: E |= Rect(q["x"], q["y"], q["x"], q["y"])
    E = (E + (-6, -6, 6, 6)) & box
    if E.width < 20 or E.height < 20: return 0.0
    W, H, S = page.render(E)
    px = lambda x, y: (S[3 * (y * W + x)], S[3 * (y * W + x) + 1], S[3 * (y * W + x) + 2])
    bg = {}; inmark = lambda x, y: any(m[0] - 1 <= x + E.x0 <= m[2] + 1 and m[1] - 1 <= y + E.y0 <= m[3] + 1 for m in marks_)
    for y in range(0, H, 3):       # the paper or panel colour: the commonest colour outside what was read
        for x in range(0, W, 3):
            if not inmark(x, y): c = px(x, y); k = (c[0] >> 3, c[1] >> 3, c[2] >> 3); bg[k] = bg.get(k, 0) + 1
    if not bg: return 0.0
    b0 = max(bg, key=bg.get); ink = [[max(abs((c >> 3) - b) for c, b in zip(px(x, y), b0)) > 3 for x in range(W)] for y in range(H)]       # differs from the commonest colour
    solid = [[ink[y][x] and 0 < x < W - 1 and 0 < y < H - 1 and ink[y - 1][x] and ink[y + 1][x] and ink[y][x - 1] and ink[y][x + 1] and ink[y - 1][x - 1] and ink[y + 1][x + 1] for x in range(W)] for y in range(H)]       # not a thin line
    total = sum(map(sum, solid))
    if total < 60: return 0.0
    def wipe(r, pad=1.5):
        for y in range(max(0, int(r[1] - E.y0 - pad)), min(H, int(r[3] - E.y0 + pad) + 1)):
            row = solid[y]
            for x in range(max(0, int(r[0] - E.x0 - pad)), min(W, int(r[2] - E.x0 + pad) + 1)): row[x] = False
    for m in marks_: wipe(m)
    for w in page.words(E): wipe(w[:4], 1)
    for l in g.get("lines", []):
        P = l["points"]
        for a, b in zip(P, P[1:]):
            n = int(max(abs(b["x"] - a["x"]), abs(b["y"] - a["y"]))) + 1
            for k in range(n + 1): x = a["x"] + (b["x"] - a["x"]) * k / n; y = a["y"] + (b["y"] - a["y"]) * k / n; wipe((x, y, x, y), 3)
    return sum(map(sum, solid)) / total


def charts(page, refused=None):
    """Every chart on the page that can be read: [(region, reading)]. Regions are clusters of the page's drawings (at least 90 x 60 points,
    not page-sized), widened to take in the labels; a reading whose marks lie inside another's of the same kind is dropped."""
    page = pdfgeom.wrap(page); W, H = page.rect.width, page.rect.height
    vis = [d["rect"] & d["clip"] for d in page.drawings(clips=True)]       # what shows: a long series clipped to its plot area spans no further
    small = [v for v in vis if v.width < 0.9 * W or v.height < 0.5 * H]       # not page-wide backgrounds
    out = []; regs = []; groups = {}
    for tol in (6, 24):       # tightly joined drawings first; then loosely, for bars standing apart with nothing drawn between them
        groups[tol] = pdfgeom.cluster(small, tol, tol, area=page.rect) if small else []
        for r in groups[tol]:
            if not any(abs(r.x0 - q.x0) + abs(r.y0 - q.y0) + abs(r.x1 - q.x1) + abs(r.y1 - q.y1) < 4 for q, _ in regs): regs.append((r, tol))
    core = {}
    def recheck(g):       # the agreement count and its note, after marks were taken out of a reading
        recs = [m["agrees"] for m in g.get("bars", []) + [p for l in g.get("lines", []) for p in l["points"]] if m["agrees"] is not None]
        g["check"] = [sum(recs), len(recs)] if recs else None; g["notes"] = [n for n in g["notes"] if not n.startswith("printed and measured values differ") and not (n.startswith("some bars carry no printed number") and all(b["printed"] is not None for b in g.get("bars", [])))]
        if recs and sum(recs) < len(recs): g["notes"].append(f"printed and measured values differ on {len(recs) - sum(recs)} of {len(recs)} marks")
    def ink(g, box):
        if "pie" in g: return g
        try:
            lo = leftover(page, box, g); g["unread_ink"] = round(lo, 2)
            if lo >= 0.3: g["notes"].append("the picture shows solid marks among these that were not read (a patterned, pale or image series?)")
        except Exception: pass
        return g
    for r, tol in regs:
        if r.width < 90 or r.height < 60 or r.width > 0.98 * W and r.height > 0.9 * H: continue
        box = (r + (-40, -30, 40, 30)) & page.rect
        others = [q for q in groups[tol] if q.width >= 90 and q.height >= 60 and not (q.width > 0.98 * W and q.height > 0.9 * H) and not q.intersects(r)]       # other charts: clusters of chart size apart from this one (one chart's clusters may overlap)
        foreign = lambda m, others=others: any(q.contains(m) for q in others)       # the widening takes in labels, not another chart's own drawings
        try: got = read(page, box, foreign=foreign)
        except Exception as e: got = {"refused": f"error {type(e).__name__}"}
        if "refused" not in got: out.append((box, ink(got, box), tol)); core[id(got)] = r
        elif refused is not None: refused.append((box, got["refused"]))       # for a caller with another source of words (see words_fn)
        def further(cur):       # several bar charts drawn in one region: read the bars again with those already read put aside
            taken = set()
            for _ in range(3):
                if "bars" not in cur: return
                taken |= {tuple(round(v, 1) for v in q["box"]) for q in cur["bars"]}
                try: cur = read(page, box, nopie=True, rects_fn=lambda pg, bx, taken=frozenset(taken): [r for r in rects(marks(pg, bx, foreign)) if tuple(round(v, 1) for v in r[:4]) not in taken])
                except Exception: return
                if "bars" not in cur or cur.get("scale") != "printed values" or not cur.get("check") or cur["check"][0] < cur["check"][1] or cur["check"][1] < len(cur["bars"]) or cur.get("log") or len({q["value"] for q in cur["bars"]}) < 3: return       # kept only if every bar has a printed number, all agree, and the numbers differ (not shaded cells or keys); numbers, not spellings: 10 and 10.0 are one
                cur["notes"].append("a further set of bars in the same region as another reading"); out.append((box, cur, tol))
        further(got)
        if "pie" in got:       # a pie may share its region with bars: look again without it (bars only: a wedge's outline could pass for a line)
            try: more = read(page, box, nopie=True, foreign=foreign)
            except Exception: more = {"refused": "error"}
            if "bars" in more:
                if more.pop("lines", None): recheck(more); more.pop("lines_scale", None)
                ck = more["check"]
                if ck and ck[1] >= 2 and ck[0] < 0.5 * ck[1]:       # read()'s own refusal, asked again of what is left: the lines' agreement may have been all that carried the reading
                    if refused is not None: refused.append((box, f"printed numbers disagree with the geometry on {ck[1] - ck[0]} of {ck[1]} marks (a table, or the wrong axis)"))
                else: out.append((box, ink(more, box), tol)); core[id(more)] = r; further(more)
            elif "refused" in more and refused is not None: refused.append((box, more["refused"]))
    def extent(g):
        M = [b["box"] for b in g.get("bars", [])] + [o["box"] for o in g.get("pie", [])] + [[q["x"], q["y"], q["x"], q["y"]] for l in g.get("lines", []) for q in l["points"]]
        return Rect(min(m[0] for m in M), min(m[1] for m in M), max(m[2] for m in M), max(m[3] for m in M))
    E = [extent(g) for _, g, _ in out]; n = lambda g: len(g.get("bars", [])) + len(g.get("pie", [])) + sum(len(l["points"]) for l in g.get("lines", []))
    kind = lambda g: "pie" if "pie" in g else "marks"; keep = []
    ids = lambda g: {tuple(round(v, 1) for v in b["box"]) for b in g.get("bars", [])} | {(round(q["x"], 1), round(q["y"], 1)) for l in g.get("lines", []) for q in l["points"]}
    I = [ids(g) for _, g, _ in out]
    def merged(i):       # a loose region's reading that is two charts already read apart: two tight readings inside it with no mark in common, each giving it a mark
        if out[i][2] <= 6: return False
        inner = [j for j in range(len(out)) if j != i and kind(out[j][1]) == kind(out[i][1]) and out[j][2] == 6 and E[i].contains(E[j]) and I[i] & I[j]]
        return any(not (I[a] & I[b]) for k, a in enumerate(inner) for b in inner[k + 1:])
    for i, (box, g, tol) in enumerate(out):
        same = [j for j in range(len(out)) if j != i and kind(out[j][1]) == kind(g)]
        if tol > 6 and any(out[j][2] == 6 and (E[i] + (-1, -1, 1, 1)).intersects(E[j]) and not (E[j] + (-1, -1, 1, 1)).contains(E[i]) and n(out[j][1]) < n(g) and not E[i].contains(E[j]) and I[i] & I[j] for j in same): continue
        if merged(i): continue
        if any((E[j] + (-1, -1, 1, 1)).contains(E[i]) and (n(out[j][1]), -j) > (n(g), -i) and not merged(j) for j in same): continue
        keep.append((box, g))
    for box, g in keep:       # a bar taken in from the chart next door (regions are widened and may overlap): it belongs to the reading whose own drawings hold it
        r = core.get(id(g)); mid = lambda b: Point(cx(b["box"]), cy(b["box"]))
        if r is None or "bars" not in g: continue
        theirs = [b for b in g["bars"] if not (r + (-2, -2, 2, 2)).contains(mid(b)) and any(h is not g and id(h) in core and (core[id(h)] + (-2, -2, 2, 2)).contains(mid(b)) and any([round(v) for v in q["box"]] == [round(v) for v in b["box"]] and (b["agrees"] is not True or q["agrees"] is True) for q in h.get("bars", [])) for _, h in keep)]       # kept here only if this copy agrees with its printed number and the other reading's does not
        if not theirs or len(theirs) > 0.34 * len(g["bars"]): continue
        g["bars"] = [b for b in g["bars"] if not any(b is t for t in theirs)]
        recheck(g)
        if g["check"] and g["check"][1] >= 2 and g["check"][0] < 0.5 * g["check"][1]: g["dropped"] = True       # the bars given away may have agreed with their numbers: what is left must still pass read()'s own threshold
    return [(box, g) for box, g in keep if not g.get("dropped")]


if __name__ == "__main__":      # python -m fugu_ocr.charts.chart_vec file.pdf [page [x0 y0 x1 y1]]      (pages count from 0)
    import pypdfium2; doc = pypdfium2.PdfDocument(sys.argv[1])
    if len(sys.argv) > 6: print(json.dumps(read(pdfgeom.page(doc, int(sys.argv[2])), [float(v) for v in sys.argv[3:7]]), indent=1, ensure_ascii=False)); sys.exit()
    for i in ([int(sys.argv[2])] if len(sys.argv) > 2 else range(len(doc))):
        for box, g in charts(pdfgeom.page(doc, i)):
            kind = "pie" if "pie" in g else " and ".join(k for k in ("bars", "lines") if k in g)
            print(json.dumps({"page": i, "region": [round(v, 1) for v in box], "kind": kind, **g}, ensure_ascii=False))
