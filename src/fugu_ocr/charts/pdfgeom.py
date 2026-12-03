# Copied from the research chart reader (pdfgeom.py, 3 Dec 2026) into fugu-ocr; change: no PyMuPDF adapter.
"""Page geometry for the vector chart reader (chart_vec.py), on pypdfium2 (BSD-3 / Apache-2.0). Clean-room: written from
pypdfium2/PDFium's public API (fpdf_edit.h, fpdf_text.h, fpdfview.h) and the PDF specification only; see
research_notes/charts_cleanroom.md for the rules followed, the design, and how every constant below was chosen.

    page(src, i)     -> Page   src: a path, bytes or a pypdfium2 PdfDocument; i counts from 0. Annotations and form fields
                                are flattened into the page first (the document is modified in memory, never saved).
    wrap(p)          -> Page   a Page as is; a pypdfium2 PdfPage as is (not flattened).
    cluster(rects, xtol, ytol, area=None) -> [Rect]   groups of rectangles joined by gaps of at most xtol / ytol.
    Page.rect                  the page as displayed: CropBox (within the MediaBox) turned by /Rotate, top-left origin, in points.
    Page.drawings(clips=False) every visible path: {"items", "rect", "type", "fill", "color", "width", "dashes", "clip", "oddclip"}
                               items: ("l", p, q), ("c", p, c1, c2, q), ("re", Rect); every coordinate is in the page frame above.
    Page.words(box=None)       [(x0, y0, x1, y1, text, block, line, word)] whose middle lies in box.
    Page.lines(box=None)       [{"dir", "bbox", "spans": [{"text", "size", "bbox"}]}] whose middle lies in box.
    Page.text()                the page's text, in content order.
    Page.render(box)           (width, height, RGB bytes) of the box at one pixel per point.
    Page.images()              [Rect] of the image objects on the page.
Nothing here is modelled on another PDF library."""
import ctypes, math, os
import pypdfium2 as pdfium, pypdfium2.raw as R

EPS = 0.01       # points: two coordinates closer than this are the same. Far below anything visible, far above float noise (~1e-4).


class Point:
    __slots__ = ("x", "y")
    def __init__(self, x=0.0, y=0.0):
        if not isinstance(x, (int, float)): x, y = x
        self.x = float(x); self.y = float(y)
    def __add__(self, o): o = o if isinstance(o, Point) else Point(o); return Point(self.x + o.x, self.y + o.y)
    def __sub__(self, o): o = o if isinstance(o, Point) else Point(o); return Point(self.x - o.x, self.y - o.y)
    def __mul__(self, k): return Point(self.x * k, self.y * k)
    __rmul__ = __mul__
    def __abs__(self): return math.hypot(self.x, self.y)
    def __iter__(self): yield self.x; yield self.y
    def __getitem__(self, i): return (self.x, self.y)[i]
    def __len__(self): return 2
    def __eq__(self, o): return tuple(self) == tuple(o)
    def __repr__(self): return f"Point({self.x:g}, {self.y:g})"


class Rect:
    """x0, y0 top left; x1, y1 bottom right. Rect() is the empty rectangle: the union with anything is that thing, even a
    rectangle of no size (a point), and it contains and meets nothing."""
    __slots__ = ("x0", "y0", "x1", "y1")
    def __init__(self, *a):
        if not a: a = (math.inf, math.inf, -math.inf, -math.inf)
        elif len(a) == 1: a = tuple(a[0])
        elif len(a) == 2: a = (a[0][0], a[0][1], a[1][0], a[1][1])
        self.x0, self.y0, self.x1, self.y1 = map(float, a)
    @property
    def valid(self): return self.x0 <= self.x1 and self.y0 <= self.y1
    @property
    def width(self): return max(0.0, self.x1 - self.x0)
    @property
    def height(self): return max(0.0, self.y1 - self.y0)
    def get_area(self): return self.width * self.height
    @property
    def tl(self): return Point(self.x0, self.y0)
    @property
    def tr(self): return Point(self.x1, self.y0)
    @property
    def bl(self): return Point(self.x0, self.y1)
    @property
    def br(self): return Point(self.x1, self.y1)
    def normalize(self): return Rect(min(self.x0, self.x1), min(self.y0, self.y1), max(self.x0, self.x1), max(self.y0, self.y1))
    def __and__(self, o): o = Rect(o); return Rect(max(self.x0, o.x0), max(self.y0, o.y0), min(self.x1, o.x1), min(self.y1, o.y1))
    def __or__(self, o):
        o = Rect(o) if not isinstance(o, Point) else Rect(o.x, o.y, o.x, o.y)
        return Rect(min(self.x0, o.x0), min(self.y0, o.y0), max(self.x1, o.x1), max(self.y1, o.y1))
    def __add__(self, d): return Rect(self.x0 + d[0], self.y0 + d[1], self.x1 + d[2], self.y1 + d[3])
    def contains(self, o):
        if isinstance(o, Point) or len(o) == 2: x, y = o; return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1
        o = Rect(o); return o.valid and self.x0 <= o.x0 and self.y0 <= o.y0 and o.x1 <= self.x1 and o.y1 <= self.y1
    def intersects(self, o):       # touching counts; a rectangle of no size counts where it lies
        o = Rect(o); return self.valid and o.valid and self.x0 <= o.x1 and o.x0 <= self.x1 and self.y0 <= o.y1 and o.y0 <= self.y1
    def __iter__(self): yield self.x0; yield self.y0; yield self.x1; yield self.y1
    def __getitem__(self, i): return (self.x0, self.y0, self.x1, self.y1)[i]
    def __len__(self): return 4
    def __eq__(self, o):
        try: return tuple(self) == tuple(o)
        except TypeError: return False
    def __repr__(self): return f"Rect({self.x0:g}, {self.y0:g}, {self.x1:g}, {self.y1:g})"


# ---------------------------------------------------------------- matrices (a, b, c, d, e, f): x' = a x + c y + e, y' = b x + d y + f
def mul(m, n):
    """m first, then n."""
    a, b, c, d, e, f = m; A, B, C, D, E, F = n
    return (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F)


def apply(m, x, y): return Point(m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def display_matrix(box, rot):
    """PDF user space -> the page as displayed: origin at the top left of the visible box, y downwards, turned by /Rotate
    (clockwise). Checked against PDFium's FPDF_PageToDevice and its renderer for all four turns."""
    l, b, r, t = box
    return {0: (1, 0, 0, -1, -l, t), 90: (0, 1, 1, 0, -b, -l), 180: (-1, 0, 0, 1, r, -b), 270: (0, -1, -1, 0, t, r)}[rot]


def _mat(obj):
    m = R.FS_MATRIX()
    if not R.FPDFPageObj_GetMatrix(obj, m): return (1, 0, 0, 1, 0, 0)
    return (m.a, m.b, m.c, m.d, m.e, m.f)


def _segments(count, get):
    """A PDFium path as subpaths: [[closed, [(kind, x, y)...]]] with kind "m", "l" or "c" (a curve is three "c" points)."""
    subs = []; x = ctypes.c_float(); y = ctypes.c_float()
    for k in range(count):
        s = get(k); R.FPDFPathSegment_GetPoint(s, x, y); t = R.FPDFPathSegment_GetType(s)
        if t == R.FPDF_SEGMENT_MOVETO or not subs: subs.append([False, []])
        subs[-1][1].append(("m" if t == R.FPDF_SEGMENT_MOVETO else "c" if t == R.FPDF_SEGMENT_BEZIERTO else "l", x.value, y.value))
        if R.FPDFPathSegment_GetClose(s): subs[-1][0] = True
    return subs


def _box_corners(P):
    """If the points (closing point left out) are the four corners of an upright rectangle, walked side by side, that rectangle."""
    if len(P) == 5 and abs(P[4].x - P[0].x) < EPS and abs(P[4].y - P[0].y) < EPS: P = P[:4]
    if len(P) != 4: return None
    for a, b in zip(P, P[1:] + P[:1]):
        if abs(a.x - b.x) >= EPS and abs(a.y - b.y) >= EPS: return None       # a slanted side
    xs = sorted(p.x for p in P); ys = sorted(p.y for p in P)
    if xs[1] - xs[0] >= EPS or xs[3] - xs[2] >= EPS or ys[1] - ys[0] >= EPS or ys[3] - ys[2] >= EPS: return None       # not two xs and two ys
    return Rect(xs[0], ys[0], xs[3], ys[3])


def _curve_extent(p0, p1, p2, p3):
    """Exact bounding box of a cubic Bezier: its ends and the points where its derivative is nought in x or in y."""
    ts = [0.0, 1.0]
    for a0, a1, a2, a3 in ((p0.x, p1.x, p2.x, p3.x), (p0.y, p1.y, p2.y, p3.y)):
        d0, d1, d2 = a1 - a0, a2 - a1, a3 - a2; A = d0 - 2 * d1 + d2; B = 2 * (d1 - d0); C = d0
        if abs(A) < 1e-12:
            if abs(B) > 1e-12: ts.append(-C / B)
        else:
            q = B * B - 4 * A * C
            if q >= 0: r = math.sqrt(q); ts += [(-B + r) / (2 * A), (-B - r) / (2 * A)]
    pts = [p0 * (1 - t) ** 3 + p1 * (3 * t * (1 - t) ** 2) + p2 * (3 * t * t * (1 - t)) + p3 * t ** 3 for t in ts if 0 <= t <= 1]
    return min(p.x for p in pts), min(p.y for p in pts), max(p.x for p in pts), max(p.y for p in pts)


def path_items(subs, m, filled):
    """Subpaths in PDF space -> (items, bounding box) in the page frame. A subpath that is an upright rectangle becomes one
    ("re", Rect): closed by the close operator or by returning to its start, or (filled) closed implicitly, since a fill closes
    every subpath. Everything else becomes lines and curves; a closed subpath gets its closing line."""
    items = []; x0 = y0 = math.inf; x1 = y1 = -math.inf
    for closed, S in subs:
        if len(S) < 2: continue        # a lone move draws nothing
        P = [apply(m, x, y) for _, x, y in S]
        if all(k != "c" for k, _, _ in S[1:]):
            back = abs(P[-1].x - P[0].x) < EPS and abs(P[-1].y - P[0].y) < EPS
            r = _box_corners(P) if (closed or back or filled) else None
            if r is not None:
                items.append(("re", r)); x0 = min(x0, r.x0); y0 = min(y0, r.y0); x1 = max(x1, r.x1); y1 = max(y1, r.y1); continue
        cur = P[0]; k = 1
        while k < len(S):
            if S[k][0] == "c" and k + 2 < len(S):
                c1, c2, q = P[k], P[k + 1], P[k + 2]; items.append(("c", cur, c1, c2, q)); e = _curve_extent(cur, c1, c2, q)
                x0 = min(x0, e[0]); y0 = min(y0, e[1]); x1 = max(x1, e[2]); y1 = max(y1, e[3]); cur = q; k += 3; continue
            q = P[k]; items.append(("l", cur, q)); cur = q; k += 1
        if closed and (abs(cur.x - P[0].x) >= EPS or abs(cur.y - P[0].y) >= EPS): items.append(("l", cur, P[0]))
        for p in P: x0 = min(x0, p.x); y0 = min(y0, p.y); x1 = max(x1, p.x); y1 = max(y1, p.y)
    return items, Rect(x0, y0, x1, y1)


def _colour(get, obj):
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    if not get(obj, r, g, b, a) or a.value == 0: return None        # no colour, or fully transparent paint: nothing shows
    return (r.value / 255, g.value / 255, b.value / 255)


def _clip(obj, m, cache):
    """The clip PDFium keeps on an object (in its parent's space; m takes that space to the page frame) ->
    (bounding box, whether some clip shape is not an upright rectangle, pieces), or None if the object is not clipped.
    pieces: when the clip is one path made only of upright rectangles (the union of several, as for a pattern laid over
    three bars at once), those rectangles in the page frame; else None.
    Many objects often share one clip, sometimes of thousands of segments (30,000 paths under one clip of 13,142 segments
    on one unseen page), so a clip is read once per page and found again by a fingerprint: the number of paths, each
    path's number of segments, five of its points spread along it, and m."""
    c = R.FPDFPageObj_GetClipPath(obj)
    n = R.FPDFClipPath_CountPaths(c) if c else -1
    if n <= 0: return None
    x = ctypes.c_float(); y = ctypes.c_float(); key = [m]
    for p in range(n):
        k = R.FPDFClipPath_CountPathSegments(c, p); key.append(k)
        for j in sorted({0, k // 4, k // 2, 3 * k // 4, k - 1}) if k else ():
            R.FPDFPathSegment_GetPoint(R.FPDFClipPath_GetPathSegment(c, p, j), x, y); key += (x.value, y.value)
    key = tuple(key)
    if key in cache: return cache[key]
    box = Rect(-math.inf, -math.inf, math.inf, math.inf); odd = False; pieces = None
    for p in range(n):
        subs = _segments(R.FPDFClipPath_CountPathSegments(c, p), lambda k: R.FPDFClipPath_GetPathSegment(c, p, k))
        P = [apply(m, x, y) for _, S in subs for _, x, y in S]
        if not P: box = Rect(); break        # an empty clip: nothing shows
        box = box & Rect(min(q.x for q in P), min(q.y for q in P), max(q.x for q in P), max(q.y for q in P))
        rs = [None if any(k == "c" for k, _, _ in S) else _box_corners([apply(m, x, y) for _, x, y in S]) for _, S in subs]
        if len(subs) != 1 or rs[0] is None: odd = True
        if n == 1 and len(rs) > 1 and all(r is not None for r in rs): pieces = rs
    cache[key] = (box, odd, pieces); return cache[key]


# ---------------------------------------------------------------- text
# Word boxes are the font's boxes for each character (PDFium's loose char box: advance width by ascent to descent), so every
# character of a word, a "-" or "." included, has the height of its line and the box's middle sits where the line's is.
# Words split at white space and where the gap between two characters, measured between those boxes (advance to next
# origin), is more than WORD_GAP of the font size. Lines (for exponents and slanted labels) split where the direction
# changes, where the next character is more than LINE_RISE of the size off the line (a raised exponent stays on its line),
# or where it lies more than LINE_GAP of the size beyond either end of the line. A glyph drawn again within DUP of the
# size of the same glyph on its line (overprinted bold) is dropped.
BOX = "loose"       # "tight" (PDFium's ink boxes) was measured against it on the generated sets and is worse; see the notes
WORD_GAP = 0.15
LINE_RISE = 0.6
LINE_GAP = 2.0
DUP = 0.15
MIRROR = str.maketrans("()[]{}<>", ")(][}{><")
SPACES = {0x20, 0xA0, 0x09, 0x3000} | set(range(0x2000, 0x200C))


class Page:
    def __init__(self, pg, doc=None):
        self.pg = pg; self.doc = doc; P = pg.raw       # keep both: a PdfPage that is collected closes its handle
        fs = R.FS_RECTF(); R.FPDF_GetPageBoundingBox(P, fs)       # the CropBox within the MediaBox
        rot = R.FPDFPage_GetRotation(P) * 90; self.D = display_matrix((fs.left, fs.bottom, fs.right, fs.top), rot)
        w, h = fs.right - fs.left, fs.top - fs.bottom
        self.rect = Rect(0, 0, h, w) if rot in (90, 270) else Rect(0, 0, w, h)
        self._drawings = self._images = self._chars = self._lines = None

    # ------------------------------------------------------------ drawings
    def _walk(self):
        out = []; imgs = []; P = self.pg.raw; full = (self.rect, False); cache = {}
        def walk(n, get, M, clip):
            for k in range(n):
                o = get(k); t = R.FPDFPageObj_GetType(o); own = _clip(o, M, cache)
                cl = clip if own is None else (clip[0] & own[0], clip[1] or own[1])
                if not cl[0].valid: continue       # clipped away entirely
                if t == R.FPDF_PAGEOBJ_PATH and own is not None and own[2]:       # a path under a union of rectangles
                    d = self._path(o, mul(_mat(o), M), cl)
                    if d and (all(it[0] == "re" for it in d["items"]) or "f" not in d["type"]):       # rectangles, or strokes: one drawing per clip rectangle
                        for r in own[2]:       # (a filled curve is kept whole, so that a wedge's area is never counted twice)
                            e = self._path(o, mul(_mat(o), M), (clip[0] & r, clip[1]))
                            if e: out.append(e)
                    elif d: out.append(d)
                    continue
                if t == R.FPDF_PAGEOBJ_FORM:
                    walk(R.FPDFFormObj_CountObjects(o), lambda j, o=o: R.FPDFFormObj_GetObject(o, j), mul(_mat(o), M), cl)
                elif t == R.FPDF_PAGEOBJ_PATH:
                    d = self._path(o, mul(_mat(o), M), cl)
                    if d: out.append(d)
                elif t == R.FPDF_PAGEOBJ_IMAGE:
                    l, b, r, tp = (ctypes.c_float() for _ in range(4)); R.FPDFPageObj_GetBounds(o, l, b, r, tp)      # in the parent's space
                    Q = [apply(M, x, y) for x in (l.value, r.value) for y in (b.value, tp.value)]
                    box = Rect(min(q.x for q in Q), min(q.y for q in Q), max(q.x for q in Q), max(q.y for q in Q)) & cl[0]
                    if box.valid: imgs.append(box)
        walk(R.FPDFPage_CountObjects(P), lambda k: R.FPDFPage_GetObject(P, k), self.D, full)
        self._drawings, self._images = out, imgs

    def _path(self, o, m, cl):
        fm = ctypes.c_int(); st = ctypes.c_int(); R.FPDFPath_GetDrawMode(o, fm, st)
        fill = _colour(R.FPDFPageObj_GetFillColor, o) if fm.value else None
        colour = _colour(R.FPDFPageObj_GetStrokeColor, o) if st.value else None
        filled = fill is not None; stroked = colour is not None
        if not (filled or stroked): return None       # neither fill nor stroke shows (on 400 tagged pages PDFium gave every fill a colour; 617 fills were fully transparent)
        items, rect = path_items(_segments(R.FPDFPath_CountSegments(o), lambda k: R.FPDFPath_GetPathSegment(o, k)), m, filled)
        if not items or not (rect & cl[0]).valid: return None       # nothing drawn, or all of it outside its clip
        scale = math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))
        width = None; dashes = None
        if stroked:
            w = ctypes.c_float(); R.FPDFPageObj_GetStrokeWidth(o, w); width = round(w.value * scale, 3)
            n = R.FPDFPageObj_GetDashCount(o)
            if n > 0:
                arr = (ctypes.c_float * n)(); R.FPDFPageObj_GetDashArray(o, arr, n); ph = R.FPDFPageObj_GetDashPhase(o, ctypes.byref(w := ctypes.c_float())) and w.value
                dashes = "[" + " ".join(f"{round(v * scale, 3):g}" for v in arr) + f"] {round((ph or 0) * scale, 3):g}"
        return {"items": items, "rect": rect, "type": ("f" if filled else "") + ("s" if stroked else ""), "fill": fill if filled else None,
                "color": colour if stroked else None, "width": width, "dashes": dashes, "clip": cl[0], "oddclip": cl[1]}

    def drawings(self, clips=False):
        """Every visible path, in content order (form XObjects entered where they are drawn). The clip is the bounding box of
        every clip on the way (and the page), so it is always there; "oddclip" says some clip on the way was not an upright rectangle."""
        if self._drawings is None: self._walk()
        return self._drawings

    def images(self):
        if self._images is None: self._walk()
        return self._images

    # ------------------------------------------------------------ text
    def _load_text(self):
        """Every character the file draws (white space included, PDFium's generated ones left out) as
        (char, box, origin, baseline direction, effective size), in content order."""
        tp = R.FPDFText_LoadPage(self.pg.raw); n = R.FPDFText_CountChars(tp); D = self.D; chars = []
        l, r_, b, t = (ctypes.c_double() for _ in range(4)); lb = R.FS_RECTF(); ox, oy = ctypes.c_double(), ctypes.c_double(); m = R.FS_MATRIX(); text = []
        for i in range(n):
            u = R.FPDFText_GetUnicode(tp, i); text.append(chr(u) if 0 < u < 0x110000 else "")
            if R.FPDFText_IsGenerated(tp, i) == 1 or u in (0, 10, 13): continue       # PDFium's own guesses at spaces and line ends: not used
            if BOX == "tight": R.FPDFText_GetCharBox(tp, i, l, r_, b, t); x0, x1, y0, y1 = l.value, r_.value, b.value, t.value
            else: R.FPDFText_GetLooseCharBox(tp, i, lb); x0, x1, y0, y1 = lb.left, lb.right, lb.bottom, lb.top
            R.FPDFText_GetCharOrigin(tp, i, ox, oy); R.FPDFText_GetMatrix(tp, i, m)
            size = R.FPDFText_GetFontSize(tp, i) * math.sqrt(abs(m.a * m.d - m.b * m.c))      # Tf size times the text and graphics scaling
            Q = [apply(D, x, y) for x in (x0, x1) for y in (y0, y1)]
            dx, dy = D[0] * m.a + D[2] * m.b, D[1] * m.a + D[3] * m.b; k = math.hypot(dx, dy) or 1.0       # the baseline's direction on the page
            chars.append((" " if u in SPACES else chr(u), Rect(min(q.x for q in Q), min(q.y for q in Q), max(q.x for q in Q), max(q.y for q in Q)),
                          apply(D, ox.value, oy.value), (dx / k, dy / k), size or 1.0, len(chars)))
        R.FPDFText_ClosePage(tp); self._text = "".join(text); self._chars = chars

    def _group(self):
        """Characters -> lines -> words. A line gathers, in content order, the characters that run the same way, sit on
        its baseline and lie within reach of its extent, on either side (right-to-left text and text set out of order
        join too); then it is sorted along the baseline and split into words at white space and gaps."""
        if self._chars is None: self._load_text()
        runs = []; cur = None
        for c in self._chars:
            ch, box, org, d, size, _ = c
            if cur is not None:
                pd = cur["dir"]; q = cur["last"]; s = max(size, q[4]); v = (org.x - q[2].x, org.y - q[2].y)
                lo, hi = self._lo(box, pd), self._hi(box, pd)
                join = (d[0] * pd[0] + d[1] * pd[1] >= 0.996 and abs(v[0] * pd[1] - v[1] * pd[0]) <= LINE_RISE * s       # 0.996: within 5 degrees
                        and max(lo - cur["hi"], cur["lo"] - hi) <= LINE_GAP * s)
                if join and ch != " " and any(e[0] == ch and abs(e[2].x - org.x) + abs(e[2].y - org.y) < DUP * s for e in cur["chars"][-40:]): continue       # the same glyph drawn again on itself (overprinted bold)
            else: join = False
            if not join:
                if ch == " ": continue
                cur = {"dir": d, "chars": [], "lo": math.inf, "hi": -math.inf}; runs.append(cur)
            cur["chars"].append(c); cur["last"] = c
            cur["lo"] = min(cur["lo"], self._lo(box, cur["dir"])); cur["hi"] = max(cur["hi"], self._hi(box, cur["dir"]))
        W = []; L = []
        for li, run in enumerate(runs):
            pd = run["dir"]; C = sorted(run["chars"], key=lambda c: self._lo(c[1], pd))
            # Line-adaptive word gap: if the line has explicit space characters with tighter spacing than
            # WORD_GAP, use that line's usual space gap so adjacent table cells don't glue together.
            sp_ratios = []
            last_ns = None; saw_sp = False
            for c in C:
                if c[0] == " ": saw_sp = True; continue
                if saw_sp and last_ns is not None:
                    g = self._lo(c[1], pd) - self._hi(last_ns[1], pd)
                    s_ = max(c[4], last_ns[4])
                    if g > 0 and s_ > 0: sp_ratios.append(g / s_)
                last_ns = c; saw_sp = False
            if sp_ratios:
                sp_ratios.sort()
                med_sp = sp_ratios[len(sp_ratios) // 2]
                line_gap_ratio = min(WORD_GAP, max(0.05, 0.85 * med_sp))
            else:
                line_gap_ratio = WORD_GAP
            words = []; spans = []; prev = None; space = True
            for c in C:
                if c[0] == " ": space = True; continue
                if prev is not None:
                    gap = self._lo(c[1], pd) - self._hi(prev[1], pd)
                    if gap > line_gap_ratio * max(c[4], prev[4]): space = True
                    elif prev[0] in ")]}\ufd3f" and c[0] in "([{\ufd3e$€£¥": space = True
                if space: words.append([])
                words[-1].append(c)
                if not spans or abs(spans[-1]["size"] - c[4]) > 0.02 * c[4]: spans.append({"size": c[4], "chars": [], "sep": []})
                spans[-1]["sep"].append(bool(spans[-1]["chars"]) and space); spans[-1]["chars"].append(c)
                prev = c; space = False
            for wi, w in enumerate(words):
                b = Rect()
                for c in w: b = b | c[1]
                t = "".join(c[0] for c in w)
                if len(w) > 1 and min(w, key=lambda c: c[5]) is w[-1]: t = t.translate(MIRROR)       # stored right to left: brackets are mirrored on display (Unicode bidi mirroring)
                W.append((b.x0, b.y0, b.x1, b.y1, t, 0, li, wi))
            sl = []; lb = Rect()
            for sp in spans:
                b = Rect()
                for c in sp["chars"]: b = b | c[1]
                lb = lb | b; sl.append({"text": "".join((" " if f else "") + c[0] for c, f in zip(sp["chars"], sp["sep"])), "size": sp["size"], "bbox": tuple(b)})
            if sl: L.append({"dir": pd, "bbox": tuple(lb), "spans": sl})
        self._words, self._lines = W, L

    @staticmethod
    def _lo(b, d): return min(b.x0 * d[0], b.x1 * d[0]) + min(b.y0 * d[1], b.y1 * d[1])       # a box's extent along a direction
    @staticmethod
    def _hi(b, d): return max(b.x0 * d[0], b.x1 * d[0]) + max(b.y0 * d[1], b.y1 * d[1])

    def words(self, box=None):
        if self._lines is None: self._group()
        if box is None: return list(self._words)
        box = Rect(box); return [w for w in self._words if box.contains(Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))]

    def lines(self, box=None):
        if self._lines is None: self._group()
        if box is None: return list(self._lines)
        box = Rect(box); return [l for l in self._lines if box.contains(Point((l["bbox"][0] + l["bbox"][2]) / 2, (l["bbox"][1] + l["bbox"][3]) / 2))]

    def text(self):
        if self._chars is None: self._load_text()
        return self._text

    # ------------------------------------------------------------ pixels
    def render(self, box):
        """The box drawn at one pixel per point: (width, height, RGB bytes, rows top to bottom). Pixel (0, 0) is the box's top
        left corner, rounded to a whole point."""
        x0, y0 = round(box[0]), round(box[1]); w = max(1, round(box[2]) - x0); h = max(1, round(box[3]) - y0)
        bm = R.FPDFBitmap_Create(w, h, 0)
        try:
            R.FPDFBitmap_FillRect(bm, 0, 0, w, h, 0xFFFFFFFF)
            R.FPDF_RenderPageBitmap(bm, self.pg.raw, -x0, -y0, round(self.rect.width), round(self.rect.height), 0, 0)
            stride = R.FPDFBitmap_GetStride(bm); buf = ctypes.string_at(R.FPDFBitmap_GetBuffer(bm), stride * h)
        finally: R.FPDFBitmap_Destroy(bm)
        out = bytearray(w * h * 3)
        for y in range(h):       # BGRA rows -> RGB
            row = buf[y * stride: y * stride + 4 * w]; o = y * w * 3
            out[o: o + 3 * w: 3] = row[2::4]; out[o + 1: o + 3 * w: 3] = row[1::4]; out[o + 2: o + 3 * w: 3] = row[0::4]
        return w, h, bytes(out)


# ---------------------------------------------------------------- opening
def page(src, i=0):
    doc = src if isinstance(src, pdfium.PdfDocument) else pdfium.PdfDocument(src)
    pg = doc[i]
    if R.FPDFPage_GetAnnotCount(pg.raw) > 0 and R.FPDFPage_Flatten(pg.raw, R.FLAT_NORMALDISPLAY) == R.FLATTEN_SUCCESS:
        pg.close(); pg = doc[i]       # PDFium applies the flattened content only to a page loaded afresh
    return Page(pg, doc)


def wrap(p):
    if isinstance(p, Page) or hasattr(p, "drawings"): return p       # ours, or already adapted
    if isinstance(p, pdfium.PdfPage): return Page(p, p.pdf)
    raise TypeError(f"not a page this reader takes: {type(p).__name__}")


# ---------------------------------------------------------------- grouping
def cluster(rects, xtol, ytol, area=None):
    """Groups of rectangles that touch, directly or through others, where touching allows a gap of up to xtol across and
    ytol up and down. -> [Rect] (each group's bounding box, within area), in the order of each group's first member.
    With an area (the page), a rectangle spanning 90% or more of its width or height takes no part: page-wide rules,
    frames and layout-grid lines would otherwise join every chart on the page into one page-sized group.
    Grid of cells with union-find: each rectangle is filed in the cells its widened box covers and compared with the others
    filed there, skipping those already in its group, so it is near linear on real pages."""
    B = [Rect(r) for r in rects]
    if area is not None:
        area = Rect(area); B = [b for b in B if b.intersects(area) and (b & area).width < 0.9 * area.width and (b & area).height < 0.9 * area.height]
    n = len(B); up = list(range(n))
    def find(i):
        while up[i] != i: up[i] = up[up[i]]; i = up[i]
        return i
    hx, hy = xtol / 2, ytol / 2; G = max(32.0, 4 * max(xtol, ytol)); cells = {}
    for i, b in enumerate(B):
        X0, Y0, X1, Y1 = b.x0 - hx, b.y0 - hy, b.x1 + hx, b.y1 + hy
        for cx in range(math.floor(X0 / G), math.floor(X1 / G) + 1):
            for cy in range(math.floor(Y0 / G), math.floor(Y1 / G) + 1):
                L = cells.setdefault((cx, cy), [])
                for j in L:
                    ri, rj = find(i), find(j)
                    if ri == rj: continue
                    c = B[j]
                    if c.x0 - hx <= X1 and X0 <= c.x1 + hx and c.y0 - hy <= Y1 and Y0 <= c.y1 + hy: up[ri] = rj
                L.append(i)
    groups = {}
    for i in range(n): r = find(i); groups[r] = groups.get(r, Rect()) | B[i]
    first = {}
    for i in range(n): first.setdefault(find(i), i)
    out = [groups[r] for r in sorted(groups, key=lambda r: first[r])]
    return [g & area for g in out] if area is not None else out
