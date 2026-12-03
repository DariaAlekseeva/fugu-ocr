# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "pillow", "numba", "pypdfium2", "scipy", "onnxruntime"]
# ///
"""Fugu OCR: read a PDF into text, line boxes and estimated character boxes, page by page.

  uv run read_pdf.py <file.pdf> [options]
  uv run read_pdf.py --file-list paths.txt --output-dir results [options]

The dependencies are declared at the top of this file, so uv installs them on the first run; by hand:
  uv run --with torch --with numpy --with pillow --with numba --with pypdfium2 --with scipy --with onnxruntime python read_pdf.py <file.pdf>
Without PyTorch: the small reader on a CPU (--reader strip --device cpu) needs only numpy, onnxruntime, pypdfium2 and pillow,
plus scipy for --text-layer or where no C++ compiler is found; everything else needs PyTorch and says so. The header above
always installs PyTorch, so for that case name the packages yourself:
  uv run --with numpy --with onnxruntime --with pypdfium2 --with pillow --with scipy python read_pdf.py <file.pdf> --reader strip --device cpu
Run it from this folder: the weights are looked up in ./weights. Standard output gets, per page, one header line (page number,
what was read, render and read seconds) and then the text; notes and the closing summary go to standard error. There is no --help,
and a misspelled option is not reported: it is ignored.

Input and output
  --pages A-B              pages to read, counted from 1 (one number or a range); all pages by default
  --json out.jsonl         also write one JSON line per page: "page", "text" and, by reader, "lines" and "chars" with boxes and
                           confidences (line reader: both; small reader: lines only; cell reader: characters only). Boxes are in
                           PDF points from the top-left corner; character boxes are estimates.
  --file-list paths.txt    batch mode: one PDF path per non-empty line (relative paths start at the list's folder); needs
  --output-dir results     --output-dir, which gets one <stem>.jsonl per PDF (file names must differ), put in place when the PDF
                           has been read in full. --json is not taken here; --pages applies to every PDF.
  --fail-fast              batch mode: stop at the first PDF that fails. Without it a PDF that cannot be opened or has a failing
                           page gets no output file and the batch goes on; the failures are listed on standard error at the end
                           and the exit status is 1.
  --page-timeout S         batch mode with --workers or --render-workers: a worker that returns no page within S seconds
                           (default 300) is replaced and that PDF fails
  --startup-timeout S      the same runs: workers that have not started within S seconds (default 900) end the batch

Serve mode (a daemon over a local folder; no network, no authentication: whoever can write the folder can submit)
  uv run read_pdf.py --serve <spool> [reader options]            the daemon: models load once, then every PDF that appears in
                           <spool>/in/ is read and ends as <spool>/out/<stem>.jsonl (the bytes --json writes for that PDF) or,
                           if it cannot be read, as <spool>/failed/<stem>.err (JSON: document, page, error) with the PDF beside
                           it; read inputs move to <spool>/done/, and <spool>/status.json is rewritten every few seconds. A
                           failing document does not stop the daemon. It takes no PDF, --json, --file-list or
                           --render-workers; --workers, --page-timeout and --startup-timeout as in batch mode. Reader options
                           are the daemon's, not the request's.
  uv run read_pdf.py --submit <spool> file.pdf [--wait] [--timeout S]   the client: copies the PDF into <spool>/in/ and returns
                           (it does not load the models). --wait blocks until the result is there and prints the JSONL to
                           standard output (exit 1 and the error on standard error if the document failed); --timeout S
                           gives up after S seconds (exit 2). A name already waiting or being read is refused.
  --stop-timeout S         the daemon, after SIGTERM or SIGINT: no new document is taken, those in hand are finished for at
                           most S seconds (default 60), the rest go back to <spool>/in/; exit status 0. A second signal
                           stops at once.
  On a GPU (CUDA) the daemon compiles the line reader by default (a one-off warm-up of a minute or two); its output then
  differs slightly from the single-document command's. --no-compile turns that off and gives the same bytes. On the CPU and
  on Apple GPUs nothing is compiled.

Readers
  --reader line|strip|cell line (default): the line reader, weights/lbm4.pt. strip: the small CPU reader (not the default).
                           cell: the micro cell reader, weights/xk4.pt (a .pt path on the command line replaces it).
  --line-weights F         the line reader's weights (weights/lbm3.pt is the earlier Latin-only one)
  --strip-finder F, --strip-rec F   the small reader's weights (weights/striprec_ht16_p2d_ctc_gt.pt is the earlier one)
  --strip-bucket N         the small reader reads lines of similar length together, N at a time (0 turns it off)

Line reader (and, where they apply, the small reader)
  --line-min-conf X        lines with mean confidence under X leave the text (default 0.6; 0 keeps all)
  --word-min-conf X        words of non-CJK lines with mean confidence under X leave the text (default 0.8; 0 turns it off); in the JSON
                           their characters stay, marked "dropped"
  --line-scale self|cell   who decides the page scale: the line reader itself (default) or the cell reader
  --cjk auto|off           Japanese and Korean lines (default auto); --image-drop also drops lines inside pictures of a CJK page
  --cell-fallback auto|off the cell reader takes over a page the line reader cannot read and that is Cyrillic (default auto)
  --no-split-columns       do not split found lines at column gaps (on by default; --split-columns is accepted and changes nothing)
  --no-table-rows          (rows are the default) in the text, the cells of a table row are on one line, left to right, joined by
                           two blanks, so a label stays with its figures; columns are NOT aligned (nothing stands for an empty
                           cell). JSON lines of one row carry the same "row". On charts, axis ticks may be paired like a row.
                           --no-table-rows gives one cell per line, as before 2 Dec 2026. Not applied with --layout,
                           --layout-text or --reader cell.
  --table-columns          off by default: a table row is tab-separated, one field per estimated column, empty where the row has
                           no cell; JSON lines also carry "col" (and "cols"), an estimate. It can put a figure in the wrong
                           field on tables with empty or merged cells. --no-table-rows wins over it.
  --no-end-marks           do not look past a line's ends for a cut-off minus sign or bracket (on by default)
  --no-rescue              do not correct look-alike characters in amounts and percentages from the reader's second choice (on
                           by default; --rescue-amounts and --rescue-percent name its two parts). Corrected characters carry
                           "guess", "raw_c" and "raw_conf" in the JSON.
  --rescue-signs           off by default: put back a thousands separator or decimal point the reader left out of an amount;
                           such characters carry "guess" and "inserted"
  --rotate auto|off        turn pages that arrive sideways or upside down (default auto); the JSON then carries "turn"
  --layout, --layout-text  run the layout model after the read: the JSON gets "blocks" in reading order; --layout-text also
                           prints the text block by block. The small reader has no layout step and says so.

Cell reader only (the line reader refuses these)
  --plain, --no-zoom, --big   page scale and enlargement of small text: no shrinking of large print / one plain pass / an
                           added half-size pass for large titles
  --letters, --scan        swap an unsure letter for the second choice when the page's language favours it (--scan: on
                           English pages too); swapped letters carry "guess"
  --fix, --fix-edits       word-list correction of unsure letters; --fix-edits also adds or removes one letter
  --pitch                  spaces by character cells, for fixed-pitch type
  --drop                   drop unsure characters next to unreadable ones
  --undouble on|off        the repeat check (default on)

Speed
  --device cuda|mps|cpu    default: the first of these that is available
  --cpu-engine torch|onnx  on the CPU: ONNX Runtime when it is installed and the graphs are in weights/ (default), else PyTorch
                           (a third engine, openvino-int8, is not included: see the end)
  --threads N              CPU threads
  --workers N              N processes, each with its own models, read whole pages; 0 = one process. Default: on CUDA with the
                           line reader and without --layout, several (for one PDF only when more than one page is read); else 0
  --render-workers N       batch mode: N processes only render the pages, this one reads
  --gpu-mem-cap G          CUDA only, off by default: no process may hold more than G GiB of GPU memory (4 is the smallest value
                           measured safe on A4/letter pages); a page that does not fit is read once more, then fails with a message
  --compile, --no-compile, --compile-parts trunk,head,cell   CUDA only: torch.compile for the line reader (off by default)

The PDF's own text (opt-in; neither level is on by default, and neither is proof against a PDF made to deceive)
  --text-layer=fast        take a page's text from the PDF itself after a spot check (12 tokens read from the picture and
                           compared) and an ink check (text where the page has ink); a page that fails is read as usual.
                           Regions drawn as shapes, such as charts, have no text in the PDF: they are read and appended.
                           Also written --text-layer fast.
  --text-layer             the verified level: every amount is read from the picture and compared, and what disagrees is
                           read as usual. Known limits: three kinds of tampering still pass (part of a prefix's strokes
                           erased; a prefix drawn as a shape in front of body text; slanted ghost text under real text).
                           With --layout the text layer is not used. Batches with either level are read in one process.

Not included in this release
  --handwriting                Handwriting support is not included in this release.
  --cpu-engine openvino-int8   The openvino-int8 CPU engine is not included in this release.
"""
import json, math, re, sys, time
from functools import partial
import os
if __name__ == "__main__" and "--submit" in sys.argv:
    import spool; sys.exit(spool.submit_main(sys.argv[1:]))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pypdfium2 as pdfium
try: import torch; TORCH = True
except ImportError: from notorch import torch; TORCH = False
import os, charnet2, fastpipe, train2 as T, upright
from notorch import NeedTorch
from charnet2 import CHARS, OTHER, char_of
fastpipe.CHARS = CHARS

def opt(a, name, default): return a[a.index(name) + 1] if name in a else default

_W = {}
def _words():
    if not _W: _W.update(fastpipe.load_words(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lexicon_en.txt")))
    return _W

_L = set()
def _lex():
    if not _L: _L.update(w.split()[0].lower() for w in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lexicon_en.txt")) if w.strip())
    return _L

def reader(a): return T.read_page if "--no-zoom" in a else ((lambda n, i, d, h: T.read_page_zoom(n, i, d, h, big=40)) if "--big" in a else T.read_page_zoom if "--plain" in a else T.read_page_auto)

def read_image(net, img, dev, half, a=(), letters=None, chars=True, lines=False):
    read = reader(a); d = read(net, img, dev, half); turn, flag, info = upright.upright(net, img, dev, half, d) if opt(a, "--rotate", "auto") != "off" else (0, None, {})
    if turn: d = read(net, np.ascontiguousarray(np.rot90(img, turn)), dev, half)
    Z = getattr(net, "_ctc", None)
    if Z is not None and opt(a, "--undouble", "on") != "off" and abs(Z.shape[2] * 4 - (img.shape[1] if turn % 2 else img.shape[0])) < 64:
        d = charnet2.ctc_undouble(d, Z[0], CHARS, _lex())
    if "--drop" in a: d = fastpipe.drop_unsure_near_unreadable(d, OTHER)
    guess, lang = set(), None
    if letters: d, ch, lang = fastpipe.choose_letters(d, letters, scan="--scan" in a); guess = set(ch.tolist())
    if "--fix" in a:
        m = []; d, ch = fastpipe.fix_words(d, _words(), edits="in" if "--fix-edits" in a else None, rows_out=m); guess = {m[j] for j in guess if m[j] >= 0} | set(int(j) for j in ch)
    oo = [] if lines else None; rec = {"text": fastpipe.to_text_fast(d, order_out=oo)}; k = 72 / 115.2; lay = ""; plain = rec["text"]
    box = upright.turn_back(d[:, 2:6], turn, img.shape[1] / 2, img.shape[0] / 2) if turn else d[:, 2:6]
    if chars:
        rec["chars"] = [{"c": char_of(int(r[0])), "conf": round(float(r[1]), 3), "box": [round(float(v) * k, 2) for v in b], **({"guess": True} if j in guess else {})} for j, (r, b) in enumerate(zip(d, box))]
    if "--layout" in a or "--layout-text" in a:
        import layout_n2
        t = time.perf_counter(); hw = img.shape[::-1] if turn % 2 else img.shape
        blocks = layout_n2.page_blocks(d, hw[1] / 2, hw[0] / 2, os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "layout_n2.pt"))
        if chars:
            rec["blocks"] = []
            for b in blocks:
                e = box[np.concatenate(b["unit_rows"])]
                rec["blocks"].append({"label": b["label"], "conf": round(b["conf"], 3), "box": [round(float(v) * k, 2) for v in np.r_[e[:, :2].min(0), e[:, 2:].max(0)]], "lines": [r.tolist() for r in b["unit_rows"]]})
        if "--layout-text" in a: rec["text"] = layout_n2.block_text(blocks)
        lay = f" | layout {1000 * (time.perf_counter() - t):.0f} ms, {len(blocks)} blocks"
    if lines and chars: cell_lines(rec, plain, [r for r, _ in oo])
    if info.get("checked"): rec["turn"] = turn
    if flag: rec["flags"] = [flag]
    return rec, f"{len(d)} characters", (f" | {lang}, {len(guess)} letters chosen from language" if letters else "") + (f" | turned {90 * turn} degrees" if turn else "") + (f" | {flag}" if flag else "") + lay

def cell_lines(rec, text, rows):
    ch, out, L, k, of = rec["chars"], [], [], 0, {}
    assert sum(not c.isspace() for c in text) == len(rows) == len(ch), "cell_lines: text and characters do not line up"
    for n, line in enumerate(text.split("\n")):
        cs = [c for c in line if not c.isspace()]
        for c in cs: of[rows[k]] = n; out.append({**ch[rows[k]], "c": c, "line": n}); k += 1
        b = np.array([c["box"] for c in out[len(out) - len(cs):]], np.float64).reshape(-1, 4); cy, ot = fastpipe._votes(line)
        L.append({"text": line, "conf": round(float(np.mean([c["conf"] for c in out[len(out) - len(cs):]])) if cs else 0.0, 3),
                  "box": [round(float(v), 2) for v in np.r_[b[:, :2].min(0), b[:, 2:].max(0)]] if cs else [0.0] * 4, "script": "cyrillic" if cy > ot else "latin"})
    rec["lines"], rec["chars"] = L, out
    for b in rec.get("blocks", []): b["lines"] = sorted({of[j] for r in b["lines"] for j in r})

LINE_TGT, LINE_SB = 30.0, 1.0
READER = "line"
LINE_SCALE = "self"
LINE_R = 0.994
LINE_BIG = 40.0 * LINE_R
LINE_SMALL, LINE_UP_MAX, LINE_MAX_MP = 20.0, 2.5, 32.0
LINE_UP_TGT = LINE_TGT
LINE_WEIGHTS = "weights/lbm4.pt"
LINE_MIN_CONF = 0.6
END_MARKS = True
RESCUE_SIGNS = False
RESCUE_AMOUNTS = True
STRIP_END_MARKS = True
SPLIT_COLUMNS = True
def split_columns_on(a): return "--no-split-columns" not in a and (SPLIT_COLUMNS or "--split-columns" in a)
TABLE_ROWS = True
TABLE_COLUMNS = False
TABLE_SEP = "  "
def table_columns_on(a): return TABLE_COLUMNS or "--table-columns" in a
def table_rows_on(a): return (TABLE_ROWS or table_columns_on(a)) and "--no-table-rows" not in a and "--layout" not in a and "--layout-text" not in a
def table_rows(B, ls, texts, on, keep=lambda i: True, stored=False):
    order, row, col = [], {}, {}; k = 0; rows = B.reading_rows(ls, [_is_figure_cell(t) for t in texts], [sum(sum(c.isalpha() for c in w) >= 2 for w in t.split()) >= 4 for t in texts]) if on and ls else B.reading_rows(ls) if ls else []
    if stored:
        real = lambda c: [i for i in c if i is not None]
        split = [g for g, c in enumerate(rows) if len(real(c)) > 1 and real(c) != list(range(real(c)[0], real(c)[0] + len(real(c))))]
        seg = []
        for g in split:
            if seg and g - seg[-1][1] <= 4: seg[-1][1] = g
            else: seg.append([g, g])
        start = {a: b for a, b in seg}; items = []; g = 0
        while g < len(rows):
            block = rows[g:start.get(g, g) + 1]; items.append((min(i for c in block for i in real(c)), block)); g += len(block)
        rows = [c for _, block in sorted(items, key=lambda t: t[0]) for c in block]
    cols = table_columns(rows, ls, texts) if on else {}
    for g, cells in enumerate(rows):
        kept = [i for i in cells if i is not None and keep(i)]; order += kept
        if kept and g in cols:
            row.update((i, k) for i in kept); col.update((i, cols[g][i]) for i in kept); k += 1
    return order, row, col
TABLE_COL = 1.0
def fig_groups(t):
    out = []; pre = ""
    for tok in t.split():
        if _RE_FIG_SIGN.fullmatch(tok):
            if tok[-1] in "%)]*" and out and not pre: out[-1] += " " + tok
            else: pre += tok + " "
        else: out.append(pre + tok); pre = ""
    if pre: out.append(pre.strip()) if not out else out.__setitem__(-1, out[-1] + " " + pre.strip())
    return out
def row_keys(row, col, i, columns=False):
    return {} if i not in row else {"row": row[i]} if not columns else {"row": row[i], "col": col[i][0], **({"cols": list(col[i][2])} if len(col[i]) > 2 else {})}
def table_columns(rows, ls, texts):
    out = {}; tab = [g for g, c in enumerate(rows) if len(c) > 1]; blocks = []
    for g in tab:
        if blocks and g - blocks[-1][-1] <= 3: blocks[-1].append(g)
        else: blocks.append([g])
    x0 = lambda i: ls[i][3]; x1 = lambda i: ls[i][4]
    for block in blocks:
        cells = [i for g in block for i in rows[g] if i is not None]; h = float(np.median([ls[i][2] for i in cells]))
        sign = {i for i in cells if _RE_FIG_SIGN.fullmatch(texts[i].strip())}
        digit = sorted((i for i in cells if i not in sign and _is_figure_cell(texts[i]) and any(c.isdigit() for c in texts[i])), key=x1)
        multi = {i: len(fig_groups(texts[i])) for i in digit}; multi = {i: m for i, m in multi.items() if m > 1}; span = {}; pend = []
        digit = [i for i in digit if i not in multi]
        fig = []; where = {}; text = []
        for i in digit:
            if fig and x1(i) - fig[-1][1] <= TABLE_COL * h: fig[-1][0] = min(fig[-1][0], x0(i)); fig[-1][1] = x1(i)
            else: fig.append([x0(i), x1(i)])
            where[i] = fig[-1]
        rowof = {i: g for g in block for i in rows[g] if i is not None}; merged = True
        while merged:
            merged = False
            for a_, b_ in zip(fig, fig[1:]):
                if min(a_[1], b_[1]) > max(a_[0], b_[0]) and not {rowof[i] for i in digit if where[i] is a_} & {rowof[i] for i in digit if where[i] is b_}:
                    for i in digit:
                        if where[i] is b_: where[i] = a_
                    a_[0] = min(a_[0], b_[0]); a_[1] = max(a_[1], b_[1]); fig = [c for c in fig if c is not b_]; merged = True; break
        for i in sorted(multi, key=x1):
            over = [c for c in fig if x0(i) < c[1] <= x1(i) + TABLE_COL * h]
            if len(over) == multi[i]: span[i] = over; where[i] = over[0]
            elif len(over) > 1: where[i] = over[-1]
            elif pend and x1(i) - x1(pend[-1][-1]) <= TABLE_COL * h: pend[-1].append(i)
            else: pend.append([i])
        for group in pend:
            lo = min(map(x0, group)); hi = max(map(x1, group)); m = multi[group[0]] if len(group) > 1 and len({multi[i] for i in group}) == 1 else 1
            last = next((c for c in fig if abs(c[1] - hi) <= TABLE_COL * h), None) or [lo + (hi - lo) * (m - 1) / m, hi]
            new = [[lo + (hi - lo) * j / m, lo + (hi - lo) * (j + 1) / m] for j in range(m - 1)] + [last]; fig += [c for c in new if not any(c is q for q in fig)]
            for i in group:
                where[i] = new[0] if m > 1 else last
                if m > 1: span[i] = new
        for i in sorted((i for i in cells if i not in sign and i not in where), key=x0):
            ov = [(min(x1(i), c[1]) - max(x0(i), c[0]), n) for n, c in enumerate(fig)]
            if ov and max(ov)[0] > 0: where[i] = fig[max(ov)[1]]; continue
            if text and x0(i) <= text[-1][1]: text[-1][1] = max(text[-1][1], x1(i))
            else: text.append([x0(i), x1(i)])
            where[i] = text[-1]
        columns = sorted(fig + text, key=lambda c: (c[0] + c[1]) / 2); lead = int(any(rows[g][0] is None for g in block) and any(columns[0] is c for c in fig))
        place = {id(c): n + lead for n, c in enumerate(columns)}; n = max(len(columns) + lead, 1)
        for g in block:
            real = [i for i in rows[g] if i is not None]; plain = [i for i in real if i not in sign]; f = {i: place[id(where[i])] for i in plain}
            for i in real:
                if i in sign: f[i] = f[min(plain, key=lambda j: max(x0(j) - x1(i), x0(i) - x1(j)))] if plain else min(place.values(), default=0)
            out[g] = {i: (f[i], n, tuple(place[id(c)] for c in span[i])) if i in span else (f[i], n) for i in real}
    return out
def rows_text(order, row, col, text, columns=False):
    out = []; last = None
    for i in order:
        k = row.get(i); t = text(i)
        if k is None:
            last = None
            if t is not None: out.append(t)
            continue
        f = col[i]
        if columns:
            if k != last: out.append([""] * f[1]); last = k
            if not t: continue
            parts = fig_groups(t) if len(f) > 2 else []
            for j, part in (zip(f[2], parts) if len(f) > 2 and len(parts) == len(f[2]) else [(f[2][-1] if len(f) > 2 else f[0], t)]):
                out[-1][j] = (out[-1][j] + " " + part) if out[-1][j] else part
            continue
        if not t: continue
        t = " ".join(t.split()); sign = bool(_RE_FIG_SIGN.fullmatch(t))
        if k != last: out.append(t); last = k
        else: out[-1] += (" " if f[0] == prev[0] and (sign or prev[1]) else TABLE_SEP) + t
        prev = (f[0], sign)
    return "\n".join(x if isinstance(x, str) else "\t".join(x) for x in out)
WORD_MIN_CONF = 0.8
WORKERS = 8
LINE_OFF = ("--letters", "--scan", "--fix", "--fix-edits", "--pitch", "--drop", "--big", "--plain", "--no-zoom", "--undouble")
_LM = {}
CELL_FALLBACK = "auto"
CELL_FFFD, CELL_FFFD_MIN = 0.01, 10
CJK = "auto"
CJK_HEAD, CJK_ROUTER = "weights/cjJK.pt", "weights/cjk_router.npz"
CJK_FFFD = 0.2
CJK_CONF = 0.0
CJK_HEAD_CONF, CJK_HEAD_MIN = 0.97, 3
LEAD = None
_CJ = {}

def line_modules(alphabet=""):
    if not _LM:
        import importlib.util
        here = os.path.dirname(os.path.abspath(__file__)); saved = sys.modules["charnet2"]; env = os.environ.get("FUGU_OCR_ALPHABET")
        os.environ["FUGU_OCR_ALPHABET"] = alphabet; sys.path.insert(0, os.path.join(here, "lineread"))
        try:
            if alphabet == "" and saved.NCLS == 419:
                C1 = saved
            else:
                spec = importlib.util.spec_from_file_location("charnet2", os.path.join(here, "charnet2.py")); C1 = importlib.util.module_from_spec(spec)
                sys.modules["charnet2"] = C1; spec.loader.exec_module(C1)
            import lineread, lineB
        finally:
            sys.modules["charnet2"] = saved
            if env is None: os.environ.pop("FUGU_OCR_ALPHABET", None)
            else: os.environ["FUGU_OCR_ALPHABET"] = env
        assert lineread.C is C1 and lineB.C is C1, "line reader modules not bound to charnet2"
        _LM.update(C=C1, L=lineread, B=lineB)
    return _LM

class _OrtLine:
    def __init__(self, hs):
        self.hs = hs

    def strips(self, fa, fc, grid, image):
        return _LM["L"].LineReader.strips(self, fa, fc, grid, image)


def load_line(path, dev, half, *, ort_threads=None, torch_head=False, ov_int8=False):
    ck = charnet2.load_checkpoint(path)
    alpha = "1" if len(ck.get("vocab", ())) == 298 else ""
    modules = line_modules(alpha)
    if ort_threads is not None and not torch_head:
        if not ck.get("ema"):
            raise ValueError(f"missing EMA weights in {path}")
        model = _OrtLine(ck.get("cfg", {}).get("hs", modules["L"].HS))
    else:
        model = modules["B"].from_checkpoint(ck, dev, "ema")
        if half:
            model = model.half()
    if ort_threads is not None:
        model._ort = ort_sessions(path, ort_threads)
        if ov_int8: model._ort = (OvTrunk(ov_int8_file(path), ort_threads), model._ort[1])
    return model

def _cjk_router(dev):
    if dev not in _CJ:
        if not all(map(os.path.exists, (CJK_HEAD, CJK_ROUTER))):
            print(f"note: {CJK_HEAD} or {CJK_ROUTER} missing: CJK lines are not read (as --cjk off)", file=sys.stderr)
            _CJ[dev] = None
        else:
            with np.load(CJK_ROUTER) as arrays:
                _CJ[dev] = {"R": {k: v.astype(np.float32) for k, v in arrays.items()}}
    return _CJ[dev]


def cjk_models(dev):
    global LEAD
    cj = _cjk_router(dev)
    if cj is not None and "head" not in cj:
        LM = line_modules(); d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cjk")
        if d not in sys.path: sys.path.insert(0, d)
        saved = sys.modules["charnet2"]; sys.modules["charnet2"] = LM["C"]
        try: import cjk_head as H, cjk_fix as FX
        finally: sys.modules["charnet2"] = saved
        head, vocab = H.load_head(CJK_HEAD, dev)
        LEAD = FX.LEAD
        cj.update(head=head, chars=vocab.chars, space=vocab.space)
    return cj


def cjk_pick(p, text, ch, conf):
    if int(np.argmax(p)) != 1: return False
    o = str(_LM["C"].CHARS[_LM["C"].OTHER]); oth = sum(c[0] == o for c in ch) / max(len(ch), 1)
    return conf < CJK_CONF or oth > CJK_FFFD

def cjk_reroute(lm, cj, fa, fc, ls, rd, rp, dev, half):
    pick = [i for i in range(len(ls)) if cjk_pick(rp[i], *rd[i][:3])]
    new = dict(zip(pick, cjk_read(lm, cj, fa, fc, [ls[i] for i in pick], dev, half) if pick else []))
    new = {i: r for i, r in new.items() if r[2] >= CJK_HEAD_CONF and len(r[1]) >= CJK_HEAD_MIN}
    if not new: return rd
    o = str(_LM["C"].CHARS[_LM["C"].OTHER]); more = [i for i in range(len(ls)) if i not in new and o in rd[i][0]]; rd = list(rd)
    new.update(zip(more, cjk_read(lm, cj, fa, fc, [ls[i] for i in more], dev, half) if more else []))
    for i, r in new.items(): rd[i] = (*r, "cjk")
    return rd


NOT_INCLUDED = [('--handwriting', None, 'Handwriting support is not included in this release.'), ('--cpu-engine', 'openvino-int8', 'The openvino-int8 CPU engine is not included in this release.')]
def not_included(a):
    for name, value, why in NOT_INCLUDED:
        if name in a and (value is None or opt(a, name, None) == value): sys.exit(why)
    return a


@torch.no_grad()
def cjk_read(lm, cj, fa, fc, lines, dev, half, chunk=256):
    if "head" not in cj:
        cjk_models(dev)
    L = _LM["L"]; ch, sp = cj["chars"], cj["space"]; name = lambda c: ch[c - 1]
    if dev == "cpu" and len(lines) > 8:
        Ts = [L.steps(l[2], l[3], l[4], 0.25 * l[2]) for l in lines]
        order = sorted(range(len(lines)), key=lambda i: Ts[i]); max_T = Ts[order[-1]]; out = [None] * len(lines)
        for s in range(0, len(order), 8):
            idx = order[s:s + 8]; sub = [lines[i] for i in idx]
            g = [(l[0], l[1], l[2], l[3] - 0.25 * l[2], l[4] + 0.25 * l[2], Ts[i]) for i, l in zip(idx, sub)]
            G = torch.tensor(g, dtype=torch.float32, device=dev); za, zc, T_ = lm.strips(fa, fc, G, None)
            if int(T_.max()) < max_T: za, zc = torch.nn.functional.pad(za, (0, 4)), torch.nn.functional.pad(zc, (0, 4))
            lg = cj["head"](za, zc, T_)
            pr = lg.float().softmax(-1).max(-1)[0].cpu().numpy(); k = lg.argmax(-1).cpu().numpy()
            for oi, r in zip(idx, _ctc_lines(g, k, pr, sub, sp, name, lambda q: "".join(" " if c == sp else name(c) for c in q))): out[oi] = r
        return out
    out = []
    for s in range(0, len(lines), chunk):
        g = []
        for l in lines[s:s + chunk]: aa, b, h, x0, x1 = l[:5]; pad = 0.25 * h; g.append((aa, b, h, x0 - pad, x1 + pad, L.steps(h, x0, x1, pad)))
        G = torch.tensor(g, dtype=torch.float32, device=dev); za, zc, T_ = lm.strips(fa, fc, G, None)
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and dev == "cuda"): lg = cj["head"](za, zc, T_)
        pr = lg.float().softmax(-1).max(-1)[0].cpu().numpy(); k = lg.argmax(-1).cpu().numpy()
        out += _ctc_lines(g, k, pr, lines[s:s + chunk], sp, name, lambda q: "".join(" " if c == sp else name(c) for c in q))
    return out

def router_p(R, za, zc, T_):
    m = (torch.arange(za.shape[2], device=za.device)[None] < T_[:, None]).float()[..., None]; v = torch.cat([za, zc], 1).float().transpose(1, 2)
    f = torch.cat([(v * m).sum(1) / m.sum(1), (v - (1 - m) * 1e4).amax(1)], 1).cpu().numpy()
    z = ((f - R["mu"]) / R["sd"]) @ R["W"].T + R["b"]; z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)

def pdf_side(doc, i):
    import pypdfium2.raw as pr, ctypes
    pg = doc[i]; W, H = (round(v * 2 * 115.2 / 72) for v in pg.get_size()); dx, dy = ctypes.c_int(), ctypes.c_int()
    def dev_(x, y): pr.FPDF_PageToDevice(pg.raw, 0, 0, W, H, 0, x, y, dx, dy); return dx.value, dy.value
    def box(l, b, r, t): (x0, y0), (x1, y1) = dev_(l, b), dev_(r, t); return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    imgs = [box(*(o.get_bounds() if hasattr(o, "get_bounds") else o.get_pos())) for o in pg.get_objects(filter=(pr.FPDF_PAGEOBJ_IMAGE,))]
    tp = pg.get_textpage(); tl = []
    for j in range(tp.count_chars()):
        if chr(pr.FPDFText_GetUnicode(tp.raw, j)).isspace(): continue
        b = box(*tp.get_charbox(j)); tl.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    return {"images": imgs, "tl": tl}

def strip_lead(t, ch, bx, tl):
    if not LEAD.search(t): return t, ch
    if tl is not None:
        n_tl = sum(1 for x, y in tl if bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]); n_rd = sum(1 for c in t if not c.isspace())
        if n_tl >= 0.7 * n_rd: return t, ch
    cut = set(j for m in LEAD.finditer(t) for j in range(*m.span())); ns = [j for j, c in enumerate(t) if not c.isspace()]
    keep = [c for j, c in zip(ns, ch) if j not in cut] if len(ns) == len(ch) else [c for c in ch if not LEAD.fullmatch(c[0] * 3)]
    return LEAD.sub("", t).strip(), keep

def device(a): return opt(a, "--device", None) or ("cpu" if not TORCH else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

_NT = [0]
def threads(): return torch.get_num_threads() if TORCH else _NT[0]

def need_torch(a):
    if TORCH: return None
    reader = opt(a, "--reader", READER); dev = opt(a, "--device", "cpu"); eng = opt(a, "--cpu-engine", "onnx")
    what = f"--reader {reader}" if reader != "strip" else f"--device {dev}" if dev != "cpu" else f"--cpu-engine {eng}" if eng != "onnx" else None
    if what: return f"{what} needs PyTorch: pip install torch (without it only --reader strip --device cpu runs)"
    import importlib.util
    if importlib.util.find_spec("onnxruntime") is None: return "without PyTorch the small reader needs ONNX Runtime: pip install onnxruntime"
    fo, graphs = strip_graphs(opt(a, "--strip-finder", STRIP_FINDER), opt(a, "--strip-rec", STRIP_REC))
    if not os.path.exists(fo) or len(graphs) != 1: return f"without PyTorch the small reader needs its graphs {fo} and {opt(a, '--strip-rec', STRIP_REC)[:-3]}.masked.onnx (or .onnx); with PyTorch (pip install torch) they are written from the weights"
    return None

def strip_graphs(finder_path, rec_path):
    here = os.path.dirname(os.path.abspath(__file__)); fp, rp = (p if os.path.isabs(p) else os.path.join(here, p) for p in (finder_path, rec_path))
    return fp[:-3] + ".onnx", [p for p in (rp[:-3] + ".masked.onnx", rp[:-3] + ".onnx") if os.path.exists(p)]

def ort_files(w):
    s = w[:-3] if w.endswith(".pt") else w; return s + ".trunk.onnx", s + ".head.onnx"

def cpu_engine(a, dev, line):
    if dev != "cpu" or not line: return None
    import importlib.util
    has = lambda m: importlib.util.find_spec(m) is not None
    w = opt(a, "--line-weights", LINE_WEIGHTS); files = ort_files(w); cf = cell_onnx(cell_weights(a)); e = opt(a, "--cpu-engine", None)
    if e == "onnx":
        if not has("onnxruntime"): sys.exit("--cpu-engine onnx needs onnxruntime (uv run --with onnxruntime ...)")
        if not all(map(os.path.exists, files + (cf,))):
            if not has("onnx"): sys.exit(f"--cpu-engine onnx: {' / '.join(f for f in files + (cf,) if not os.path.exists(f))} missing; add --with onnx once to export")
            import tempfile; line_modules(); import cpuB16
            d = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(w)))
            if not all(map(os.path.exists, files)):
                for f, g in zip(cpuB16.export(load_line(w, "cpu", False), d), files): os.replace(f, g)
                print(f"exported {files[0]}, {files[1]}", file=sys.stderr)
            if not os.path.exists(cf): os.replace(cpuB16.export_cell(T.load(cell_weights(a), "cpu", "state"), os.path.join(d, "cell.onnx")), cf); print(f"exported {cf}", file=sys.stderr)
            os.rmdir(d)
        return e
    if e == "openvino-int8":
        if not (has("openvino") and has("onnxruntime")): sys.exit("--cpu-engine openvino-int8 needs openvino and onnxruntime (uv run --with openvino --with onnxruntime ...)")
        miss = [f for f in files + (ov_int8_file(w),) if not os.path.exists(f)]
        if miss: sys.exit(f"--cpu-engine openvino-int8: {' / '.join(miss)} missing")
        import platform
        if platform.machine().lower() not in ("x86_64", "amd64"): print("note: --cpu-engine openvino-int8 is for x86 CPUs", file=sys.stderr)
        return e
    if e: return e
    if has("onnxruntime") and all(map(os.path.exists, files)):
        if not os.path.exists(cf): print(f"note: the cell reader's scale and rotation checks run on torch; add --with onnx and --cpu-engine onnx once to export {cf}", file=sys.stderr)
        return "onnx"
    print(f"note: the line reader runs on torch; ONNX Runtime is about 2-3x faster on the CPU at 4-8 threads: add --with onnxruntime --with onnx and --cpu-engine onnx once to export {files[0]}" if not all(map(os.path.exists, files))
          else "note: the line reader runs on torch; add --with onnxruntime to use the ONNX graphs, about 2-3x faster on the CPU at 4-8 threads", file=sys.stderr)
    return "torch"

def ov_int8_file(w): return (w[:-3] if w.endswith(".pt") else w) + ".trunk.int8.xml"

class OvTrunk:
    def __init__(s, path, threads):
        import openvino as ov
        s.cm = ov.Core().compile_model(path, "CPU", {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}); s.rq = s.cm.create_infer_request()
    def run(s, _, feeds):
        s.rq.infer({"x": feeds["x"]}); return [np.array(s.rq.get_tensor(s.cm.output(k)).data, copy=True) for k in ("fa", "fc", "P", "Rg")]

def ort_sessions(w, threads, files=None):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return tuple(ort.InferenceSession(f, o, providers=["CPUExecutionProvider"]) for f in files or ort_files(w))

def cell_weights(a):
    a_ = [x for j, x in enumerate(a) if not (j and a[j - 1] == "--line-weights")]; return next((x for x in a_[1:] if x.endswith(".pt")), "weights/xk4.pt")

def cell_onnx(w): return (w[:-3] if w.endswith(".pt") else w) + ".onnx"

class _CellLoader:
    def __init__(self, weights, dev, half, onnx):
        self.weights, self.dev, self.half, self.onnx = weights, dev, half, onnx
        self.net = None

    def get(self):
        if self.net is None:
            if self.onnx:
                self.net = OrtCell(self.weights, torch.get_num_threads())
            else:
                net = T.load(self.weights, self.dev, "state")
                self.net = net.half() if self.half else net
        return self.net


def _cell(net):
    return net.get() if isinstance(net, _CellLoader) else net


class OrtCell:
    _ctc = None
    def __init__(s, w, threads): s.s, = ort_sessions(None, threads, (cell_onnx(w),))
    def __call__(s, x): return tuple(map(torch.from_numpy, s.s.run(None, {"x": x.numpy()})))

def page_maps(lm, a, dev, half):
    o = getattr(lm, "_ort", None)
    if o is None: return line_modules()["B"].page_maps(lm, a, dev, half)
    H, W = a.shape; x = np.pad(a, ((0, (-H) % 32), (0, (-W) % 32)), constant_values=255)[None, None].astype(np.float32) / 255
    fa, fc, P, Rg = o[0].run(None, {"x": x}); return torch.from_numpy(fa), torch.from_numpy(fc), P[0], Rg[0], x.shape[-2:]

COMPILE = False
SERVE_COMPILE = True
COMPILE_MODE = "default"
TRUNK_CANVASES = ((2560, 1984), (2720, 1920), (1984, 2560), (1920, 2720))
CELL_CANVASES = ((960, 736), (736, 960), (1024, 736), (736, 1024), (1920, 1472), (1472, 1920), (2048, 1440), (1440, 2048))
_C = {}

COMPILE_PARTS = "trunk,head"

def compile_on(a, dev):
    on = dev == "cuda" and ("--compile" in a or (COMPILE and "--no-compile" not in a))
    return set(opt(list(a), "--compile-parts", COMPILE_PARTS).split(",")) if on else set()

def _canvas(h, w, canvases):
    c = (-(-h // 32) * 32, -(-w // 32) * 32); return c if c in canvases else None

def _compiled(key, fn, **kw):
    if key not in _C:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _C[key] = torch.compile(fn, mode=COMPILE_MODE, **kw)
    return _C[key]

def _cl(m):
    k = ("cl", id(m))
    if k not in _C:
        import copy
        z = getattr(m, "_ctc", None); m._ctc = None
        try: _C[k] = copy.deepcopy(m).to(memory_format=torch.channels_last)
        finally: m._ctc = z
    return _C[k]

@torch.no_grad()
def page_maps_c(lm, a, dev, half):
    H, W = a.shape; c = _canvas(H, W, TRUNK_CANVASES)
    if c is None: return line_modules()["B"].page_maps(lm, a, dev, half)
    m = _cl(lm)
    def f(x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            fa, fc = m.trunk_lite(x); fd = m.find(fa).float()
        return fa, fc, fd
    h, w = -(-H // 32) * 32, -(-W // 32) * 32; Hc, Wc = c
    x = torch.from_numpy(np.pad(a, ((0, Hc - H), (0, Wc - W)), constant_values=255)).to(dev)[None, None]
    x = ((x.half() if half else x.float()) / 255).contiguous(memory_format=torch.channels_last)
    fa, fc, fd = _compiled(("trunk", id(lm)), f, dynamic=False)(x)
    fa, fc, fd = fa[..., :h // 4, :w // 4], fc[..., :h // 16, :w // 16], fd[..., :h // 4, :w // 4]
    return fa, fc, torch.sigmoid(fd[0, 0]).cpu().numpy(), fd[0, 1:].cpu().numpy(), (h, w)

def head_c(lm, za, zc, T, half):
    def f(za, zc, T):
        with torch.autocast("cuda", dtype=torch.float16, enabled=half): return lm.head(za, zc, T)
    n = len(T)
    if n == 1: za, zc, T = za.repeat(2, 1, 1), zc.repeat(2, 1, 1), T.repeat(2)
    return _compiled(("head", id(lm)), f, dynamic=True)(za, zc, T)[:n]

def compile_warm(net, lm, half, parts):
    t = time.perf_counter(); fa = fc = None
    if "trunk" in parts:
        for H, W in TRUNK_CANVASES: fa, fc, *_ = page_maps_c(lm, np.full((H, W), 255, np.uint8), "cuda", half)
    if "cell" in parts:
        c = NetC(_cell(net))
        for H, W in CELL_CANVASES: c(torch.ones(1, 1, H, W, device="cuda", dtype=torch.float16 if half else torch.float32))
    if "head" in parts:
        if fa is None: fa, fc, *_ = line_modules()["B"].page_maps(lm, np.full(TRUNK_CANVASES[0], 255, np.uint8), "cuda", half)
        for k in (1, 3, 40):
            read_lines_pos(lm, fa, fc, [(200.0 + 50 * j, 0.0, 30.0 + j, 100.0, 300.0 + 37 * j) for j in range(k)], "cuda", half, cmp=True)
    torch.cuda.synchronize(); return time.perf_counter() - t

class NetC:
    def __init__(s, net):
        m = _cl(net)
        def f(x):
            a = m.s1(m.stem(x)); b = m.s2(a); c = m.attn(m.s3(b))
            b = b + torch.nn.functional.interpolate(m.u2(c), size=b.shape[-2:], mode="nearest")
            a = m.rowmix(m.m(a + torch.nn.functional.interpolate(m.u1(b), size=a.shape[-2:], mode="nearest")))
            return m.cls(a), m.reg(a)
        s.f = _compiled(("cell", id(net)), f, dynamic=False); s.net = net
    @torch.no_grad()
    def __call__(s, x):
        h, w = x.shape[-2:]; c = _canvas(h, w, CELL_CANVASES)
        if c is None: return s.net(x)
        Hc, Wc = c
        x = torch.nn.functional.pad(x, (0, Wc - w, 0, Hc - h), value=1.0).contiguous(memory_format=torch.channels_last)
        lg, rg = s.f(x); return lg[..., :h // 4, :w // 4], rg[..., :h // 4, :w // 4]

def _tick(prof, dev):
    t = [time.perf_counter()]
    def tick(name):
        if prof is None: return
        if dev == "cuda": torch.cuda.synchronize()
        now = time.perf_counter(); prof[name] = prof.get(name, 0.0) + now - t[0]; t[0] = now
    return tick

class _RunChars(list):
    __slots__ = ("choices", "signs")


def _ctc_scores(logits, space, bias, rescue):
    scores = logits.float().clone()
    scores[..., space] += bias
    probs = scores.softmax(-1)
    p1 = probs.max(-1).values.cpu().numpy()
    if not rescue:
        probs = None
    biased = logits.clone()
    biased[..., space] += bias
    winner = biased.argmax(-1)
    return winner.cpu().numpy(), p1, probs


def _sign_columns(probs, C1):
    import amount_rescue
    if "cols" not in _SIGN: _SIGN["cols"] = [next(i for i, c in enumerate(C1.CHARS) if i and str(c) == s) for s in amount_rescue.SIGN_CHARS]
    return probs[..., _SIGN["cols"]].cpu().numpy()

_SIGN = {}

def _attach_choices(out, candidates, probs, space, name, thresholds):
    import amount_rescue
    flat = [row * probs.shape[1] + step for row, _, step, _, _ in candidates]
    peaks = probs.reshape(-1, probs.shape[-1]).index_select(
        0, torch.as_tensor(flat, device=probs.device))
    values, ids = peaks.topk(2, dim=-1)
    top = torch.cat((ids.to(values.dtype), values), -1).cpu().numpy()
    for (row, ci, _, primary, char), (first, second, p1, p2) in zip(candidates, top):
        alt, prob = (int(second), float(p2)) if primary == first else (int(first), float(p1))
        if alt in (0, space) or name(alt) != amount_rescue.PAIRS[char]:
            continue
        if prob < thresholds[char]:
            continue
        text, chars, conf = out[row]
        if not isinstance(chars, _RunChars):
            chars = _RunChars(chars)
            chars.choices = {}
            out[row] = text, chars, conf
        chars.choices[ci] = char, prob


def _ctc_lines(g, k, pr, lines, space, name, text_of, posterior=None, thresholds=None, signs=None):
    out = []
    candidates = [] if posterior is not None else None
    if candidates is not None and thresholds is None:
        from amount_rescue import THRESHOLDS as thresholds
    for (aa, b, h, x0p, x1p, t), r, p, l in zip(g, k, pr, lines):
        r = r[:t]
        if not len(r): out.append(("", [], 0.0)); continue
        changes = np.flatnonzero(r[1:] != r[:-1]) + 1
        starts = np.empty(len(changes) + 1, dtype=np.intp)
        starts[0] = 0; starts[1:] = changes
        held = r[starts] != 0
        j0 = starts[held]
        if not len(j0): out.append(("", [], 0.0)); continue
        ends = np.empty_like(starts)
        ends[:-1] = changes - 1; ends[-1] = len(r) - 1
        j1 = ends[held]
        cls = r[j0].tolist(); x = x0p + (j0 + j1 + 1) / 2 * (x1p - x0p) / t
        pc = np.maximum.reduceat(p[:len(r)], starts)[held].tolist()
        text = text_of(cls).strip(); n = len(cls); mid = (x[:-1] + x[1:]) / 2
        lo = [float(min(l[3], x[0])), *mid.tolist()]; hi = [*mid.tolist(), float(max(l[4], x[-1]))]
        ch = [(name(c), pc[i], lo[i], hi[i]) for i, c in enumerate(cls) if c != space]
        if candidates is not None:
            ci = 0
            for i, c in enumerate(cls):
                if c == space:
                    continue
                char = ch[ci][0]
                threshold = thresholds.get(char)
                if threshold is not None and 1.0 - pc[i] + 1e-5 >= threshold:
                    step = j0[i] if j0[i] == j1[i] else j0[i] + np.argmax(p[j0[i]:j1[i] + 1])
                    candidates.append((len(out), ci, int(step), c, char))
                ci += 1
        if signs is not None and any(c.isdigit() for c in text):
            import amount_rescue
            ch = _RunChars(ch); ch.choices = {}
            ch.signs = amount_rescue.SignLine(signs[len(out), :t].copy(), j0, j1, np.asarray(cls) == space, x0p, (x1p - x0p) / t, l[3], l[4])
        out.append((text, ch, float(np.mean(p[j0]))))
    if candidates:
        _attach_choices(out, candidates, posterior, space, name, thresholds)
    return out

def _ctc_lines_ref(g, k, pr, lines, space, name, text_of):
    out = []
    for (aa, b, h, x0p, x1p, t), r, p, l in zip(g, k, pr, lines):
        r = r[:t]; runs = []
        for j in np.nonzero(r != 0)[0]:
            if runs and runs[-1][1] == j - 1 and r[runs[-1][0]] == r[j]: runs[-1][1] = j
            else: runs.append([j, j])
        sym = [(int(r[j0]), x0p + (j0 + j1 + 1) / 2 * (x1p - x0p) / t, float(p[j0:j1 + 1].max())) for j0, j1 in runs]
        text = text_of([c for c, _, _ in sym]).strip(); ch = []
        for i, (c, x, pc) in enumerate(sym):
            if c == space: continue
            lo = (sym[i - 1][1] + x) / 2 if i else min(l[3], x); hi = (sym[i + 1][1] + x) / 2 if i + 1 < len(sym) else max(l[4], x)
            ch.append((name(c), pc, lo, hi))
        out.append((text, ch, float(np.mean([p[j0] for j0, _ in runs])) if runs else 0.0))
    return out

@torch.no_grad()
def read_lines_pos(lm, fa, fc, lines, dev, half, sb=LINE_SB, chunk=256, tick=None, cmp=False, router=None, rp=None, rescue=None, signs=False):
    L, C1 = _LM["L"], _LM["C"]
    if dev == "cpu" and len(lines) > 8:
        Ts = [L.steps(l[2], l[3], l[4], 0.25 * l[2]) for l in lines]
        order = sorted(range(len(lines)), key=lambda i: Ts[i]); max_T = Ts[order[-1]]
        out = [None] * len(lines); rp_tmp = [None] * len(lines) if router is not None else None
        for s in range(0, len(order), 8):
            idx = order[s:s + 8]; sub = [lines[i] for i in idx]
            g = [(l[0], l[1], l[2], l[3] - 0.25 * l[2], l[4] + 0.25 * l[2], Ts[i]) for i, l in zip(idx, sub)]
            G = torch.tensor(g, dtype=torch.float32, device=dev); za, zc, T_ = lm.strips(fa, fc, G, None)
            if router is not None:
                for oi, p in zip(idx, router_p(router, za, zc, T_)): rp_tmp[oi] = p
            if int(T_.max()) < max_T: za, zc = torch.nn.functional.pad(za, (0, 4)), torch.nn.functional.pad(zc, (0, 4))
            if getattr(lm, "_ort", None): lg = torch.from_numpy(lm._ort[1].run(None, {"za": za.numpy(), "zc": zc.numpy(), "T": T_.long().numpy()})[0])
            else: lg = lm.head(za, zc, T_)
            k, pr, posterior = _ctc_scores(lg, C1.NCLS, sb, rescue or signs); sg = _sign_columns(posterior, C1) if signs else None
            if not rescue: posterior = None
            if tick: tick("strips + CTC head")
            for oi, r in zip(idx, _ctc_lines(g, k, pr, sub, C1.NCLS, lambda c: str(C1.CHARS[c]), L.text_of, posterior, rescue, sg)): out[oi] = r
            if tick: tick("CTC decode")
        if router is not None: rp.extend(rp_tmp)
        return out
    out = []
    for s in range(0, len(lines), chunk):
        g = []
        for l in lines[s:s + chunk]: aa, b, h, x0, x1 = l[:5]; pad = 0.25 * h; g.append((aa, b, h, x0 - pad, x1 + pad, L.steps(h, x0, x1, pad)))
        G = torch.tensor(g, dtype=torch.float32, device=dev); za, zc, T_ = lm.strips(fa, fc, G, None)
        if router is not None: rp.extend(router_p(router, za, zc, T_))
        if cmp: lg = head_c(lm, za, zc, T_, half)
        elif getattr(lm, "_ort", None): lg = torch.from_numpy(lm._ort[1].run(None, {"za": za.numpy(), "zc": zc.numpy(), "T": T_.long().numpy()})[0])
        else:
            with torch.autocast("cuda", dtype=torch.float16, enabled=half and dev == "cuda"): lg = lm.head(za, zc, T_)
        k, pr, posterior = _ctc_scores(lg, C1.NCLS, sb, rescue or signs); sg = _sign_columns(posterior, C1) if signs else None
        if not rescue: posterior = None
        if tick: tick("strips + CTC head")
        out += _ctc_lines(g, k, pr, lines[s:s + chunk], C1.NCLS, lambda c: str(C1.CHARS[c]), L.text_of, posterior, rescue, sg)
        if tick: tick("CTC decode")
    return out

_RE_MONTH = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"январ[яь]|феврал[яь]|март[а]?|апрел[яь]|ма[яй]|июн[яь]|июл[яь]|август[а]?|"
    r"сентябр[яь]|октябр[яь]|ноябр[яь]|декабр[яь])\b",
    re.IGNORECASE,
)
_RE_DATE_NUM = re.compile(r"^\s*\d{1,4}[./-]\d{1,2}[./-]\d{2,4}\s*$")
_RE_YEAR_HDR = re.compile(
    r"^\s*(?:(?:fy|cy|q[1-4]|h[12]|ytd|note|notes)\s*)?(?:19|20)\d{2}(?:\s*[/\-]\s*(?:\d{2}|(?:19|20)\d{2}))?\s*$"
    r"|^\s*(?:fy\s*\d{2,4}|notes?)\s*$",
    re.IGNORECASE,
)
_RE_NOTE_REF = re.compile(r"(?:^|\b)(?:note|notes|см\.|прим\.?)\s*\d+|\bsee\s+notes?\b", re.IGNORECASE)
_RE_PLACEHOLDER = re.compile(r"^\s*(?:n/?a|n\.a\.|nil|none|[-–—−]+|[-–—−]+\s*\([^)]*\)|n/?a\s*\([^)]*\))\s*$", re.IGNORECASE)
_RE_FIN_TOKEN = re.compile(
    r"^(?:usd|eur|gbp|chf|jpy|cad|aud|rub|cny|rmb|hkd|sgd|inr|krw|brl|mxn|sek|nok|dkk|pln|czk|try|zar|"
    r"us\$|eu\$|c\$|a\$|s\$|hk\$|£|€|\$|¥|₽|"
    r"k|m|mm|mn|bn|b|t|million|billion|thousand|hundred|mln|bln|тыс\.?|млн\.?|млрд\.?|"
    r"cr|dr|credit|debit|balance|net|gross|total|loss|gain|unaudited|audited|restated|"
    r"\[[a-z0-9]{1,3}\]|\([a-z0-9]{1,2}\)|[*†‡§¹²³⁴⁵⁶⁷⁸⁹⁰]+)$",
    re.IGNORECASE,
)
_RE_HEADING_CONT = re.compile(
    r"^\s*(?:at|as\s+of|as\s+at|for\s+the\s+(?:year|period|quarter|six\s+months|nine\s+months)|ended|ending)\b",
    re.IGNORECASE,
)


def _is_table_cell(tx):
    s = tx.strip()
    if not s:
        return False
    if _RE_PLACEHOLDER.match(s) or _RE_DATE_NUM.match(s) or _RE_YEAR_HDR.match(s) or _RE_NOTE_REF.search(s):
        return True
    if _RE_MONTH.search(s) and any(ch.isdigit() for ch in s) and len(s.split()) <= 5:
        return True
    if not any(ch.isdigit() for ch in s):
        return False
    compact = "".join(s.split())
    num_chars = sum(1 for ch in compact if ch.isdigit() or ch in "$€£¥₽%.,()+-−–—/¹²³⁴⁵⁶⁷⁸⁹⁰*†‡")
    if (num_chars / len(compact)) >= 0.50:
        return True
    toks = re.findall(r"\[[^\]]+\]|\([^)]+\)|[^\s]+", s)
    if toks:
        fin_toks = 0
        for tk in toks:
            t_clean = tk.strip("(),;:")
            if not t_clean:
                fin_toks += 1
                continue
            if any(ch.isdigit() for ch in t_clean):
                core = re.sub(r"(?:mm|mn|bn|mln|bln|k|m|b|t|%|cr|dr|[*†‡¹²³⁴⁵⁶⁷⁸⁹⁰]+)$", "", t_clean, flags=re.IGNORECASE)
                nc = sum(1 for ch in core if ch.isdigit() or ch in "$€£¥₽.,+-−–—/()")
                if core and nc / len(core) >= 0.65:
                    fin_toks += 1
                    continue
            if _RE_FIN_TOKEN.match(t_clean):
                fin_toks += 1
        if fin_toks / len(toks) >= 0.65:
            return True
    return False


_is_amount_cell = _is_table_cell


_FIG_DASH = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_FIG_WORDS = frozenset(("n/a", "na", "n.a.", "n.a", "n/m", "nm", "n.m.", "nil", "none", "million", "millions", "billion", "thousand", "trillion", "mil", "mn", "bn", "pts", "bps", "bp", "pp", "x"))
_RE_FIG_TOKEN = re.compile(r"[(\[]?[+\-\u2212\u2013\u25b3\u25b2\u00b1]?(?:(?:US|C|A|S|HK|NZ)?\$|[\u20ac\u00a3\u00a5\u20bd])?[+\-\u2212\u2013]?\(?[\d\u00bd\u00bc\u00be][\d\u00bd\u00bc\u00be.,'\u2019/:\-]*(?:%|\u2030|x|X|pp|pts?|bps?|p|c|k|m|mm|mn|bn|b|t)?[)\]]?[%*\u2020\u2021\u00b9\u00b2\u00b3\u2074-\u2079\u2070]*[)\]]?[,;.]?")
_FIG_CODES = frozenset("USD EUR GBP CHF JPY CAD AUD CNY RMB HKD SGD INR KRW BRL MXN SEK NOK DKK PLN CZK HUF TRY ZAR RUB".split())
_RE_FIG_PERIOD = re.compile(r"(?:FY|CY|Q[1-4]|[1-4]Q|H[12]|[12]H|YTD|FYTD|LTM|TTM|QTD|MTD)['\u2019]?\d{0,4}|\d{1,2}-(?:yrs?|years?|mos?|months?)|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[-'\u2019]?\d{0,4},?|['\u2019]\d{2}", re.IGNORECASE)
_RE_FIG_SIGN = re.compile(r"[$\u20ac\u00a3\u00a5\u20bd%()\[\]*\u00b1+]+")


def _is_figure_cell(tx):
    toks = tx.split()
    return bool(toks) and all(_RE_FIG_TOKEN.fullmatch(t) or all(c in _FIG_DASH for c in t) or t.lower() in _FIG_WORDS or t in _FIG_CODES or _RE_FIG_SIGN.fullmatch(t) or _RE_FIG_PERIOD.fullmatch(t) for t in toks)


def _is_year_header(tx):
    return bool(_RE_YEAR_HDR.match(tx.strip()))


def _upper_ratio(tx):
    alphas = [ch for ch in tx if ch.isalpha()]
    if len(alphas) < 4:
        return None
    return sum(1 for ch in alphas if ch.isupper()) / len(alphas)


def _map_split_groups(ls_raw, ls):
    mapping = []
    j = 0
    n_ls = len(ls)
    for raw in ls_raw:
        if j < n_ls and ls[j] == raw:
            mapping.append([j])
            j += 1
            continue
        k = j
        while (
            k < n_ls
            and ls[k][:3] == raw[:3]
            and ls[k][5] == raw[5]
            and ls[k][3] >= raw[3] - 4.0
            and ls[k][4] <= raw[4] + 4.0
        ):
            k += 1
        if k > j:
            mapping.append(list(range(j, k)))
            j = k
        else:
            mapping.append([])
    return mapping


_RE_PAGE_REFERENCES = re.compile(r"\d+(?:\s*[-–—]\s*\d+)?(?:\s*[,;.]\s*\d+(?:\s*[-–—]\s*\d+)?)*")
_RE_AMOUNT_MARK = re.compile(r"[$€£¥₽%]|\d[.,]\d|\(\s*\d|(?:^|\s)[+−-]\d")
_RE_FIELD_VALUE = re.compile(
    r"(?:yes|no|true|false|active|inactive|pending|under review(?: now)?|"
    r"not (?:yet )?(?:applicable|available|recogni[sz]ed|recoverable|disclosed)|"
    r"\d+(?:[.,]\d+)?\s+(?:days?|months?|years?|hours?|weeks?))", re.IGNORECASE,
)


def _keep_river_row(left, right):
    left, right = left.strip(), right.strip()
    if not right or not any(ch.isalpha() for ch in left):
        return False
    if left.endswith((":", "：")):
        return True
    if right.isdecimal() and len(left.split()) <= 5 and re.search(
        r"(?:\bnumber of\b|\b(?:count|headcount|quantity|age)$)", left, re.IGNORECASE
    ):
        return True
    if _RE_PAGE_REFERENCES.fullmatch(right) and (
        right.isdecimal() or any(dash in right for dash in "-–—")
    ):
        return False
    if _RE_AMOUNT_MARK.search(right) and _is_table_cell(right):
        words = re.findall(r"[^\W\d_]+", right)
        if all(len(word) == 1 or _RE_FIN_TOKEN.fullmatch(word) for word in words):
            return True
    if len(left.split()) <= 5 and len(right.split()) <= 4:
        has_digit = any(ch.isdigit() for ch in right)
        has_unit = any(_RE_FIN_TOKEN.fullmatch(word) for word in right.split())
        return bool(
            _RE_FIELD_VALUE.fullmatch(right) or _RE_PLACEHOLDER.fullmatch(right)
            or _RE_DATE_NUM.fullmatch(right)
            or (has_digit and _RE_MONTH.search(right))
            or (has_digit and has_unit and _is_table_cell(right))
        )
    return False


def _table_row_evidence(ls, texts, split_groups):
    from bisect import bisect_left, bisect_right

    ys = [line[0] + line[1] * (line[3] + line[4]) * 0.5 for line in ls]
    order = sorted(range(len(ls)), key=ys.__getitem__)
    sorted_y = [ys[j] for j in order]
    words = [s.casefold().split() for s in texts]
    numbers = [bool(re.fullmatch(r"[\d\s.,()/%$€£¥₽+−–-]+", s.strip()))
               and any(c.isdigit() for c in s) for s in texts]

    keep = set()
    for y, h, raw_idx, idxs in split_groups:
        cells = [words[j] for j in idxs]
        if any(len(b) >= 3 and a[-len(b):] == b for a, b in zip(cells, cells[1:])):
            keep.add(raw_idx)
            continue
        h = max(h, 4.0)
        near = order[bisect_left(sorted_y, y - 10 * h):bisect_right(sorted_y, y + 10 * h)]
        left, right = idxs[0], idxs[-1]
        if len(words[right]) >= 3 and (len(words[left]) <= 7 or _RE_AMOUNT_MARK.search(texts[right])):
            column = [j for j in near if abs(ls[j][3] - ls[right][3]) <= 0.6 * h]
            peers = [j for j in column if abs(ys[j] - y) > 0.6 * h
                     and words[j][:2] == words[right][:2]]
            if len(peers) >= 2:
                def left_cells(j):
                    return [k for k in near if abs(ys[k] - ys[j]) <= 0.4 * h
                            and ls[k][4] <= ls[j][3]]
                witnesses = [j for j in peers if any(0 < len(words[k]) <= 7 for k in left_cells(j))]
                if (witnesses and ys[witnesses[-1]] - ys[witnesses[0]] > 0.6 * h
                        and (any(c in "$€£¥₽%" for c in texts[right])
                             or any(not left_cells(j) for j in column))):
                    keep.add(raw_idx)
                    continue

        if len(words[left]) <= 8 and any(ch.isalpha() for ch in texts[right]):
            external = [j for j in near if abs(ys[j] - y) <= 0.4 * h and ls[j][3] >= ls[right][4]]
            siblings = [j for j in external if numbers[j]]
            currency = "$€£¥₽"
            marked = (texts[right].rstrip().endswith(tuple(currency))
                      or any(c in currency for j in external for c in texts[j]))
            if len(siblings) < 2 and not marked:
                continue
            if any(numbers[j] and 0.6 * h < abs(ys[j] - y) <= 6 * h
                   and abs(ls[j][4] - ls[k][4]) <= 0.8 * h for k in siblings for j in near):
                keep.add(raw_idx)
    return keep


def _filter_river_splits_by_region(ls_raw, ls, texts):
    mapping = _map_split_groups(ls_raw, ls)
    split_groups = []
    for raw_idx, idxs in enumerate(mapping):
        if len(idxs) >= 2:
            ln = ls_raw[raw_idx]
            yc = ln[0] + ln[1] * 0.5 * (ln[3] + ln[4])
            split_groups.append((yc, ln[2], raw_idx, idxs))
    if not split_groups:
        return set(), mapping

    split_groups.sort(key=lambda t: t[0])
    regions = [[split_groups[0]]]
    for item in split_groups[1:]:
        reg = regions[-1]
        h_reg = float(np.median([g[1] for g in reg]))
        if item[0] - reg[-1][0] > 2.2 * max(h_reg, 4.0):
            regions.append([item])
        else:
            reg.append(item)

    reverted = {
        raw_idx for _, _, raw_idx, idxs in split_groups
        if _keep_river_row(texts[idxs[0]], " ".join(texts[k] for k in idxs[1:]))
    }
    reverted.update(_table_row_evidence(ls, texts, split_groups))
    for reg in regions:
        body = reg
        if len(reg) >= 2:
            _, _, r0_idx, r0_idxs = reg[0]
            r0_full = " ".join(texts[k] for k in r0_idxs)
            r0_right = " ".join(texts[k] for k in r0_idxs[1:])
            r0_up = _upper_ratio(r0_full)
            body_ups = [u for g in reg[1:] for u in [_upper_ratio(" ".join(texts[k] for k in g[3]))] if u is not None]
            body_is_mixed = bool(body_ups) and float(np.median(body_ups)) < 0.50
            if body_is_mixed and ((r0_up is not None and r0_up >= 0.75) or _RE_HEADING_CONT.match(r0_right)):
                reverted.add(r0_idx)
                body = reg[1:]

        if not body:
            continue

        n_rows = len(body)
        n_table_right = 0
        left_word_counts = []
        for _, _, _, idxs in body:
            left_word_counts.append(len(texts[idxs[0]].split()))
            if any(_is_table_cell(texts[k]) for k in idxs[1:]):
                n_table_right += 1

        row0_idxs = body[0][3]
        has_year_header = any(_is_year_header(texts[k]) for k in row0_idxs[1:])
        if not has_year_header:
            y_top = body[0][0]
            h_reg_body = max(float(np.median([g[1] for g in body])), 4.0)
            yr_hits = 0
            for idx_l, ln_l in enumerate(ls):
                yc_l = ln_l[0] + ln_l[1] * 0.5 * (ln_l[3] + ln_l[4])
                if 0.3 * h_reg_body <= (y_top - yc_l) <= 2.5 * h_reg_body:
                    t_l = texts[idx_l].strip()
                    if _is_year_header(t_l):
                        yr_hits += 1
                    else:
                        yr_hits += len(re.findall(r"\b(?:19|20)\d{2}\b", t_l))
            if yr_hits >= 2:
                has_year_header = True
        med_left_words = float(np.median(left_word_counts)) if left_word_counts else 0.0

        veto_region = (
            n_table_right >= max(2, math.ceil(0.20 * n_rows))
            or has_year_header
            or (n_table_right >= 1 and med_left_words <= 1.5)
        )
        if veto_region:
            for _, _, r_idx, _ in body:
                reverted.add(r_idx)

    return reverted, mapping


def _line_read(lm, q, dev, half, tick, prof, cmp=(), cj=None, split_rivers=False, end_marks=None, rescue=None, signs=False):
    B = _LM["B"]; fa, fc, P, Rg, _ = (page_maps_c if "trunk" in cmp else page_maps)(lm, q, dev, half); tick("trunk + line head")
    ls_raw = (B.decode_lines_t(P, Rg, q, thr=0.5, ink="band", dev=dev) if (dev == "cuda" or B._load_decode_cpp() is not None) else B.decode_lines(P, Rg, q, thr=0.5, ink="band"))
    ls = B.split_column_rivers(ls_raw, q) if (split_rivers and len(ls_raw) >= 6) else ls_raw
    tick("line finding")
    if not ls: return ls, []
    proposals = ls
    marks = END_MARKS if end_marks is None else end_marks
    if marks:
        ls = B.extend_line_end_marks(proposals, q)
    rp = [] if cj else None
    rd = [(*r, "latin") for r in read_lines_pos(lm, fa, fc, ls, dev, half, tick=tick if prof is not None else None, cmp="head" in cmp, router=cj["R"] if cj else None, rp=rp, rescue=rescue, signs=signs)]
    if split_rivers and len(ls) > len(ls_raw):
        reverted, mapping = _filter_river_splits_by_region(ls_raw, proposals, [r[0] for r in rd])
        if reverted:
            rev_sorted = sorted(reverted)
            rev_lines = [ls_raw[i] for i in rev_sorted]
            if marks:
                rev_lines = B.extend_line_end_marks(rev_lines, q, neighbours=ls_raw)
            rev_rp = [] if cj else None
            rev_rd = [(*r, "latin") for r in read_lines_pos(lm, fa, fc, rev_lines, dev, half, tick=tick if prof is not None else None, cmp="head" in cmp, router=cj["R"] if cj else None, rp=rev_rp, rescue=rescue, signs=signs)]
            rev_map = {r_idx: k for k, r_idx in enumerate(rev_sorted)}
            ls_new, rd_new = [], []
            rp_new = [] if cj else None
            for raw_idx, idxs in enumerate(mapping):
                if raw_idx in rev_map:
                    k = rev_map[raw_idx]
                    ls_new.append(rev_lines[k])
                    rd_new.append(rev_rd[k])
                    if cj: rp_new.append(rev_rp[k])
                else:
                    for idx in idxs:
                        ls_new.append(ls[idx])
                        rd_new.append(rd[idx])
                        if cj: rp_new.append(rp[idx])
            ls, rd, rp = ls_new, rd_new, rp_new
    if cj: rd = cjk_reroute(lm, cj, fa, fc, ls, rd, rp, dev, half); tick("CJK")
    return ls, rd

def _rescue_amounts(rd, order, dropped, lines, coordinate_scale):
    import amount_rescue
    if not any(getattr(rd[i][1], "choices", None) for i in order):
        return rd, {}
    words, candidates = [], []
    for i in order:
        text, chars, _, script = rd[i]
        visible = [j for j, ch in enumerate(chars)
                   if j not in dropped.get(i, ()) and not ch[0].isspace()]
        if "".join(chars[j][0] for j in visible) != "".join(text.split()):
            continue
        choices = getattr(chars, "choices", {}) if script == "latin" else {}
        at = 0
        a, slope, h = lines[i][:3]
        for match in re.finditer(r"\S+", text):
            word = match.group()
            indexes = visible[at:at + len(word)]
            at += len(word)
            if len(indexes) != len(word):
                continue
            x0 = min(chars[j][2] for j in indexes)
            x1 = max(chars[j][3] for j in indexes)
            y0, y1 = sorted((a + slope * x0, a + slope * x1))
            box = [round(v * coordinate_scale, 2) for v in (x0, y0 - h / 2, x1, y1 + h / 2)]
            w = len(words)
            words.append({"text": word, "box": box})
            for pos, j in enumerate(indexes):
                if j in choices and choices[j][0] == word[pos]:
                    candidates.append((w, pos, i, match.start() + pos, j, choices[j][1]))
    if not candidates:
        return rd, {}
    wants_percent = any(words[w]["text"][pos] == "8" for w, pos, *_ in candidates)
    wants_primary = any(words[w]["text"][pos] != "8" for w, pos, *_ in candidates)
    ctx = amount_rescue.Context(words) if wants_primary else None
    percent = {}
    if wants_percent:
        tokens = [token for i in order for token in rd[i][0].split()]
        percent = amount_rescue.percent_positions(tokens)
    edits = {}
    for w, pos, i, text_pos, j, p2 in candidates:
        word = words[w]["text"]
        qualifies = percent.get(word) == pos if word[pos] == "8" else ctx.reason(w, pos)
        if qualifies:
            edits.setdefault(i, []).append((text_pos, j, p2))
    result, audit = list(rd), {}
    for i, changes in edits.items():
        text, chars, conf, script = rd[i]
        letters, chars = list(text), list(chars)
        for text_pos, j, p2 in changes:
            raw, p1, lo, hi = chars[j]
            alt = amount_rescue.PAIRS[raw]
            letters[text_pos] = alt
            chars[j] = (alt, p2, lo, hi)
            audit[i, j] = {"guess": True, "raw_c": raw, "raw_conf": round(p1, 3)}
        result[i] = ("".join(letters), chars, conf, script)
    return result, audit


def _rescue_signs(rd, order, dropped, info, audit):
    import amount_rescue as AR
    trace = AR.SIGN_TRACE; edits = {}; kinds = None if trace is not None else set(AR.SIGN_THRESHOLDS); fmt = AR.page_format([w for i in order for w in rd[i][0].split()]); col = AR.SIGN_CHARS.index
    if kinds is not None and not fmt and kinds <= {"group", "join"}: return rd, dropped, audit
    def note(word, new, kind, pos, ev, pad, applied):
        if max(ev) >= AR.SIGN_FLOOR: trace.append({"tok": word, "new": new, "kind": kind, "pos": pos, "ev": [float("%.3g" % v) for v in ev], "pad": bool(pad), "applied": applied})
        else: trace.append(kind)
    for i in order:
        line = info[i]; text, chars, _, script = rd[i]
        if line is None or script == "cjk" or len(line.chars) != len(chars): continue
        visible = [j for j, ch in enumerate(chars) if j not in dropped.get(i, ()) and not ch[0].isspace()]
        if "".join(chars[j][0] for j in visible) != "".join(text.split()): continue
        at = 0; before = None
        for match in re.finditer(r"\S+", text):
            word = match.group(); idx = visible[at:at + len(word)]; at += len(word)
            if len(idx) != len(word): break
            if not word[0].isdigit() and not any(c.isdigit() for c in word): before = None; continue
            sym = line.chars[idx]; cands = AR.sign_candidates(word, sym, line, fmt, kinds)
            pick = AR.sign_pick(cands)
            if pick is not None:
                pos, char, kind, a, b = pick[:5]; x, pad = line.peak(a, b, col(char))
                edits.setdefault(i, []).append((match.start() + pos, idx[pos] if pos < len(idx) else idx[-1] + 1, (char, AR.sign_score(pick), x - line.dx / 2, x + line.dx / 2), False))
            if trace is not None:
                for c in cands: note(word, word[:c[0]] + c[1] + word[c[0]:], c[2], c[0], c[5:], line.peak(c[3], c[4], col(c[1]))[1], c is pick)
            if before is not None and sym[0] - before[1] == 2 and match.start() - before[2] == 1 and AR.join_slot(before[0], word, fmt):
                cand = (len(before[0]), ".", "join", before[1], sym[0], *line.evidence(before[1], sym[0], col(".")))
                pick = AR.sign_pick([cand])
                if pick is not None:
                    x, pad = line.peak(before[1], sym[0], col("."))
                    edits.setdefault(i, []).append((before[2], idx[0], (".", AR.sign_score(pick), x - line.dx / 2, x + line.dx / 2), True))
                if trace is not None: note(before[0] + " " + word, before[0] + "." + word, "join", cand[0], cand[5:], False, pick is not None)
            before = (word, sym[-1], match.end())
    if not edits: return rd, dropped, audit
    rd, dropped, audit = list(rd), dict(dropped), dict(audit)
    for i, changes in edits.items():
        text, chars, conf, script = rd[i]; letters, chars = list(text), list(chars); dr = set(dropped.get(i, ())); au = {j: audit.pop((i, j)) for j in range(len(chars)) if (i, j) in audit}
        for text_pos, j, new, joined in sorted(changes, reverse=True):
            if joined: letters[text_pos] = new[0]
            else: letters.insert(text_pos, new[0])
            chars.insert(j, new)
            dr = {q + (q >= j) for q in dr}; au = {q + (q >= j): v for q, v in au.items()}; au[j] = {"guess": True, "inserted": True}
        rd[i] = ("".join(letters), chars, conf, script)
        if dr: dropped[i] = dr
        for j, v in au.items(): audit[i, j] = v
    return rd, dropped, audit

def word_filter(t, ch, wmc):
    ws = t.split(); cs = [j for j, c in enumerate(ch) if not c[0].isspace()]
    if sum(map(len, ws)) != len(cs): return t, set()
    keep, drop, j = [], set(), 0
    for w in ws:
        cf = [round(ch[x][1], 3) for x in cs[j:j + len(w)]]
        if math.fsum(cf) / len(cf) >= wmc: keep.append(w)
        else: drop.update(cs[j:j + len(w)])
        j += len(w)
    return (" ".join(keep) if drop else t), drop

def _line_bare_ink(q, bx, dev):
    H, W = q.shape[0] // 2, q.shape[1] // 2
    if (dev == "cpu" and q.dtype == np.uint8 and 0 < H * W <= 2**24
            and bx.dtype == np.float32 and len(bx) < 2**24
            and np.isfinite(bx).all() and (np.abs(bx) < 2**24).all()):
        g = np.float32(0.25) * (bx[:, 3] - bx[:, 1])
        lo = np.clip(np.floor(bx[:, :2] - g[:, None]), 0, [W, H]).astype(np.intp)
        hi = np.clip(np.floor(bx[:, 2:] + g[:, None]) + np.float32(1), 0, [W, H]).astype(np.intp)
        if (lo <= hi).all():
            a = q[:2 * H, :2 * W]
            ink = a[::2, ::2] < 160
            ink |= a[1::2, ::2] < 160
            ink |= a[::2, 1::2] < 160
            ink |= a[1::2, 1::2] < 160
            n = int(np.count_nonzero(ink))
            for (x0, y0), (x1, y1) in zip(lo, hi):
                ink[y0:y1, x0:x1] = False
            return int(np.count_nonzero(ink)) / max(n, 1), n / ink.size
    return T.bare_ink(q, np.c_[np.zeros((len(bx), 2), np.float32), bx], dev)


def line_height(ls, rd):
    oth = str(_LM["C"].CHARS[_LM["C"].OTHER]); h = np.array([l[2] for l in ls], np.float64); n = np.array([sum(c[1] > 0.5 and c[0] != oth for c in ch) for _, ch, *_ in rd], np.float64)
    if not len(h) or n.sum() == 0: return 0.0, 0
    o = np.argsort(h); c = np.cumsum(n[o]); return float(h[o][np.searchsorted(c, c[-1] / 2)]), int(n.sum())

def _round_box_points(boxes, k):
    with np.errstate(over="ignore", invalid="ignore"):
        points = boxes * k
        scaled = points * 100.0
        rounded = np.rint(scaled)
        fallback = (~np.isfinite(scaled) | (np.abs(scaled) >= 2**50)
                    | (np.abs(scaled - rounded) == .5))
        result = rounded / 100.0
    for j in zip(*np.nonzero(fallback)):
        result[j] = round(float(points[j]), 2)
    return result.tolist()


def _resize(page, sc):
    from PIL import Image
    return np.asarray(Image.fromarray(page).resize((max(32, round(page.shape[1] * sc)), max(32, round(page.shape[0] * sc))), Image.LANCZOS)) if sc != 1.0 else page

def _cap_page(page, max_mp=LINE_MAX_MP):
    max_px = max_mp * 1_000_000.0; H, W = page.shape
    if H * W <= max_px: return 1.0, page
    s0 = math.sqrt(max_px / (H * W)); return s0, _resize(page, s0)

def line_self(lm, page, dev, half, tick, prof, cmp=(), net=None, cj=None, split_rivers=False, end_marks=None, rescue=None, signs=False):
    max_px = LINE_MAX_MP * 1_000_000.0; s0, p0 = _cap_page(page)
    ls, rd = _line_read(lm, p0, dev, half, tick, prof, cmp, cj, split_rivers=split_rivers, end_marks=end_marks, rescue=rescue, signs=signs); h, n = line_height(ls, rd)
    if n >= 20 and LINE_SMALL <= h <= LINE_BIG: return s0, p0, ls, rd
    if n >= 20 and h < LINE_SMALL:
        up = min(LINE_UP_MAX, LINE_UP_TGT / h, math.sqrt(max_px / (p0.shape[0] * p0.shape[1])))
        if up > 1.05: q = _resize(p0, up); tick("scale"); return (s0 * up, q, *_line_read(lm, q, dev, half, tick, prof, cmp, cj, split_rivers=split_rivers, end_marks=end_marks, rescue=rescue, signs=signs))
        return s0, p0, ls, rd
    info = {}; T.read_page_auto(_cell(net), p0, dev, half, info=info, scale_only=True); tick("cell read (scale)")
    if info["scale"] < 1:
        sc = min(1.0, LINE_TGT / info["height"])
        if sc < 1.0: q = _resize(p0, sc); tick("scale"); return (s0 * sc, q, *_line_read(lm, q, dev, half, tick, prof, cmp, cj, split_rivers=split_rivers, end_marks=end_marks, rescue=rescue, signs=signs))
        return s0, p0, ls, rd
    if 0 < info["height"] < LINE_SMALL:
        up = min(LINE_UP_MAX, LINE_UP_TGT / info["height"], math.sqrt(max_px / (p0.shape[0] * p0.shape[1])))
        if up > 1.05: q = _resize(p0, up); tick("scale"); return (s0 * up, q, *_line_read(lm, q, dev, half, tick, prof, cmp, cj, split_rivers=split_rivers, end_marks=end_marks, rescue=rescue, signs=signs))
    return s0, p0, ls, rd

def _uniform_page(page):
    if page.ndim != 2 or page.size == 0 or page.dtype != np.uint8:
        return False
    H, W = page.shape
    v = page[0, 0]
    if np.any(page[::max(1, H // 8), ::max(1, W // 8)] != v):
        return False
    if v == 255:
        return int(page.min()) == 255
    if v == 0:
        return int(page.max()) == 0
    return page.min() == v and page.max() == v


def line_poor(ls, rd, q, dev):
    oth = str(_LM["C"].CHARS[_LM["C"].OTHER]); cs = [c for _, ch, *_ in rd for c in ch]
    if len(cs) < T.ROT_MIN_CHARS or np.mean([c[0] == oth for c in cs]) > T.ROT_MAX_OTHER or np.mean([c[1] < 0.6 for c in cs]) > T.ROT_MAX_UNSURE: return True
    bx = np.array([[x0, min(aa + b * x0, aa + b * x1) - h / 2, x1, max(aa + b * x0, aa + b * x1) + h / 2] for aa, b, h, x0, x1 in (l[:5] for l in ls)], np.float32).reshape(-1, 4) / 2
    bare, ink = _line_bare_ink(q, bx, dev)
    return ink >= T.ROT_MIN_INK and bare > T.ROT_MAX_BARE

def read_image_line(net, lm, img, dev, half, a=(), chars=True, prof=None, pdf=None):
    B = line_modules()["B"]; tick = _tick(prof, dev); rot = opt(a, "--rotate", "auto") != "off"; lay_on = "--layout" in a or "--layout-text" in a; sr = split_columns_on(a)
    rescue = None
    if RESCUE_AMOUNTS and "--no-rescue" not in a: a = [*a, *[f for f in ("--rescue-amounts", "--rescue-percent") if f not in a]]
    if "--no-rescue" not in a and ("--rescue-amounts" in a or "--rescue-percent" in a):
        import amount_rescue
        rescue = amount_rescue.thresholds(a)
    marks = END_MARKS and "--no-end-marks" not in a; signs = RESCUE_SIGNS or "--rescue-signs" in a
    page = img; turn, flag, rinfo, d = 0, None, {}, None; cmp = compile_on(a, dev); cj = _cjk_router(dev) if opt(a, "--cjk", CJK) == "auto" else None
    if opt(a, "--line-scale", LINE_SCALE) == "self":
        sc, q, ls, rd = line_self(lm, page, dev, half, tick, prof, cmp, net=net, cj=cj, split_rivers=sr, end_marks=marks, rescue=rescue, signs=signs)
        poor = rot and line_poor(ls, rd, q, dev); tick("rotation gate")
        if poor:
            rp = _cap_page(page)[1]
            ort_cell = isinstance(net, OrtCell) or (isinstance(net, _CellLoader) and net.onnx)
            if dev == "cpu" and ort_cell and "cell" not in cmp and T.ROT_MARGIN == 1.5 and T.ROT_FLOOR > 0 and _uniform_page(rp):
                turn, flag = 0, "orientation not sure"
            else:
                net = _cell(net)
                turn, flag, _ = T.page_turn(NetC(net) if "cell" in cmp else net, rp, dev, half)
            rinfo = {"checked": True}; tick("rotation")
            if turn: page = np.ascontiguousarray(np.rot90(img, turn)); sc, q, ls, rd = line_self(lm, page, dev, half, tick, prof, cmp, net=net, cj=cj, split_rivers=sr, end_marks=marks, rescue=rescue, signs=signs)
    else:
        net = _cell(net)
        info = {}; d = T.read_page_auto(net, img, dev, half, info=info); tick("cell read (scale, rotation gate)")
        turn, flag, rinfo = upright.upright(net, img, dev, half, d) if rot else (0, None, {})
        if turn: page = np.ascontiguousarray(np.rot90(img, turn)); info = {}; d = T.read_page_auto(net, page, dev, half, info=info)
        tick("rotation")
        sc = min(1.0, LINE_TGT / info["height"]) if info["scale"] < 1 else 1.0
        q = _resize(page, sc)
        ls, rd = _line_read(lm, q, dev, half, tick, prof, cmp, cj, split_rivers=sr, end_marks=marks, rescue=rescue, signs=signs)
    if opt(a, "--cell-fallback", CELL_FALLBACK) == "auto" and not any(r[3] == "cjk" for r in rd):
        o = str(_LM["C"].CHARS[_LM["C"].OTHER]); nc = sum(len(r[1]) for r in rd); nf = sum(c[0] == o for r in rd for c in r[1])
        if nf >= CELL_FFFD_MIN and nf > CELL_FFFD * nc:
            cs0, cimg = _cap_page(img)
            crec, n, note = read_image(_cell(net), cimg, dev, half, a, chars=chars, lines=True); cy, ot = fastpipe._votes(crec["text"]); tick("cell fall-back")
            if cy >= 20 and cy > ot:
                if cs0 < 1.0:
                    for key in ("lines", "chars", "blocks"):
                        for it in crec.get(key, ()): it["box"] = [round(v / cs0, 2) for v in it["box"]]
                why = f"line reader: {nf} of {nc} characters U+FFFD; cell reader: {cy} Cyrillic-only letters, {ot} of other scripts"
                return {"text": crec.pop("text"), "reader": "cell", "reason": why, **crec}, n + " (cell reader: Cyrillic page)", note + f" | Cyrillic: read by the cell reader ({why})"
    mc = float(opt(a, "--line-min-conf", LINE_MIN_CONF)); order, trow, tcol = table_rows(B, ls, [r[0] for r in rd], table_rows_on(a), lambda i: rd[i][2] >= mc or rd[i][3] in ("cjk", "hand")); tick("reading order")
    k = 72 / 115.2; f = 1 / (2 * sc)
    def band(l, x0, x1):
        ya, yb = l[0] + l[1] * x0, l[0] + l[1] * x1; return [x0, min(ya, yb) - l[2] / 2, x1, max(ya, yb) + l[2] / 2]
    back = (lambda b: upright.turn_back(b, turn, img.shape[1] / 2, img.shape[0] / 2)) if turn else (lambda b: b)
    if cj and any(r[3] == "cjk" for r in rd):
        side = pdf() if callable(pdf) else pdf; tl = side["tl"] if side else None; FX = sys.modules["cjk_fix"]; rd = list(rd); keep = []
        gb = back(np.array([band(ls[i], ls[i][3], ls[i][4]) for i in order], np.float64).reshape(-1, 4) * f) * 2
        for i, bx in zip(order, gb):
            if side and "--image-drop" in a and FX.image_drop(list(bx), side["images"], tl): continue
            t, ch = strip_lead(rd[i][0], rd[i][1], bx, tl)
            if t: rd[i] = (t, ch, *rd[i][2:]); keep.append(i)
        order = keep; tick("CJK fixes")
    wmc = float(opt(a, "--word-min-conf", WORD_MIN_CONF)); wd = {}; sinfo = [getattr(r[1], "signs", None) for r in rd] if signs else None
    if wmc > 0:
        rd = list(rd)
        for i in order:
            if rd[i][3] == "cjk": continue
            t, dr = word_filter(rd[i][0], rd[i][1], wmc)
            if dr: rd[i] = (t, *rd[i][1:]); wd[i] = dr
        tick("word filter")
    if _LM["C"].NCLS > _LM["C"].NCLS_V1 and order:
        non_cjk = [i for i in order if rd[i][3] != "cjk"]
        if non_cjk:
            raw_joined = "\n".join(rd[i][0] for i in non_cjk)
            fixed_joined = fastpipe.script_fix(raw_joined)
            if fixed_joined != raw_joined:
                rd = list(rd)
                for i, nt in zip(non_cjk, fixed_joined.split("\n")):
                    ch = rd[i][1]; dr = wd.get(i, ())
                    cs_idx = [j for j, c in enumerate(ch) if j not in dr and not c[0].isspace()]
                    ns = [c for c in nt if not c.isspace()]
                    if len(ns) == len(cs_idx):
                        ch = list(ch)
                        for j, nc_ in zip(cs_idx, ns): ch[j] = (nc_, *ch[j][1:])
                    cy, ot = fastpipe._votes(nt)
                    rd[i] = (nt, ch, rd[i][2], "cyrillic" if cy > ot else rd[i][3])
    audit = {}
    if rescue:
        rd, audit = _rescue_amounts(rd, order, wd, ls, f * k)
    if signs: rd, wd, audit = _rescue_signs(rd, order, wd, sinfo, audit)
    shown = lambda ns: [rd[order[n]][0] for n in ns if not wd or rd[order[n]][0]]
    rec = {"text": rows_text(order, trow, tcol, lambda i: rd[i][0] if not wd or rd[i][0] else None, table_columns_on(a)) if trow else "\n".join(shown(range(len(order))))}
    if chars or lay_on:
        lb = np.array([band(ls[i], ls[i][3], ls[i][4]) for i in order], np.float64).reshape(-1, 4) * f
    if chars:
        cl = [(n, c) for n, i in enumerate(order) for c in rd[i][1]]
        dm = [j in wd.get(i, ()) for i in order for j in range(len(rd[i][1]))]
        cb = np.array([band(ls[order[n]], c[2], c[3]) for n, c in cl], np.float64).reshape(-1, 4) * f
        n_chars = len(cl)
    else:
        n_chars = sum(len(rd[i][1]) for i in order)
    pts = lambda b: [round(float(v) * k, 2) for v in b]
    if chars:
        rec["lines"] = [{"text": rd[i][0], "conf": round(rd[i][2], 3), "box": b, "script": rd[i][3], **row_keys(trow, tcol, i, table_columns_on(a))} for i, b in zip(order, _round_box_points(back(lb), k))]
        rec["chars"] = [{"c": c[0], "conf": round(c[1], 3), "box": b, "line": n, **({"dropped": True} if x else {})} for (n, c), b, x in zip(cl, _round_box_points(back(cb), k), dm)]
        if audit:
            offset = 0
            for i in order:
                for j in range(len(rd[i][1])):
                    if (i, j) in audit:
                        rec["chars"][offset + j].update(audit[i, j])
                offset += len(rd[i][1])
    lay = ""
    if lay_on:
        import layout_n2
        if d is None:
            s0, p0 = _cap_page(page); d = T.read_page_auto(_cell(net), p0, dev, half)
            if s0 < 1.0: d[:, 2:6] /= s0
            tick("cell read (layout)")
        t = time.perf_counter(); hw = page.shape
        blocks = layout_n2.page_blocks(d, hw[1] / 2, hw[0] / 2, os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "layout_n2.pt"))
        bb = np.array([np.r_[d[np.concatenate(b["unit_rows"]), 2:4].min(0), d[np.concatenate(b["unit_rows"]), 4:6].max(0)] for b in blocks], np.float64).reshape(-1, 4)
        own = [[] for _ in blocks]
        for n, (x0, y0, x1, y1) in enumerate(lb if len(blocks) else []):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; dx = np.maximum(np.maximum(bb[:, 0] - cx, cx - bb[:, 2]), 0); dy = np.maximum(np.maximum(bb[:, 1] - cy, cy - bb[:, 3]), 0)
            own[int(np.argmin(dx * dx + dy * dy))].append(n)
        if chars: rec["blocks"] = [{"label": b["label"], "conf": round(b["conf"], 3), "box": pts(back(e[None].copy())[0]), "lines": o} for b, e, o in zip(blocks, bb, own) if o]
        tgroups = [o for b, o in zip(blocks, own) if b["label"] == "Table" and len(o) >= 2]
        if tgroups and len(order) >= 2:
            reord = _table_gate_reorder(lb, hw[1] / 2, hw[0] / 2, tgroups)
            if reord is not None and reord != list(range(len(order))):
                inv = {old_i: new_i for new_i, old_i in enumerate(reord)}
                order = [order[i] for i in reord]; lb = lb[reord]
                own = [[inv[i] for i in o] for o in own]
                for idx_b, o in enumerate(own):
                    if blocks[idx_b]["label"] == "Table":
                        own[idx_b] = sorted(o)
                rec["text"] = "\n".join(shown(range(len(order))))
                if chars:
                    rec["lines"] = [rec["lines"][i] for i in reord]
                    for c_ in rec["chars"]: c_["line"] = inv[c_["line"]]
                    rec["blocks"] = [{"label": b["label"], "conf": round(b["conf"], 3), "box": pts(back(e[None].copy())[0]), "lines": o} for b, e, o in zip(blocks, bb, own) if o]
        if "--layout-text" in a: rec["text"] = "\n\n".join("\n".join(shown(o)) for o in own if shown(o))
        lay = f" | layout {1000 * (time.perf_counter() - t):.0f} ms, {len(blocks)} blocks"
    if rinfo.get("checked"): rec["turn"] = turn
    if flag: rec["flags"] = [flag]
    tick("JSON build")
    sc_note = f", {'upscaled' if sc > 1 else 'shrunk'} x{sc:.2f}" if sc != 1 else ""
    return rec, f"{len(order)} lines ({len(ls) - len(order)} dropped, conf < {mc:g}), {n_chars} characters{f' ({sum(map(len, wd.values()))} in words dropped, conf < {wmc:g})' if wmc > 0 else ''} (line reader{sc_note})", (f" | turned {90 * turn} degrees" if turn else "") + (f" | {flag}" if flag else "") + lay

_TG = {}
def _table_gate_reorder(boxes, W, H, table_groups):
    if not _TG:
        import ctypes, hashlib, subprocess, tempfile
        here = os.path.dirname(os.path.abspath(__file__))
        w_path = os.path.join(here, "weights", "order_n3_v4_prefilt.pt")
        src = os.path.join(here, "lineread", "order_n3_cpp.cpp")
        if not (os.path.exists(w_path) and os.path.exists(src)):
            _TG["ok"] = False; print("note: --layout's table reading order is off (its weights or order_n3_cpp.cpp are missing): tables keep the plain row order", file=sys.stderr); return None
        try:
            h = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
            cdir = os.path.join(tempfile.gettempdir(), f"fugu_ocr_ordern3_{os.getuid()}")
            os.makedirs(cdir, mode=0o700, exist_ok=True)
            so = os.path.join(cdir, f"order_n3_{h}.so")
            if not os.path.exists(so):
                tmp = f"{so}.{os.getpid()}.tmp"
                cc = "clang++" if sys.platform == "darwin" else "g++"
                subprocess.run([cc, "-O3", "-std=c++17", "-shared", "-fPIC", src, "-o", tmp], check=True)
                os.replace(tmp, so)
            lib = ctypes.CDLL(so)
            c_dp, c_fp, c_ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
            lib.reading_order_n3_cpp.argtypes = [c_dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, c_fp, c_fp, c_fp, c_fp, ctypes.c_float, c_ip]
            ck = torch.load(w_path, map_location="cpu", weights_only=False)
            sd = ck["state"]
            _TG.update(ok=True, lib=lib, c_dp=c_dp, c_fp=c_fp, c_ip=c_ip, thr=np.float32(ck.get("thr", 0.5)),
                       W1=np.ascontiguousarray(sd["0.weight"].numpy().T, dtype=np.float32),
                       b1=np.ascontiguousarray(sd["0.bias"].numpy(), dtype=np.float32),
                       W2=np.ascontiguousarray(sd["2.weight"].numpy().reshape(-1), dtype=np.float32),
                       b2=np.ascontiguousarray(sd["2.bias"].numpy(), dtype=np.float32))
        except Exception as e:
            _TG["ok"] = False; print(f"note: --layout's table reading order is off: could not build order_n3_cpp.cpp ({type(e).__name__}; it needs g++ or clang++ with C++17): tables keep the plain row order", file=sys.stderr); return None
    if not _TG.get("ok"): return None
    N = len(boxes); ord_ = list(range(N))
    lib, c_dp, c_fp, c_ip = _TG["lib"], _TG["c_dp"], _TG["c_fp"], _TG["c_ip"]
    for grp in table_groups:
        if len(grp) < 2: continue
        bx = np.ascontiguousarray(boxes[grp], dtype=np.float64); out = np.empty(len(grp), dtype=np.int32)
        lib.reading_order_n3_cpp(bx.ctypes.data_as(c_dp), len(grp), float(W), float(H), 1,
                                 _TG["W1"].ctypes.data_as(c_fp), _TG["b1"].ctypes.data_as(c_fp),
                                 _TG["W2"].ctypes.data_as(c_fp), _TG["b2"].ctypes.data_as(c_fp),
                                 _TG["thr"], out.ctypes.data_as(c_ip))
        reordered = [grp[k] for k in out.tolist()]
        pos = sorted(ord_.index(i) for i in grp)
        for p_idx, lid in zip(pos, reordered): ord_[p_idx] = lid
    return ord_


STRIP_FINDER = "weights/tinyfinder_v1.pt"
STRIP_REC = "weights/striprec_ht16_p2f_masked_fbn.pt"
STRIP_REC_P2D = "weights/striprec_ht16_p2d_ctc_gt.pt"
STRIP_BUCKET_BS = 8

def load_strip(finder_path, rec_path, dev, use_onnx=False, *, runtime_only=False):
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "cpu_lines"))
    import cpu_lines as CL
    line_modules("")
    fp = finder_path if os.path.isabs(finder_path) else os.path.join(here, finder_path)
    rp = rec_path if os.path.isabs(rec_path) else os.path.join(here, rec_path)
    ort = None
    if dev == "cpu" and use_onnx:
        try:
            import onnxruntime as ort
        except ImportError:
            if TORCH: print("note: onnxruntime not installed; --reader strip is running on PyTorch CPU (add --with onnxruntime for faster ONNX CPU)", file=sys.stderr)
    fo, graphs = strip_graphs(fp, rp)
    if runtime_only and ort is not None and os.path.exists(fo) and len(graphs) == 1:
        so = ort.SessionOptions(); so.intra_op_num_threads = threads(); so.inter_op_num_threads = 1
        sf, sr = (ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for p in (fo, graphs[0]))
        masked = any(i.name == "mask" for i in sr.get_inputs())
        return {"finder": None, "rec": None, "ht": int(sr.get_inputs()[0].shape[2]) // 2, "CL": CL, "ort": (sf, sr), "masked": masked,
                "bucket_bs": STRIP_BUCKET_BS if masked else 0}
    if not TORCH: raise NeedTorch(f"without PyTorch the small reader needs onnxruntime and its graphs {fo} and {rp[:-3]}.masked.onnx (or .onnx): install them, or pip install torch")
    rck = charnet2.load_checkpoint(rp, weights_only=False)
    ht = int(rck.get("ht", rck["cfg"].get("ht", 16)))
    masked = bool(rck["cfg"].get("masked", rck.get("masked", "masked" in os.path.basename(rp).lower())))
    ro = rp[:-3] + (".masked.onnx" if masked else ".onnx")
    fnet = rnet = None
    if not runtime_only or ort is None or not os.path.exists(fo):
        fck = charnet2.load_checkpoint(fp, weights_only=False)
        fnet = CL.TinyFinder(**fck["cfg"]).eval()
        fnet.load_state_dict(fck["ema"])
        fnet.to(dev)
    if not runtime_only or ort is None or not os.path.exists(ro):
        rcfg = {k: v for k, v in rck["cfg"].items() if k in ("ch", "d", "nb", "ncls")}
        rnet = CL.StripRec(**rcfg).eval()
        rnet.load_state_dict(rck["ema"])
        rnet.to(dev)
    sm = {"finder": fnet, "rec": rnet, "ht": ht, "CL": CL, "ort": None, "masked": masked,
          "bucket_bs": STRIP_BUCKET_BS if masked else 0}
    if ort is not None:
        with torch.no_grad():
            if not os.path.exists(fo):
                torch.onnx.export(fnet, (torch.rand(1, 1, 640, 480),), fo, input_names=["x"], output_names=["y"],
                                  opset_version=17, dynamo=False, dynamic_axes={"x": {2: "H", 3: "W"}, "y": {2: "h", 3: "w"}})
            if not os.path.exists(ro):
                if masked:
                    torch.onnx.export(rnet, (torch.rand(2, 1, 2 * ht, 512), torch.ones(2, 256, 1)), ro,
                                      input_names=["x", "mask"], output_names=["y"], opset_version=17, dynamo=False,
                                      dynamic_axes={"x": {0: "n", 3: "W"}, "mask": {0: "n", 1: "t"}, "y": {0: "n", 1: "t"}})
                else:
                    torch.onnx.export(rnet, (torch.rand(2, 1, 2 * ht, 512),), ro, input_names=["x"], output_names=["y"],
                                      opset_version=17, dynamo=False, dynamic_axes={"x": {0: "n", 3: "W"}, "y": {0: "n", 1: "t"}})
        so = ort.SessionOptions(); so.intra_op_num_threads = threads(); so.inter_op_num_threads = 1
        sm["ort"] = (ort.InferenceSession(fo, so, providers=["CPUExecutionProvider"]),
                     ort.InferenceSession(ro, so, providers=["CPUExecutionProvider"]))
    return sm

def _strip_read_geometry(sm, pyr, lines_in, dev, a, bucket_bs_override=None, fast_text_only=False):
    CL, L, C = sm["CL"], _LM["L"], _LM["C"]
    strip_dev = "cpu" if sm["ort"] is not None else dev
    masked = sm.get("masked", False)
    if bucket_bs_override is not None and masked:
        bucket_bs = int(bucket_bs_override)
    else:
        bucket_bs = int(opt(a, "--strip-bucket", sm.get("bucket_bs", 0))) if masked else 0

    def _run_batch(Gs_, Ts_):
        X_ = CL.student_strips(pyr, Gs_, ht=sm["ht"])
        if masked:
            Tmax = X_.shape[-1] // 2
            if sm["ort"] is not None:
                m_np = (np.arange(Tmax)[None, :] < np.array(Ts_)[:, None]).astype(np.float32)[:, :, None]
                lg_np = sm["ort"][1].run(None, {"x": X_, "mask": m_np})[0]
            else:
                m_t = (torch.arange(Tmax, device=strip_dev)[None, :] < torch.tensor(Ts_, device=strip_dev)[:, None]).float().unsqueeze(-1)
                with torch.inference_mode(): lg_np = sm["rec"](X_, m_t).float().cpu().numpy()
        else:
            if sm["ort"] is not None:
                lg_np = sm["ort"][1].run(None, {"x": X_})[0]
            else:
                with torch.inference_mode(): lg_np = sm["rec"](X_).float().cpu().numpy()
        if fast_text_only:
            lg_np = lg_np.copy()
            lg_np[..., C.NCLS] += LINE_SB
            ks = lg_np.argmax(-1)
            out_t = []
            for r, t in zip(ks, Ts_):
                r = r[:t]
                prev = 0
                toks = []
                for v in r.tolist():
                    if v != 0 and v != prev:
                        toks.append(v)
                    prev = v
                out_t.append((L.text_of(toks).strip(), 1.0))
            return out_t
        return CL.decode_steps(lg_np if sm["ort"] is not None else torch.from_numpy(lg_np), Ts_, C.NCLS, L.text_of, sb=LINE_SB)

    G_ = CL.teacher_grid(lines_in)
    T_ = [int(g[5]) for g in G_]
    if bucket_bs <= 0 or len(lines_in) <= bucket_bs:
        return _run_batch(G_, T_)
    order_len = sorted(range(len(lines_in)), key=lambda i: T_[i])
    out_dec = [None] * len(lines_in)
    for s in range(0, len(order_len), bucket_bs):
        sub = order_len[s:s + bucket_bs]
        ds = _run_batch([G_[i] for i in sub], [T_[i] for i in sub])
        for idx_l, d_item in zip(sub, ds):
            out_dec[idx_l] = d_item
    return out_dec


def read_image_strip(sm, img, dev, a, chars=False):
    CL, B = sm["CL"], _LM["B"]
    H, W = img.shape; Hp, Wp = (H + 15) // 16 * 16, (W + 15) // 16 * 16
    xp = np.pad(img, ((0, Hp - H), (0, Wp - W)), constant_values=255)
    if sm["ort"] is not None:
        fd = sm["ort"][0].run(None, {"x": CL.halve(xp.astype(np.float32) / np.float32(255))[None, None]})[0]
        with np.errstate(over="ignore"): P = np.float32(1) / (np.float32(1) + np.exp(-fd[0, 0]))
        Rg = fd[0, 1:]
    else:
        xh = torch.nn.functional.interpolate(torch.from_numpy(xp)[None, None].float() / 255.0, scale_factor=0.5, mode="area")
        with torch.inference_mode(): fd = sm["finder"](xh.to(dev)).float().cpu()
        P = torch.sigmoid(fd[0, 0]).numpy(); Rg = fd[0, 1:].numpy()
    split_rivers = split_columns_on(a)
    ls_raw = B.decode_lines_t(P, Rg, img, thr=0.5, ink="band", dev="cpu", split_rivers=False)
    ls = B.split_column_rivers(ls_raw, img) if (split_rivers and len(ls_raw) >= 6) else ls_raw
    if ls and STRIP_END_MARKS and "--no-end-marks" not in a: ls = B.extend_line_end_marks(ls, img, neighbours=ls)
    mc = float(opt(a, "--line-min-conf", LINE_MIN_CONF))
    if not ls:
        return ({"text": "", "lines": []} if chars else {"text": ""}), "0 lines (strip reader)", ""
    pyr = CL.pyramid(img, None if sm["ort"] is not None else dev)
    dec = _strip_read_geometry(sm, pyr, ls, dev, a)
    if split_rivers and len(ls) > len(ls_raw):
        reverted, mapping = _filter_river_splits_by_region(ls_raw, ls, [d[0] for d in dec])
        if reverted:
            rev_sorted = sorted(reverted)
            rev_dec = _strip_read_geometry(sm, pyr, [ls_raw[i] for i in rev_sorted], dev, a)
            rev_map = {r_idx: k for k, r_idx in enumerate(rev_sorted)}
            ls_new, dec_new = [], []
            for raw_idx, idxs in enumerate(mapping):
                if raw_idx in rev_map:
                    ls_new.append(ls_raw[raw_idx])
                    dec_new.append(rev_dec[rev_map[raw_idx]])
                else:
                    for idx in idxs:
                        ls_new.append(ls[idx])
                        dec_new.append(dec[idx])
            ls, dec = ls_new, dec_new
    order, trow, tcol = table_rows(B, ls, [d[0] for d in dec], table_rows_on(a), lambda i: dec[i][1] >= mc)
    raw = "\n".join(dec[i][0] for i in order)
    fixed = fastpipe.script_fix(raw) if raw else ""
    fixed_lines = fixed.split("\n") if fixed else []
    k = 72.0 / (2 * 115.2)
    rec = {"text": rows_text(order, trow, tcol, dict(zip(order, fixed_lines)).get, table_columns_on(a)) if trow else fixed}
    if chars:
        rec["lines"] = []
        for idx_l, tx in zip(order, fixed_lines):
            aa, bb_, hh, x0, x1 = ls[idx_l][:5]
            yc = aa + bb_ * 0.5 * (x0 + x1)
            cy, ot = fastpipe._votes(tx)
            rec["lines"].append({"text": tx, "conf": round(dec[idx_l][1], 3),
                                 "box": [round(float(v) * k, 2) for v in (x0, yc - 0.5 * hh, x1, yc + 0.5 * hh)],
                                 "script": "cyrillic" if cy > ot else "latin", **row_keys(trow, tcol, idx_l, table_columns_on(a))})
    return rec, f"{len(order)} lines ({len(ls) - len(order)} dropped, conf < {mc:g}) (strip reader)", ""


_TL_MODS = {}
def _tl_mods():
    if not _TL_MODS:
        here = os.path.dirname(os.path.abspath(__file__))
        tl_dir = os.path.join(here, "textlayer")
        if tl_dir not in sys.path: sys.path.insert(0, tl_dir)
        import ink_fast, pdfgeom, tl_fast, pypdfium2.raw as pdf_raw
        _TL_MODS.update(ink_fast=ink_fast, pdfgeom=pdfgeom, tl_fast=tl_fast, raw=pdf_raw)
    return _TL_MODS

_TL_TRUE_HYPHEN_AMT_RE = re.compile(r"(?<![A-Za-z])[\u2010\u2011\u2012\u2013\u2014\u2212\ufe63\uff0d](?=\s*[\d$€£¥(])|[\u2010\u2011\u2212\ufe63\uff0d](?=\d)|(?<=\d)[\u2010\u2011\u2212\ufe63\uff0d]")
_TL_SOFT_HYPHEN_SOLE_NUM_RE = re.compile(r"^([$€£¥]?)\u00ad(\d.*)$")
_TL_ORNATE_PARENS = str.maketrans({"\ufd3e": "(", "\ufd3f": ")"})
_TL_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")

def _tl_is_cjk_text(s):
    if not s:
        return False
    n_cjk = len(_TL_CJK_RE.findall(s))
    if n_cjk >= 8:
        return True
    if n_cjk >= 3:
        n_alpha = sum(ch.isalpha() for ch in s)
        return n_alpha > 0 and (n_cjk / float(n_alpha)) > 0.1
    return False

def _tl_read_bands_routed(net, lm, m, geo, dev, half, a, _override_reads=None, sm=None):
    L = _LM["L"]
    if _override_reads is not None:
        reads = list(_override_reads)
    elif sm is not None:
        max_h = max((g[2] for g in geo), default=0.0)
        n_lvl = 1 if max_h <= 2.0 * sm["ht"] else 4
        pyr = sm["CL"].pyramid(m, None if sm["ort"] is not None else dev, levels=n_lvl)
        reads = [text for text, _ in _strip_read_geometry(sm, pyr, geo, dev, a, bucket_bs_override=8, fast_text_only=True)]
    elif getattr(lm, "_ort", None) is not None:
        with torch.inference_mode():
            fa, fc, _, _, _ = page_maps(lm, m, dev, half)
            reads = [r[0] for r in read_lines_pos(lm, fa, fc, geo, dev, half)]
    else:
        with torch.inference_mode():
            H_m, W_m = m.shape[:2]
            x = torch.from_numpy(np.pad(m, ((0, (-H_m) % 32), (0, (-W_m) % 32)), constant_values=255)).to(dev)[None, None]
            x = (x.half() if half else x.float()) / 255.0
            with torch.autocast("cuda", dtype=torch.float16, enabled=half and dev == "cuda"):
                fa, fc = lm.trunk_lite(x)
            reads = [r[0] for r in read_lines_pos(lm, fa, fc, geo, dev, half)]
    used_cell = False
    if sm is None and opt(a, "--cell-fallback", CELL_FALLBACK) == "auto" and net is not None:
        oth = str(_LM["C"].CHARS[_LM["C"].OTHER])
        nc = sum(len(r.replace(" ", "")) for r in reads)
        nf = sum(r.count(oth) for r in reads)
        if nc > 0 and nf >= CELL_FFFD_MIN and nf > CELL_FFFD * nc:
            H_m, W_m = m.shape[:2]
            cell_net = net.get() if isinstance(net, _CellLoader) else net
            c_reads = []
            with torch.inference_mode():
                for g in geo:
                    yc, _, hh, x0, x1 = g[:5]
                    y0 = max(0, int(yc - 1.2 * hh)); y1 = min(H_m, int(yc + 1.2 * hh))
                    cx0 = max(0, int(x0 - 8)); cx1 = min(W_m, int(x1 + 8))
                    if y1 - y0 < 4 or cx1 - cx0 < 4:
                        c_reads.append("")
                        continue
                    crop = np.ascontiguousarray(m[y0:y1, cx0:cx1])
                    crec, _, _ = read_image(cell_net, crop, dev, half, ["--rotate", "off"], chars=False, lines=False)
                    c_reads.append(crec.get("text", "").replace("\n", " ").strip())
            cy, ot = fastpipe._votes("\n".join(c_reads))
            if cy > ot or _override_reads is not None:
                reads = c_reads
                used_cell = True
    if _LM["C"].NCLS > _LM["C"].NCLS_V1 and reads and not all(r.isascii() for r in reads):
        fixed = fastpipe.script_fix("\n".join(reads))
        parts = fixed.split("\n")
        if len(parts) == len(reads):
            reads = parts
    return reads, used_cell

def _tl_band_has_minus_ink(band):
    if band is None or band.size == 0 or band.shape[0] < 3 or band.shape[1] < 2:
        return False
    h, w = band.shape[:2]
    y0, y1 = max(0, int(0.18 * h)), min(h, max(int(0.82 * h), int(0.18 * h) + 1))
    mid = band[y0:y1, :]
    dark = mid < 200
    n_dark = int(dark.sum())
    if n_dark < 2:
        return False
    ys, xs = np.nonzero(dark)
    span_x = int(xs.max() - xs.min() + 1)
    span_y = int(ys.max() - ys.min() + 1)
    return span_x >= 2 and span_x >= 0.7 * span_y and (n_dark / float(mid.size)) >= 0.01

def _tl_normalize_word(w, soft_hyphen_has_ink=None):
    if not w:
        return w
    w = w.translate(_TL_ORNATE_PARENS)
    w = _TL_TRUE_HYPHEN_AMT_RE.sub("-", w)
    if "\u00ad" in w:
        m = _TL_SOFT_HYPHEN_SOLE_NUM_RE.match(w)
        if m and not any(ch in w for ch in "-+("):
            if soft_hyphen_has_ink is not None and soft_hyphen_has_ink():
                w = m.group(1) + "-" + m.group(2)
            else:
                w = m.group(1) + m.group(2)
        w = w.replace("\u00ad", "")
    return w

def _tl_norm(w):
    w = _tl_normalize_word(w, soft_hyphen_has_ink=lambda: True)
    w = re.sub(r"[\u2212\u2013\u2014\u2010\u2011]", "-", w).strip("\"'“”‘’")
    return re.sub(r"[,.;:]+$", "", w)

def _tl_fast_tokens(tp, n_min=3):
    s = tp.get_text_range()
    if len(s) != tp.count_chars(): return s, None
    out = []
    for m in re.finditer(r"\S+", s):
        tok = m.group()
        nd = len(re.sub(r"\D", "", tok))
        nl = len(re.sub(r"[\W\d_]", "", tok))
        if nd >= n_min or nl >= 4:
            out.append((m.start(), tok))
    return s, out

def _tl_mode(a):
    if "--text-layer=fast" in a:
        return "fast"
    if "--text-layer=verified" in a:
        return "verified"
    if "--text-layer" in a:
        i = a.index("--text-layer")
        if i + 1 < len(a) and a[i + 1] == "fast":
            return "fast"
        return "verified"
    return None


def _tl_table_rows(lines, ord_name, a):
    plain = lambda: (lines, "\n".join(l["text"] for l in lines))
    if not table_rows_on(a) or len(lines) < 2: return plain()
    B = _LM["B"]; ls = [((l["box"][1] + l["box"][3]) / 2, 0.0, l["box"][3] - l["box"][1], l["box"][0], l["box"][2]) for l in lines]; texts = [l["text"] for l in lines]
    order, row, col = table_rows(B, ls, texts, True, stored=ord_name == "stored")
    if not row: return plain()
    tc = table_columns_on(a); return [{**lines[i], **row_keys(row, col, i, tc)} for i in order], rows_text(order, row, col, texts.__getitem__, tc)

def _tl_finish_page(prep, ok, K, net, lm, doc1, pg_idx, img, dev, half, a, chars=False, pdf=None, sm=None):
    tlf = _tl_mods()["tl_fast"]
    SCALE = tlf.SCALE

    def _fallback(reason):
        im_ = img
        if im_ is None and prep is not None:
            im_ = prep.get("page_img")
        if im_ is None:
            r_kw = {"may_draw_forms": True, "draw_annots": True} if (prep and prep.get("draw_forms")) else {}
            im_ = doc1[pg_idx].render(scale=SCALE, grayscale=True, **r_kw).to_numpy()
            im_ = np.ascontiguousarray(im_[..., 0] if im_.ndim == 3 else im_)
        if sm is not None:
            rec, note, wnote = read_image_strip(sm, im_, dev, a, chars=chars)
        else:
            rec, note, wnote = read_image_line(net, lm, im_, dev, half, a, chars=chars, pdf=pdf)
        rec["path"] = "ocr"
        rec["path_reason"] = reason
        return rec, f"{note} [ocr: {reason}]", wnote

    if prep is None:
        return _fallback("not_pdf")
    if prep["reject"] is not None:
        return _fallback(prep["reject"])

    if prep.get("fast"):
        if ok < K - 1:
            return _fallback(f"reader_check:{ok}/{K}")
        out_lines, ord_name = tlf.build_lines_fast(prep, _LM["B"])
        if not out_lines:
            return _fallback("empty_pdf_lines")
        pix_lines = []
        nt = prep.get("notext_for_leftover")
        if nt is not None:
            _, cand_boxes = tlf._find_leftover_regions_fast(nt)
            if cand_boxes:
                def _read_reg(im_crop):
                    if sm is not None:
                        prec, _, _ = read_image_strip(sm, im_crop, dev, ["--no-split-columns", "--no-table-rows"], chars=True)
                    else:
                        prec, _, _ = read_image_line(net, lm, im_crop, dev, half, ["--no-split-columns", "--no-table-rows", "--cjk", "off"], chars=True)
                    return prec.get("lines", [])
                pix_lines = tlf.ocr_leftover_regions_fast(prep, cand_boxes, _read_reg)
        out_lines, text = _tl_table_rows(out_lines, ord_name, a)
        if pix_lines:
            out_lines = out_lines + pix_lines; text = "\n".join([text] + [l["text"] for l in pix_lines])
            path = "text_layer+pixels"
        else:
            path = "text_layer"
        reason = f"fast;ink_ok;reader_{ok}/{K};order_{ord_name}"
        rec = {"text": text, "path": path, "path_reason": reason}
        if chars:
            rec["lines"] = out_lines
        return rec, f"{len(out_lines)} lines [{path}: {reason}]", ""

    max_miss = max(1, int(0.05 * K)) + len(prep.get("ocr_fixes") or [])
    if ok < K - max_miss:
        return _fallback(f"reader_check:{ok}/{K}")

    out_lines, ord_name = prep["pdf_lines"]
    if not out_lines:
        return _fallback("empty_pdf_lines")
    path = "text_layer"; out_lines, text = _tl_table_rows(out_lines, ord_name, a)
    lboxes = prep.get("leftover_boxes") or []
    if lboxes:
        lkind = prep.get("leftover_kind") or "raster_text"
        def _read_reg_v(im_crop):
            if sm is not None:
                prec, _, _ = read_image_strip(sm, im_crop, dev, ["--no-split-columns", "--no-table-rows"], chars=True)
            else:
                prec, _, _ = read_image_line(net, lm, im_crop, dev, half, ["--no-split-columns", "--no-table-rows", "--cjk", "off"], chars=True)
            return prec.get("lines", [])
        pix_lines = tlf.ocr_leftover_regions_fast(prep, lboxes, _read_reg_v)
        if pix_lines:
            out_lines = out_lines + pix_lines; text = "\n".join([text] + [l["text"] for l in pix_lines])
            path = "text_layer+pixels"
    fixes = prep.get("ocr_fixes") or []
    reason = (f"ink_ok;reader_{ok}/{K};amounts_{prep['amount_count']};"
              f"cells_{prep['cell_count']};order_{ord_name}"
              + (f";ocr_fix_{len(fixes)}" if fixes else ""))
    rec = {"text": text, "path": path, "path_reason": reason}
    if chars:
        rec["lines"] = out_lines
    return rec, f"{len(out_lines)} lines [{path}: {reason}]", ""

def read_page_textlayer(net, lm, doc1, doc2, pg_idx, img, dev, half, a, chars=False, pdf=None, sm=None):
    if doc1 is None or doc2 is None:
        return _tl_finish_page(None, 0, 12, net, lm, doc1, pg_idx, img, dev, half, a, chars=chars, pdf=pdf, sm=sm)
    tlf = _tl_mods()["tl_fast"]
    fast = _tl_mode(a) == "fast"
    prep = tlf.prepare_page_fast(doc1, doc2, pg_idx) if fast else tlf.prepare_page(doc1, doc2, pg_idx, _LM["B"], page_img=img)
    if prep["reject"] is not None:
        return _tl_finish_page(prep, 0, tlf.K_SAMPLE, net, lm, doc1, pg_idx, img, dev, half, a, chars=chars, pdf=pdf, sm=sm)
    read_fn = partial(_tl_read_bands_routed, sm=sm)
    check_fn = tlf.batch_reader_check_fast if fast else tlf.batch_reader_check
    (ok, K) = check_fn([prep], net, lm, dev, half, a, read_fn)[0]
    return _tl_finish_page(prep, ok, K, net, lm, doc1, pg_idx, img, dev, half, a, chars=chars, pdf=pdf, sm=sm)

def read_pages_textlayer_batch(pages, chunk_size=8):
    S = _S
    tlf = _tl_mods()["tl_fast"]
    sm = S.get("sm")
    fast = _tl_mode(S["a"]) == "fast"
    read_fn = partial(_tl_read_bands_routed, sm=sm)
    check_fn = tlf.batch_reader_check_fast if fast else tlf.batch_reader_check
    pages_list = list(pages)
    for c0 in range(0, len(pages_list), chunk_size):
        chunk = pages_list[c0:c0 + chunk_size]
        preps, prep_dts = [], []
        for i in chunk:
            t_p0 = time.perf_counter()
            preps.append(tlf.prepare_page_fast(S["doc"], S["doc2"], i) if fast else tlf.prepare_page(S["doc"], S["doc2"], i, _LM["B"]))
            prep_dts.append(time.perf_counter() - t_p0)
        cand_idx = [k for k, p in enumerate(preps) if p["reject"] is None]
        t_gpu0 = time.perf_counter()
        gpu_res = check_fn(
            [preps[k] for k in cand_idx], S["net"], S["lm"], S["dev"], S["half"], S["a"], read_fn
        ) if cand_idx else []
        t_gpu1 = time.perf_counter()
        gpu_share = (t_gpu1 - t_gpu0) / max(1, len(cand_idx)) if cand_idx else 0.0
        ok_map = {k: res for k, res in zip(cand_idx, gpu_res)}
        for k, i in enumerate(chunk):
            t_f0 = time.perf_counter()
            ok, K = ok_map.get(k, (0, tlf.K_SAMPLE))
            rec, n, note = _tl_finish_page(
                preps[k], ok, K, S["net"], S["lm"], S["doc"], i, None, S["dev"], S["half"], S["a"],
                chars=S["chars"], pdf=lambda i_=i: pdf_side(S["doc"], i_), sm=sm,
            )
            dt = prep_dts[k] + (gpu_share if k in ok_map else 0.0) + (time.perf_counter() - t_f0)
            js = json.dumps({"page": i + 1, **rec}) + "\n" if S["chars"] else None
            yield (i, 0.0, rec["text"], n, note, dt, js)


_S = {}
def setup_models(a, chars):
    not_included(a); reader = opt(a, "--reader", READER); line = reader == "line"; strip = reader == "strip"
    tl = (line or strip) and any(x == "--text-layer" or x.startswith("--text-layer=") for x in a) and "--layout" not in a and "--layout-text" not in a
    weights = cell_weights(a)
    dev = device(a); half = dev == "cuda"
    if "--threads" in a: torch.set_num_threads(int(opt(a, "--threads", 0))) if TORCH else _NT.__setitem__(0, int(opt(a, "--threads", 0)))
    cap = float(opt(a, "--gpu-mem-cap", 0)) if dev == "cuda" else 0.0
    if cap > 0: torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    ort = line and dev == "cpu" and opt(a, "--cpu-engine", "torch") in ("onnx", "openvino-int8")
    net = None if strip else _CellLoader(weights, dev, half, ort and os.path.exists(cell_onnx(weights)))
    if not (strip or line):
        net = net.get()
    lm = load_line(opt(a, "--line-weights", LINE_WEIGHTS), dev, half,
                   ort_threads=torch.get_num_threads() if ort else None,
                   ov_int8=bool(ort) and opt(a, "--cpu-engine", "torch") == "openvino-int8") if line else None
    sm = load_strip(opt(a, "--strip-finder", STRIP_FINDER), opt(a, "--strip-rec", STRIP_REC), dev,
                    use_onnx=(dev == "cpu" and opt(a, "--cpu-engine", "onnx") == "onnx"), runtime_only=True) if strip else None
    if "--pitch" in a: fastpipe.PITCH = 1.5
    letters = fastpipe.load_letters(os.path.join(os.path.dirname(os.path.abspath(__file__)), "letters.json")) if "--letters" in a or "--scan" in a else None; charnet2.TOP2 = letters is not None or "--fix" in a
    cmp = compile_on(a, dev) if line else set()
    if cmp: print(f"--compile ({','.join(sorted(cmp))}): compiled in {compile_warm(net, lm, half, cmp):.1f} s (pid {os.getpid()})", file=sys.stderr)
    _S.update(a=a, reader=reader, line=line, strip=strip, tl=tl, weights=weights, dev=dev, half=half, net=net, lm=lm, sm=sm, letters=letters, chars=chars, gpu_cap=cap)

def setup(a):
    setup_models(a, chars="--json" in a)
    _S["doc"] = pdfium.PdfDocument(a[0])
    _S["doc2"] = pdfium.PdfDocument(a[0]) if _S.get("tl") else None

def render(i):
    t = time.perf_counter(); img = _S["doc"][i].render(scale=2 * 115.2 / 72, grayscale=True).to_numpy(); return np.ascontiguousarray(img[..., 0] if img.ndim == 3 else img), time.perf_counter() - t

def read(i, img):
    if not _S.get("gpu_cap"): return _read(i, img)
    try: return _read(i, img)
    except torch.cuda.OutOfMemoryError: pass
    torch.cuda.empty_cache(); print(f"page {i + 1}: out of GPU memory under --gpu-mem-cap {_S['gpu_cap']:g}; reading it again", file=sys.stderr)
    try: return _read(i, img)
    except torch.cuda.OutOfMemoryError as e: raise RuntimeError(f"page {i + 1} does not fit in --gpu-mem-cap {_S['gpu_cap']:g} GiB; raise the cap or run without it") from e

def _read(i, img):
    S = _S; t = time.perf_counter()
    if S["tl"]:
        rec, n, note = read_page_textlayer(S["net"], S["lm"], S["doc"], S["doc2"], i, img, S["dev"], S["half"], S["a"], chars=S["chars"], pdf=lambda: pdf_side(S["doc"], i), sm=S.get("sm"))
    elif S["strip"]:
        rec, n, note = read_image_strip(S["sm"], img, S["dev"], S["a"], chars=S["chars"])
    elif S["line"]:
        rec, n, note = read_image_line(S["net"], S["lm"], img, S["dev"], S["half"], S["a"], chars=S["chars"], pdf=lambda: pdf_side(S["doc"], i))
    else:
        rec, n, note = read_image(S["net"], img, S["dev"], S["half"], S["a"], S["letters"], chars=S["chars"])
    return rec["text"], n, note, time.perf_counter() - t, json.dumps({"page": i + 1, **rec}) + "\n" if S["chars"] else None

def page(i):
    if _S.get("tl"):
        return (0.0, *read(i, None))
    img, tr = render(i); return (tr, *read(i, img))

def batch_inputs(a):
    import argparse
    import unicodedata
    from pathlib import Path

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--file-list", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--render-workers", type=int)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--page-timeout", type=float, default=PAGE_TIMEOUT)
    parser.add_argument("--startup-timeout", type=float, default=STARTUP_TIMEOUT)
    parser.add_argument("--pages")
    parser.add_argument("--json")
    batch, options = parser.parse_known_args(a)
    if batch.json is not None:
        parser.error("--file-list writes one JSONL per PDF in --output-dir; omit --json")
    if any(value.lower().endswith(".pdf") for value in options):
        parser.error("put PDF inputs in --file-list")
    if (batch.workers or 0) < 0 or (batch.render_workers or 0) < 0:
        parser.error("--workers and --render-workers are 0 or more")
    if batch.page_timeout <= 0 or batch.startup_timeout <= 0:
        parser.error("--page-timeout and --startup-timeout are seconds above 0")
    if batch.workers and batch.render_workers:
        parser.error("--workers (whole pages in model processes) and --render-workers (rendering only) do not combine")
    if batch.pages is not None:
        bounds = batch.pages.split("-")
        if not re.fullmatch(r"[1-9][0-9]*(?:-[1-9][0-9]*)?", batch.pages) or int(bounds[0]) > int(bounds[-1]):
            parser.error("--pages requires a positive page number or an ascending range")
        options.extend(["--pages", batch.pages])

    documents = []
    outputs = {}
    try:
        with batch.file_list.open(encoding="utf-8-sig") as manifest:
            for number, raw in enumerate(manifest, 1):
                name = raw.rstrip("\r\n")
                if not name.strip():
                    continue
                source = batch.file_list.parent / name
                if not source.is_file():
                    parser.error(f"{batch.file_list}:{number}: missing PDF file {source}")
                target = batch.output_dir / (source.stem + ".jsonl")
                key = unicodedata.normalize("NFC", target.name).casefold()
                if key in outputs:
                    parser.error(f"{source} and {outputs[key]} both map to {target.name}")
                outputs[key] = source
                documents.append((source, target))
        if not documents:
            parser.error(f"empty PDF list: {batch.file_list}")
        inputs = {src.resolve() for src, _ in documents} | {batch.file_list.resolve()}
        for _, target in documents:
            if target.resolve() in inputs or target.is_dir():
                parser.error(f"output conflicts with an input or directory: {target}")
        batch.output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    return [str(documents[0][0]), *options], documents, dict(workers=batch.workers, render_workers=batch.render_workers, fail_fast=batch.fail_fast, page_timeout=batch.page_timeout, startup_timeout=batch.startup_timeout)


def document_pages(a, n_doc):
    first, last = 1, n_doc
    if "--pages" in a:
        value = opt(a, "--pages", "").split("-")
        first, last = int(value[0]), int(value[-1])
    return range(first - 1, min(last, n_doc))


_PT = []

ON_PAGE = None

def show_page(out, i, tr, text, n, note, tt, js):
    if ON_PAGE is None: print(f"--- page {i + 1}: {n} | render {1000 * tr:.0f} ms, read {1000 * tt:.0f} ms{note} ---"); print(text)
    if out: out.write(js)
    if ON_PAGE is None: _PT.append(time.perf_counter())
    else: ON_PAGE()


PAGE_TIMEOUT = 300.0
STARTUP_TIMEOUT = 900.0

def _open(path):
    docs = _S.setdefault("docs", {}); two = bool(_S.get("tl")); st = os.stat(path); key = (path, st.st_ino, st.st_mtime_ns)
    if key not in docs:
        if len(docs) > 1:
            for d in docs.pop(next(iter(docs))): d.close()
        docs[key] = tuple(pdfium.PdfDocument(path) for _ in range(1 + two))
    _S["doc"] = docs[key][0]; _S["doc2"] = docs[key][1] if two else None

def render_task(path, i): _open(path); return render(i)
def page_task(path, i): _open(path); return page(i)
def worker_setup(a): setup_models(a, chars=True)

def _batch_worker(conn, a, init, task):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        if init is not None: init(a)
        conn.send(("ready", None))
    except BaseException as exc:
        conn.send(("dead", f"{type(exc).__name__}: {exc}")); return
    while True:
        try: job = conn.recv()
        except (EOFError, OSError): return
        try: msg = ("ok", task(*job))
        except Exception as exc: msg = ("err", f"{type(exc).__name__}: {exc}")
        conn.send(msg)

class BatchAbort(BaseException):
    pass

class BatchPool:
    def __init__(s, n, a, init, task, page_timeout, startup_timeout):
        import multiprocessing
        s.ctx = multiprocessing.get_context("spawn"); s.args = (a, init, task); s.pt, s.st = page_timeout, startup_timeout; s.ws = []; s.restarts = 0
        for _ in range(n): s.spawn()
    def spawn(s):
        pc, cc = s.ctx.Pipe(); p = s.ctx.Process(target=_batch_worker, args=(cc, *s.args), daemon=True); p.start(); cc.close()
        s.ws.append({"p": p, "c": pc, "job": None, "ready": False, "t": time.monotonic()})
    def drop(s, w):
        w["p"].kill(); w["p"].join(10); w["c"].close(); s.ws.remove(w); return w["p"].exitcode
    def close(s):
        for w in list(s.ws): s.drop(w)
    def idle(s): return [w for w in s.ws if w["ready"] and w["job"] is None]
    def send(s, w, job, path, i):
        w["job"] = job; w["t"] = time.monotonic()
        try: w["c"].send((path, i))
        except OSError: pass
    def events(s, timeout=None):
        from multiprocessing.connection import wait
        now = time.monotonic(); lim = [w["t"] + (s.pt if w["ready"] else s.st) - now for w in s.ws if w["job"] is not None or not w["ready"]]
        got = wait([w["c"] for w in s.ws], max(0.0, min(lim + ([timeout] if timeout is not None else []), default=1.0))); out = []; now = time.monotonic()
        for w in list(s.ws):
            if w["c"] in got:
                try: kind, val = w["c"].recv()
                except (EOFError, OSError): kind, val = "gone", None
                if kind == "ready": w["ready"] = True
                elif kind in ("ok", "err"): out.append(("ok" if kind == "ok" else "fail", w["job"], val)); w["job"] = None
                elif kind == "dead": raise BatchAbort(f"a worker process could not start: {val}")
                else:
                    job, ready, code = w["job"], w["ready"], s.drop(w)
                    if not ready: raise BatchAbort(f"a worker process died while starting (exit code {code})")
                    if job is not None: out.append(("fail", job, f"its worker process died (exit code {code})"))
                    s.spawn(); s.restarts += 1
            elif not w["ready"] and now - w["t"] > s.st: raise BatchAbort(f"a worker process did not start within {s.st:g} s (--startup-timeout)")
            elif w["job"] is not None and now - w["t"] > s.pt:
                out.append(("fail", w["job"], f"no result within {s.pt:g} s (--page-timeout); its worker process was stopped")); s.drop(w); s.spawn(); s.restarts += 1
        return out
    def start(s):
        while not all(w["ready"] for w in s.ws): s.events()

def _pdf_error(exc):
    return "cannot open as a PDF: " + str(exc).replace("PDFium: Success", "PDFium names no cause; the file may have no pages or a damaged page tree")

_TMP = set()

class BatchDoc:
    def __init__(s, source, target): s.source, s.target, s.out, s.n, s.err = source, target, None, 0, None
    def _tmp(s):
        import tempfile
        if s.out is None: s.out = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=s.target.parent, prefix=f".{s.target.stem}.", suffix=".jsonl.tmp", delete=False); _TMP.add(s.out.name)
        return s.out
    def write(s, i, r): show_page(s._tmp(), i, *r); s.n += 1
    def finish(s, rep):
        try:
            if s.err is None: s._tmp()
            if s.out is not None: s.out.close()
            if s.err is None: os.replace(s.out.name, s.target); s.out = None
        except OSError as exc: s.err = s.err or f"cannot write the output: {exc}"
        if s.out is not None:
            try: os.unlink(s.out.name)
            except OSError: pass
        _TMP.clear()
        if rep.get("on_finish"): rep["on_finish"](s)
        if s.err is None: rep["done"].add(s.target); rep["pages"] += s.n; print(f"{s.source}: wrote {s.n} pages to {s.target}", file=sys.stderr)
        else: rep["failed"][s.source] = s.err; print(f"{s.source}: FAILED: {s.err}", file=sys.stderr)

def read_batch_pool(a, documents, pool, rep, parent_reads, ahead, fail_fast, poll=None):
    import collections
    todo = iter(documents); queue = collections.deque(); more = [True]; end = object()
    def out_pages(): return sum(len(e["res"]) for e in queue) + sum(w["job"] is not None for w in pool.ws)
    def fail(e, i, why):
        if e["doc"].err is None: e["doc"].err = f"page {i + 1}: {why}"
        e["send"].clear(); e["res"].clear()
    while True:
        rep["in_flight"] = len(queue)
        if rep.get("tick"): rep["tick"]()
        while more[0] and len(queue) < ahead and sum(len(e["send"]) for e in queue) < ahead:
            nxt = next(todo, end)
            if nxt is end: more[0] = False; break
            if nxt is None: break
            e = {"doc": BatchDoc(*nxt), "pages": [], "send": collections.deque(), "res": {}, "w": 0, "pdf": None}; queue.append(e)
            try:
                d = pdfium.PdfDocument(str(nxt[0]))
                try: e["pages"] = list(document_pages(a, len(d))); e["send"].extend(e["pages"])
                finally: d.close()
            except Exception as exc: e["doc"].err = _pdf_error(exc)
        if not queue:
            if not more[0]: return
            pool.events(poll); continue
        for w in pool.idle():
            e = next((e for e in queue if e["send"]), None)
            if e is None or out_pages() >= ahead: break
            pool.send(w, (e, e["send"][0]), str(e["doc"].source), e["send"].popleft())
        e = queue[0]; moved = False
        while e["doc"].err is None and e["w"] < len(e["pages"]) and e["pages"][e["w"]] in e["res"]:
            i = e["pages"][e["w"]]; r = e["res"].pop(i); e["w"] += 1; moved = True
            try:
                if parent_reads:
                    if e["pdf"] is None: e["pdf"] = pdfium.PdfDocument(str(e["doc"].source))
                    _S["doc"] = e["pdf"]; r = (r[1], *read(i, r[0]))
                e["doc"].write(i, r)
            except Exception as exc: fail(e, i, f"{type(exc).__name__}: {exc}")
        if e["doc"].err is not None or e["w"] == len(e["pages"]):
            queue.popleft(); _S.pop("doc", None)
            if e["pdf"] is not None: e["pdf"].close()
            e["doc"].finish(rep)
            if e["doc"].err is not None and fail_fast: return
            continue
        if moved: continue
        for kind, (e, i), val in pool.events(poll):
            if kind == "fail": fail(e, i, val)
            elif e["doc"].err is None: e["res"][i] = val

def read_batch_serial(a, documents, rep, fail_fast):
    for source, target in documents:
        d = BatchDoc(source, target); doc = doc2 = None; where = None
        try:
            try: doc = pdfium.PdfDocument(str(source)); doc2 = pdfium.PdfDocument(str(source)) if _S.get("tl") else None
            except Exception as exc: raise ValueError(_pdf_error(exc)) from None
            _S["doc"] = doc; _S["doc2"] = doc2; pages = document_pages(a, len(doc))
            if _S.get("tl") and len(pages) > 1:
                where = f"pages from {pages[0] + 1} on"
                for r in read_pages_textlayer_batch(pages): d.write(r[0], r[1:]); where = f"after page {r[0] + 1}"
            else:
                for i in pages: where = f"page {i + 1}"; d.write(i, page(i))
        except Exception as exc: d.err = str(exc) if where is None else f"{where}: {type(exc).__name__}: {exc}"
        finally:
            _S.pop("doc", None); _S.pop("doc2", None)
            for x in (doc, doc2):
                if x is not None: x.close()
        d.finish(rep)
        if d.err is not None and fail_fast: return

def auto_workers(a, dev):
    if dev != "cuda" or opt(a, "--reader", READER) != "line" or "--layout" in a or "--layout-text" in a or any(x == "--text-layer" or x.startswith("--text-layer=") for x in a): return 0
    return min(WORKERS, os.cpu_count() or 1, int(torch.cuda.mem_get_info(0)[0] / 2 ** 30 // 5))

def read_batch(a, documents, workers=None, render_workers=None, fail_fast=False, page_timeout=PAGE_TIMEOUT, startup_timeout=STARTUP_TIMEOUT):
    import glob
    t0 = time.perf_counter(); dev = device(a); render_workers = render_workers or 0
    has_tl = any(x == "--text-layer" or x.startswith("--text-layer=") for x in a)
    if render_workers and has_tl:
        print("note: --text-layer does not render pages up front; --render-workers ignored, reading serially", file=sys.stderr); render_workers = 0; workers = workers or 0
    if workers is None: workers = 0 if render_workers else auto_workers(a, dev)
    if workers and has_tl: print("note: --text-layer with --workers: some pages can come out differently from the serial read (--workers 0)", file=sys.stderr)
    for _, target in documents:
        for p in glob.glob(os.path.join(glob.escape(str(target.parent)), f".{glob.escape(target.stem)}.*.jsonl.tmp")): os.unlink(p)
    rep = {"done": set(), "failed": {}, "pages": 0}; fatal = None; pool = None; t1 = t0
    try:
        if not workers: setup_models(a, chars=True)
        if workers or render_workers:
            n = workers or render_workers; pool = BatchPool(n, a, worker_setup if workers else None, page_task if workers else render_task, page_timeout, startup_timeout)
            pool.start(); t1 = time.perf_counter(); read_batch_pool(a, documents, pool, rep, not workers, 2 * n + 2, fail_fast)
        else:
            t1 = time.perf_counter(); read_batch_serial(a, documents, rep, fail_fast)
    except BatchAbort as exc: fatal = str(exc)
    finally:
        if pool is not None: pool.close()
        for p in _TMP:
            try: os.unlink(p)
            except OSError: pass
    batch_summary(len(documents), rep["pages"], t0, t1, dev, workers, render_workers)
    left = [(src, tgt) for src, tgt in documents if tgt not in rep["done"]]
    if not left: return
    began = bool(rep["done"] or rep["failed"])
    if began:
        for _, tgt in left: tgt.unlink(missing_ok=True)
    print(f"=== batch: {len(left)} of {len(documents)} documents have no output{' (stopped: ' + fatal + ')' if fatal else ''}; older output files of these were {'removed' if began else 'left as they were (no document was started)'}:", file=sys.stderr)
    for src, _ in left: print(f"  failed: {src}: {rep['failed'][src]}" if src in rep["failed"] else f"  not done: {src}", file=sys.stderr)
    first = next(iter(rep["failed"].items()), None)
    sys.exit(f"batch stopped: {fatal}" if fatal else f"{first[0]}: {first[1]}")


STOP_TIMEOUT = 60.0

def serve(a, root, workers=None, page_timeout=PAGE_TIMEOUT, startup_timeout=STARTUP_TIMEOUT, stop_timeout=STOP_TIMEOUT, poll=0.2, status_every=2.0):
    global ON_PAGE
    import collections, signal, spool
    t0 = time.time(); dev = device(a); workers = auto_workers(a, dev) if workers is None else workers
    sp = spool.Spool(root); stop = []; recent = collections.deque(); pool = None; fatal = None
    st = {"pid": os.getpid(), "state": "starting", "device": dev, "workers": workers, "started": t0, "startup_s": None, "documents_done": 0, "documents_failed": 0,
          "pages_done": 0, "requeued_at_start": sp.requeued}
    rep = {"done": set(), "failed": {}, "pages": 0, "in_flight": 0}; last = [0.0]
    def status(force=False):
        now = time.time()
        if not force and now - last[0] < status_every: return
        while recent and recent[0] < now - 60: recent.popleft()
        last[0] = now; sp.status({**st, "in_flight_documents": rep["in_flight"], "queue_length": sp.queue_length(), "pages_per_s_last_minute": round(len(recent) / 60, 3),
                                  "worker_restarts": pool.restarts if pool else 0, "updated": now})
    def on_page(): recent.append(time.time()); st["pages_done"] += 1; status()
    def on_finish(d):
        sp.finish(d.source, d.err); st["documents_failed" if d.err else "documents_done"] += 1; rep["done"].clear(); rep["failed"].clear(); status(True)
    def on_signal(sig, frame):
        if stop: raise BatchAbort("stopped at once by a second signal")
        stop.append(sig); st["state"] = "stopping"; signal.setitimer(signal.ITIMER_REAL, stop_timeout)
        print(f"--serve: signal {sig}: finishing the documents held (at most {stop_timeout:g} s)", file=sys.stderr)
    def on_alarm(sig, frame): raise BatchAbort(f"documents held were not finished within {stop_timeout:g} s of the stop signal (--stop-timeout)")
    def feed():
        while not stop:
            p = sp.claim(); yield (p, sp.out / (p.stem + ".jsonl")) if p is not None else None
    rep.update(on_finish=on_finish, tick=status); ON_PAGE = on_page
    old = {s_: signal.signal(s_, h) for s_, h in ((signal.SIGTERM, on_signal), (signal.SIGINT, on_signal), (signal.SIGALRM, on_alarm))}
    try:
        status(True)
        if workers:
            pool = BatchPool(workers, a, worker_setup, page_task, page_timeout, startup_timeout); pool.start()
        else: setup_models(a, chars=True)
        st.update(state="stopping" if stop else "running", startup_s=round(time.time() - t0, 2)); status(True)
        print(f"--serve: watching {sp.root / 'in'} on {dev} ({f'{workers} model workers' if workers else 'serial'}), start-up {st['startup_s']} s, {sp.requeued} documents of a dead daemon put back", file=sys.stderr)
        if workers: read_batch_pool(a, feed(), pool, rep, False, 2 * workers + 2, False, poll=poll)
        else:
            for doc in feed():
                rep["in_flight"] = int(doc is not None); status()
                if doc is None: time.sleep(poll)
                else: read_batch_serial(a, [doc], rep, False)
    except BatchAbort as exc: fatal = str(exc); print(f"--serve: {fatal}", file=sys.stderr)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for s_, h in old.items(): signal.signal(s_, h)
        if pool is not None: pool.close()
        for p in _TMP:
            try: os.unlink(p)
            except OSError: pass
        _TMP.clear(); ON_PAGE = None; rep["in_flight"] = 0; st["state"] = "stopped"; sp.release(); status(True)
    print(f"--serve: stopped; {st['documents_done']} documents read, {st['documents_failed']} failed, {st['pages_done']} pages", file=sys.stderr)
    if fatal and not stop: sys.exit(f"--serve stopped: {fatal}")


def serve_inputs(a):
    import argparse
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--serve", required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--page-timeout", type=float, default=PAGE_TIMEOUT)
    parser.add_argument("--startup-timeout", type=float, default=STARTUP_TIMEOUT)
    parser.add_argument("--stop-timeout", type=float, default=STOP_TIMEOUT)
    o, options = parser.parse_known_args(a)
    if any(v.lower().endswith(".pdf") for v in options) or any(x in options for x in ("--json", "--file-list", "--output-dir", "--render-workers")):
        parser.error("--serve reads the PDFs put into <spool-dir>/in/ (read_pdf.py --submit <spool-dir> file.pdf); it takes no PDF, --json, --file-list or --render-workers")
    if (o.workers or 0) < 0 or min(o.page_timeout, o.startup_timeout, o.stop_timeout) <= 0: parser.error("--workers is 0 or more; the timeouts are seconds above 0")
    return [o.serve, *options], dict(root=o.serve, workers=o.workers, page_timeout=o.page_timeout, startup_timeout=o.startup_timeout, stop_timeout=o.stop_timeout)


def batch_summary(n_docs, n, t0, t1, dev, workers, render_workers):
    t2 = time.perf_counter(); how = f"{workers} model workers" if workers else f"{render_workers} render workers" if render_workers else "serial"
    q = len(_PT) // 4; steady = f", last three quarters {(len(_PT) - q) / max(t2 - _PT[q - 1], 1e-9):.2f} pages/s" if q else ""
    print(f"=== batch: {n} pages of {n_docs} documents in {t2 - t0:.2f} s on {dev} ({how}): start-up {t1 - t0:.2f} s, pages {t2 - t1:.2f} s, {n / max(t2 - t1, 1e-9):.2f} pages/s{steady}", file=sys.stderr)


def main():
    a = sys.argv[1:]
    documents = None; serve_opts = None
    if any(arg.partition("=")[0] == "--serve" for arg in a): a, serve_opts = serve_inputs(a)
    elif any(arg.partition("=")[0] in ("--file-list", "--output-dir") for arg in a):
        a, documents, b_opts = batch_inputs(a)
    if serve_opts is not None and SERVE_COMPILE and "--no-compile" not in a and "--compile" not in a: a = [*a, "--compile"]
    a = not_included(a); reader = opt(a, "--reader", READER); line = reader == "line"
    if reader not in ("cell", "line", "strip"): sys.exit("--reader is line (the default), strip, or cell")
    if need_torch(a): sys.exit(need_torch(a))
    if opt(a, "--line-scale", LINE_SCALE) not in ("self", "cell"): sys.exit("--line-scale is self (the default) or cell")
    if opt(a, "--cpu-engine", "torch") not in ("torch", "onnx", "openvino-int8"): sys.exit("--cpu-engine is torch, onnx or openvino-int8")
    if opt(a, "--cjk", CJK) not in ("auto", "off"): sys.exit("--cjk is auto (the default) or off")
    if opt(a, "--cell-fallback", CELL_FALLBACK) not in ("auto", "off"): sys.exit("--cell-fallback is auto (the default) or off")
    if line and any(x in a for x in LINE_OFF): sys.exit(f"--reader line does not take {' '.join(x for x in LINE_OFF if x in a)}")
    if reader == "strip" and ("--layout" in a or "--layout-text" in a): print("note: --reader strip has no layout step: --layout and --layout-text are ignored", file=sys.stderr)
    dev = device(a); eng = cpu_engine(a, dev, line)
    if eng: a = [x for j, x in enumerate(a) if x != "--cpu-engine" and not (j and a[j - 1] == "--cpu-engine")] + ["--cpu-engine", eng]
    if serve_opts is not None:
        return serve(a, **serve_opts)
    if documents is not None:
        return read_batch(a, documents, **b_opts)
    pages = document_pages(a, len(pdfium.PdfDocument(a[0])))
    workers = int(opt(a, "--workers", auto_workers(a, dev) if len(pages) > 1 else 0))
    out = open(a[a.index("--json") + 1], "w") if "--json" in a else None
    t0 = time.perf_counter()
    if not workers:
        setup(a); t0 = time.perf_counter()
        if _S.get("tl") and len(pages) > 1:
            for r in read_pages_textlayer_batch(pages): show_page(out, *r)
        else:
            for i in pages: show_page(out, i, *page(i))
    else:
        import collections, itertools, multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=setup, initargs=(a,)) as ex:
            todo, pend = iter(pages), collections.deque()
            for i in itertools.islice(todo, 2 * workers + 2): pend.append((i, ex.submit(page, i)))
            while pend:
                i, f = pend.popleft(); show_page(out, i, *f.result())
                for j in itertools.islice(todo, 1): pend.append((j, ex.submit(page, j)))
    if "doc" in _S: _S["doc"].close()
    total = time.perf_counter() - t0
    if reader == "strip":
        s_eng = ("onnx" if (_S.get("sm") or {}).get("ort") is not None else "torch") if dev == "cpu" else None
        print(f"=== {len(pages)} pages in {total:.1f} s on {dev} with strip reader {opt(a, '--strip-finder', STRIP_FINDER)} + {opt(a, '--strip-rec', STRIP_REC)}, lines with conf < {opt(a, '--line-min-conf', LINE_MIN_CONF)} dropped" + (f", CPU engine {s_eng}, {opt(a, '--threads', threads() or 'default')} threads" if s_eng else ""), file=sys.stderr)
    else:
        print(f"=== {len(pages)} pages in {total:.1f} s on {dev} with {_S.get('weights', 'worker processes')}" + (f" + line reader {opt(a, '--line-weights', LINE_WEIGHTS)}, lines with conf < {opt(a, '--line-min-conf', LINE_MIN_CONF)} dropped" if line else "") + (f", CPU engine {eng}, {opt(a, '--threads', threads() or 'default')} threads" if eng else ""), file=sys.stderr)

if __name__ == "__main__":
    try: main()
    except NeedTorch as e: sys.exit(str(e))
