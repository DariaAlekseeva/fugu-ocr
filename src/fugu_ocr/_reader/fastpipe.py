import math as _math, collections
import numpy as np
try: import torch, torch.nn.functional as F
except ImportError: from notorch import torch, F
from charnet import STRIDE, VOCAB

DPI = 115.2; TILE = 128; CORE = 2 * TILE; MARGIN = 32; SIDE = CORE + 2 * MARGIN
SMALL = 8.5; THR = 0.3

def render(pdf, page_index, _docs={}):
    import pypdfium2 as pdfium
    d = _docs.get(pdf) or _docs.setdefault(pdf, pdfium.PdfDocument(pdf))
    return _gray(d[page_index])

def _gray(page):
    a = page.render(scale=2 * DPI / 72, grayscale=True).to_numpy()
    return np.ascontiguousarray(a[..., 0] if a.ndim == 3 else a)

def _cands(logits, reg, thr=THR):
    conf, k = logits.float().softmax(1)[:, 1:].max(1); b, ys, xs = torch.nonzero(conf > thr, as_tuple=True)
    return torch.cat([b[:, None].float(), (k[b, ys, xs] + 1)[:, None].float(), conf[b, ys, xs][:, None], xs[:, None].float(), ys[:, None].float(), reg[b, :, ys, xs].float()], 1), conf, reg

@torch.inference_mode()
def read_batch(net, imgs, tile_batch=32, second=True):
    dev = next(net.parameters()).device; half = next(net.parameters()).dtype == torch.float16
    H2, W2 = imgs[0].shape; ph, pw = (-H2) % 16, (-W2) % 16
    x2 = torch.from_numpy(np.stack(imgs)).to(dev)[:, None]; x2 = (x2.half() if half else x2.float()).div_(255)
    x2 = F.pad(x2, (0, pw, 0, ph), value=1.0).contiguous(memory_format=torch.channels_last)
    x1 = F.avg_pool2d(x2, 2); logits, reg = net(x1); rows, conf, reg = _cands(logits, reg)
    out = [[rows[rows[:, 0] == i, 1:].cpu().numpy(), [], []] for i in range(len(imgs))]
    if not second: return out
    hpred = torch.exp(reg[:, 3].float()) * 16; peak = conf == F.max_pool2d(conf[:, None], 3, 1, 1)[:, 0]
    flag = (peak & (conf > THR) & ((hpred < SMALL) | (conf < 0.6))).float()[:, None]
    cnt = F.avg_pool2d(flag, TILE // STRIDE, ceil_mode=True, count_include_pad=False) * (TILE // STRIDE) ** 2
    b, ty, tx = torch.nonzero(cnt[:, 0] >= 1.5, as_tuple=True)
    if len(b):
        xp = F.pad(x2, (MARGIN, MARGIN + CORE, MARGIN, MARGIN + CORE), value=1.0)
        tiles = torch.stack([xp[i, :, y * CORE:y * CORE + SIDE, x * CORE:x * CORE + SIDE] for i, y, x in zip(b.tolist(), ty.tolist(), tx.tolist())]).contiguous(memory_format=torch.channels_last)
        for s in range(0, len(tiles), tile_batch):
            lg, rg = net(tiles[s:s + tile_batch]); r2, _, _ = _cands(lg, rg); r2 = r2.cpu().numpy()
            for n in range(min(tile_batch, len(tiles) - s)):
                i, y, x = int(b[s + n]), int(ty[s + n]), int(tx[s + n]); out[i][1].append((x, y)); out[i][2].append(r2[r2[:, 0] == n, 1:])
    return out

def _boxes(r, scale=1.0, ox=0.0, oy=0.0):
    cx = (r[:, 2] + r[:, 4]) * STRIDE / scale + ox; cy = (r[:, 3] + r[:, 5]) * STRIDE / scale + oy; w = np.exp(r[:, 6]) * 8 / scale; h = np.exp(r[:, 7]) * 16 / scale
    return np.stack([r[:, 0], r[:, 1], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1).astype(np.float32)

def assemble(first, tiles, second):
    d1 = _boxes(first); keep = np.ones(len(d1), bool); parts = []
    if tiles:
        cx = (d1[:, 2] + d1[:, 4]) / 2; cy = (d1[:, 3] + d1[:, 5]) / 2; h1 = d1[:, 5] - d1[:, 3]
        flagged = np.zeros((int(cy.max() // TILE) + 2 if len(d1) else 1, int(cx.max() // TILE) + 2 if len(d1) else 1), bool)
        for (tx, ty), r in zip(tiles, second):
            if ty < flagged.shape[0] and tx < flagged.shape[1]: flagged[ty, tx] = True
            d = _boxes(r, 2.0, tx * TILE - MARGIN / 2, ty * TILE - MARGIN / 2); c2x = (d[:, 2] + d[:, 4]) / 2; c2y = (d[:, 3] + d[:, 5]) / 2
            parts.append(d[(c2x >= tx * TILE) & (c2x < (tx + 1) * TILE) & (c2y >= ty * TILE) & (c2y < (ty + 1) * TILE) & (d[:, 5] - d[:, 3] < 11)])
        if len(d1): keep &= ~(flagged[(cy // TILE).astype(int), (cx // TILE).astype(int)] & ((h1 < 9) | (d1[:, 1] < 0.6)))
    a = np.concatenate([d1[keep]] + parts) if parts else d1
    return dedupe_fast(a[np.argsort(-a[:, 1], kind="stable")])

def _cached_kernel(fn):
    from functools import lru_cache, wraps

    @lru_cache(maxsize=1)
    def implementation():
        try:
            from numba import njit
        except Exception:
            return fn
        return njit(cache=True)(fn)

    @wraps(fn)
    def call(*args):
        return implementation()(*args)
    return call


@_cached_kernel
def _dedupe_keep(a, floor, thin, merge):
    n = len(a); keep = np.zeros(n, np.bool_)
    if n == 0: return keep
    cx = (a[:, 2] + a[:, 4]) / 2; cy = (a[:, 3] + a[:, 5]) / 2
    gw = int(cx.max() // 16) + 3; gh = int(cy.max() // 16) + 3; K = 12
    grid = np.full((gh, gw, K), -1, np.int32); cnt = np.zeros((gh, gw), np.int32)
    for i in range(n):
        gx = int(max(cx[i], 0) // 16) + 1; gy = int(max(cy[i], 0) // 16) + 1; dup = False
        for ay in range(-1, 2):
            for ax in range(-1, 2):
                for s in range(cnt[gy + ay, gx + ax]):
                    j = grid[gy + ay, gx + ax, s]
                    if abs(cx[i] - cx[j]) < max(0.5 * (a[j, 4] - a[j, 2]), min(floor, thin * max(a[i, 4] - a[i, 2], a[j, 4] - a[j, 2]))) and abs(cy[i] - cy[j]) < 0.5 * (a[j, 5] - a[j, 3]):
                        dup = True
                        if merge and a.shape[1] > 6 and a[i, 6] > a[j, 6]: a[j, 6] = a[i, 6]
        if not dup:
            keep[i] = True
            if cnt[gy, gx] < K: grid[gy, gx, cnt[gy, gx]] = i; cnt[gy, gx] += 1
    return keep

FLOOR = float(__import__('os').environ.get('DEDUPE_FLOOR', '2.0'))
THIN = float(__import__('os').environ.get('DEDUPE_THIN', '0.6'))
WEND_MERGE = __import__('os').environ.get('WEND_MERGE', '0') == '1'
def dedupe_fast(a): return a[_dedupe_keep(a, FLOOR, THIN, WEND_MERGE)]

@_cached_kernel
def _chain(x0, y0, x1, y1):
    n = len(x0); parent = np.arange(n); h = y1 - y0; cy = (y0 + y1) / 2
    gh = int(cy.max() // 24) + 3; K = 6; last = np.full((gh, K), -1, np.int32); pos = np.zeros(gh, np.int32)
    for i in range(n):
        gy = int(max(cy[i], 0) // 24) + 1; best = -1; bg = 1e9
        for ay in range(-1, 2):
            for s in range(K):
                j = last[gy + ay, s]
                if j < 0: continue
                ov = min(y1[i], y1[j]) - max(y0[i], y0[j]); gap = x0[i] - x1[j]
                if ov >= 0.5 * min(h[i], h[j]) and gap > -0.6 * h[j] and gap < 2.5 * max(h[i], h[j]) and gap < bg: best = j; bg = gap
        if best >= 0: parent[i] = best
        last[gy, pos[gy] % K] = i; pos[gy] += 1
    for i in range(n):
        r = i
        while parent[r] != r: r = parent[r]
        parent[i] = r
    return parent

CHARS = np.array(["�"] + VOCAB + ["�"])

WEND_HI, WEND_LO = 0.5, 0.2
WEND = float(__import__('os').environ.get('WORD_ENDS', '1'))
GLUE = float(__import__('os').environ.get('NUMBER_GLUE', '0.22'))
PITCH = float(__import__('os').environ.get('FIXED_PITCH', '0'))
PITCH_ADD = float(__import__('os').environ.get('FIXED_PITCH_ADD', '0'))
PITCH_SPREAD, PITCH_MIN, PITCH_SLOPE = 0.06, 6, 0.2
def _pitch(cx, w, cs):
    al = np.char.isalpha(cs); pair = al[1:] & al[:-1]; cd = np.diff(cx)
    if pair.sum() < PITCH_MIN: return 0.0
    m = float(np.median(cd[pair])); pair &= cd < 1.4 * m
    if pair.sum() < PITCH_MIN: return 0.0
    v = cd[pair]; m = float(np.median(v)); ws = ((w[1:] + w[:-1]) / 2)[pair]
    if m <= 0 or np.median(np.abs(v - m)) >= PITCH_SPREAD * m or ws.std() < 0.05 * m: return 0.0
    if np.cov(ws, v)[0, 1] / ws.var(ddof=1) >= PITCH_SLOPE: return 0.0
    c = np.diff(cx) / m
    return 0.0 if ((c >= 1.3) & (c < 1.7)).any() else m

TWIN = dict(zip("ιςναρτυχγηεκο", "isvaptuxyneko"))
TWINS = float(__import__('os').environ.get('GREEK_TWINS', '1'))
_TW = __import__('re').compile("[A-Za-z\u00c0-\u017f" + "".join(TWIN) + "]{3,}")
def twin_fix(text):
    def one(m):
        w = m.group(0); g = [c for c in w if c in TWIN]
        if len(g) != 1 or len(w) - 1 < 2: return w
        i = w.index(g[0]); near = w[max(i - 1, 0):i] + w[i + 1:i + 2]
        return w if any(c.isupper() for c in near) else w.replace(g[0], TWIN[g[0]])
    return _TW.sub(one, text)

SAME = dict(zip("АВЕМНОРСТХаеорсухЁёГП", "ABEMHOPCTXaeopcyxËëΓΠ"))
SAME_I = dict(zip("ІіЇї", "IiÏï"))
_BACK = {l: c for c, l in SAME.items()}; _BACK_I = {**_BACK, **{l: c for c, l in SAME_I.items()}}
SCRIPT = float(__import__('os').environ.get('SCRIPT_FIX', '1'))
_SW = __import__('re').compile(r"[^\W\d_]+")
_ALNUM_W = __import__('re').compile(r"[^\W_]+", __import__('re').UNICODE)
_LOOKALIKE_CYR = {"\u041a": "K", "\u0433": "r", "\u0417": "3", "\u0437": "3"}
_ROMAN = __import__('re').compile(r"^(?=[IVXLCDM]*[IVX])M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
def _is_latin_or_digit(ch):
    if "0" <= ch <= "9": return True
    return ch.isalpha() and __import__('unicodedata').name(ch, "").startswith("LATIN")
def _votes(t, back=_BACK):
    c = l = 0
    for ch in t:
        if "\u0400" <= ch <= "\u052f": c += 1
        elif ch.isalpha() and ch not in back: l += 1
    return c, l
def _writes_i(text):
    n = k = 0
    for w in _SW.findall(text):
        c, l = _votes(w, _BACK_I)
        if c and not l: n += 1; k += 0 < _votes(w)[1] < c
    return k >= 2 and 20 * k >= n
def script_fix(text):
    pc, pl = _votes(text)
    if not pc: return text
    back = _BACK_I if _writes_i(text) else _BACK
    if back is not _BACK: pc, pl = _votes(text, back)
    page_cyr = pc >= 20 and pc > pl; out = []
    for line in text.split("\n"):
        lc, ll = _votes(line, back)
        if not page_cyr and lc >= 1:
            def _is_lookalike_word(w):
                if len(w) < 2: return False
                cpos = [i for i, ch in enumerate(w) if "\u0400" <= ch <= "\u052f"]
                return len(cpos) == 1 and w[cpos[0]] in _LOOKALIKE_CYR and all(_is_latin_or_digit(c) for j, c in enumerate(w) if j != cpos[0])
            n_cand = sum(1 for m in _ALNUM_W.finditer(line) if _is_lookalike_word(m.group(0)))
            if n_cand >= 1 and lc == n_cand:
                def _fix_lookalike(m):
                    w = m.group(0)
                    if not _is_lookalike_word(w): return w
                    i = next(j for j, ch in enumerate(w) if "\u0400" <= ch <= "\u052f")
                    return w[:i] + _LOOKALIKE_CYR[w[i]] + w[i + 1:]
                line = _ALNUM_W.sub(_fix_lookalike, line)
                lc, ll = _votes(line, back)
        line_cyr = (lc > ll) if lc + ll >= 2 else None
        def one(m):
            w = m.group(0)
            if not any(ch in _BACK_I for ch in w): return w
            wc, wl = _votes(w, back); b = back
            if back is _BACK and wc > wl and not _votes(w, _BACK_I)[1]: b = _BACK_I
            elif not any(ch in back for ch in w): return w
            if wc or wl: cyr = wc > wl if wc != wl else (line_cyr if line_cyr is not None else page_cyr)
            elif _ROMAN.match(w) and (w != "I" or back is _BACK): cyr = False
            else: cyr = line_cyr if line_cyr is not None else page_cyr
            return "".join(b.get(ch, ch) for ch in w) if cyr else w
        out.append(_SW.sub(one, line))
    return "\n".join(out)

def to_text_fast(d, space=0.14, cell_gap=None, words_out=None, order_out=None, seg_fn=None, keep_fn=None):
    if not len(d): return ""
    order = np.argsort(d[:, 2], kind="stable"); d = d[order]; x0, y0, x1, y1 = (np.ascontiguousarray(d[:, i]).astype(np.float64) for i in (2, 3, 4, 5))
    root = _chain(x0, y0, x1, y1); h = y1 - y0; cy = (y0 + y1) / 2; ch = CHARS[d[:, 0].astype(int)]; we = d[:, 6] if d.shape[1] > 6 and WEND > 0 and (d[:, 6] >= 0).any() else None
    segs = {}
    for i, r in enumerate(root.tolist()): segs.setdefault(r, []).append(i)
    items = sorted(((float(np.median(cy[ids])), float(x0[ids[0]]), float(np.median(h[ids])), ids) for ids in segs.values()))
    rows = []
    for c, xs, hh, ids in items:
        for r in reversed(rows[-8:]):
            if abs(c - r[0]) < 0.35 * min(hh, r[1]): r[2].append((xs, ids)); break
        else: rows.append([c, hh, [(xs, ids)]])
    out = []
    for _, _, parts in rows:
        line = []
        for _, ids in sorted(parts):
            if seg_fn is not None: line.append(seg_fn(order[np.array(ids)])); continue
            if keep_fn is not None:
                ids = np.array(ids); ids = ids[np.asarray(keep_fn(order[ids]), bool)]
                if not len(ids): continue
            ids = np.array(ids); gn = (x0[ids[1:]] - x1[ids[:-1]]) / np.maximum(h[ids[1:]], h[ids[:-1]]); gap = gn > space; t = [ch[ids[0]]]
            if we is not None: gap = ((we[ids[:-1]] > WEND_HI) & (gn > 0.02)) | ((we[ids[:-1]] > WEND_LO) & gap) | (gn > 0.6)
            if PITCH > 0 or PITCH_ADD > 0:
                cx = (x0[ids] + x1[ids]) / 2; p = _pitch(cx, x1[ids] - x0[ids], ch[ids])
                if p:
                    c = np.diff(cx) / p
                    if PITCH > 0: gap &= c >= PITCH
                    if PITCH_ADD > 0: gap |= c >= PITCH_ADD
            if GLUE > 0:
                cs = ch[ids]
                for k in range(1, len(ids) - 1):
                    if cs[k] in ",." and cs[k - 1].isdigit() and cs[k + 1].isdigit() and 0.07 < gn[k - 1] < GLUE and gn[k] < GLUE: gap[k - 1] = gap[k] = False
            wide = (x0[ids[1:]] - x1[ids[:-1]] > cell_gap * np.maximum(h[ids[1:]], h[ids[:-1]])).tolist() if cell_gap else [False] * len(gap)
            if order_out is not None: order_out.extend(zip(order[ids].tolist(), [2] + [1 if g else 0 for g in gap.tolist()]))
            if words_out is not None: words_out.extend(order[w] for w in np.split(ids, np.nonzero(gap)[0] + 1))
            for g, w, c in zip(gap.tolist(), wide, ch[ids[1:]].tolist()): t.append(("\t" if w else " ") + c if g else c)
            line.append("".join(t))
        out.append(("\t" if cell_gap else " ").join(line))
    text = twin_fix("\n".join(out)) if TWINS else "\n".join(out)
    return script_fix(text) if SCRIPT else text


def drop_unsure_near_unreadable(d, other, conf=0.7, reach=1.6):
    o = d[d[:, 0] == other]
    if not len(o) or not len(d): return d
    h = d[:, 5] - d[:, 3]; cx = (d[:, 2] + d[:, 4]) / 2; cy = (d[:, 3] + d[:, 5]) / 2; ocx = (o[:, 2] + o[:, 4]) / 2; ocy = (o[:, 3] + o[:, 5]) / 2
    weak = np.nonzero((d[:, 0] != other) & (d[:, 1] < conf))[0]; keep = np.ones(len(d), bool)
    for i in weak:
        if ((np.abs(ocx - cx[i]) < reach * h[i]) & (np.abs(ocy - cy[i]) < 0.6 * h[i])).any(): keep[i] = False
    return d[keep]


def _sharpness(ys, xs, w, angles):
    out = []
    for t in np.radians(angles):
        y = ys * np.cos(t) - xs * np.sin(t); y -= y.min(); i = y.astype(np.int64); f = y - i
        p = np.bincount(i, w * (1 - f), i.max() + 2) + np.bincount(i + 1, w * f, i.max() + 2); out.append(float(np.square(np.diff(p)).sum()))
    return np.array(out)

def _ink(a, side):
    from PIL import Image
    f = side / max(a.shape); im = Image.fromarray(a).resize((max(1, round(a.shape[1] * f)), max(1, round(a.shape[0] * f))), Image.BOX)
    ink = 1 - np.asarray(im, np.float32) / 255; ys, xs = np.nonzero(ink > 0.1)
    return ys.astype(np.float64), xs.astype(np.float64), ink[ys, xs].astype(np.float64)

def skew_angle(a, reach=10.0, least=0.3):
    ys, xs, w = _ink(a, 150)
    if len(w) < 50: return 0.0
    coarse = np.arange(-reach, reach + 1e-6, 2.0); s = _sharpness(ys, xs, w, coarse); top = coarse[np.argsort(-s)[:2]]
    ys, xs, w = _ink(a, 800)
    mid = np.unique(np.round(np.concatenate([c + np.arange(-1.0, 1.01, 0.5) for c in (*top, 0.0)]), 2)); best = mid[np.argmax(_sharpness(ys, xs, w, mid))]
    fine = best + np.arange(-0.4, 0.41, 0.1); best = float(fine[np.argmax(_sharpness(ys, xs, w, fine))])
    return round(best, 2) if abs(best) >= least else 0.0

def rotate_page(a, angle):
    from PIL import Image
    return np.asarray(Image.fromarray(a).rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255))

def unrotate_boxes(d, angle, shape, shape_rot, k=0.5):
    if not len(d) or not angle: return d
    d = d.copy(); t = np.radians(angle); c, s = np.cos(t), np.sin(t)
    cx = (d[:, 2] + d[:, 4]) / 2 / k - shape_rot[1] / 2; cy = (d[:, 3] + d[:, 5]) / 2 / k - shape_rot[0] / 2
    ox = (c * cx - s * cy + shape[1] / 2) * k; oy = (s * cx + c * cy + shape[0] / 2) * k; hw = (d[:, 4] - d[:, 2]) / 2; hh = (d[:, 5] - d[:, 3]) / 2
    d[:, 2], d[:, 4], d[:, 3], d[:, 5] = ox - hw, ox + hw, oy - hh, oy + hh
    return d


def drop_junk(d, conf=0.6, most=2, symbols=False):
    if not len(d): return d
    order = np.argsort(d[:, 2], kind="stable"); e = d[order]
    root = _chain(*(np.ascontiguousarray(e[:, i]).astype(np.float64) for i in (2, 3, 4, 5)))
    ch = CHARS[e[:, 0].astype(int)]; an = np.char.isalnum(ch) | (ch == "�"); n = len(e)
    cnt = np.bincount(root, an, n); sure = np.bincount(root, an & (e[:, 1] >= conf), n)
    bad = ((cnt == 0) & symbols) | ((cnt > 0) & (cnt <= most) & (sure == 0)); keep = np.zeros(len(d), bool); keep[order] = ~bad[root]
    return d[keep]


def load_words(path):
    out = {}
    for l in open(path):
        w, c = l.split(); out[w] = int(c)
    return out

FIX_EDITS = __import__('os').environ.get('FIX_EDITS', '')
EDIT_ROOM, EDIT_CONF, EDIT_MARGIN, EDIT_FREQ = 0.08, 0.9, 2.0, 1e6

def fix_words(d, freq, max_conf=0.9, min_len=4, edits=None, rows_out=None, log=None):
    edits = FIX_EDITS if edits is None else edits
    if d.shape[1] < 9 or not len(d):
        if rows_out is not None: rows_out.extend(range(len(d)))
        return d, np.zeros(0, int)
    import itertools
    words = []; to_text_fast(d, words_out=words); d = d.copy(); ch = CHARS[d[:, 0].astype(int)]; ch2 = CHARS[d[:, 7].astype(int)]; changed = []; plan = []
    for idx in words:
        letters = [k for k, c in enumerate(ch[idx]) if c.isalpha() and ord(c) < 128]
        if len(letters) < min_len - (1 if edits else 0) or any(c.isdigit() for c in ch[idx]): continue
        lo, hi = letters[0], letters[-1]
        if hi - lo + 1 != len(letters): continue
        core = idx[lo:hi + 1]; w = "".join(ch[core]); low = w.lower()
        if low in freq or (w.isupper() and len(w) <= 4): continue
        best = None
        if len(core) >= min_len:
            weak = [k for k in range(len(core)) if d[core[k], 1] < max_conf and ch2[core[k]].isalpha() and ord(ch2[core[k]]) < 128][:4]
            for n in range(1, min(len(weak), 3) + 1):
                for pos in itertools.combinations(weak, n):
                    v = list(low)
                    for k in pos: v[k] = ch2[core[k]].lower()
                    v = "".join(v)
                    if v in freq and (best is None or freq[v] > best[0]): best = (freq[v], pos)
                if best: break
        if best:
            for k in best[1]:
                j = core[k]; up = ch[j].isupper(); new = ch2[j].upper() if up else ch2[j].lower(); cls = np.nonzero(CHARS == new)[0]
                d[j, 0], d[j, 7] = (cls[0] if len(cls) else d[j, 7]), d[j, 0]; d[j, 1], d[j, 8] = d[j, 8], d[j, 1]; changed.append(j)
            if log is not None: plan.append(("swap", w, "".join(CHARS[d[core, 0].astype(int)]), idx, None))
            continue
        if not edits: continue
        cand = {}
        h = np.maximum(d[core[1:], 5] - d[core[1:], 3], d[core[:-1], 5] - d[core[:-1], 3]); gp = (d[core[1:], 2] - d[core[:-1], 4]) / h if len(core) > 1 else np.zeros(0)
        room = gp - np.median(gp) if len(gp) else gp
        spots = [k for k in range(1, len(core)) if room[k - 1] > EDIT_ROOM] + ([0, len(core)] if edits == "edge" else [])
        for k in spots:
            for c in "abcdefghijklmnopqrstuvwxyz":
                v = low[:k] + c + low[k:]
                if v in freq and v not in cand: cand[v] = (("add", k, c), 0.0)
        for k in (range(len(core)) if edits == "edge" else range(1, len(core) - 1)):
            v = low[:k] + low[k + 1:]
            if len(v) >= min_len and v in freq and d[core[k], 1] < EDIT_CONF and (v not in cand or (cand[v][0][0] == "cut" and d[core[k], 1] < cand[v][1])): cand[v] = (("cut", k), float(d[core[k], 1]))
        if not cand: continue
        top = sorted(cand, key=lambda v: -freq[v])
        if freq[top[0]] < EDIT_FREQ: continue
        if len(top) > 1 and freq[top[0]] < EDIT_MARGIN * freq[top[1]]: continue
        plan.append((cand[top[0]][0], w, top[0], idx, core))
    if not any(p[0] != "swap" for p in plan):
        if rows_out is not None: rows_out.extend(range(len(d)))
        if log is not None: log.extend(("swap", w, v, True, _box(d, idx)) for _, w, v, idx, _ in plan)
        return d, np.array(changed, int)
    edit = [p for p in plan if p[0] != "swap"]
    for _ in range(2):
        out, new_of, marks, anc = _apply_edits(d, edit); ws = []; to_text_fast(out, words_out=ws); ch_o = CHARS[out[:, 0].astype(int)]
        word_of = {}
        for x in ws:
            for j in x.tolist(): word_of[j] = "".join(ch_o[x])
        bad = [p for p, a in zip(edit, anc) if "".join(c for c in word_of.get(a, "") if c.isalpha()).lower() != p[2]]
        if not bad: break
        nb = {id(p) for p in bad}; edit = [p for p in edit if id(p) not in nb]
    if bad: out, new_of, marks, anc = _apply_edits(d, edit)
    changed = [int(new_of[j]) for j in changed] + [int(new_of[j]) for j in marks if new_of[j] >= 0]
    if rows_out is not None: rows_out.extend(new_of[:len(d)].tolist())
    if log is not None: ok = {id(q) for q in edit}; log.extend(("swap" if p[0] == "swap" else p[0][0], p[1], p[2], p[0] == "swap" or id(p) in ok, _box(d, p[3])) for p in plan)
    return out, np.array(sorted(set(changed)), int)

def _box(d, rows): return tuple(round(float(v), 1) for v in (d[rows, 2].min(), d[rows, 3].min(), d[rows, 4].max(), d[rows, 5].max()))

def _apply_edits(d, plan):
    keep = np.ones(len(d), bool); extra = []; marks = []; anchor = []; d = d.copy()
    for e, w, v, idx, core in plan:
        if e[0] == "cut":
            k = e[1]; keep[core[k]] = False; nb = [core[j] for j in (k - 1, k + 1) if 0 <= j < len(core)]; marks += nb; anchor.append(nb[0])
            continue
        k, c = e[1], e[2]; c = c.upper() if w.isupper() else c; cls = np.nonzero(CHARS == c)[0][0]; r = np.zeros(d.shape[1], d.dtype)
        nb = core[max(k - 1, 0):k + 1]; y0, y1 = d[nb, 3].mean(), d[nb, 5].mean(); wd = float(np.median(d[core, 4] - d[core, 2]))
        if 0 < k < len(core): a, b = d[core[k - 1], 4], d[core[k], 2]; g = b - a; x0, x1 = (a + 0.15 * g, b - 0.15 * g) if g > 0 else ((a + b) / 2 - 0.5, (a + b) / 2 + 0.5)
        elif k == 0: x1 = d[core[0], 2] - 0.02 * (y1 - y0); x0 = x1 - wd
        else: x0 = d[core[-1], 4] + 0.02 * (y1 - y0); x1 = x0 + wd
        wend = 0.0 if (d[nb, 6] >= 0).any() else -1.0
        r[0], r[1], r[2:6], r[6], r[7], r[8] = cls, 0.0, (x0, y0, x1, y1), wend, cls, 0.0
        if k == len(core) and wend == 0.0: r[6] = d[core[-1], 6]; d[core[-1], 6] = 0.0
        extra.append(r); marks.append(len(d) + len(extra) - 1); anchor.append(len(d) + len(extra) - 1)
    if extra: d = np.concatenate([d, np.array(extra, d.dtype)])
    keep = np.concatenate([keep, np.ones(len(extra), bool)]); new_of = np.cumsum(keep) - 1; new_of[~keep] = -1
    return d[keep], new_of, marks, [int(new_of[a]) for a in anchor]
def load_letters(path):
    return __import__("json").load(open(path, encoding="utf-8"))["tables"]

def _lp(c, t, i):
    f = 1.0
    for k in range(min(4, i), 0, -1):
        n = c.get(t[i - k:i + 1], 0)
        if n: return _math.log(f * n / max(c.get(t[i - k:i], n), n))
        f *= 0.4
    return _math.log(f * (c.get(t[i], 0) + 1) / (c[""] + 400))

_LATIN = {}
def _latin():
    if id(CHARS) not in _LATIN:
        import re, unicodedata
        L = {c for c in CHARS.tolist() if len(c) == 1 and c.isalpha() and unicodedata.name(c, "").startswith("LATIN")}; _LATIN.clear(); _LATIN[id(CHARS)] = (L, re.compile("[" + re.escape("".join(sorted(L))) + "]+"))
    return _LATIN[id(CHARS)]

def choose_letters(d, tables, lang=None, scan=False, lam=0.5, gate=0.02, sample=60):
    none = np.zeros(0, int)
    if d.shape[1] < 9 or not len(d): return d, none, lang
    L, run_re = _latin(); words = []; to_text_fast(d, words_out=words); ch = CHARS[d[:, 0].astype(int)]; ch2 = CHARS[d[:, 7].astype(int)]
    if lang is None:
        sure = list(__import__("itertools").islice((r for idx in words if d[idx, 1].min() > 0.9 for r in run_re.findall("".join(ch[idx])) if len(r) > 2), sample))
        fit = lambda c: sum(_lp(c, t, j) for r in sure for t in ["^" + r + "$"] for j in range(1, len(t)))
        lang = max(tables, key=lambda g: fit(tables[g])) if sure else "English"
    if lang == "English" and not scan: return d, none, lang
    c = tables[lang]; d = d.copy(); changed = []; lg = _math.log(gate)
    for idx in words:
        w = "".join(ch[idx])
        if any(x.isdigit() for x in w): continue
        for m in run_re.finditer(w):
            t = "^" + m.group(0) + "$"
            for k in range(1, len(t) - 1):
                j = idx[m.start() + k - 1]; a = ch2[j]; p2 = d[j, 8]
                if a not in L or p2 <= 0 or (a.isascii() and not t[k].isascii()): continue
                r = _math.log(p2 / d[j, 1])
                if r < lg: continue
                u = t[:k] + a + t[k + 1:]; hi = min(k + 5, len(t))
                if r + lam * sum(_lp(c, u, i) - _lp(c, t, i) for i in range(k, hi)) > 0:
                    t = u; d[j, 0], d[j, 7] = d[j, 7], d[j, 0]; d[j, 1], d[j, 8] = d[j, 8], d[j, 1]; changed.append(j)
    return d, np.array(changed, int), lang


class Rerank:
    def __init__(s, path, dev="cpu"):
        import torch, rerank_net
        ck = torch.load(path, map_location="cpu"); s.net = rerank_net.Net(**ck["cfg"]); s.net.load_state_dict(ck["state"]); s.net.eval().to(dev); s.dev = dev; s.torch = torch
    def __call__(s, d, thr=0.5):
        if d.shape[1] < 9 or len(d) < 2: return d, np.zeros(0, int)
        order = []; to_text_fast(d, order_out=order); idx = np.array([o[0] for o in order]); sep = np.array([o[1] for o in order]); t = s.torch
        with t.no_grad(): p = t.sigmoid(s.net(*[t.from_numpy(v)[None].to(s.dev) for v in (d[idx, 0].astype(np.int64), d[idx, 7].astype(np.int64), sep.astype(np.int64), d[idx][:, [1, 8]].astype(np.float32))]))[0].cpu().numpy()
        swap = idx[(p > thr) & (d[idx, 8] > 0.01)]; d = d.copy(); d[swap, 0], d[swap, 7] = d[swap, 7].copy(), d[swap, 0].copy(); d[swap, 1], d[swap, 8] = d[swap, 8].copy(), d[swap, 1].copy()
        return d, swap
