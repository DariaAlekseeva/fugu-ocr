import io, math, random
import numpy as np
try: import torch, torch.nn as nn, torch.nn.functional as F
except ImportError: from notorch import torch, nn, F
from PIL import Image, ImageFilter

NORM = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-", "·": "•", "●": "•", "▪": "•", "■": "•", "∙": "•", " ": " "}
LATIN = [chr(c) for c in list(range(0xC0, 0x100)) + list(range(0x100, 0x180)) if chr(c).isalpha()]
VOCAB = [chr(c) for c in range(33, 127)] + list("€£¥¢§©®™°±×÷…•") + LATIN
NCLS_V1 = len(VOCAB) + 2
import os
_GREEK, _SIGNS, _TONOS = list("αβγδεζηθικλμνξπρσςτυφχψωΓΔΘΛΞΠΣΦΨΩ"), list("²³¹½¼¾«»¿¡¶†‡≤≥≠≈∞√∑∏∫∂∇∈∩∪→←↔⇒‰"), list("άέήίόύώϊϋΐΰ")
_CYR = list("БДЖЗИЙКЛУФЦЧШЩЪЫЬЭЮЯ" "бвгджзийклмнптфцчшщъыьэюя")
_CYR_SAME = dict(zip("АВЕМНОРСТХаеорсухЁё", "ABEMHOPCTXaeopcyxËë"))
_CYR_GREEK = {"Г": "Γ", "П": "Π"}
_CYR2 = list("ЄєЎўҐґ"); _SIGNS2 = list("„№")
_CYR2_SAME = dict(zip("ІіЇї", "IiÏï"))
_A = os.environ.get("FUGU_OCR_ALPHABET", "")
_SECOND = _GREEK + _SIGNS
EXTRA = {"1": [], "signs": _SIGNS, "greek": _GREEK, "greek+tonos": _GREEK + _TONOS, "all+tonos": _GREEK + _SIGNS + _TONOS, "2": _SECOND,
         "cyr": _CYR + list(_CYR_GREEK), "3": _SECOND + _CYR, "": _SECOND + _CYR + _CYR2 + _SIGNS2, "cyr-b": _SECOND + _CYR + list(_CYR_SAME) + list(_CYR_GREEK)}[_A]
if _A not in ("1", "signs", "cyr"): NORM.update({"µ": "μ", "ο": "o"})
if _A in ("", "3", "cyr", "cyr-b") or os.environ.get("FUGU_OCR_NORM_FIX") == "1": NORM.update({"\u00ad": "-", "\u037e": ";", "\ufd3e": "(", "\ufd3f": ")"})
if _A in ("", "3", "cyr"): NORM.update(_CYR_SAME)
if _A in ("", "3"): NORM.update(_CYR_GREEK)
if _A == "": NORM.update(_CYR2_SAME)
if _A in ("", "2", "3", "cyr-b"):
    _P = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϴΣΤΥΦΧΨΩ∇αβγδεζηθικλμνξοπρςστυφχψω∂ϵϑϰϕϱϖ"; _V = {"ϵ": "ε", "ϕ": "φ", "ϑ": "θ", "ϱ": "ρ", "ϴ": "Θ", "∆": "Δ"}
    NORM.update(_V); NORM.update({chr(o): _V.get(_P[(o - 0x1D6A8) % 58], _P[(o - 0x1D6A8) % 58]) for o in range(0x1D6A8, 0x1D7CA)})
VOCAB_V1 = list(VOCAB); VOCAB_V2 = VOCAB_V1 + [c for c in _GREEK + _SIGNS if c not in VOCAB_V1]; NCLS_V2 = len(VOCAB_V2) + 2
VOCAB = VOCAB + [c for c in EXTRA if c not in VOCAB]
OTHER = len(VOCAB) + 1; NCLS = OTHER + 1
assert NCLS == {"": 419, "3": 411, "2": 366, "1": 300, "cyr": 347, "cyr-b": 432}.get(_A, NCLS), (_A, NCLS)

def load_checkpoint(path, **options):
    import inspect
    import zipfile
    if isinstance(path, (str, os.PathLike)) and "mmap" in inspect.signature(torch.load).parameters:
        if zipfile.is_zipfile(path):
            options["mmap"] = True
    return torch.load(path, map_location="cpu", **options)


def expand_head(sd, bias=-3.0, vocab=None):
    w, b = sd["cls.weight"], sd["cls.bias"]; n = w.shape[0]
    if vocab is None:
        if n == NCLS: return sd
        assert n in (NCLS_V1, NCLS_V2), n; vocab = VOCAB_V1 if n == NCLS_V1 else VOCAB_V2
    vocab = list(vocab); assert len(vocab) + 2 == n, (len(vocab), n)
    if vocab == VOCAB: return sd
    sd = dict(sd); nw = w[n - 1:].repeat(NCLS, 1, 1, 1); nb = b[n - 1:].repeat(NCLS) + bias
    nw[0], nb[0] = w[0], b[0]; nw[NCLS - 1], nb[NCLS - 1] = w[n - 1], b[n - 1]
    held = set(vocab); rows = []
    for i, c in enumerate(vocab):
        t = NORM.get(c, c)
        if t != c and t in held: continue
        j = IDX.get(t)
        if j is not None: nw[j], nb[j] = w[i + 1], b[i + 1]; rows.append((i + 1, j))
    sd["cls.weight"], sd["cls.bias"] = nw, nb
    if "ctc.weight" in sd and sd["ctc.weight"].shape[0] == n + 1:
        cw, cb = sd["ctc.weight"], sd["ctc.bias"]
        ncw = cw[n - 1:n].repeat(NCLS + 1, 1, 1, 1); ncb = cb[n - 1:n].repeat(NCLS + 1) - 30.0
        ncw[0], ncb[0] = cw[0], cb[0]; ncw[NCLS - 1], ncb[NCLS - 1] = cw[n - 1], cb[n - 1]; ncw[NCLS], ncb[NCLS] = cw[n], cb[n]
        for i, j in rows: ncw[j], ncb[j] = cw[i], cb[i]
        sd["ctc.weight"], sd["ctc.bias"] = ncw, ncb
    return sd
IDX = {c: i + 1 for i, c in enumerate(VOCAB)}
def cls_of(cp): return IDX.get(NORM.get(chr(int(cp)), chr(int(cp))), OTHER)
def char_of(k): return VOCAB[k - 1] if 1 <= k <= len(VOCAB) else "�"
CHARS = np.array(["�"] + VOCAB + ["�"])
STRIDE = 4
PRESENCE = False
TOP2 = False

class Res(nn.Module):
    def __init__(s, c, k=3):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.BatchNorm2d(2 * c), nn.Hardswish(),
                            nn.Conv2d(2 * c, 2 * c, k, padding=k // 2, groups=2 * c, bias=False), nn.BatchNorm2d(2 * c), nn.Hardswish(),
                            nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c))
    def forward(s, x): return x + s.f(x)
class RowAttn(nn.Module):
    def __init__(s, c, heads=4):
        super().__init__(); s.n = nn.GroupNorm(1, c); s.a = nn.MultiheadAttention(c, heads, batch_first=True); s.f = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.Hardswish(), nn.Conv2d(2 * c, c, 1)); s.g = nn.Parameter(torch.zeros(2))
    def forward(s, x):
        B, C, H, W = x.shape; t = s.n(x).permute(0, 2, 3, 1).reshape(B * H, W, C)
        pos = torch.arange(W, device=x.device, dtype=t.dtype)[:, None] / torch.pow(10000.0, torch.arange(0, C, 2, device=x.device, dtype=t.dtype) / C)[None]
        t = t + torch.cat([pos.sin(), pos.cos()], 1)[None, :, :C]
        y = s.a(t, t, t, need_weights=False)[0].reshape(B, H, W, C).permute(0, 3, 1, 2); x = x + s.g[0] * y
        return x + s.g[1] * s.f(x)
def down(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.Hardswish())
class RowMix(nn.Module):
    def __init__(s, c, k=9):
        super().__init__(); s.d = nn.Conv2d(c, c, (1, k), padding=(0, k // 2), groups=c); s.f = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.Hardswish(), nn.Conv2d(2 * c, c, 1)); s.g = nn.Parameter(torch.zeros(1))
    def forward(s, x): return x + s.g * s.f(s.d(x))

SIZES = {"medium": ((48, 96, 192), (2, 4, 6)), "large": ((64, 128, 256), (3, 4, 6)), "xl": ((96, 192, 384), (3, 6, 8))}

class CharNet2(nn.Module):
    def __init__(s, size="medium", stem=32, wend=False, attn=0, rowmix=0, ctc=False):
        super().__init__(); w, n = SIZES[size]; s.rowmix = nn.Sequential(*[RowMix(w[0]) for _ in range(rowmix)]);
        s.attn = nn.Sequential(*[RowAttn(w[2]) for _ in range(attn)])
        s.stem = down(1, stem)
        s.s1 = nn.Sequential(down(stem, w[0]), *[Res(w[0]) for _ in range(n[0])])
        s.s2 = nn.Sequential(down(w[0], w[1]), *[Res(w[1]) for _ in range(n[1])])
        s.s3 = nn.Sequential(down(w[1], w[2]), *[Res(w[2], 5) for _ in range(n[2])])
        s.u2 = nn.Conv2d(w[2], w[1], 1); s.u1 = nn.Conv2d(w[1], w[0], 1); s.m = nn.Sequential(Res(w[0]), Res(w[0]))
        s.ctc = nn.Conv2d(w[0], NCLS + 1, 1) if ctc else None; s._ctc = None
        s.cls = nn.Conv2d(w[0], NCLS, 1); s.reg = nn.Conv2d(w[0], 5 if wend else 4, 1)
        nn.init.zeros_(s.cls.bias); s.cls.bias.data[0] = 10.0
    def forward(s, x):
        a = s.s1(s.stem(x)); b = s.s2(a); c = s.attn(s.s3(b))
        b = b + F.interpolate(s.u2(c), size=b.shape[-2:], mode="nearest")
        a = s.rowmix(s.m(a + F.interpolate(s.u1(b), size=a.shape[-2:], mode="nearest")))
        if s.ctc is not None: s._ctc = s.ctc(a)
        return s.cls(a), s.reg(a)

ACCENT = 1.0
THIN = 1.0
RING_WEND = False
RING = 0.0

def targets(lab, H, W):
    h, w = H // STRIDE, W // STRIDE; cm = np.zeros((h, w), np.int64); rg = np.zeros((7 if RING else 6, h, w), np.float32);
    rg[4] = 1; rg[5] = -1
    for _, x0, y0, x1, y1 in lab[lab[:, 0] < 0][:, :5] if len(lab) else []:
        cm[max(int(y0 // STRIDE), 0):int(y1 // STRIDE) + 1, max(int(x0 // STRIDE), 0):int(x1 // STRIDE) + 1] = -1
    lab = lab[lab[:, 0] >= 0] if len(lab) else lab
    if len(lab):
        cx = (lab[:, 1] + lab[:, 3]) / 2 / STRIDE; cy = (lab[:, 2] + lab[:, 4]) / 2 / STRIDE
        ix = np.clip(cx.astype(int), 0, w - 1); iy = np.clip(cy.astype(int), 0, h - 1)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1): cm[np.clip(iy + dy, 0, h - 1), np.clip(ix + dx, 0, w - 1)] = -1
        if RING:
            claim = np.zeros((h, w), np.int64); bw = np.log(np.maximum(lab[:, 3] - lab[:, 1], 1) / 16); bh = np.log(np.maximum(lab[:, 4] - lab[:, 2], 1) / 32)
            nb = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
            for dy, dx in nb: np.add.at(claim, (np.clip(iy + dy, 0, h - 1), np.clip(ix + dx, 0, w - 1)), 1)
            for dy, dx in nb:
                yy, xx = np.clip(iy + dy, 0, h - 1), np.clip(ix + dx, 0, w - 1); s1 = claim[yy, xx] == 1; yy, xx = yy[s1], xx[s1]
                rg[0, yy, xx] = cx[s1] - xx; rg[1, yy, xx] = cy[s1] - yy; rg[2, yy, xx] = bw[s1]; rg[3, yy, xx] = bh[s1]; rg[6, yy, xx] = 1
                if RING_WEND and lab.shape[1] > 5: rg[5, yy, xx] = lab[s1, 5]
            rg[6, iy, ix] = 0
        cm[iy, ix] = lab[:, 0].astype(np.int64); rg[0, iy, ix] = cx - ix; rg[1, iy, ix] = cy - iy
        rg[2, iy, ix] = np.log(np.maximum(lab[:, 3] - lab[:, 1], 1) / 16); rg[3, iy, ix] = np.log(np.maximum(lab[:, 4] - lab[:, 2], 1) / 32)
        rg[4, iy, ix] = np.where(lab[:, 3] - lab[:, 1] < 7, THIN, 1.0)
        if ACCENT != 1.0: k = lab[:, 0]; rg[4, iy, ix] *= np.where((k >= 109) & (k < NCLS_V1 - 1), ACCENT, 1.0)
        if lab.shape[1] > 5: rg[5, iy, ix] = lab[:, 5]
    return cm, rg

CTC = 0.0

def line_targets(lab, MAXL=160, MAXT=128):
    L = np.full((MAXL, 4), -1, np.int64); S = np.zeros((MAXL, MAXT), np.int64); N = np.zeros(MAXL, np.int64); st = {"n": 0}; cur = []
    def close(cur):
        if len(cur) < 2 or st["n"] >= MAXL: return
        a = np.array(cur, np.float32)
        if (a[:-1, 5] < 0).any(): return
        seq = []
        for k, r in enumerate(a):
            seq.append(int(r[0]))
            if k < len(a) - 1 and r[5] == 1: seq.append(NCLS)
        if len(seq) > MAXT: return
        n = st["n"]; L[n] = (int(max(a[:, 2].min(), 0) // STRIDE), int(a[:, 4].max() // STRIDE), int(max(a[:, 1].min(), 0) // STRIDE), int(a[:, 3].max() // STRIDE)); S[n, :len(seq)] = seq; N[n] = len(seq); st["n"] += 1
    for r in lab:
        r = list(r[:6]) if len(r) > 5 else list(r[:5]) + [-1]
        if r[0] < 0: close(cur); cur = []; continue
        if cur:
            p = np.array(cur, np.float32); h = float(np.median(p[:, 4] - p[:, 2])); cy = float(np.median((p[:, 2] + p[:, 4]) / 2))
            if abs((r[2] + r[4]) / 2 - cy) > 0.5 * h or r[1] < p[-1, 3] - 0.5 * h or r[1] - p[-1, 3] > 3 * h: close(cur); cur = []
        cur.append(r)
    close(cur); return L, S, N

def ctc_loss_batched(Z, L, S, N, maxlines=192, idx=None):
    B, K, H, W = Z.shape; dev = Z.device
    if idx is None:
        idx = torch.nonzero(N > 0)
        if len(idx) > maxlines: idx = idx[torch.randperm(len(idx), device=idx.device)[:maxlines]]
    if not len(idx): return Z.float().sum() * 0
    b, l = idx[:, 0], idx[:, 1]; box = L[b, l]; y0 = box[:, 0].clamp(0, H - 1); y1 = box[:, 1].clamp(0, H - 1); x0 = box[:, 2].clamp(0, W - 1); x1 = box[:, 3].clamp(0, W - 1)
    ok = (x1 >= x0) & (y1 >= y0); b, l, y0, y1, x0, x1 = b[ok], l[ok], y0[ok], y1[ok], x0[ok], x1[ok]
    if not len(b): return Z.float().sum() * 0
    C = torch.cat([torch.zeros(B, K, 1, W, device=dev), Z.float().cumsum(2)], 2)
    band = (C[b, :, y1 + 1, :] - C[b, :, y0, :]) / (y1 - y0 + 1).float()[:, None, None]
    T = int((x1 - x0 + 1).max()); col = (x0[:, None] + torch.arange(T, device=dev)[None]).clamp(max=W - 1)
    seq = band.gather(2, col[:, None, :].expand(-1, K, -1)).permute(2, 0, 1).log_softmax(-1)
    n_ = N[b, l]; tgt = S[b, l][torch.arange(S.shape[2], device=dev)[None] < n_[:, None]]
    return F.ctc_loss(seq, tgt, x1 - x0 + 1, n_, blank=0, reduction="mean", zero_infinity=True)

def ctc_loss(Z, L, S, N, maxlines=192):
    B, K, H, W = Z.shape; Lc = L.tolist(); idx = torch.nonzero(N > 0).tolist()
    if len(idx) > maxlines: idx = [idx[i] for i in torch.randperm(len(idx))[:maxlines].tolist()]
    outs, seqs, tl = [], [], []
    for b, l in idx:
        y0, y1, x0, x1 = Lc[b][l]; y0 = max(y0, 0); x0 = max(x0, 0); y1 = min(y1, H - 1); x1 = min(x1, W - 1)
        if x1 < x0 or y1 < y0: continue
        n = int(N[b, l]); outs.append(Z[b, :, y0:y1 + 1, x0:x1 + 1].float().mean(1).t()); seqs.append(S[b, l, :n]); tl.append(n)
    if not outs: return Z.float().sum() * 0
    lp = torch.nn.utils.rnn.pad_sequence(outs).log_softmax(-1); il = torch.tensor([o.shape[0] for o in outs], device=Z.device)
    return F.ctc_loss(lp, torch.cat(seqs), il, torch.tensor(tl, device=Z.device), blank=0, reduction="mean", zero_infinity=True)

def ctc_keep_fn(d, Z, chars):
    import difflib
    def keep(rows):
        b = d[rows]; rule = "".join(chars[int(c)] for c in b[:, 0]); m = [True] * len(rule)
        if not any(rule[k] == rule[k + 1] for k in range(len(rule) - 1)): return m
        ctc = ctc_decode(Z, b[:, 3].min() / 2, b[:, 5].max() / 2, b[:, 2].min() / 2 - 1, b[:, 4].max() / 2 + 1, chars).replace(" ", "")
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, rule, ctc, autojunk=False).get_opcodes():
            if op == "delete":
                for k in range(i1, i2):
                    if (k > 0 and rule[k] == rule[k - 1]) or (k + 1 < len(rule) and rule[k] == rule[k + 1]): m[k] = False
        return m
    return keep

def ctc_undouble(d, Z, chars, words):
    import re, fastpipe
    ws = []; fastpipe.to_text_fast(d, words_out=ws); drop = []
    core = lambda s: re.sub(r"[^a-z]", "", s.lower())
    for rows in ws:
        rows = np.asarray(rows); s = "".join(chars[int(k)] for k in d[rows, 0])
        if core(s) in words or not any(s[i] == s[i + 1] and s[i].isalpha() for i in range(len(s) - 1)): continue
        b = d[rows]; ctc = ctc_decode(Z, b[:, 3].min() / 2, b[:, 5].max() / 2, b[:, 2].min() / 2 - 1, b[:, 4].max() / 2 + 1, chars).replace(" ", "")
        for i in range(len(s) - 1):
            if s[i] == s[i + 1] and s[i].isalpha() and core(s[:i] + s[i + 1:]) in words and ctc.count(s[i]) < s.count(s[i]):
                drop.append(rows[i + 1] if d[rows[i + 1], 1] <= d[rows[i], 1] else rows[i]); break
    if not drop: return d
    keep = np.ones(len(d), bool); keep[drop] = False; return d[keep]

def ctc_decode(Z, y0, y1, x0, x1, chars):
    H, W = Z.shape[1:]; y0 = max(int(y0), 0); x0 = max(int(x0), 0); y1 = min(int(y1), H - 1); x1 = min(int(x1), W - 1)
    if x1 < x0 or y1 < y0: return ""
    k = Z[:, y0:y1 + 1, x0:x1 + 1].float().mean(1).argmax(0).tolist(); out = []; prev = 0
    for c in k:
        if c != prev and c != 0: out.append(" " if c == NCLS else chars[c])
        prev = c
    return "".join(out).strip()

def loss_fn(logits, reg, cm, rg):
    ce = F.cross_entropy(logits.float(), cm, ignore_index=-1, reduction="none"); pos = cm > 0; bg = cm == 0; n = pos.sum().clamp(min=1)
    l_pos = (ce * rg[:, 4])[pos].sum() / n; l_bg = ce[bg].sum() / n
    l_reg = F.l1_loss(reg[:, :4].float().permute(0, 2, 3, 1)[pos], rg[:, :4].permute(0, 2, 3, 1)[pos]) if pos.any() else reg.sum() * 0
    if rg.shape[1] > 6 and RING:
        m = (rg[:, 6] > 0) & ~pos
        if m.any(): l_reg = l_reg + RING * F.l1_loss(reg[:, :4].float().permute(0, 2, 3, 1)[m], rg[:, :4].permute(0, 2, 3, 1)[m])
    if reg.shape[1] > 4:
        m = (pos | ((rg[:, 6] > 0) if RING_WEND and rg.shape[1] > 6 else torch.zeros_like(pos))) & (rg[:, 5] >= 0)
        if m.any(): l_reg = l_reg + 0.5 * F.binary_cross_entropy_with_logits(reg[:, 4].float()[m], rg[:, 5][m])
    return l_pos + l_bg + l_reg, (l_pos.item(), l_bg.item(), float(l_reg.detach()))

@torch.no_grad()
def candidates(logits, reg, thr=0.3):
    p = logits.float().softmax(1); conf, k = p[:, 1:].max(1)
    score = 1 - p[:, 0] if PRESENCE else conf
    b, ys, xs = torch.nonzero(score > thr, as_tuple=True); r = reg[b, :, ys, xs].float()
    if PRESENCE: conf = score
    cx = (xs + r[:, 0]) * STRIDE; cy = (ys + r[:, 1]) * STRIDE; w = torch.exp(r[:, 2]) * 16; h = torch.exp(r[:, 3]) * 32
    cols = [b.float(), (k[b, ys, xs] + 1).float(), conf[b, ys, xs], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    if r.shape[1] > 4 or TOP2: cols.append(torch.sigmoid(r[:, 4]) if r.shape[1] > 4 else torch.full_like(cx, -1.0))
    if TOP2:
        q = p[b, 1:, ys, xs].clone(); q[torch.arange(len(q), device=q.device), k[b, ys, xs]] = 0; p2, k2 = q.max(1); cols += [(k2 + 1).float(), p2]
    return torch.stack(cols, 1)

def scan_damage(a, rng, wide=False):
    H, W = a.shape; im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.5:
        f = rng.uniform(0.25 if wide else 0.45, 0.8); im = im.resize((round(W * f), round(H * f)), Image.BILINEAR).resize((W, H), rng.choice([Image.BILINEAR, Image.BICUBIC, Image.NEAREST]))
    a = np.asarray(im, np.float32) / 255
    if rng.random() < 0.5:
        m = np.asarray(im.filter(ImageFilter.MinFilter(5 if wide and rng.random() < 0.3 else 3) if rng.random() < 0.6 else ImageFilter.MaxFilter(3)), np.float32) / 255; k = rng.uniform(0.3, 1.0); a = a + k * (m - a)
    if rng.random() < 0.3:
        back = np.asarray(im.transpose(Image.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(rng.uniform(1, 2.5))), np.float32) / 255; a = a * (1 - rng.uniform(0.05, 0.2) * (1 - back))
    if rng.random() < 0.6:
        g = Image.fromarray(np.random.rand(rng.randint(2, 5), rng.randint(2, 5)).astype(np.float32)).resize((W, H), Image.BICUBIC); a = a * (1 - rng.uniform(0.05, 0.35) * np.clip(np.asarray(g), 0, 1))
    if rng.random() < 0.5:
        n = np.kron(np.random.rand(H // 2, W // 2).astype(np.float32), np.ones((2, 2), np.float32)); k = rng.uniform(0.0005, 0.004); a = np.where(n < k, rng.uniform(0, 0.4), a); a = np.where(n > 1 - k * rng.random(), 1.0, a)
    if rng.random() < 0.25:
        a = np.array(a)
        for _ in range(rng.randint(1, 4)):
            w = rng.randint(1, 3); v = rng.uniform(0.3, 0.9)
            if rng.random() < 0.5: x = rng.randrange(W); a[:, x:x + w] *= v
            else: y = rng.randrange(H); a[y:y + w] *= v
    if rng.random() < 0.35:
        a = (a + np.random.normal(0, rng.uniform(0.02, 0.1), a.shape) > rng.uniform(0.4, 0.75)).astype(np.float32)
        if rng.random() < 0.5: a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0))), np.float32) / 255
    return np.asarray(a, np.float32)


def augment(im, lab, size=(1024, 1280), rng=random, smin=0.7, smax=1.4, recolour=0.3, scan=0.0, big=0.0, wide=False):
    H, W = size; s = rng.uniform(1.5, 3.0) if rng.random() < big else math.exp(rng.uniform(math.log(smin), math.log(smax))); sw, sh = round(W / s), round(H / s)
    if len(lab) and rng.random() < 0.85: j = rng.randrange(len(lab)); x0 = int(lab[j, 1] - rng.uniform(0, sw)); y0 = int(lab[j, 2] - rng.uniform(0, sh))
    else: x0 = rng.randint(-64, max(im.width - sw + 64, -63)); y0 = rng.randint(-64, max(im.height - sh + 64, -63))
    canvas = Image.new("L", (sw, sh), 255); canvas.paste(im, (-x0, -y0)); im = canvas.resize((W, H), Image.BICUBIC if s > 1 else Image.LANCZOS)
    lab = lab.copy(); lab[:, [1, 3]] = (lab[:, [1, 3]] - x0) * s; lab[:, [2, 4]] = (lab[:, [2, 4]] - y0) * s
    if rng.random() < 0.25:
        ang = rng.uniform(-6, 6) if wide and rng.random() < 0.4 else rng.uniform(-1.5, 1.5); im = im.rotate(ang, resample=Image.BICUBIC, fillcolor=int(np.median(np.asarray(im)[::16, ::16]))); t = -math.radians(ang)
        cx = (lab[:, 1] + lab[:, 3]) / 2 - W / 2; cy = (lab[:, 2] + lab[:, 4]) / 2 - H / 2; w = lab[:, 3] - lab[:, 1]; h = lab[:, 4] - lab[:, 2]
        nx = cx * math.cos(t) - cy * math.sin(t) + W / 2; ny = cx * math.sin(t) + cy * math.cos(t) + H / 2
        lab[:, 1], lab[:, 3], lab[:, 2], lab[:, 4] = nx - w / 2, nx + w / 2, ny - h / 2, ny + h / 2
    cx = (lab[:, 1] + lab[:, 3]) / 2; cy = (lab[:, 2] + lab[:, 4]) / 2; lab = lab[((cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)) | ((lab[:, 0] < 0) & (lab[:, 3] > 0) & (lab[:, 1] < W) & (lab[:, 4] > 0) & (lab[:, 2] < H))]
    if rng.random() < 0.4: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 3.4 if wide and rng.random() < 0.4 else 1.8)))
    a = np.asarray(im, np.float32) / 255
    if rng.random() < recolour:
        a = a.copy()
        for _ in range(rng.randint(1, 5)):
            if rng.random() < 0.25: bx0, by0, bx1, by1 = 0, 0, W, H
            else:
                w, h = rng.randint(80, W), rng.randint(40, H // 2); bx0 = rng.randint(0, W - w); by0 = rng.randint(0, H - h); bx1, by1 = bx0 + w, by0 + h
            bg = rng.random(); fg = rng.random()
            while abs(fg - bg) < 0.25: fg = rng.random()
            a[by0:by1, bx0:bx1] = bg + (fg - bg) * (1 - a[by0:by1, bx0:bx1])
    if rng.random() < scan: a = scan_damage(a, rng, wide)
    if rng.random() < 0.5: a = a ** math.exp(rng.uniform(-0.7, 0.7))
    if rng.random() < 0.3: a = a * rng.uniform(0.6, 1.0) + rng.uniform(0, 0.15)
    if rng.random() < 0.4: a = a + np.random.normal(0, rng.uniform(0.01, 0.08), a.shape).astype(np.float32)
    if rng.random() < 0.12: a = (a > rng.uniform(0.45, 0.7)).astype(np.float32)
    if rng.random() < 0.08: a = 1 - a
    a = np.clip(a, 0, 1)
    if rng.random() < 0.3:
        b = io.BytesIO(); Image.fromarray((a * 255).astype(np.uint8)).save(b, "JPEG", quality=rng.randint(25, 85)); a = np.asarray(Image.open(b), np.float32) / 255
    return a, lab


@torch.no_grad()
def candidates_fast(logits, reg, thr=0.3, margin=-1.5):
    m, k = logits[:, 1:].max(1); b, ys, xs = torch.nonzero(m > logits[:, 0] + margin, as_tuple=True)
    lg = logits[b, :, ys, xs].float(); conf = torch.exp(m[b, ys, xs].float() - torch.logsumexp(lg, 1)); ok = conf > thr
    b, ys, xs, conf = b[ok], ys[ok], xs[ok], conf[ok]; r = reg[b, :, ys, xs].float()
    cx = (xs + r[:, 0]) * STRIDE; cy = (ys + r[:, 1]) * STRIDE; w = torch.exp(r[:, 2]) * 16; h = torch.exp(r[:, 3]) * 32
    cols = [b.float(), (k[b, ys, xs] + 1).float(), conf, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    if r.shape[1] > 4: cols.append(torch.sigmoid(r[:, 4]))
    return torch.stack(cols, 1)
