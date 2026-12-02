import io, math, random
import numpy as np
try: import torch, torch.nn as nn, torch.nn.functional as F
except ImportError: from notorch import torch, nn, F
from PIL import Image, ImageFilter

NORM = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-", "·": "•", "●": "•", "▪": "•", "■": "•", "∙": "•", " ": " "}
VOCAB = [chr(c) for c in range(33, 127)] + list("€£¥¢§©®™°±×÷…•")
OTHER = len(VOCAB) + 1
NCLS = OTHER + 1
IDX = {c: i + 1 for i, c in enumerate(VOCAB)}
def cls_of(cp): return IDX.get(NORM.get(chr(int(cp)), chr(int(cp))), OTHER)
def char_of(k): return VOCAB[k - 1] if 1 <= k <= len(VOCAB) else "�"
STRIDE = 2

class Res(nn.Module):
    def __init__(s, c, k=3):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.BatchNorm2d(2 * c), nn.Hardswish(),
                            nn.Conv2d(2 * c, 2 * c, k, padding=k // 2, groups=2 * c, bias=False), nn.BatchNorm2d(2 * c), nn.Hardswish(),
                            nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c))
    def forward(s, x): return x + s.f(x)

def down(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.Hardswish())

SIZES = {"medium": ((48, 96, 192), (2, 4, 6)), "xl": ((96, 192, 384), (3, 6, 8))}

class CharNet(nn.Module):
    def __init__(s, size="medium"):
        super().__init__(); w, n = SIZES[size]
        s.s1 = nn.Sequential(down(1, w[0]), *[Res(w[0]) for _ in range(n[0])])
        s.s2 = nn.Sequential(down(w[0], w[1]), *[Res(w[1]) for _ in range(n[1])])
        s.s3 = nn.Sequential(down(w[1], w[2]), *[Res(w[2], 5) for _ in range(n[2])])
        s.u2 = nn.Conv2d(w[2], w[1], 1); s.u1 = nn.Conv2d(w[1], w[0], 1); s.m = nn.Sequential(Res(w[0]), Res(w[0]))
        s.cls = nn.Conv2d(w[0], NCLS, 1); s.reg = nn.Conv2d(w[0], 4, 1)
        nn.init.zeros_(s.cls.bias); s.cls.bias.data[0] = 8.0
    def forward(s, x):
        a = s.s1(x); b = s.s2(a); c = s.s3(b)
        b = b + F.interpolate(s.u2(c), size=b.shape[-2:], mode="nearest")
        a = s.m(a + F.interpolate(s.u1(b), size=a.shape[-2:], mode="nearest"))
        return s.cls(a), s.reg(a)

def targets(lab, H, W):
    h, w = H // STRIDE, W // STRIDE
    cm = np.zeros((h, w), np.int64); rg = np.zeros((4, h, w), np.float32)
    if len(lab):
        cx = (lab[:, 1] + lab[:, 3]) / 2 / STRIDE; cy = (lab[:, 2] + lab[:, 4]) / 2 / STRIDE
        ix = np.clip(cx.astype(int), 0, w - 1); iy = np.clip(cy.astype(int), 0, h - 1)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cm[np.clip(iy + dy, 0, h - 1), np.clip(ix + dx, 0, w - 1)] = -1
        cm[iy, ix] = lab[:, 0].astype(np.int64)
        rg[0, iy, ix] = cx - ix; rg[1, iy, ix] = cy - iy
        rg[2, iy, ix] = np.log(np.maximum(lab[:, 3] - lab[:, 1], 1) / 8); rg[3, iy, ix] = np.log(np.maximum(lab[:, 4] - lab[:, 2], 1) / 16)
    return cm, rg

def loss_fn(logits, reg, cm, rg):
    ce = F.cross_entropy(logits.float(), cm, ignore_index=-1, reduction="none")
    pos = cm > 0; bg = cm == 0; n = pos.sum().clamp(min=1)
    l_pos = ce[pos].sum() / n; l_bg = ce[bg].sum() / n
    l_reg = F.l1_loss(reg.float().permute(0, 2, 3, 1)[pos], rg.permute(0, 2, 3, 1)[pos]) if pos.any() else reg.sum() * 0
    return l_pos + l_bg + l_reg, (l_pos.item(), l_bg.item(), float(l_reg.detach()))

@torch.no_grad()
def decode(logits, reg, thr=0.3):
    p = logits.float().softmax(0); conf, k = p[1:].max(0); k = k + 1
    ys, xs = torch.nonzero(conf > thr, as_tuple=True)
    if len(ys) == 0: return np.zeros((0, 6), np.float32)
    c = conf[ys, xs]; r = reg[:, ys, xs].float()
    cx = (xs + r[0]) * STRIDE; cy = (ys + r[1]) * STRIDE; w = torch.exp(r[2]) * 8; h = torch.exp(r[3]) * 16
    o = torch.argsort(c, descending=True)
    a = torch.stack([k[ys, xs].float(), c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)[o].cpu().numpy()
    return dedupe(a)

def dedupe(a):
    cxs, cys = (a[:, 2] + a[:, 4]) / 2, (a[:, 3] + a[:, 5]) / 2; keep = []; grid = {}
    for i in range(len(a)):
        gx, gy = int(cxs[i] // 16), int(cys[i] // 16); dup = False
        for j in [j for ax in (-1, 0, 1) for ay in (-1, 0, 1) for j in grid.get((gx + ax, gy + ay), [])]:
            if abs(cxs[i] - cxs[j]) < max(0.5 * (a[j, 4] - a[j, 2]), 2.0) and abs(cys[i] - cys[j]) < 0.5 * (a[j, 5] - a[j, 3]): dup = True; break
        if not dup: keep.append(i); grid.setdefault((gx, gy), []).append(i)
    return a[keep]

def augment(im, lab, size=(512, 640), rng=random, smin=0.75, recolour=0.0):
    H, W = size; lab = lab.copy()
    s = math.exp(rng.uniform(math.log(smin), math.log(1.35)))
    im = im.resize((max(8, round(im.width * s)), max(8, round(im.height * s))), Image.BICUBIC if s > 1 else Image.LANCZOS); lab[:, 1:] *= s
    if rng.random() < 0.3:
        ang = rng.uniform(-1.5, 1.5); cx0, cy0 = im.width / 2, im.height / 2
        im = im.rotate(ang, resample=Image.BICUBIC, fillcolor=int(np.median(np.asarray(im)[::16, ::16])))
        t = -math.radians(ang); cx = (lab[:, 1] + lab[:, 3]) / 2 - cx0; cy = (lab[:, 2] + lab[:, 4]) / 2 - cy0; w = lab[:, 3] - lab[:, 1]; h = lab[:, 4] - lab[:, 2]
        nx = cx * math.cos(t) - cy * math.sin(t) + cx0; ny = cx * math.sin(t) + cy * math.cos(t) + cy0
        lab[:, 1], lab[:, 3], lab[:, 2], lab[:, 4] = nx - w / 2, nx + w / 2, ny - h / 2, ny + h / 2
    if len(lab) and rng.random() < 0.8:
        j = rng.randrange(len(lab)); x0 = int(lab[j, 1] - rng.uniform(0, W)); y0 = int(lab[j, 2] - rng.uniform(0, H))
    else:
        x0 = rng.randint(-32, max(im.width - W + 32, -31)); y0 = rng.randint(-32, max(im.height - H + 32, -31))
    canvas = Image.new("L", (W, H), 255); canvas.paste(im, (-x0, -y0)); im = canvas
    lab[:, [1, 3]] -= x0; lab[:, [2, 4]] -= y0
    cx = (lab[:, 1] + lab[:, 3]) / 2; cy = (lab[:, 2] + lab[:, 4]) / 2
    lab = lab[(cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)]
    if rng.random() < 0.4: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    a = np.asarray(im, np.float32) / 255
    if rng.random() < recolour:
        a = a.copy()
        for _ in range(rng.randint(1, 5)):
            if rng.random() < 0.25: x0, y0, x1, y1 = 0, 0, W, H
            else:
                w, h = rng.randint(40, W), rng.randint(20, H // 2); x0 = rng.randint(0, W - w); y0 = rng.randint(0, H - h); x1, y1 = x0 + w, y0 + h
            bg = rng.random(); fg = rng.random()
            while abs(fg - bg) < 0.25: fg = rng.random()
            a[y0:y1, x0:x1] = bg + (fg - bg) * (1 - a[y0:y1, x0:x1])
    if rng.random() < 0.5: a = a ** math.exp(rng.uniform(-0.7, 0.7))
    if rng.random() < 0.3: a = a * rng.uniform(0.6, 1.0) + rng.uniform(0, 0.15)
    if rng.random() < 0.4: a = a + np.random.normal(0, rng.uniform(0.01, 0.08), a.shape).astype(np.float32)
    if rng.random() < 0.15: a = (a > rng.uniform(0.45, 0.7)).astype(np.float32)
    if rng.random() < 0.1: a = 1 - a
    a = np.clip(a, 0, 1)
    if rng.random() < 0.35:
        b = io.BytesIO(); Image.fromarray((a * 255).astype(np.uint8)).save(b, "JPEG", quality=rng.randint(25, 85)); a = np.asarray(Image.open(b), np.float32) / 255
    return a, lab

SPACE = 0.14

def to_text(d, min_conf=0.3, space=None):
    space = SPACE if space is None else space
    d = d[d[:, 1] >= min_conf]; n = len(d)
    if not n: return ""
    x0, y0, x1, y1 = d[:, 2], d[:, 3], d[:, 4], d[:, 5]; h = y1 - y0; cy = (y0 + y1) / 2
    order = np.argsort(x0); parent = list(range(n)); cell = {}
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in order:
        best, bg = -1, 1e9; gy = int(cy[i] // 24); gx = int(x0[i] // 64)
        for ax in (0, -1, -2):
            for ay in (-1, 0, 1):
                for j in cell.get((gx + ax, gy + ay), ()):
                    ov = min(y1[i], y1[j]) - max(y0[i], y0[j]); gap = x0[i] - x1[j]
                    if ov >= 0.5 * min(h[i], h[j]) and -0.6 * h[j] < gap < 2.5 * max(h[i], h[j]) and gap < bg: best, bg = j, gap
        if best >= 0: parent[find(i)] = find(best)
        cell.setdefault((gx, gy), []).append(i)
    seg = {}
    for i in order: seg.setdefault(find(i), []).append(i)
    segs = sorted(seg.values(), key=lambda ids: (float(np.median(cy[ids])), float(x0[ids[0]])))
    rows = []
    for ids in segs:
        c = float(np.median(cy[ids])); hh = float(np.median(h[ids]))
        for r in reversed(rows[-8:]):
            if abs(c - r["cy"]) < 0.35 * min(hh, r["h"]): r["segs"].append(ids); break
        else: rows.append({"cy": c, "h": hh, "segs": [ids]})
    out = []
    for r in rows:
        parts = []
        for ids in sorted(r["segs"], key=lambda ids: x0[ids[0]]):
            t = ""; prev = None
            for i in ids:
                if prev is not None and x0[i] - x1[prev] > space * max(h[i], h[prev]): t += " "
                t += char_of(int(d[i, 0])); prev = i
            parts.append(t)
        out.append(" ".join(parts))
    return "\n".join(out)
