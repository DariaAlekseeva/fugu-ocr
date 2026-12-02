import math, numpy as np
try: import torch, torch.nn as nn, torch.nn.functional as F
except ImportError: from notorch import torch, nn, F
from PIL import Image

MIN_CONF = 0.6

def resize(a, s):
    return a if s == 1 else np.asarray(Image.fromarray(a).resize((max(32, round(a.shape[1] * s)), max(32, round(a.shape[0] * s))), Image.LANCZOS))

def find_lines(R, lm, img, s, dev, half):
    B = R._LM["B"]; q = resize(img, s); fa, fc, P, Rg, _ = R.page_maps(lm, q, dev, half)
    ls = B.decode_lines_t(P, Rg, q, thr=0.5, ink="band", dev=dev) if dev == "cuda" else B.decode_lines(P, Rg, q, thr=0.5, ink="band")
    if s == 1: return ls, (fa, fc)
    return [(a / s, b, h / s, x0 / s, x1 / s, sc) for a, b, h, x0, x1, sc in ls], None

def read(R, lm, maps, ls, dev, half, geo=None):
    if not ls: return "", []
    rd = R.read_lines_pos(lm, maps[0], maps[1], geo if geo is not None else ls, dev, half)
    order = [i for i in R._LM["B"].reading_order(ls) if rd[i][2] >= MIN_CONF]
    return "\n".join(rd[i][0] for i in order), rd

def canvas(img, ls, ht, V=1.0, ctx=0.5, Wmin=2048):
    Hs = int(round(2 * V * ht)); levels = [img]; out = []
    for a, b, h, x0, x1 in (l[:5] for l in ls):
        f = ht / h; L = 0
        while f * 2 ** L < 0.5 and L < 4: L += 1
        while len(levels) <= L: p = levels[-1]; levels.append(np.asarray(Image.fromarray(p).reduce(2)))
        e = (0.25 + ctx) * h; X0 = x0 - e; w = max(2, int(math.ceil((x1 - x0 + 2 * e) * f))); out.append((a, b, h, X0, f, L, w, x0, x1))
    strips = [None] * len(out)
    for L in sorted({o[5] for o in out}):
        idx = [i for i, o in enumerate(out) if o[5] == L]; src = torch.from_numpy(255 - levels[L].astype(np.float32))[None, None]; H, W = levels[L].shape
        Wm = max(out[i][6] for i in idx); g = torch.empty(len(idx), Hs, Wm, 2)
        u = torch.arange(Wm, dtype=torch.float32) + 0.5; v = torch.arange(Hs, dtype=torch.float32) + 0.5 - Hs / 2
        for k, i in enumerate(idx):
            a, b, h, X0, f, _, w, _, _ = out[i]; xs = X0 + u / f; ys = a + b * xs[None, :] + v[:, None] / f
            xs, ys = xs / 2 ** L, ys / 2 ** L
            g[k, :, :, 0] = (xs[None, :].expand(Hs, Wm) * 2) / W - 1; g[k, :, :, 1] = (ys * 2) / H - 1
        o = F.grid_sample(src, g.reshape(1, -1, Wm, 2), mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].reshape(len(idx), Hs, Wm)
        for k, i in enumerate(idx): strips[i] = (255 - o[k, :, :out[i][6]]).clamp(0, 255).round().to(torch.uint8).numpy()
    Wc = max(Wmin, int(math.ceil((max((o[6] for o in out), default=32)) / 32)) * 32); shelves = []; pos = [None] * len(out)
    for i in sorted(range(len(out)), key=lambda i: -out[i][6]):
        w = out[i][6]
        for s in shelves:
            if s[0] + w <= Wc: pos[i] = (s[1], s[0]); s[0] += w + ht; break
        else: pos[i] = (len(shelves), 0); shelves.append([w + ht, len(shelves)])
    Hc = int(math.ceil(len(shelves) * Hs / 32)) * 32 if shelves else 32
    cv = np.full((Hc, Wc), 255, np.uint8); geo = []
    for i, (a, b, h, X0, f, L, w, x0, x1) in enumerate(out):
        r, c = pos[i]; cv[r * Hs:(r + 1) * Hs, c:c + w] = strips[i]
        geo.append((r * Hs + Hs / 2, 0.0, float(ht), c + (x0 - X0) * f, c + (x1 - X0) * f, 1.0))
    st = dict(shelves=len(shelves), canvas_px=int(Hc * Wc), strip_px=int(sum(o[6] for o in out) * Hs), page_px=int(img.size), Wc=Wc)
    return cv, geo, st

def _ds(cin, cout, s=1, d=1):
    return nn.Sequential(nn.Conv2d(cin, cin, 3, s, d, dilation=d, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.Hardswish(),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.Hardswish())

class TinyFinder(nn.Module):
    def __init__(s, c=(24, 48, 96)):
        super().__init__(); a, b, d = c
        s.stem = nn.Sequential(nn.Conv2d(1, a, 3, 2, 1, bias=False), nn.BatchNorm2d(a), nn.Hardswish())
        s.s1 = nn.Sequential(_ds(a, b), _ds(b, b)); s.down = _ds(b, d, 2)
        s.s2 = nn.Sequential(_ds(d, d, d=1), _ds(d, d, d=2), _ds(d, d, d=4), _ds(d, d, d=8)); s.up = nn.Conv2d(d, b, 1)
        s.head = nn.Sequential(_ds(b, b), nn.Conv2d(b, 5, 1))
    def forward(s, x):
        a = s.s1(s.stem(x)); c = s.s2(s.down(a)); return s.head(a + F.interpolate(s.up(c), size=a.shape[-2:], mode="nearest"))

class Block1(nn.Module):
    def __init__(s, d, k=9):
        super().__init__(); s.n = nn.LayerNorm(d); s.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d); s.up = nn.Linear(d, 2 * d)
        s.se = nn.Sequential(nn.Linear(2 * d, d // 2), nn.ReLU(), nn.Linear(d // 2, 2 * d), nn.Sigmoid()); s.down = nn.Linear(2 * d, d)
    def forward(s, x, mask=None):
        if mask is None:
            y = s.dw(s.n(x).transpose(1, 2)).transpose(1, 2); y = F.hardswish(s.up(y)); return x + s.down(y * s.se(y.mean(1, keepdim=True)))
        u = (s.n(x) * mask).transpose(1, 2)
        y = s.dw(u).transpose(1, 2)
        y = F.hardswish(s.up(y)) * mask
        se_in = y.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1.0)
        return (x + s.down(y * s.se(se_in))) * mask

class StripRec(nn.Module):
    def __init__(s, ch=(32, 64, 128, 192), d=160, nb=4, ncls=302):
        super().__init__(); a, b, c, e = ch
        s.cnn = nn.Sequential(nn.Conv2d(1, a, 3, 2, 1, bias=False), nn.BatchNorm2d(a), nn.Hardswish(),
                              _ds(a, b), _ds(b, b), _ds(b, c, (2, 1)), _ds(c, c), _ds(c, c), _ds(c, e, (2, 1)), _ds(e, e), _ds(e, e))
        s.proj = nn.Linear(4 * e, d); s.blocks = nn.Sequential(*[Block1(d) for _ in range(nb)]); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ncls))
    def forward(s, x, mask=None):
        if mask is None:
            f = s.cnn(x); n, c, h, w = f.shape; z = s.proj(f.permute(0, 3, 1, 2).reshape(n, w, c * h)); return s.out(s.blocks(z))
        m3 = mask.unsqueeze(-1) if mask.dim() == 2 else mask
        m3 = m3.to(dtype=x.dtype)
        m4 = m3.squeeze(-1)[:, None, None, :]
        f = s.cnn[2](s.cnn[1](s.cnn[0](x))) * m4
        for i in range(3, len(s.cnn)):
            f = s.cnn[i](f) * m4
        n, c, h, w = f.shape
        z = s.proj(f.permute(0, 3, 1, 2).reshape(n, w, c * h)) * m3
        for blk in s.blocks:
            z = blk(z, m3)
        return s.out(z)

def nparams(m): return sum(p.numel() for p in m.parameters())

def export_students(out):
    import os; os.makedirs(out, exist_ok=True); r = {}
    with torch.no_grad():
        m = TinyFinder().eval(); p = f"{out}/finder.onnx"
        torch.onnx.export(m, (torch.rand(1, 1, 640, 480),), p, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False, dynamic_axes={"x": {2: "H", 3: "W"}, "y": {2: "h", 3: "w"}})
        r["finder"] = (p, nparams(m))
        for name, kw in (("rec12", {}), ("rec06", dict(ch=(24, 48, 96, 128), d=128))):
            m = StripRec(**kw).eval(); p = f"{out}/{name}.onnx"
            torch.onnx.export(m, (torch.rand(2, 1, 32, 512),), p, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False, dynamic_axes={"x": {0: "n", 3: "W"}, "y": {0: "n", 1: "t"}})
            r[name] = (p, nparams(m))
    return r

def teacher_grid(ls):
    import lineread as L
    return [(a, b, h, x0 - 0.25 * h, x1 + 0.25 * h, L.steps(h, x0, x1, 0.25 * h)) for a, b, h, x0, x1 in (l[:5] for l in ls)]

def student_strips(pyr, G, ht=16, V=1.0):
    if isinstance(pyr[0], np.ndarray): return _student_strips_np(pyr, G, ht, V)
    dev = pyr[0].device; Hs = int(round(2 * V * ht)); Tm = max(int(g[5]) for g in G); out = torch.zeros(len(G), 1, Hs, 2 * Tm, device=dev)
    u = torch.arange(2 * Tm, device=dev, dtype=torch.float32) + 0.5; v = torch.arange(Hs, device=dev, dtype=torch.float32) + 0.5 - Hs / 2
    by = {}
    for j, (a, b, h, x0p, x1p, T) in enumerate(G):
        f = ht / h; L = 0
        while f * 2 ** L < 0.5 and L < len(pyr) - 1: L += 1
        by.setdefault(L, []).append(j)
    for L, js in by.items():
        src = pyr[L]; H, W = src.shape[-2:]; g = torch.empty(len(js), Hs, 2 * Tm, 2, device=dev)
        for k, j in enumerate(js):
            a, b, h, x0p, x1p, T = G[j]; xs = x0p + u * (x1p - x0p) / (2 * T); ys = a + b * xs[None, :] + v[:, None] * h / ht
            g[k, :, :, 0] = (xs / 2 ** L * 2 / W - 1)[None, :]; g[k, :, :, 1] = ys / 2 ** L * 2 / H - 1
        o = F.grid_sample(src, g.reshape(1, -1, 2 * Tm, 2), mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].reshape(len(js), Hs, 2 * Tm)
        for k, j in enumerate(js): out[j, 0, :, :2 * int(G[j][5])] = o[k, :, :2 * int(G[j][5])]
    return out

_f = np.float32

def halve(x):
    return (x[0::2, 0::2] + x[0::2, 1::2] + x[1::2, 0::2] + x[1::2, 1::2]) / _f(4)

def _sum4(e):
    K = e.shape[-1]; a = np.zeros(e.shape[:-1] + (4,), _f); a[..., :min(K, 4)] = e[..., :4]
    for i in range(4, K - K % 4, 4): a += e[..., i:i + 4]
    if K > 4 and K % 4: a[..., :K % 4] += e[..., K - K % 4:]
    return (a[..., 0] + a[..., 2]) + (a[..., 1] + a[..., 3])

def _pool2(x):
    H, W = x.shape; h, w = H // 2, W // 2; o = np.empty(((H + 1) // 2, (W + 1) // 2), _f); a = x[:2 * h:2]; b = x[1:2 * h:2]
    o[:h, :w] = (a[:, :2 * w:2] + a[:, 1:2 * w:2] + b[:, :2 * w:2] + b[:, 1:2 * w:2]) / _f(4)
    if W & 1: o[:h, w] = (a[:, W - 1] + b[:, W - 1]) / _f(2)
    if H & 1:
        o[h, :w] = (x[H - 1, :2 * w:2] + x[H - 1, 1:2 * w:2]) / _f(2)
        if W & 1: o[h, w] = x[H - 1, W - 1]
    return o

def _grid_sample(src, gx, gy):
    H, W = src.shape; x = (gx + _f(1)) * _f(W / 2) - _f(0.5); y = (gy + _f(1)) * _f(H / 2) - _f(0.5)
    xw = np.floor(x); yn = np.floor(y); w = x - xw; e = _f(1) - w; n = y - yn; s = _f(1) - n; ix = xw.astype(np.int64); iy = yn.astype(np.int64)
    def at(yy, xx):
        return np.where((xx >= 0) & (xx < W) & (yy >= 0) & (yy < H), src[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)], _f(0))
    return at(iy, ix) * (s * e) + at(iy, ix + 1) * (s * w) + at(iy + 1, ix) * (n * e) + at(iy + 1, ix + 1) * (n * w)

def _student_strips_np(pyr, G, ht, V):
    Hs = int(round(2 * V * ht)); Tm = max(int(g[5]) for g in G); out = np.zeros((len(G), 1, Hs, 2 * Tm), _f)
    u = np.arange(2 * Tm, dtype=_f) + _f(0.5); v = np.arange(Hs, dtype=_f) + _f(0.5) - _f(Hs / 2)
    for j, (a, b, h, x0p, x1p, T) in enumerate(G):
        f = ht / h; L = 0; T = int(T)
        while f * 2 ** L < 0.5 and L < len(pyr) - 1: L += 1
        H, W = pyr[L].shape; xs = _f(x0p) + u[:2 * T] * _f(x1p - x0p) / _f(2 * T); ys = _f(a) + _f(b) * xs[None, :] + v[:, None] * _f(h) / _f(ht)
        gx = xs / _f(2 ** L) * _f(2) / _f(W) - _f(1); gy = ys / _f(2 ** L) * _f(2) / _f(H) - _f(1)
        out[j, 0, :, :2 * T] = _grid_sample(pyr[L], np.broadcast_to(gx[None, :], gy.shape), gy)
    return out

def pyramid(img, dev, levels=4):
    if dev is None:
        p = [_f(1) - np.asarray(img).astype(_f) / _f(255)]
        for _ in range(levels - 1): p.append(_pool2(p[-1]))
        return p
    x = (1 - torch.from_numpy(np.ascontiguousarray(img)).to(dev).float() / 255)[None, None]; p = [x]
    for _ in range(levels - 1): p.append(F.avg_pool2d(p[-1], 2, ceil_mode=True))
    return p

def decode_steps(lg, T, NCLS, text_of, sb=1.0):
    if isinstance(lg, np.ndarray):
        lf = lg.astype(_f); lf[..., NCLS] += _f(sb); k = lf.argmax(-1); pr = _f(1) / _sum4(np.exp(lf - lf.max(-1, keepdims=True))); out = []
    else: lf = lg.float().clone(); lf[..., NCLS] += sb; pr = lf.softmax(-1).max(-1)[0].cpu().numpy(); k = lf.argmax(-1).cpu().numpy(); out = []
    for r, p, t in zip(k, pr, T):
        r = r[:t]; runs = []
        for j in np.nonzero(r != 0)[0]:
            if runs and runs[-1][1] == j - 1 and r[runs[-1][0]] == r[j]: runs[-1][1] = j
            else: runs.append([j, j])
        out.append((text_of([int(r[j0]) for j0, _ in runs]).strip(), float(np.mean([p[j0] for j0, _ in runs])) if runs else 0.0))
    return out
