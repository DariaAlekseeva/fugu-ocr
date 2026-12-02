import os, re
import numpy as np, torch, torch.nn as nn
import fastpipe

CLASSES = ["Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header", "Picture", "Section-header", "Table", "Text", "Title", "Outside"]
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "layout_n2.pt")
CUT = 0.5
BULLET = set("•·-–—*▪●○■□►▸◦‣∙➢✓✔")
NUMRE = re.compile(r"^(\(?\d{1,3}[\.\)]|\(?[a-zA-Z][\.\)]\s|\(?[ivxIVX]{1,4}[\.\)])")
N_TEXT = 15


def units(d):
    if not len(d): return [], [], np.zeros((0, 4)), np.zeros((0, 2), np.float32)
    order = []; fastpipe.to_text_fast(d, order_out=order)
    idx = np.array([o[0] for o in order]); sep = np.array([o[1] for o in order]); st = np.nonzero(sep == 2)[0]
    ch = fastpipe.CHARS[d[:, 0].astype(int)]; rows, tx, bx, cf = [], [], [], []
    for a, b in zip(st, list(st[1:]) + [len(idx)]):
        r = idx[a:b]; e = d[r]; rows.append(r)
        tx.append("".join((" " if s == 1 else "") + c for s, c in zip(sep[a:b], ch[r])).strip())
        bx.append([e[:, 2].min(), e[:, 3].min(), e[:, 4].max(), e[:, 5].max()])
        cf.append([float(e[:, 1].mean()), float((e[:, 1] < 0.6).mean())])
    return rows, tx, np.array(bx, np.float64), np.array(cf, np.float32)


def _text_feats(t):
    s = t.strip(); n = max(len(s), 1); al = [c for c in s if c.isalpha()]
    return [np.log1p(len(s)), sum(c.isdigit() for c in s) / n, len(al) / n, (sum(c.isupper() for c in al) / len(al)) if al else 0.0,
            float(s[:1] in BULLET), float(bool(NUMRE.match(s))), float(s.endswith(".")), float(s.endswith(":")), float(s.endswith("-")),
            float(s[:1].isupper()), float(s[:1].islower()), float(len(al) > 1 and all(c.isupper() for c in al)), np.log1p(len(s.split())),
            float(s.endswith(",") or s.endswith(";")), float(any(c in s for c in "=+∑∫√^_"))]


def features(B, texts, conf, W, H):
    W, H = float(W), float(H); n = len(B)
    x0, y0, x1, y1 = B.T; w = x1 - x0; h = np.maximum(y1 - y0, 1e-3); cx = (x0 + x1) / 2; cy = (y0 + y1) / 2
    hm = float(np.median(h))
    T = np.array([_text_feats(t) for t in texts], np.float64)
    xov = np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None])
    yov = np.minimum(y1[:, None], y1[None]) - np.maximum(y0[:, None], y0[None])
    vg = y0[None] - y1[:, None]
    eye = np.eye(n, dtype=bool)
    below_ok = (xov > 0) & (vg > -0.3 * np.minimum(h[:, None], h[None])) & ~eye & (cy[None] > cy[:, None])
    above_ok = below_ok.T
    gb = np.where(below_ok, vg, np.inf); ib = gb.argmin(1); hb = np.isfinite(gb.min(1))
    ga = np.where(above_ok, vg.T, np.inf); ia = ga.argmin(1); ha = np.isfinite(ga.min(1))
    row = (yov > 0.5 * np.minimum(h[:, None], h[None])) & ~eye
    hg = x0[None] - x1[:, None]
    gr = np.where(row & (hg > -0.5 * hm), hg, np.inf); ir = gr.argmin(1); hr = np.isfinite(gr.min(1))
    gl = np.where(row.T & (hg.T > -0.5 * hm), hg.T, np.inf); il = gl.argmin(1); hl = np.isfinite(gl.min(1))
    cap = lambda v, ok: np.where(ok, np.log1p(np.clip(v, 0, 50 * hm) / hm), np.log1p(50.0))
    F = [x0 / W, y0 / H, x1 / W, y1 / H, cx / W, cy / H, w / W, h / H, np.log(h / hm), np.log(np.maximum(w, 1) / h),
         cap(gb.min(1), hb), cap(ga.min(1), ha), cap(gr.min(1), hr), cap(gl.min(1), hl),
         np.where(hb, np.log(h[ib] / h), 0), np.where(ha, np.log(h[ia] / h), 0),
         np.where(hb, (x0[ib] - x0) / hm, 0).clip(-30, 30), np.where(ha, (x0 - x0[ia]) / hm, 0).clip(-30, 30),
         np.where(hb, (x1[ib] - x1) / hm, 0).clip(-30, 30), np.where(ha, (x1 - x1[ia]) / hm, 0).clip(-30, 30),
         hb.astype(float), ha.astype(float), row.sum(1).astype(float),
         (np.abs(x0[:, None] - x0[None]) < 0.5 * hm).sum(1) / n, (np.abs(x1[:, None] - x1[None]) < 0.5 * hm).sum(1) / n,
         (np.abs(cx[:, None] - cx[None]) < 0.5 * hm).sum(1) / n,
         np.full(n, np.log(n)), np.full(n, hm / H),
         ((x1[None] < x0[:, None]) & (np.abs(cy[:, None] - cy[None]) < 3 * hm)).sum(1) / np.maximum(row.sum(1) + 1, 1),
         (cx / W > 0.5).astype(float) * (w / W < 0.45)]
    F = np.column_stack(F + [T])
    ctx = [8, 9, 10] + list(range(30, 30 + N_TEXT))
    Fa = np.where(ha[:, None], F[ia][:, ctx], 0); Fb = np.where(hb[:, None], F[ib][:, ctx], 0)
    return np.column_stack([np.column_stack([F, Fa, Fb]).astype(np.float32), conf]).astype(np.float32)


def _pair_geo(B):
    x0, y0, x1, y1 = B.unbind(-1); h = (y1 - y0).clamp(min=1e-3); w = (x1 - x0).clamp(min=1e-3)
    I = lambda v: v[:, :, None]; J = lambda v: v[:, None, :]
    xo = (torch.minimum(I(x1), J(x1)) - torch.maximum(I(x0), J(x0))) / torch.minimum(I(w), J(w))
    yo = (torch.minimum(I(y1), J(y1)) - torch.maximum(I(y0), J(y0))) / torch.minimum(I(h), J(h))
    hg = torch.maximum(J(x0) - I(x1), I(x0) - J(x1)); vg = torch.maximum(J(y0) - I(y1), I(y0) - J(y1))
    return torch.stack([xo.clamp(-20, 1), yo.clamp(-20, 1), hg.clamp(-20, 50), vg.clamp(-20, 50), (J(x0) - I(x0)).clamp(-50, 50) / 5, (J(x1) - I(x1)).clamp(-50, 50) / 5,
                        torch.log(J(h) / I(h)), ((J(y0) + J(y1)) - (I(y0) + I(y1))).clamp(-100, 100) / 10], -1)


class Net(nn.Module):
    def __init__(s, nf=83, nc=12, d=128, layers=4, ff=256, heads=4, pd=64, nfreq=8):
        super().__init__()
        s.pd = pd
        s.freq = nn.Parameter(2 ** torch.arange(nfreq).float() * 3.14159, requires_grad=False)
        s.inp = nn.Sequential(nn.Linear(nf + 6 * 2 * nfreq, d), nn.GELU(), nn.Linear(d, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, 0.1, batch_first=True, norm_first=True, activation="gelu"), layers, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d); s.cls = nn.Linear(d, nc); s.q = nn.Linear(d, pd); s.k = nn.Linear(d, pd)
        s.geo = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(s, F, pos, box, mask):
        e = pos[..., None] * s.freq; e = torch.cat([e.sin(), e.cos()], -1).flatten(2)
        h = s.norm(s.enc(s.inp(torch.cat([F, e], -1)), src_key_padding_mask=mask))
        q, k = s.q(h), s.k(h); pl = q @ k.transpose(1, 2) / s.pd ** 0.5
        return s.cls(h), pl + s.geo(_pair_geo(box)).squeeze(-1)


_M = {}
def load(path=WEIGHTS):
    if path not in _M:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = Net(ck["nf"], ck["nc"]); net.load_state_dict(ck["sd"]); net.eval()
        _M[path] = (net, ck["mu"].numpy(), ck["sdv"].numpy())
    return _M[path]


def predict(F, B, W, H, path=WEIGHTS):
    net, mu, sd = load(path); W, H = float(W), float(H)
    hm = max(float(np.median(B[:, 3] - B[:, 1])), 1e-3)
    pos = np.column_stack([B[:, 0] / W, B[:, 1] / H, B[:, 2] / W, B[:, 3] / H, (B[:, 0] + B[:, 2]) / 2 / W, (B[:, 1] + B[:, 3]) / 2 / H]).astype(np.float32)
    x = [torch.from_numpy(a)[None] for a in (((F - mu) / sd).astype(np.float32), pos, (B / hm).astype(np.float32))]
    with torch.inference_mode():
        cl, pl = net(*x, torch.zeros(1, len(B), dtype=torch.bool))
    return cl[0].softmax(-1).numpy(), torch.sigmoid(pl[0]).numpy()


def avg_linkage(P, cut=CUT):
    n = len(P)
    if n == 1: return np.zeros(1, int)
    D = (1 - (P + P.T) / 2).clip(0, 1).astype(np.float64); np.fill_diagonal(D, np.inf); t = 1 - cut
    size = np.ones(n); lab = np.arange(n); rmin = D.min(1); rarg = D.argmin(1)
    while True:
        i = int(rmin.argmin()); j = int(rarg[i])
        if not rmin[i] <= t: break
        new = (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j]); new[i] = new[j] = np.inf
        D[i] = new; D[:, i] = new; D[j] = np.inf; D[:, j] = np.inf; size[i] += size[j]; lab[lab == j] = i
        rmin[j] = np.inf
        for k in np.nonzero((rarg == i) | (rarg == j))[0].tolist() + [i]:
            if np.isfinite(rmin[k]) or k == i: rarg[k] = D[k].argmin(); rmin[k] = D[k, rarg[k]]
        b = new < rmin; rmin[b] = new[b]; rarg[b] = i
    return lab


def smooth(cp, blk):
    out = cp.argmax(1).copy(); lp = np.log(cp + 1e-6)
    for b in np.unique(blk):
        m = blk == b; out[m] = lp[m].sum(0).argmax()
    return out


def rows_of(B):
    x0, y0, x1, y1 = B.T; h = y1 - y0; cy = (y0 + y1) / 2; rows = []
    for k in sorted(range(len(B)), key=lambda k: (cy[k], x0[k])):
        for r in reversed(rows[-8:]):
            if abs(cy[k] - r[0]) < 0.35 * min(h[k], r[1]): r[2].append(k); break
        else: rows.append([cy[k], h[k], [k]])
    return [sorted(r[2], key=lambda k: x0[k]) for r in rows]


def _xycut(ids, B):
    if len(ids) <= 1: return list(ids)
    bx = B[ids]
    for axis in (0, 1):
        lo, hi = bx[:, axis], bx[:, axis + 2]; o = np.argsort(lo); reach = np.maximum.accumulate(hi[o])
        gaps = lo[o][1:] - reach[:-1]
        if (gaps > 0).any():
            c = int(np.argmax(gaps)) + 1
            return _xycut([ids[k] for k in o[:c]], B) + _xycut([ids[k] for k in o[c:]], B)
    return [ids[k] for k in np.lexsort((bx[:, 0], bx[:, 1]))]


def block_order(B, blk):
    ub = np.unique(blk); bb = np.array([[B[blk == b, 0].min(), B[blk == b, 1].min(), B[blk == b, 2].max(), B[blk == b, 3].max()] for b in ub])
    out = []
    for k in _xycut(list(range(len(ub))), bb):
        ids = np.nonzero(blk == ub[k])[0]; out.append((ub[k], [[int(ids[m]) for m in r] for r in rows_of(B[ids])]))
    return out


def page_blocks(d, W, H, path=WEIGHTS, timing=None):
    import time
    t0 = time.perf_counter(); rows, tx, B, cf = units(d)
    if not rows: return []
    t1 = time.perf_counter(); F = features(B, tx, cf, W, H)
    t2 = time.perf_counter(); cp, pp = predict(F, B, W, H, path)
    t3 = time.perf_counter(); blk = avg_linkage(pp); cls = smooth(cp, blk); out = []
    for b, rr in block_order(B, blk):
        us = [u for r in rr for u in r]; c = int(cls[us[0]])
        out.append({"label": CLASSES[c], "conf": float(cp[us, c].mean()), "rows": rr, "units": us})
    t4 = time.perf_counter()
    if timing is not None: timing.update(units=t1 - t0, features=t2 - t1, net=t3 - t2, decode=t4 - t3, n_units=len(rows))
    for o in out: o["unit_rows"] = [rows[u] for u in o["units"]]; o["unit_text"] = [tx[u] for u in o["units"]]
    return out


def block_text(blocks):
    text = "\n\n".join("\n".join(" ".join(b["unit_text"][b["units"].index(u)] for u in r) for r in b["rows"]) for b in blocks)
    text = fastpipe.twin_fix(text) if fastpipe.TWINS else text
    return fastpipe.script_fix(text) if fastpipe.SCRIPT else text
