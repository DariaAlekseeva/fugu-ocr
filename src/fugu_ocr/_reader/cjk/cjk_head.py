import io, math, os, random, time, json, glob, re, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import charnet2 as C, lineread as L, lineB as B
import cjknorm as N


class CJKHead(nn.Module):
    def __init__(s, K, d=256, nb=4, hs=8, wa=96, wc=384):
        super().__init__(); s.hs = hs; s.K = K
        s.ea = nn.Conv1d(wa * hs, d, 1); s.ec = nn.Conv1d(wc * 2, d, 1); s.blocks = nn.ModuleList([L.Block(d) for _ in range(nb)])
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K + 2))
    def strips(s, fa, fc, G_):
        return L.LineReader.strips(s, fa, fc, G_, None)
    def forward(s, za, zc, T):
        x = F.hardswish(s.ea(za) + s.ec(zc)).transpose(1, 2); m = (torch.arange(x.shape[1], device=x.device)[None] < T[:, None]).float()[..., None]; x = x * m
        for bl in s.blocks: x = bl(x, m)
        return s.out(x)

class Vocab:
    def __init__(s, chars): s.chars = list(chars); s.idx = {c: i + 1 for i, c in enumerate(s.chars)}; s.K = len(s.chars); s.space = s.K + 1
    def seq(s, lab, rows):
        out = []
        for k, i in enumerate(rows):
            j = s.idx.get(N.fold(chr(int(lab[i, 0]))))
            if j is None: return None
            out.append(j)
            if k < len(rows) - 1 and lab[i, 5] == 1: out.append(s.space)
        return out
    def text(s, seq): return "".join(" " if k == s.space else s.chars[k - 1] for k in seq if 0 < k <= s.space)


def decode(lg, T, V):
    k = lg.argmax(-1).cpu().numpy(); out = []
    for r, t in zip(k, T.tolist()):
        r = r[:t]; keep = (r != 0) & np.r_[True, r[1:] != r[:-1]]; out.append(V.text(r[keep].tolist()).strip())
    return out

def run_lines(trunk, head, x, Gs, half=True):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
        fa, fc = trunk.trunk_lite(x)
    zs = [head.strips(fa[i:i + 1].float(), fc[i:i + 1].float(), g) for i, g in enumerate(Gs) if len(g)]
    Tm = max(int(z[2].max()) for z in zs); pad = lambda t: F.pad(t, (0, Tm - t.shape[-1]))
    za = torch.cat([pad(z[0]) for z in zs]); zc = torch.cat([pad(z[1]) for z in zs]); T = torch.cat([z[2] for z in zs])
    with torch.autocast("cuda", dtype=torch.float16, enabled=half): lg = head(za, zc, T)
    return lg, T


@torch.no_grad()
def read_true(trunk, head, a, lines, V, dev="cuda"):
    H, W = a.shape; x = torch.from_numpy(np.pad(a, ((0, (-H) % 32), (0, (-W) % 32)), constant_values=255)).to(dev)[None, None].float() / 255
    out = []
    for s0 in range(0, len(lines), 256):
        g = [(aa, b, h, x0 - 0.25 * h, x1 + 0.25 * h, L.steps(h, x0, x1, 0.25 * h)) for aa, b, h, x0, x1 in lines[s0:s0 + 256]]
        lg, T = run_lines(trunk, head, x, [torch.tensor(g, dtype=torch.float32, device=dev)], half=dev == "cuda"); out += decode(lg, T, V)
    return out


def load_head(path, dev="cuda", which="ema"):
    ck = C.load_checkpoint(path); h = CJKHead(**ck["cfg"]); h.load_state_dict(ck[which]); return h.to(dev).eval(), Vocab(ck["vocab"])

@torch.no_grad()
def route_p(trunk, fa, fc, lines, R, dev="cuda"):
    G_ = torch.tensor([(aa, b, h, x0 - 0.25 * h, x1 + 0.25 * h, L.steps(h, x0, x1, 0.25 * h)) for aa, b, h, x0, x1 in lines], dtype=torch.float32, device=dev)
    za, zc, T = trunk.strips(fa.float(), fc.float(), G_, None); mask = (torch.arange(za.shape[2], device=dev)[None] < T[:, None]).float()[..., None]
    v = torch.cat([za, zc], 1).transpose(1, 2); f = torch.cat([(v * mask).sum(1) / mask.sum(1), (v - (1 - mask) * 1e4).amax(1)], 1).cpu().numpy()
    z = ((f - R["mu"]) / R["sd"]) @ R["W"].T + R["b"]; z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
