import io, math, os, random, time, json, glob, re, collections
import numpy as np
try: import torch, torch.nn as nn, torch.nn.functional as F
except ImportError: from notorch import torch, nn, F
import charnet2 as C

R, HS = 8, 8
MAXL, MAXT = 64, 160

def lines_of(lab):
    out, cur = [], []
    def close():
        if cur: out.append((list(cur), bool((lab[cur[:-1], 5] >= 0).all()) if len(cur) > 1 else True))
    for i, r in enumerate(lab):
        if r[0] < 0: close(); cur = []; continue
        if cur:
            p = lab[cur]; h = float(np.median(p[:, 4] - p[:, 2])); cy = float(np.median((p[:, 2] + p[:, 4]) / 2))
            if abs((r[2] + r[4]) / 2 - cy) > 0.5 * h or r[1] < p[-1, 3] - 0.5 * h or r[1] - p[-1, 3] > 3 * h: close(); cur = []
        cur.append(i)
    close(); return out

def geom(lab, rows):
    p = lab[rows]; cx = (p[:, 1] + p[:, 3]) / 2; cy = (p[:, 2] + p[:, 4]) / 2; h = float(np.median(p[:, 4] - p[:, 2]))
    b = 0.0
    if len(p) >= 3 and np.ptp(cx) > 2 * h: b = float(np.clip(np.polyfit(cx, cy, 1)[0], -0.12, 0.12))
    a = float(np.median(cy - b * cx)); return a, b, h, float(p[:, 1].min()), float(p[:, 3].max())

def seq_of(lab, rows):
    s = []
    for k, i in enumerate(rows):
        s.append(int(lab[i, 0]))
        if k < len(rows) - 1 and lab[i, 5] == 1: s.append(C.NCLS)
    return s

def text_of(seq): return "".join(" " if k == C.NCLS else C.CHARS[k] for k in seq)

def steps(h, x0, x1, pad):
    return max(2, math.ceil((x1 - x0 + 2 * pad) / h * R))

def need(seq):
    return len(seq) + sum(1 for i in range(len(seq) - 1) if seq[i] == seq[i + 1])

def crop_lines(lab, H, W, rng=None):
    G = np.zeros((MAXL, 6), np.float32); S = np.zeros((MAXL, MAXT), np.int64); N = np.zeros(MAXL, np.int64); n = 0; short = 0
    for rows, known in lines_of(lab):
        if not known or len(rows) < 2 or n >= MAXL: continue
        a, b, h, x0, x1 = geom(lab, rows); p = lab[rows]
        if x0 < 2 or x1 > W - 2 or p[:, 2].min() < 2 or p[:, 4].max() > H - 2 or h < 4: continue
        s = seq_of(lab, rows)
        if len(s) > MAXT: continue
        pad = 0.25 * h
        if rng is not None:
            a += rng.uniform(-0.08, 0.08) * h; h *= rng.uniform(0.9, 1.12); pad = rng.uniform(0.1, 0.5) * h; x0 += rng.uniform(-0.15, 0.15) * h; x1 += rng.uniform(-0.15, 0.15) * h
        T = steps(h, x0, x1, pad)
        if T < need(s): short += 1; T = need(s)
        G[n] = (a, b, h, x0 - pad, x1 + pad, T); S[n, :len(s)] = s; N[n] = len(s); n += 1
    return G, S, N, short

class Block(nn.Module):
    def __init__(s, d, k=9):
        super().__init__(); s.n = nn.LayerNorm(d); s.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d); s.up = nn.Linear(d, 2 * d)
        s.se = nn.Sequential(nn.Linear(2 * d, d // 2), nn.ReLU(), nn.Linear(d // 2, 2 * d), nn.Sigmoid()); s.down = nn.Linear(2 * d, d)
    def forward(s, x, m):
        y = s.dw(s.n(x).transpose(1, 2)).transpose(1, 2); y = F.hardswish(s.up(y))
        g = s.se((y * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)); return (x + s.down(y * g)) * m

class LineReader(nn.Module):
    def __init__(s, d=128, nb=4, hs=HS, size="medium"):
        super().__init__(); s.net = C.CharNet2(size, 32, wend=True); s.hs = hs; w = C.SIZES[size][0]; s.w = w
        s.ea = nn.Conv1d(w[0] * hs, d, 1); s.ec = nn.Conv1d(w[2] * 2, d, 1); s.blocks = nn.ModuleList([Block(d) for _ in range(nb)])
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C.NCLS + 1))
    def trunk_lite(s, x):
        n = s.net; a = n.s1(n.stem(x)); b = n.s2(a); c = n.attn(n.s3(b))
        b = b + F.interpolate(n.u2(c), size=b.shape[-2:], mode="nearest")
        a = n.rowmix(n.m(a + F.interpolate(n.u1(b), size=a.shape[-2:], mode="nearest")))
        return a, c
    def trunk(s, x):
        a, c = s.trunk_lite(x)
        return a, c, s.net.cls(a), s.net.reg(a)
    def strips(s, fa, fc, G, img):
        T = G[:, 5].long(); Tm = int(T.max()); j = torch.arange(Tm, device=G.device, dtype=torch.float32)[None]
        a, b, h, x0, x1 = (G[:, k:k + 1] for k in range(5))
        xs = x0 + (j + 0.5) * (x1 - x0) / T[:, None].float(); yc = a + b * xs
        def samp(f, stride, offs):
            H, W = f.shape[-2:]; u = ((xs - 0.5) / stride * 2 + 1) / W - 1
            ys = yc[:, None, :] + offs[None, :, None] * h[:, :, None]
            v = ((ys - 0.5) / stride * 2 + 1) / H - 1
            g = torch.stack([u[:, None, :].expand_as(v), v], -1).reshape(1, -1, Tm, 2)
            o = F.grid_sample(f.float(), g, mode="bilinear", padding_mode="zeros", align_corners=False)
            return o.reshape(f.shape[1], len(G), len(offs), Tm).permute(1, 0, 2, 3).reshape(len(G), -1, Tm)
        oa = torch.linspace(-0.75, 0.75, s.hs * 2 + 1, device=G.device)[1::2]
        oc = torch.tensor([-0.3, 0.3], device=G.device)
        return samp(fa, 4, oa), samp(fc, 16, oc), T
    def head(s, za, zc, T):
        x = F.hardswish(s.ea(za) + s.ec(zc)).transpose(1, 2); m = (torch.arange(x.shape[1], device=x.device)[None] < T[:, None]).float()[..., None]; x = x * m
        for bl in s.blocks: x = bl(x, m)
        return s.out(x)
    def forward(s, x, G):
        fa, fc, cl, rg = s.trunk(x); idx = torch.nonzero(G[:, :, 5] > 0); zs = []
        for i in idx[:, 0].unique().tolist():
            gi = G[i][G[i, :, 5] > 0]; zs.append(s.strips(fa[i:i + 1], fc[i:i + 1], gi, x.shape[-2:]))
        if not zs: return cl, rg, None, None, idx
        Tm = max(int(z[2].max()) for z in zs); pad = lambda t: F.pad(t, (0, Tm - t.shape[-1]))
        za = torch.cat([pad(z[0]) for z in zs]); zc = torch.cat([pad(z[1]) for z in zs]); T = torch.cat([z[2] for z in zs])
        return cl, rg, s.head(za, zc, T), T, idx

def ctc(lg, T, S, N, idx):
    s = S[idx[:, 0], idx[:, 1]]; n = N[idx[:, 0], idx[:, 1]]; tgt = s[torch.arange(s.shape[1], device=s.device)[None] < n[:, None]]
    return F.ctc_loss(lg.float().log_softmax(-1).transpose(0, 1), tgt, T, n, blank=0, reduction="mean", zero_infinity=True)

def decode(lg, T, space_bias=0.0):
    if space_bias: lg = lg.clone(); lg[..., C.NCLS] += space_bias
    k = lg.argmax(-1).cpu().numpy(); out = []
    for r, t in zip(k, T.tolist()):
        r = r[:t]; keep = (r != 0) & np.r_[True, r[1:] != r[:-1]]; out.append(text_of(r[keep].tolist()).strip())
    return out

def load(path, dev="cuda", which="ema"):
    ck = torch.load(path, map_location="cpu"); m = LineReader(**ck.get("cfg", {})); m.load_state_dict(ck[which]); return m.to(dev).eval()

def init_from(m, path):
    ck = torch.load(path, map_location="cpu"); sd = ck["state"]
    if sd["reg.weight"].shape[0] == 4: sd["reg.weight"] = torch.cat([sd["reg.weight"], torch.zeros_like(sd["reg.weight"][:1])]); sd["reg.bias"] = torch.cat([sd["reg.bias"], torch.zeros(1)])
    sd = C.expand_head({k: v for k, v in sd.items() if not k.startswith("ctc.")}, bias=-3.0, vocab=ck.get("vocab")); m.net.load_state_dict(sd, strict=True)

@torch.no_grad()
def read_lines(m, a, lines, dev="cuda", half=True, chunk=256):
    H, W = a.shape; x = torch.from_numpy(np.pad(a, ((0, (-H) % 32), (0, (-W) % 32)), constant_values=255)).to(dev)[None, None]
    x = (x.half() if half else x.float()) / 255
    with torch.autocast("cuda", dtype=torch.float16, enabled=half and dev == "cuda"): fa, fc = m.trunk_lite(x)
    out = []
    for s in range(0, len(lines), chunk):
        g = []
        for (aa, b, h, x0, x1) in lines[s:s + chunk]: pad = 0.25 * h; g.append((aa, b, h, x0 - pad, x1 + pad, steps(h, x0, x1, pad)))
        G = torch.tensor(g, dtype=torch.float32, device=dev); za, zc, T = m.strips(fa, fc, G, x.shape[-2:])
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and dev == "cuda"): lg = m.head(za, zc, T)
        out += decode(lg, T)
    return out

def _lab(l): return np.concatenate([np.array([C.cls_of(c) if c >= 0 else -1 for c in l[:, 0]], np.float32)[:, None], l[:, 1:5], l[:, 5:6] if l.shape[1] > 5 else np.full((len(l), 1), -1, np.float32)], 1)

def _exclude():
    import sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labels")); import exclude; return exclude

def _kept(keep, ds): ds.keep = keep; return ds

class Pages(torch.utils.data.IterableDataset):
    def __init__(s, files, weights, size=(1024, 1280), **kw): s.files, s.weights, s.size, s.kw = files, weights, size, kw
    def __iter__(s):
        from PIL import Image
        info = torch.utils.data.get_worker_info(); rng = random.Random((info.id if info else 0) * 7919 + time.time_ns() + os.getpid()); np.random.seed(rng.randrange(1 << 30)); cache = collections.OrderedDict()
        while True:
            f = rng.choices(s.files, s.weights)[0]
            if f not in cache:
                z = np.load(f, allow_pickle=True); k = getattr(s, "keep", {}).get(f); cache[f] = (z["imgs"], z["labs"]) if k is None else (z["imgs"][k], z["labs"][k])
                if len(cache) > 10: cache.popitem(last=False)
            imgs, labs = cache[f]
            for _ in range(6):
                i = rng.randrange(len(imgs)); im = Image.open(io.BytesIO(np.asarray(imgs[i], dtype=np.uint8).tobytes())); im.load()
                a, l = C.augment(im.convert("L"), _lab(np.asarray(labs[i], np.float32)), size=s.size, rng=rng, **s.kw); cm, rg = C.targets(l, *a.shape)
                G, S, N, short = crop_lines(l, *a.shape, rng=rng)
                yield torch.from_numpy(a)[None], torch.from_numpy(cm), torch.from_numpy(rg), torch.from_numpy(G), torch.from_numpy(S), torch.from_numpy(N), torch.tensor(short)

def val_set(files, n=48, size=(1024, 1280)):
    from PIL import Image
    rng = random.Random(0); out = []
    while len(out) < n:
        for f in files:
            z = np.load(f, allow_pickle=True); i = rng.randrange(len(z["imgs"])); im = Image.open(io.BytesIO(np.asarray(z["imgs"][i], dtype=np.uint8).tobytes())).convert("L"); lab = _lab(np.asarray(z["labs"][i], np.float32))
            lab = lab[lab[:, 0] >= 0] if False else lab
            H, W = size; ok = lab[lab[:, 0] >= 0]
            if not len(ok): continue
            j = rng.randrange(len(ok)); x0 = int(min(max(ok[j, 1] - W / 2, 0), max(im.width - W, 0))); y0 = int(min(max(ok[j, 2] - H / 2, 0), max(im.height - H, 0)))
            c = Image.new("L", (W, H), 255); c.paste(im, (-x0, -y0)); l = lab.copy(); l[:, [1, 3]] -= x0; l[:, [2, 4]] -= y0
            cx = (l[:, 1] + l[:, 3]) / 2; cy = (l[:, 2] + l[:, 4]) / 2; l = l[(cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)]
            G, S, N, _ = crop_lines(l, H, W); out.append((np.asarray(c, np.float32)[None] / 255, G, S, N))
            if len(out) >= n: break
    return [torch.from_numpy(np.stack([o[k] for o in out])) for k in range(4)]

def edits(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

@torch.no_grad()
def quick_eval(m, ev, dev):
    m.eval(); e = n = ok = lines = 0; loss = 0.0
    for i in range(0, len(ev[0]), 8):
        x, G, S, N = (t[i:i + 8].to(dev) for t in ev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): _, _, lg, T, idx = m(x, G)
        if lg is None: continue
        loss += float(ctc(lg, T, S, N, idx)) * len(idx)
        for t, (b, l) in zip(decode(lg, T), idx.tolist()):
            g = text_of(S[b, l, :N[b, l]].tolist()); e += edits(t, g); n += len(g); ok += t == g; lines += 1
    m.train(); return {"eval_ctc": loss / max(lines, 1), "eval_cer": e / max(n, 1), "eval_lines_exact": ok / max(lines, 1), "eval_lines": lines}

def train(data, out, steps, batch=16, workers=14, lr=7e-4, only=None, boost=None, init=None, log=None, saved=None, cell=1.0, dev="cuda", size=(1024, 1280), trunk="medium", **aug):
    files = sorted(glob.glob(f"{data}/train/*.npz"))
    if only: files = [f for f in files if re.search(only, os.path.basename(f))]
    files, weights, keep = _exclude().select(files)
    for rule in [r for r in (boost or "").split(",") if r]:
        pat, k = rule.split("="); weights = [w * float(k) if re.search(pat, os.path.basename(f)) else w for f, w in zip(files, weights)]
    print(len(files), "documents", flush=True)
    dl = iter(torch.utils.data.DataLoader(_kept(keep, Pages(files, weights, size, **aug)), batch_size=batch, num_workers=workers, persistent_workers=workers > 0, prefetch_factor=4 if workers else None))
    m = LineReader(size=trunk)
    if init: init_from(m, init)
    m = m.to(dev); ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda"); vf = sorted(glob.glob(f"{data}/val/*.npz"))
    if only: vf = [f for f in vf if re.search(only, os.path.basename(f))]
    ev = val_set(vf, size=size); t0 = time.time(); run = None; nshort = nlines = 0
    print("params", sum(p.numel() for p in m.parameters()), "trunk+cell heads", sum(p.numel() for p in m.net.parameters()), flush=True)
    for step in range(1, steps + 1):
        x, cm, rg, G, S, N, short = (t.to(dev) for t in next(dl)); nshort += int(short.sum()); nlines += int((N > 0).sum())
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): cl, reg, lg, T, idx = m(x, G)
        lc, parts = C.loss_fn(cl, reg, cm, rg); lt = ctc(lg, T, S, N, idx) if lg is not None else lc * 0
        loss = cell * lc + lt
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); ema.update_parameters(m)
        cur = (float(lt), float(lc)); run = cur if run is None else tuple(0.98 * a + 0.02 * b for a, b in zip(run, cur))
        if step % 1000 == 0 or step == steps or (step % 50 == 0 and step <= 200):
            r = {"step": step, "train_ctc": run[0], "train_cell": run[1], "short_lines": nshort / max(nlines, 1), "lines_per_batch": nlines / step, "minutes": (time.time() - t0) / 60, "it_s": step / (time.time() - t0)}
            if step % 1000 == 0 or step == steps: r.update(quick_eval(m, ev, dev)); r.update({"ema_" + k: v for k, v in quick_eval(ema.module, ev, dev).items()})
            print(json.dumps(r), flush=True)
            if log: log(json.dumps(r))
        if step % 4000 == 0 or step == steps:
            torch.save({"cfg": {"size": trunk} if trunk != "medium" else {}, "R": R, "HS": HS, "state": m.state_dict(), "ema": ema.module.state_dict(), "step": step, "vocab": list(C.VOCAB)}, out)
            if saved: saved(out)
    return out
