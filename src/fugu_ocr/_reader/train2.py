import glob, io, json, os, random, re, time, collections
import numpy as np
try: import torch
except ImportError: from notorch import torch
from PIL import Image
from charnet2 import CharNet2, augment, targets, loss_fn, cls_of, char_of, candidates, CHARS, STRIDE

def _lab(l): return np.concatenate([np.array([cls_of(c) if c >= 0 else -1 for c in l[:, 0]], np.float32)[:, None], l[:, 1:5], l[:, 5:6] if l.shape[1] > 5 else np.full((len(l), 1), -1, np.float32)], 1)

def _exclude():
    import sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".", "labels")); import exclude; return exclude

def _kept(keep, ds): ds.keep = keep; return ds

class Pages(torch.utils.data.IterableDataset):
    def __init__(s, files, weights, recolour, smin, smax, scan=0.0, big=0.0, wide=False): s.files, s.weights, s.kw = files, weights, dict(recolour=recolour, smin=smin, smax=smax, scan=scan, big=big, wide=wide)
    def __iter__(s):
        import charnet2; charnet2.THIN = float(os.environ.get('CHARNET_THIN', '1')); charnet2.ACCENT = float(os.environ.get('CHARNET_ACCENT', '1')); charnet2.RING = float(os.environ.get('CHARNET_RING', '0')); charnet2.RING_WEND = os.environ.get('CHARNET_RING_WEND', '0') == '1'; charnet2.CTC = float(os.environ.get('CHARNET_CTC', '0'))
        info = torch.utils.data.get_worker_info(); rng = random.Random((info.id if info else 0) * 7919 + time.time_ns() + os.getpid()); np.random.seed(rng.randrange(1 << 30)); cache = collections.OrderedDict()
        while True:
            f = rng.choices(s.files, s.weights)[0]
            if f not in cache:
                z = np.load(f, allow_pickle=True); k = getattr(s, "keep", {}).get(f); cache[f] = (z["imgs"], z["labs"]) if k is None else (z["imgs"][k], z["labs"][k])
                if len(cache) > 10: cache.popitem(last=False)
            imgs, labs = cache[f]
            for _ in range(6):
                i = rng.randrange(len(imgs)); im = Image.open(io.BytesIO(np.asarray(imgs[i], dtype=np.uint8).tobytes())); im.load()
                a, l = augment(im.convert("L"), _lab(np.asarray(labs[i], np.float32)), rng=rng, **s.kw); cm, rg = targets(l, *a.shape)
                if rg.shape[0] != (7 if charnet2.RING else 6): raise RuntimeError(f'target channels {rg.shape} with RING={charnet2.RING} in pid {os.getpid()}')
                if charnet2.CTC: yield (torch.from_numpy(a)[None], torch.from_numpy(cm), torch.from_numpy(rg), *(torch.from_numpy(v) for v in charnet2.line_targets(l)))
                else: yield torch.from_numpy(a)[None], torch.from_numpy(cm), torch.from_numpy(rg)

def val_crops(files, n=160):
    rng = random.Random(0); xs, cms, rgs = [], [], []
    while len(xs) < n:
        for f in files:
            z = np.load(f, allow_pickle=True); i = rng.randrange(len(z["imgs"])); im = Image.open(io.BytesIO(np.asarray(z["imgs"][i], dtype=np.uint8).tobytes())).convert("L"); lab = _lab(np.asarray(z["labs"][i], np.float32))
            H, W = 1024, 1280; j = rng.randrange(len(lab)); x0 = int(min(max(lab[j, 1] - W / 2, 0), max(im.width - W, 0))); y0 = int(min(max(lab[j, 2] - H / 2, 0), max(im.height - H, 0)))
            c = Image.new("L", (W, H), 255); c.paste(im, (-x0, -y0)); l = lab.copy(); l[:, [1, 3]] -= x0; l[:, [2, 4]] -= y0
            cx = (l[:, 1] + l[:, 3]) / 2; cy = (l[:, 2] + l[:, 4]) / 2; l = l[(cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)]; cm, rg = targets(l, H, W)
            xs.append(np.asarray(c, np.float32) / 255); cms.append(cm); rgs.append(rg)
            if len(xs) >= n: break
    return torch.from_numpy(np.stack(xs))[:, None], torch.from_numpy(np.stack(cms)), torch.from_numpy(np.stack(rgs))

@torch.no_grad()
def quick_eval(net, ev, dev):
    net.eval(); tot = np.zeros(3); n = found = right = 0
    for i in range(0, len(ev[0]), 16):
        x, cm, rg = (t[i:i + 16].to(dev) for t in ev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): logits, reg = net(x.to(memory_format=torch.channels_last))
        _, parts = loss_fn(logits, reg, cm, rg); k = int((cm > 0).sum()); tot += np.array(parts) * k; n += k
        pred = logits.argmax(1); pos = cm > 0; found += int((pred[pos] > 0).sum()); right += int((pred[pos] == cm[pos]).sum())
    net.train(); p, b, r = tot / max(n, 1)
    return {"eval_loss": float(p + b + r), "eval_found": found / max(n, 1), "eval_right": right / max(n, 1)}

def train(data, out, size, steps, batch=16, workers=14, lr=2e-3, recolour=0.3, smin=0.7, smax=1.4, only=None, log=None, saved=None, init=None, stem=32, thin=1.0, boost=None, scan=0.0, big=0.0, wend=False, attn=0, wide=False, newbias=-3.0, accent=1.0, ring=0.0, rowmix=0, ringwend=False, ctc=0.0, ctc_start=0):
    import charnet2; charnet2.RING = ring; os.environ['CHARNET_RING'] = str(ring); charnet2.RING_WEND = ringwend; os.environ['CHARNET_RING_WEND'] = '1' if ringwend else '0'; charnet2.CTC = ctc; os.environ['CHARNET_CTC'] = str(ctc); charnet2.THIN = thin; os.environ['CHARNET_THIN'] = str(thin); charnet2.ACCENT = accent; os.environ['CHARNET_ACCENT'] = str(accent)
    dev = "cuda"; files = sorted(glob.glob(f"{data}/train/*.npz"))
    if only: files = [f for f in files if re.search(only, os.path.basename(f))]
    files, weights, keep = _exclude().select(files); print(len(files), "documents", sum(weights), "pages", flush=True)
    for rule in [r for r in (boost or "").split(",") if r]:
        pat, k = rule.split("="); weights = [w * float(k) if re.search(pat, os.path.basename(f)) else w for f, w in zip(files, weights)]
    dl = iter(torch.utils.data.DataLoader(_kept(keep, Pages(files, weights, recolour, smin, smax, scan, big, wide)), batch_size=batch, num_workers=workers, persistent_workers=True, prefetch_factor=4))
    net = CharNet2(size, stem, wend, attn, rowmix, ctc > 0)
    if init:
        ck0 = torch.load(init, map_location="cpu"); sd = {k: v for k, v in ck0["state"].items() if not (k.startswith("ctc.") and k in net.state_dict() and v.shape != net.state_dict()[k].shape)};
        sd = {**{k: v for k, v in net.state_dict().items() if k.startswith(("attn.", "rowmix.", "ctc."))}, **sd}
        if wend and sd["reg.weight"].shape[0] == 4:
            sd["reg.weight"] = torch.cat([sd["reg.weight"], torch.zeros_like(sd["reg.weight"][:1])]); sd["reg.bias"] = torch.cat([sd["reg.bias"], torch.zeros(1)])
        import charnet2; net.load_state_dict(charnet2.expand_head(sd, bias=newbias, vocab=ck0.get("vocab")))
    net = net.to(dev).to(memory_format=torch.channels_last); ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(); ev = val_crops(sorted(glob.glob(f"{data}/val/*.npz"))); t0 = time.time(); run = None
    for step in range(1, steps + 1):
        bt = next(dl); x, cm, rg = bt[:3]; x = x.to(dev).to(memory_format=torch.channels_last); cm = cm.to(dev); rg = rg.to(dev)
        with torch.autocast("cuda", dtype=torch.float16): logits, reg = net(x)
        loss, parts = loss_fn(logits, reg, cm, rg)
        if ctc > 0 and step > ctc_start: lc = charnet2.ctc_loss_batched(net._ctc, *(t.to(dev) for t in bt[3:])); loss = loss + ctc * lc; parts = parts + (float(lc.detach()),)
        elif ctc > 0: parts = parts + (0.0,)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); ema.update_parameters(net)
        run = parts if run is None else tuple(0.98 * a + 0.02 * b for a, b in zip(run, parts))
        if step % 1000 == 0 or step == steps:
            m = {"step": step, "train_loss": sum(run), "minutes": (time.time() - t0) / 60, "it_s": step / (time.time() - t0), **quick_eval(net, ev, dev), **{"ema_" + k: v for k, v in quick_eval(ema.module, ev, dev).items()}}
            print(json.dumps(m), flush=True)
            if log: log(json.dumps(m))
        if step % 5000 == 0 or step == steps:
            torch.optim.swa_utils.update_bn(((ev[0][i:i + 16].to(dev),) for i in range(0, 64, 16)), ema) if False else None
            torch.save({"size": size, "stem": stem, "wend": wend, "attn": attn, "rowmix": rowmix, "ctc": ctc > 0, "vocab": list(__import__("charnet2").VOCAB), "state": net.state_dict(), "ema": ema.module.state_dict(), "step": step}, out)
            if saved: saved(out)
    return out

def load(path, dev="cuda", which="state"):
    import charnet2
    ck = charnet2.load_checkpoint(path); net = CharNet2(ck["size"], ck.get("stem", 32), ck.get("wend", False), ck.get("attn", 0), ck.get("rowmix", 0), ck.get("ctc", False)); net.load_state_dict(charnet2.expand_head(ck[which], bias=-30.0, vocab=ck.get("vocab"))); return net.to(dev).eval()

@torch.no_grad()
def read_page(net, a, dev="cuda", half=True, thr=0.3):
    import fastpipe
    H, W = a.shape; ph, pw = (-H) % 32, (-W) % 32
    x = torch.from_numpy(np.pad(a, ((0, ph), (0, pw)), constant_values=255)).to(dev)[None, None]; x = (x.half() if half else x.float()) / 255
    lg, rg = net(x); r = candidates(lg, rg, thr).cpu().numpy()[:, 1:]; r[:, 2:6] /= 2
    return fastpipe.dedupe_fast(r[np.argsort(-r[:, 1], kind="stable")].astype(np.float32))


@torch.no_grad()
def read_page_zoom(net, a, dev="cuda", half=True, thr=0.3, small=None, tile=256, margin=32, zoom=2.0, stats=None, big=float(os.environ.get('READ_BIG', '40')), raw_rule=False, big_conf=0.3, keep_first=False):
    import fastpipe, torch.nn.functional as F
    H, W = a.shape; ph, pw = (-H) % 32, (-W) % 32
    x = torch.from_numpy(np.pad(a, ((0, ph), (0, pw)), constant_values=255)).to(dev)[None, None]; x = (x.half() if half else x.float()) / 255
    lg, rg = net(x); r = candidates(lg, rg, thr).cpu().numpy()[:, 1:]; d1 = fastpipe.dedupe_fast(r[np.argsort(-r[:, 1], kind="stable")].astype(np.float32))
    ctc0 = getattr(net, "_ctc", None)
    if small is None: small, keep_first = (20.0, False) if len(d1) and float((d1[:, 1] < 0.6).mean()) <= 0.05 else (30.0, True)
    h = d1[:, 5] - d1[:, 3]; cx = (d1[:, 2] + d1[:, 4]) / 2; cy = (d1[:, 3] + d1[:, 5]) / 2; sel = h < small
    gh, gw = -(-x.shape[2] // tile), -(-x.shape[3] // tile); cnt = np.zeros((gh, gw), int); np.add.at(cnt, ((cy[sel] // tile).astype(int).clip(0, gh - 1), (cx[sel] // tile).astype(int).clip(0, gw - 1)), 1)
    tys, txs = np.nonzero(cnt >= 2); parts = []; keep = np.ones(len(d1), bool)
    if raw_rule:
        rs = r[(r[:, 5] - r[:, 3]) < small]; cnt = np.zeros((gh, gw), int); np.add.at(cnt, (((rs[:, 3] + rs[:, 5]) / 2 // tile).astype(int).clip(0, gh - 1), ((rs[:, 2] + rs[:, 4]) / 2 // tile).astype(int).clip(0, gw - 1)), 1); tys, txs = np.nonzero(cnt >= 6)
    if stats is not None: stats["tiles"] += len(tys); stats["cells"] += gh * gw
    if len(tys):
        xp = F.pad(x, (margin, margin + tile, margin, margin + tile), value=1.0); side = tile + 2 * margin
        crops = torch.cat([xp[:, :, ty * tile:ty * tile + side, tx * tile:tx * tile + side] for ty, tx in zip(tys, txs)])
        for s in range(0, len(crops), 16):
            z = F.interpolate(crops[s:s + 16].float(), scale_factor=zoom, mode="bicubic", align_corners=False).clamp(0, 1); z = z.half() if half else z
            lg2, rg2 = net(z); r2 = candidates(lg2, rg2, thr).cpu().numpy()
            for n in range(len(z)):
                ty, tx = tys[s + n], txs[s + n]; q = r2[r2[:, 0] == n, 1:].copy(); q[:, 2:6] = q[:, 2:6] / zoom; q[:, [2, 4]] += tx * tile - margin; q[:, [3, 5]] += ty * tile - margin
                qx = (q[:, 2] + q[:, 4]) / 2; qy = (q[:, 3] + q[:, 5]) / 2
                parts.append(q[(qx >= tx * tile) & (qx < (tx + 1) * tile) & (qy >= ty * tile) & (qy < (ty + 1) * tile) & (q[:, 5] - q[:, 3] < small * 1.3)])
        flagged = np.zeros((gh, gw), bool); flagged[tys, txs] = True
        keep = ~(flagged[(cy // tile).astype(int).clip(0, gh - 1), (cx // tile).astype(int).clip(0, gw - 1)] & sel) | keep_first
    out = np.concatenate([d1[keep]] + parts) if parts else d1; out = out.astype(np.float32)
    if big:
        xh = F.avg_pool2d(x.float(), 2); xh = F.pad(xh, (0, (-xh.shape[3]) % 32, 0, (-xh.shape[2]) % 32), value=1.0); xh = xh.half() if half else xh
        lg3, rg3 = net(xh); r3 = candidates(lg3, rg3, thr).cpu().numpy()[:, 1:]; r3[:, 2:6] *= 2
        b = r3[((r3[:, 5] - r3[:, 3]) >= big) & (r3[:, 1] >= big_conf)]; out = np.concatenate([out[(out[:, 5] - out[:, 3]) < big * 1.25], b]).astype(np.float32)
        if stats is not None: stats["big chars"] += len(b)
    out[:, 2:6] /= 2
    if ctc0 is not None: net._ctc = ctc0
    return fastpipe.dedupe_fast(out[np.argsort(-out[:, 1], kind="stable")])

@torch.no_grad()
def read_page_auto(net, a, dev="cuda", half=True, thr=0.3, big_h=40.0, target_h=26.0, doubt=0.0, low_thr=0.12, info=None, deskew=False, junk=None, scale_only=False, **kw):
    import charnet2, fastpipe
    ang = fastpipe.skew_angle(a) if deskew else 0.0
    if ang: a = fastpipe.rotate_page(a, ang)
    a1 = a.shape
    d = read_page_zoom(net, a, dev, half, thr, **kw); ok = d[d[:, 1] > 0.5] if len(d) else d
    h = float(np.median(ok[:, 5] - ok[:, 3]) * 2) if len(ok) >= 20 else 0.0
    if len(ok) < 20 and (a < 128).mean() > 0.004:
        q = np.asarray(Image.fromarray(a).resize((max(32, a.shape[1] // 4), max(32, a.shape[0] // 4)), Image.LANCZOS)); dq = read_page(net, q, dev, half, thr); okq = dq[dq[:, 1] > 0.5] if len(dq) else dq
        if len(okq) >= 6: h = float(np.median(okq[:, 5] - okq[:, 3]) * 2) * 4
    s = target_h / h if h > big_h else 1.0
    if scale_only:
        if info is not None: info.update(height=h, scale=s, skew=ang, turned=a1)
        return d
    if s < 1:
        a = np.asarray(Image.fromarray(a).resize((max(32, round(a.shape[1] * s)), max(32, round(a.shape[0] * s))), Image.LANCZOS)); d = read_page_zoom(net, a, dev, half, thr, **kw)
    unsure = float((d[:, 1] < 0.6).mean()) if len(d) else 1.0
    foreign = float((d[:, 0] == charnet2.OTHER).mean()) if len(d) else 0.0
    low = doubt > 0 and unsure > doubt and foreign < 0.03
    if low: d = read_page_zoom(net, a, dev, half, low_thr, **kw)
    if info is not None: info["reads"] = 1 + (s < 1) + bool(low)
    d[:, 2:6] /= s
    if junk: d = fastpipe.drop_junk(d, *junk)
    if info is not None: info.update(height=h, scale=s, unsure=unsure, low_bar=bool(low), skew=ang, turned=a1)
    return d

ROT_MIN_CHARS, ROT_MAX_OTHER, ROT_MAX_UNSURE = 30, 0.10, 0.15
ROT_MAX_BARE, ROT_MIN_INK = 0.8, 0.002
ROT_SIZES, ROT_MARGIN, ROT_FLOOR, ROT_GUARD = (0.75, 1.5), 1.5, 5.0, 0.35

@torch.no_grad()
def bare_ink(a, d, dev="cuda"):
    x = torch.from_numpy(np.ascontiguousarray(a)).to(dev); ink = torch.nn.functional.max_pool2d((x < 160).float()[None, None], 2)[0, 0]; H, W = ink.shape
    b = torch.from_numpy(np.ascontiguousarray(d[:, 2:6], np.float32)).to(dev); g = 0.25 * (b[:, 3] - b[:, 1]); acc = torch.zeros(H + 1, W + 1, device=dev)
    x0, x1 = ((b[:, 0] - g).floor().clamp(0, W)).long(), ((b[:, 2] + g).floor() + 1).clamp(0, W).long(); y0, y1 = ((b[:, 1] - g).floor().clamp(0, H)).long(), ((b[:, 3] + g).floor() + 1).clamp(0, H).long()
    one = torch.ones(len(b), device=dev)
    for ys, xs, v in ((y0, x0, one), (y1, x0, -one), (y0, x1, -one), (y1, x1, one)): acc.index_put_((ys, xs), v, accumulate=True)
    cov = acc.cumsum(0).cumsum(1)[:H, :W] > 0.5; n = float(ink.sum())
    return float((ink * ~cov).sum()) / max(n, 1.0), n / ink.numel()

def looks_poor(d, a=None, dev="cuda"):
    import charnet2
    if len(d) < ROT_MIN_CHARS or float((d[:, 0] == charnet2.OTHER).mean()) > ROT_MAX_OTHER or float((d[:, 1] < 0.6).mean()) > ROT_MAX_UNSURE: return True
    if a is None: return False
    bare, ink = bare_ink(a, d, dev); return ink >= ROT_MIN_INK and bare > ROT_MAX_BARE

@torch.no_grad()
def page_turn(net, a, dev="cuda", half=True, margin=ROT_MARGIN):
    import charnet2
    for size in ROT_SIZES:
        small = np.asarray(Image.fromarray(a).resize((max(32, round(a.shape[1] * size / 2)), max(32, round(a.shape[0] * size / 2))), Image.LANCZOS))
        reads = [read_page(net, np.ascontiguousarray(np.rot90(small, j)), dev, half) for j in range(4)]
        score = [float(r[r[:, 0] != charnet2.OTHER, 1].sum()) for r in reads]; j = int(np.argmax(score)); best, second = sorted(score, reverse=True)[:2]
        if best >= ROT_FLOOR and best >= margin * second:
            return (0, "unreadable script", score) if float((reads[j][:, 0] == charnet2.OTHER).mean()) > ROT_GUARD else (j, None, score)
    return 0, "orientation not sure", score

def read_page_upright(net, a, dev="cuda", half=True, info=None, read=None, **kw):
    read = read or read_page_auto; d = read(net, a, dev, half, **kw); turn, flag, score = 0, None, None
    if looks_poor(d, a, dev):
        turn, flag, score = page_turn(net, a, dev, half)
        if turn: d = read(net, np.ascontiguousarray(np.rot90(a, turn)), dev, half, **kw)
    if info is not None: info.update(checked=score is not None, turn=turn, flag=flag, scores=score)
    return d

def turn_back(box, turn, W, H):
    x0, y0, x1, y1 = box.T; turn %= 4
    if turn == 1: return np.stack([W - y1, x0, W - y0, x1], 1)
    if turn == 2: return np.stack([W - x1, H - y1, W - x0, H - y0], 1)
    if turn == 3: return np.stack([y0, H - x1, y1, H - x0], 1)
    return box
