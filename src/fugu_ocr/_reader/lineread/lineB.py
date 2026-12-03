import math, os, time, json, glob, re, random, collections
import numpy as np
try: import torch, torch.nn as nn, torch.nn.functional as F
except ImportError: from notorch import torch, nn, F
import charnet2 as C, lineread as L

BAND, SHORT, RING, GAP = 0.2, 0.15, 0.15, 3.0

def find_targets(lab, H, W):
    h4, w4 = H // 4, W // 4; ft = np.zeros((5, h4, w4), np.float32)
    for _, x0, y0, x1, y1 in (lab[lab[:, 0] < 0][:, :5] if len(lab) else []):
        ft[0, max(int(y0 // 4), 0):max(int(y1 // 4) + 1, 0), max(int(x0 // 4), 0):max(int(x1 // 4) + 1, 0)] = -1
    if not len(lab): return ft
    lines = [L.geom(lab, rows) for rows, _ in L.lines_of(lab)]
    for a, b, h, x0, x1 in sorted(lines, key=lambda g: -g[2]):
        if h < 2: continue
        hw = max(BAND * h, 2.0); sh = min(SHORT * h, 0.25 * (x1 - x0))
        j0 = max(int(math.ceil((x0 + sh - 2) / 4)), 0); j1 = min(int(math.floor((x1 - sh - 2) / 4)), w4 - 1)
        if j1 < j0:
            j0 = j1 = int(np.clip(((x0 + x1) / 2) // 4, 0, w4 - 1))
        px = 4 * np.arange(j0, j1 + 1) + 2.0; yc = a + b * px; out = hw + RING * h
        i0 = max(int(math.floor((yc.min() - out - 2) / 4)), 0); i1 = min(int(math.ceil((yc.max() + out - 2) / 4)), h4 - 1)
        if i1 < i0: continue
        py = (4 * np.arange(i0, i1 + 1) + 2.0)[:, None]; dy = py - yc[None]
        band = np.abs(dy) <= hw; band[np.abs(dy).argmin(0), np.arange(len(px))] = True
        ring = (np.abs(dy) <= out) & ~band; sub = ft[:, i0:i1 + 1, j0:j1 + 1]
        sub[0][ring & (sub[0] == 0)] = -1
        sub[0][band] = 1; pyb = np.broadcast_to(py, dy.shape)[band]; ycb = np.broadcast_to(yc[None], dy.shape)[band]; pxb = np.broadcast_to(px[None], dy.shape)[band]
        sub[1][band] = np.log(np.maximum(pyb - (ycb - h / 2), 1) / 16); sub[2][band] = np.log(np.maximum(ycb + h / 2 - pyb, 1) / 16)
        sub[3][band] = np.log((np.maximum(pxb - x0, 0) + 4) / 16); sub[4][band] = np.log((np.maximum(x1 - pxb, 0) + 4) / 16)
    return ft

def find_loss(fd, ft):
    t = ft[:, 0]; valid = (t >= 0).float(); pos = t > 0; n = pos.sum().clamp(min=1)
    lb = (F.binary_cross_entropy_with_logits(fd[:, 0].float(), t.clamp(min=0), reduction="none") * valid).sum() / n
    lr = F.l1_loss(fd[:, 1:].float().permute(0, 2, 3, 1)[pos], ft[:, 1:].permute(0, 2, 3, 1)[pos]) if pos.any() else fd.sum() * 0
    return lb, lr

def otsu(img):
    h = np.bincount(img.ravel(), minlength=256).astype(np.float64); p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"): v = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(v)) + 1 if np.isfinite(v).any() else 128

def decode_lines(P, Rg, img=None, thr=0.5, gap=GAP, merge=True, ink=128, split_rivers=False):
    from scipy import ndimage
    lab, n = ndimage.label(P > thr); out = []; comps = []
    if not n: return out
    objs = ndimage.find_objects(lab)
    for k, sl in enumerate(objs, 1):
        m = lab[sl] == k; ys, xs = np.nonzero(m); ys = ys + sl[0].start; xs = xs + sl[1].start
        if len(ys) < 2: continue
        px = 4 * xs + 2.0; py = 4 * ys + 2.0; top = py - 16 * np.exp(Rg[0, ys, xs]); bot = py + 16 * np.exp(Rg[1, ys, xs])
        yc = (top + bot) / 2; hh = float(np.median(bot - top))
        if hh < 3: continue
        b = 0.0
        if np.ptp(px) > 2 * hh and len(px) >= 3: b = float(np.clip(np.polyfit(px, yc, 1)[0], -0.12, 0.12))
        a = float(np.median(yc - b * px))
        jl = xs <= xs.min() + 1; jr = xs >= xs.max() - 1
        x0 = float(np.median(px[jl] - 16 * np.exp(Rg[2, ys[jl], xs[jl]]) + 4)); x1 = float(np.median(px[jr] + 16 * np.exp(Rg[3, ys[jr], xs[jr]]) - 4))
        x0 = min(x0, px.min()); x1 = max(x1, px.max()); comps.append([a, b, hh, x0, x1, float(P[ys, xs].mean()), len(ys)])
    if merge: comps = merge_collinear(comps)
    for a, b, hh, x0, x1, sc, _ in comps:
        pieces = [(x0, x1)]
        if img is not None and x1 - x0 > gap * hh:
            H, W = img.shape; xa, xb = max(int(x0), 0), min(int(math.ceil(x1)), W)
            if xb - xa > 2:
                xx = np.arange(xa, xb); yy0 = np.clip((a + b * xx - hh / 2).astype(int), 0, H - 1); yy1 = np.clip((a + b * xx + hh / 2).astype(int) + 1, 1, H)
                ys_ = np.clip(yy0[None] + (np.arange(int(hh) + 2)[:, None]), 0, H - 1); inside = ys_ < yy1[None]
                band = np.where(inside, img[ys_, xx[None]], 255)
                if isinstance(ink, str) and ink == "band":
                    v = img[ys_, xx[None]][inside]; paper, dark = np.percentile(v, 90), np.percentile(v, 2)
                    col = band.min(0) < ((paper + dark) / 2 if paper - dark >= 24 else -1)
                else: col = band.min(0) < ink
                on = np.nonzero(col)[0]
                if len(on):
                    cuts = np.nonzero(np.diff(on) > gap * hh)[0]; starts = [on[0]] + [on[c + 1] for c in cuts]; ends = [on[c] for c in cuts] + [on[-1]]
                    if len(cuts): pieces = [(xa + s0, xa + e0 + 1) for s0, e0 in zip(starts, ends)]
        for p0, p1 in pieces: out.append((a, b, hh, float(p0), float(p1), sc))
    if split_rivers and img is not None and len(out) >= 6:
        out = split_column_rivers(out, img)
    return out


def _pct(cum, n, q):
    vi = (n - 1) * (q / 100); lo = min(int(math.floor(vi)), n - 1); hi = min(lo + 1, n - 1); t = vi - lo
    a, b = int(np.searchsorted(cum, lo, side="right")), int(np.searchsorted(cum, hi, side="right")); d = float(b - a)
    return float(b - d * (1 - t)) if t >= 0.5 else float(a + d * t)

_CPP_LIB = None

def _load_decode_cpp():
    global _CPP_LIB
    if _CPP_LIB is not None:
        return _CPP_LIB or None
    if os.environ.get("FUGU_OCR_NO_CPP"):
        _CPP_LIB = False
        return None
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decode_lines_cpp.cpp")
    if not os.path.exists(src):
        _CPP_LIB = False
        return None
    try:
        import ctypes, hashlib, stat, subprocess, sys, tempfile
        flags = ("-O3", "-ffp-contract=off", "-shared", "-fPIC", "-std=c++17")
        h = hashlib.sha256(open(src, "rb").read() + (" ".join(flags)).encode()).hexdigest()[:12]
        uid = os.getuid() if hasattr(os, "getuid") else None
        cache_base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        cache_dir = os.path.join(cache_base, "fugu-ocr")
        try:
            os.makedirs(cache_dir, mode=0o700, exist_ok=True)
            os.chmod(cache_dir, 0o700)
        except OSError:
            cache_dir = os.path.join(tempfile.gettempdir(), f"fugu-ocr-{uid if uid is not None else os.getpid()}")
            os.makedirs(cache_dir, mode=0o700, exist_ok=True)
            os.chmod(cache_dir, 0o700)
        if uid is not None:
            dst_st = os.lstat(cache_dir)
            if not stat.S_ISDIR(dst_st.st_mode) or dst_st.st_uid != uid or (dst_st.st_mode & 0o022):
                print("note: decode_lines_cpp cache directory has unsafe ownership/permissions; using Python fallback", file=sys.stderr)
                _CPP_LIB = False
                return None
        so = os.path.join(cache_dir, f"fugu_decode_lines_{h}.so")
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}.tmp"
            ok = False
            for cc in ("c++", "g++"):
                try:
                    r = subprocess.run([cc, *flags, src, "-o", tmp], capture_output=True)
                except FileNotFoundError:
                    continue
                if r.returncode == 0:
                    os.chmod(tmp, 0o700)
                    os.replace(tmp, so)
                    ok = True
                    break
            if not ok:
                if os.path.exists(tmp): os.remove(tmp)
                print("note: no C++17 compiler found for decode_lines_cpp; using Python/torch line decoder", file=sys.stderr)
                _CPP_LIB = False
                return None
        if uid is not None:
            st = os.lstat(so)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != uid or (st.st_mode & 0o022):
                print("note: decode_lines_cpp shared library has unsafe ownership/permissions; using Python fallback", file=sys.stderr)
                _CPP_LIB = False
                return None
        lib = ctypes.CDLL(so)
        lib.decode_lines_cpp.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.decode_lines_cpp.restype = ctypes.c_int
        lib.split_column_rivers_cpp.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.split_column_rivers_cpp.restype = ctypes.c_int
        lib.extend_end_marks_cpp.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.extend_end_marks_cpp.restype = ctypes.c_int
        _CPP_LIB = lib
        return lib
    except Exception:
        _CPP_LIB = False
        return None

def decode_lines_t(P, Rg, img=None, thr=0.5, gap=GAP, merge=True, ink=128, dev="cpu", split_rivers=False):
    lib = _load_decode_cpp()
    if lib is not None:
        P_c = np.ascontiguousarray(P, dtype=np.float32)
        Rg_c = np.ascontiguousarray(Rg, dtype=np.float32)
        h4, w4 = P_c.shape
        if img is not None:
            img_c = np.ascontiguousarray(img, dtype=np.uint8)
            img_ptr, H, W = img_c.ctypes.data, img_c.shape[0], img_c.shape[1]
        else:
            img_ptr, H, W = 0, 0, 0
        ink_mode = -1 if (isinstance(ink, str) and ink == "band") else int(ink)
        cap = 512
        buf = np.empty((cap, 6), dtype=np.float64)
        n = lib.decode_lines_cpp(P_c.ctypes.data, Rg_c.ctypes.data, h4, w4, img_ptr, H, W, float(thr), float(gap), 1 if merge else 0, ink_mode, buf.ctypes.data, cap)
        if n > cap:
            buf = np.empty((n, 6), dtype=np.float64)
            n = lib.decode_lines_cpp(P_c.ctypes.data, Rg_c.ctypes.data, h4, w4, img_ptr, H, W, float(thr), float(gap), 1 if merge else 0, ink_mode, buf.ctypes.data, n)
        out = [tuple(buf[i].tolist()) for i in range(n)]
        if split_rivers and img is not None and len(out) >= 6:
            out = split_column_rivers(out, img)
        return out
    if not hasattr(torch, "__version__"): return decode_lines(P, Rg, img, thr, gap, merge, ink, split_rivers)
    from scipy import ndimage
    lab, n = ndimage.label(P > thr); out = []; comps = []
    if not n: return out
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == k; ys, xs = np.nonzero(m); ys = ys + sl[0].start; xs = xs + sl[1].start
        if len(ys) < 2: continue
        px = 4 * xs + 2.0; py = 4 * ys + 2.0; top = py - 16 * np.exp(Rg[0, ys, xs]); bot = py + 16 * np.exp(Rg[1, ys, xs])
        yc = (top + bot) / 2; hh = float(np.median(bot - top))
        if hh < 3: continue
        b = 0.0
        if np.ptp(px) > 2 * hh and len(px) >= 3: b = float(np.clip(np.polyfit(px, yc, 1)[0], -0.12, 0.12))
        a = float(np.median(yc - b * px))
        jl = xs <= xs.min() + 1; jr = xs >= xs.max() - 1
        x0 = float(np.median(px[jl] - 16 * np.exp(Rg[2, ys[jl], xs[jl]]) + 4)); x1 = float(np.median(px[jr] + 16 * np.exp(Rg[3, ys[jr], xs[jr]]) - 4))
        x0 = min(x0, px.min()); x1 = max(x1, px.max()); comps.append([a, b, hh, x0, x1, float(P[ys, xs].mean()), len(ys)])
    if merge: comps = merge_collinear(comps)
    cut = []
    if img is not None:
        H, W = img.shape
        for i, (a, b, hh, x0, x1, sc, _) in enumerate(comps):
            if x1 - x0 > gap * hh:
                xa, xb = max(int(x0), 0), min(int(math.ceil(x1)), W)
                if xb - xa > 2:
                    xx = np.arange(xa, xb); cut.append((i, xa, np.clip((a + b * xx - hh / 2).astype(int), 0, H - 1), np.clip((a + b * xx + hh / 2).astype(int) + 1, 1, H), int(hh) + 2))
    mins = {}
    if cut:
        band_ = isinstance(ink, str) and ink == "band"; nb = len(cut)
        wc = np.array([len(c[2]) for c in cut]); xs_ = np.concatenate([np.arange(c[1], c[1] + len(c[2])) for c in cut])
        rows = np.repeat([c[4] for c in cut], wc); bid = np.repeat(np.arange(nb), wc)
        T = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64)).to(dev)
        rows_t, y0_t, y1_t, x_t = T(rows), T(np.concatenate([c[2] for c in cut])), T(np.concatenate([c[3] for c in cut])), T(xs_)
        col = torch.repeat_interleave(torch.arange(len(rows), device=dev), rows_t)
        r = torch.arange(len(col), device=dev) - torch.repeat_interleave(torch.cumsum(rows_t, 0) - rows_t, rows_t)
        yy = torch.clamp(y0_t[col] + r, 0, H - 1); inside = yy < y1_t[col]
        v = torch.from_numpy(img).to(dev).view(-1)[yy * W + x_t[col]].int()
        cmin = torch.full((len(rows),), 255, dtype=torch.int32, device=dev).scatter_reduce(0, col, torch.where(inside, v, 255), "amin")
        if band_: hist = torch.bincount(torch.where(inside, T(bid)[col] * 256 + v, nb * 256), minlength=nb * 256 + 1)[:-1].view(nb, 256).cpu().numpy()
        cmin = cmin.cpu().numpy(); off = np.r_[0, np.cumsum(wc)]
        for j, (i, xa, y0, y1, _) in enumerate(cut):
            cm = cmin[off[j]:off[j + 1]]
            if band_:
                cum = np.cumsum(hist[j]); nv = int(cum[-1]); paper, dark = _pct(cum, nv, 90), _pct(cum, nv, 2)
                mins[i] = cm < ((paper + dark) / 2 if paper - dark >= 24 else -1)
            else: mins[i] = cm < ink
    for i, (a, b, hh, x0, x1, sc, _) in enumerate(comps):
        pieces = [(x0, x1)]
        if i in mins:
            on = np.nonzero(mins[i])[0]; xa = max(int(x0), 0)
            if len(on):
                cuts = np.nonzero(np.diff(on) > gap * hh)[0]; starts = [on[0]] + [on[c + 1] for c in cuts]; ends = [on[c] for c in cuts] + [on[-1]]
                if len(cuts): pieces = [(xa + s0, xa + e0 + 1) for s0, e0 in zip(starts, ends)]
        for p0, p1 in pieces: out.append((a, b, hh, float(p0), float(p1), sc))
    if split_rivers and img is not None and len(out) >= 6:
        out = split_column_rivers(out, img)
    return out


def split_column_rivers(lines, img, min_gap_h=0.85, min_rows=5, min_col_w_h=6.5, min_piece_h=2.0, max_band_gap_h=2.5, min_both_frac=0.50, use_cpp=True):
    n = len(lines)
    if n < min_rows or img is None:
        return lines
    H, W = img.shape
    if H < 16 or W < 16:
        return lines
    if use_cpp:
        lib = _load_decode_cpp()
        if lib is not None:
            in_arr = np.ascontiguousarray(lines, dtype=np.float64)
            img_c = np.ascontiguousarray(img, dtype=np.uint8)
            cap = max(n * 4, 256)
            out_arr = np.empty((cap, 6), dtype=np.float64)
            nout = lib.split_column_rivers_cpp(
                in_arr.ctypes.data, n, img_c.ctypes.data, H, W,
                float(min_gap_h), int(min_rows), float(min_col_w_h),
                float(min_piece_h), float(max_band_gap_h), float(min_both_frac),
                out_arr.ctypes.data, cap,
            )
            if nout > cap:
                out_arr = np.empty((nout, 6), dtype=np.float64)
                nout = lib.split_column_rivers_cpp(
                    in_arr.ctypes.data, n, img_c.ctypes.data, H, W,
                    float(min_gap_h), int(min_rows), float(min_col_w_h),
                    float(min_piece_h), float(max_band_gap_h), float(min_both_frac),
                    out_arr.ctypes.data, nout,
                )
            return [tuple(out_arr[i].tolist()) for i in range(nout)]

    hs = np.array([l[2] for l in lines], dtype=np.float64)
    hmed = max(float(np.median(hs)), 4.0)
    ycs = np.array([l[0] + l[1] * 0.5 * (l[3] + l[4]) for l in lines], dtype=np.float64)
    y0s = ycs - 0.5 * hs
    y1s = ycs + 0.5 * hs

    order_y = np.argsort(ycs, kind="mergesort")
    bands = []
    cur_band = [int(order_y[0])]
    band_y1 = float(y1s[order_y[0]])
    for idx in order_y[1:]:
        idx = int(idx)
        if y0s[idx] > band_y1 + max_band_gap_h * hmed:
            bands.append(cur_band)
            cur_band = [idx]
            band_y1 = float(y1s[idx])
        else:
            cur_band.append(idx)
            if y1s[idx] > band_y1:
                band_y1 = float(y1s[idx])
    bands.append(cur_band)

    replacements = {}

    def _scan_line_gaps(line):
        a, b, h, x0, x1, _ = line[:6]
        xa = max(0, int(x0))
        xb = min(W, int(math.ceil(x1)))
        if xb - xa < max(16, int(5.0 * h)):
            return False, x0, x1, [], None, -1.0
        xs = np.arange(xa, xb, 2, dtype=np.int32)
        if len(xs) < 8:
            return False, x0, x1, [], None, -1.0
        yc_cols = a + b * xs
        y_lo = max(0, int(np.floor(yc_cols.min() - 0.45 * h)))
        y_hi = min(H, int(np.ceil(yc_cols.max() + 0.45 * h)) + 1)
        if y_hi - y_lo < 2:
            return False, x0, x1, [], None, -1.0
        ys = np.arange(y_lo, y_hi, 2, dtype=np.int32)
        patch = img[np.ix_(ys, xs)]
        inside = np.abs(ys[:, None] - yc_cols[None, :]) <= 0.45 * h
        vals = patch[inside]
        if vals.size < 16:
            return False, x0, x1, [], None, -1.0
        cum = np.cumsum(np.bincount(vals, minlength=256))
        nv = int(cum[-1])
        dark = _pct(cum, nv, 2)
        paper = _pct(cum, nv, 90)
        if paper - dark < 24.0:
            return False, x0, x1, [], None, -1.0
        thr = 0.5 * (paper + dark)
        col_ink = np.any(inside & (patch < thr), axis=0)
        on = np.nonzero(col_ink)[0]
        if len(on) < 2:
            return False, x0, x1, [], None, thr
        first_c, last_c = int(on[0]), int(on[-1])
        first_x = float(xs[first_c])
        last_x = float(xs[last_c] + 1)
        if last_x - first_x < 4.5 * h:
            return False, first_x, last_x, [], None, thr
        diffs = np.diff(on)
        gap_px = (diffs - 1) * 2.0
        large_idx = np.nonzero(gap_px >= 0.9 * h)[0]
        if len(large_idx) >= 5:
            chunk_starts = [first_c] + [int(on[ci + 1]) for ci in large_idx]
            chunk_ends = [int(on[ci]) for ci in large_idx] + [last_c]
            chunk_ws = [(e - s) * 2.0 + 1.0 for s, e in zip(chunk_starts, chunk_ends)]
            if float(np.median(chunk_ws)) <= 3.5 * h:
                return True, first_x, last_x, [], None, thr
        cand_idx = np.nonzero(gap_px >= min_gap_h * h)[0]
        runs = []
        for ci in cand_idx:
            rx0 = float(xs[on[ci]] + 1)
            rx1 = float(xs[on[ci + 1]])
            if (rx0 - first_x) >= min_piece_h * h and (last_x - rx1) >= min_piece_h * h:
                runs.append((rx0, rx1))
        return False, first_x, last_x, runs, xs[on], thr

    for band in bands:
        if len(band) < min_rows:
            continue
        hmed_b = max(float(np.median([lines[i][2] for i in band])), 4.0)
        bw = max(2, int(math.floor(0.25 * hmed_b + 0.5)))
        n_bins = (W + bw - 1) // bw

        rows = []
        cur_row = [band[0]]
        row_yc = float(ycs[band[0]])
        for idx in band[1:]:
            if ycs[idx] - row_yc <= 0.6 * hmed_b:
                cur_row.append(idx)
                row_yc = float(np.mean([ycs[j] for j in cur_row]))
            else:
                rows.append(cur_row)
                cur_row = [idx]
                row_yc = float(ycs[idx])
        rows.append(cur_row)
        if len(rows) < min_rows:
            continue

        line_info = {}
        has_any_glued_cand = False
        for idx in band:
            ln = lines[idx]
            if (ln[4] - ln[3]) >= 10.0 * ln[2]:
                info = _scan_line_gaps(ln)
                line_info[idx] = info
                if not info[0] and info[3]:
                    has_any_glued_cand = True
        if not has_any_glued_cand:
            continue

        gutter_rows = np.zeros(n_bins, dtype=np.int32)
        ink_rows = np.zeros(n_bins, dtype=np.int32)
        bin_lw = [[] for _ in range(n_bins)]
        bin_rw = [[] for _ in range(n_bins)]
        row_spans = []

        for r_idxs in rows:
            segs = []
            for idx in r_idxs:
                ln = lines[idx]
                info = line_info.get(idx)
                if info is not None:
                    is_per, fx, lx, runs, ink_xs, _ = info
                    if is_per:
                        continue
                    if runs:
                        cur_x = fx
                        for rx0, rx1 in runs:
                            segs.append((cur_x, rx0))
                            cur_x = rx1
                        segs.append((cur_x, lx))
                    else:
                        segs.append((ln[3], ln[4]))
                else:
                    segs.append((ln[3], ln[4]))
            if not segs:
                continue
            segs.sort()
            merged = [list(segs[0])]
            for sx0, sx1 in segs[1:]:
                if sx0 <= merged[-1][1] + 0.5 * hmed_b:
                    if sx1 > merged[-1][1]:
                        merged[-1][1] = sx1
                else:
                    merged.append([sx0, sx1])
            row_spans.append((merged[0][0], merged[-1][1]))

            ink_row_bins = set()
            for sx0, sx1 in merged:
                ix0 = sx0 + 0.5 * hmed_b
                ix1 = sx1 - 0.5 * hmed_b
                if ix1 > ix0:
                    b0 = max(0, int(ix0 // bw))
                    b1 = min(n_bins - 1, int(ix1 // bw))
                    for b in range(b0, b1 + 1):
                        ink_row_bins.add(b)
            for b in ink_row_bins:
                ink_rows[b] += 1

            gut_row_bins = {}
            for k in range(len(merged) - 1):
                g0, g1 = merged[k][1], merged[k + 1][0]
                if g1 - g0 >= min_gap_h * hmed_b:
                    lw = merged[k][1] - merged[k][0]
                    rw = merged[k + 1][1] - merged[k + 1][0]
                    if lw >= 1.5 * hmed_b and rw >= 1.5 * hmed_b:
                        b0 = max(0, int(g0 // bw))
                        b1 = min(n_bins - 1, int(g1 // bw))
                        for b in range(b0, b1 + 1):
                            if b not in gut_row_bins:
                                gut_row_bins[b] = (lw, rw)
            for b, (lw, rw) in gut_row_bins.items():
                gutter_rows[b] += 1
                bin_lw[b].append(lw)
                bin_rw[b].append(rw)

        rivers = []
        b = 0
        while b < n_bins:
            if gutter_rows[b] < min_rows:
                b += 1
                continue
            best_b = b
            while b < n_bins and gutter_rows[b] >= min_rows:
                if gutter_rows[b] > gutter_rows[best_b]:
                    best_b = b
                b += 1
            gr = int(gutter_rows[best_b])
            ir = int(ink_rows[best_b])
            xr = (best_b + 0.5) * bw
            n_left = sum(1 for rx0, _ in row_spans if rx0 < xr - 0.5 * hmed_b)
            n_right = sum(1 for _, rx1 in row_spans if rx1 > xr + 0.5 * hmed_b)
            n_either = max(n_left, n_right, 1)
            if gr >= 0.55 * (gr + ir) and (gr / n_either) >= min_both_frac:
                med_lw = float(np.median(bin_lw[best_b]))
                med_rw = float(np.median(bin_rw[best_b]))
                if med_lw >= min_col_w_h * hmed_b and med_rw >= min_col_w_h * hmed_b:
                    rivers.append(xr)

        if not rivers:
            continue

        for idx in band:
            info = line_info.get(idx)
            if info is None:
                continue
            is_per, fx, lx, runs, ink_xs, thr_l = info
            if is_per or not runs:
                continue
            ln = lines[idx]
            a, bb, h, x0, x1, sc = ln[:6]
            if h > 1.20 * hmed_b:
                continue
            chosen = []
            for rx0, rx1 in runs:
                if any(rx0 - 0.5 * h <= xr <= rx1 + 0.5 * h for xr in rivers):
                    chosen.append((rx0, rx1))
            if not chosen:
                continue
            refined_cuts = []
            ok = True
            for rx0, rx1 in chosen:
                c0, c1 = float(rx0), float(rx1)
                if thr_l > 0.0:
                    gx0 = max(0, int(math.floor(rx0)) - 2)
                    gx1 = min(W, int(math.ceil(rx1)) + 2)
                    if gx1 > gx0:
                        mid = 0.5 * (rx0 + rx1)
                        left_ink_end = c0
                        right_ink_start = c1
                        for gx in range(gx0, gx1):
                            yc_g = a + bb * gx
                            yy0 = max(0, int(math.floor(yc_g - 0.45 * h)))
                            yy1 = min(H, int(math.ceil(yc_g + 0.45 * h)) + 1)
                            if yy1 > yy0 and float(img[yy0:yy1, gx].min()) < thr_l:
                                if float(gx) + 0.5 <= mid:
                                    if float(gx + 1) > left_ink_end:
                                        left_ink_end = float(gx + 1)
                                else:
                                    if float(gx) < right_ink_start:
                                        right_ink_start = float(gx)
                        c0, c1 = left_ink_end, right_ink_start
                        if c1 <= c0:
                            ok = False
                            break
                refined_cuts.append((c0, c1))
            if not ok:
                continue
            pieces = []
            cur_x = float(x0)
            for c0, c1 in refined_cuts:
                pieces.append((cur_x, c0))
                cur_x = c1
            pieces.append((cur_x, float(x1)))
            snapped = []
            for px0, px1 in pieces:
                if px1 - px0 < min_piece_h * h:
                    ok = False
                    break
                snapped.append((a, bb, h, float(px0), float(px1), sc))
            if ok and len(snapped) >= 2:
                replacements[idx] = snapped

    if not replacements:
        return lines
    out = []
    for i, ln in enumerate(lines):
        if i in replacements:
            out.extend(replacements[i])
        else:
            out.append(ln)
    return out


def _end_mark_columns(img, edges, offsets, threshold, radius_h):
    n, k = len(edges), len(offsets)
    out = np.empty((n, k, 3), dtype=np.int32)
    if not out.size:
        return out
    empty = 1 << 28
    H, W = img.shape
    if H == 0 or W == 0:
        out[:] = (empty, -empty, 0)
        return out
    thresholds = np.ascontiguousarray(np.broadcast_to(threshold, (n,)), dtype=np.float64)
    radii = np.ceil(radius_h * edges[:, 2]).astype(np.int32)
    radius = int(radii.max())
    dy = np.arange(-radius, radius + 1, dtype=np.int32)
    chunk = max(1, 262144 // (k * len(dy)))
    for first in range(0, n, chunk):
        stop = min(n, first + chunk)
        a, b, _, anchor, direction = edges[first:stop].T
        x = anchor[:, None] + direction[:, None] * offsets
        visible = (x >= 0) & (x < W)
        x = np.clip(x, 0, W - 1).astype(np.intp)
        centers = np.floor(a[:, None] + b[:, None] * x + 0.5)
        cy = np.clip(centers, -radius - 1, H + radius).astype(np.int32)
        y = cy[:, :, None] + dy
        ink = img[np.clip(y, 0, H - 1), x[:, :, None]] < thresholds[first:stop, None, None]
        ink &= visible[:, :, None] & (y >= 0) & (y < H)
        ink &= np.abs(dy) <= radii[first:stop, None, None]
        count = ink.sum(axis=2, dtype=np.int32)
        out[first:stop, :, 0] = np.where(count, ink.argmax(axis=2) - radius, empty)
        out[first:stop, :, 1] = np.where(count, radius - ink[:, :, ::-1].argmax(axis=2), -empty)
        out[first:stop, :, 2] = count
    return out


def extend_line_end_marks(lines, img, *, neighbours=None, use_cpp=True):
    if len(lines) == 0 or img.size == 0:
        return lines
    boxes = np.ascontiguousarray(lines, dtype=np.float64)
    bounds = boxes if neighbours is None else np.ascontiguousarray(neighbours, dtype=np.float64)
    if not bounds.size:
        bounds = boxes[:0]
    if use_cpp and img.dtype == np.uint8 and boxes.shape[1] == 6 and bounds.shape[1] == 6:
        lib = _load_decode_cpp()
        if lib is not None:
            ends = np.empty((len(boxes), 2), dtype=np.float64)
            changed = lib.extend_end_marks_cpp(
                img.ctypes.data, *img.shape, *img.strides, boxes.ctypes.data, len(boxes),
                bounds.ctypes.data, len(bounds), ends.ctypes.data,
            )
            if not changed:
                return lines
            result = list(lines)
            for i in np.flatnonzero(np.any(ends != boxes[:, 3:5], axis=1)):
                result[i] = (*lines[i][:3], *ends[i].tolist(), *lines[i][5:])
            return result

    h = boxes[:, 2]
    valid = np.flatnonzero((h >= 6) & (h <= 128) & (boxes[:, 4] > boxes[:, 3]))
    if not valid.size:
        return lines
    row = np.repeat(valid, 2)
    direction = np.tile([-1, 1], len(valid))
    anchor = np.where(direction < 0, np.ceil(boxes[row, 3]) - 1, np.floor(boxes[row, 4]))
    a, b, h = boxes[row, :3].T
    H, W = img.shape
    inward = np.arange(1, 16, 2)
    depth = np.minimum((h[:, None] * inward) / 12, (boxes[row, 4] - boxes[row, 3])[:, None])
    x = np.clip(np.rint(anchor[:, None] - direction[:, None] * depth).astype(int), 0, W - 1)
    yc = a[:, None] + b[:, None] * x
    y = np.rint(yc[:, :, None] + (h[:, None, None] * np.arange(-2, 3)) / 6).astype(int)
    samples = img[np.clip(y, 0, H - 1), x[:, :, None]].reshape(len(row), -1)
    ranked = np.partition(samples, (1, 35), axis=1)
    dark, paper = ranked[:, 1].astype(float), ranked[:, 35].astype(float)
    usable = (paper - dark >= 24) & (anchor >= 0) & (anchor < W)
    indices = np.flatnonzero(usable)
    if not indices.size:
        return lines
    edges = np.column_stack((a, b, h, anchor, direction))[indices]
    max_h = edges[:, 2].max()
    offsets = np.arange(-int(np.ceil(1.10 * max_h)) - 3, int(np.ceil(1.35 * max_h)) + 3, dtype=np.int32)
    cols = _end_mark_columns(img, edges, offsets, (paper[indices] + dark[indices]) / 2, .50)
    on = ((cols[:, :, 2] > 0)
          & (offsets >= -np.ceil(1.10 * edges[:, 2, None]) - 3)
          & (offsets <= np.ceil(1.35 * edges[:, 2, None]) + 2))
    transitions = np.diff(on, axis=1, prepend=False, append=False)
    erow, boundary = np.nonzero(transitions)
    if not len(boundary):
        return lines
    erow = erow[::2]
    first, last = boundary[::2], boundary[1::2] - 1
    inner = np.r_[-1000000, last[:-1]]
    outer = np.r_[first[1:], 1000000]
    inner[1:][erow[1:] != erow[:-1]] = -1000000
    outer[:-1][erow[1:] != erow[:-1]] = 1000000
    e = indices[erow]
    size = h[e]
    width = last - first + 1
    near, far = offsets[first], offsets[last]
    beyond = anchor[e] + direction[e] * (far + np.ceil(.30 * size))
    possible = ((far >= 0) & (near <= .45 * size) & (width <= .60 * size)
                & (first - inner - 1 <= .50 * size)
                & (outer - last - 1 >= .30 * size) & (beyond >= 0) & (beyond < W))
    if not possible.any():
        return lines
    first, last, width, size, e = (v[possible] for v in (first, last, width, size, e))
    pixels = cols[erow[possible]]
    j = np.arange(len(offsets))
    glyph = (j >= first[:, None]) & (j <= last[:, None])
    top = np.min(pixels[:, :, 0], where=glyph, initial=1 << 28, axis=1)
    bottom = np.max(pixels[:, :, 1], where=glyph, initial=-(1 << 28), axis=1)
    height = bottom - top + 1
    center = (bottom + top) / 2
    ink = np.sum(pixels[:, :, 2], where=glyph, axis=1)
    minus = ((direction[e] < 0) & (np.abs(center) <= .25 * size)
             & (height <= .24 * size) & (width >= np.maximum(2, .14 * size))
             & (width >= 1.5 * height) & (ink >= .55 * width * height))
    bracket = (width >= 2) & (width <= .42 * size) & (height >= .55 * size)
    if bracket.any():
        k = np.flatnonzero(bracket)
        ix = erow[possible][k]
        full = _end_mark_columns(img, edges[ix], offsets, (paper[e[k]] + dark[e[k]]) / 2, .90)
        t = np.min(full[:, :, 0], where=glyph[k], initial=1 << 28, axis=1)
        btm = np.max(full[:, :, 1], where=glyph[k], initial=-(1 << 28), axis=1)
        ht = btm - t + 1
        tip = full[np.arange(len(k)), last[k]]
        midpoint = (t + btm) / 2
        inward = (j >= first[k, None]) & (j < first[k, None] + np.ceil(.45 * width[k, None]))
        tips = (inward & (full[:, :, 0] <= t[:, None] + .18 * ht[:, None])
                & (full[:, :, 1] >= btm[:, None] - .18 * ht[:, None])
                & (full[:, :, 2] <= .60 * (full[:, :, 1] - full[:, :, 0] + 1))).any(axis=1)
        belly = ((tip[:, 0] <= midpoint) & (tip[:, 1] >= midpoint)
                 & (tip[:, 2] >= .80 * (tip[:, 1] - tip[:, 0] + 1)))
        bracket[k] = (tips & belly & (ht >= .55 * size[k]) & (ht <= 1.60 * size[k]) & (width[k] <= .48 * ht)
                      & (np.abs((t + btm) / 2) <= .25 * size[k]))
    good = minus | bracket
    if not good.any():
        return lines
    e, last = e[good], last[good]
    xend = anchor[e] + direction[e] * offsets[last] + (direction[e] > 0)
    updates = []
    for edge, dest in zip(e, xend):
        i, side = row[edge], 3 if direction[edge] < 0 else 4
        old = boxes[i, side]
        cy = a[edge] + b[edge] * dest
        owned = ((bounds[:, 3] < max(old, dest)) & (bounds[:, 4] > min(old, dest))
                 & (np.abs(bounds[:, 0] + bounds[:, 1] * dest - cy) < .5 * np.minimum(boxes[i, 2], bounds[:, 2])))
        if not owned.any():
            updates.append((i, side, dest))
    if not updates:
        return lines
    result = list(lines)
    for i, side, dest in updates:
        line = result[i]
        result[i] = (*line[:side], float(dest), *line[side + 1:])
    return result


def merge_collinear(comps):
    comps = sorted(comps, key=lambda c: c[3]); par = list(range(len(comps)))
    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i, p in enumerate(comps):
        for j in range(i + 1, len(comps)):
            q = comps[j]
            if q[3] > p[4] + p[2]: break
            h = min(p[2], q[2])
            if max(p[2], q[2]) > 1.6 * h or q[3] > p[4] + h: continue
            xm = (max(p[3], q[3]) + min(p[4], q[4])) / 2
            if abs((p[0] + p[1] * xm) - (q[0] + q[1] * xm)) <= 0.5 * h: par[root(j)] = root(i)
    groups = collections.defaultdict(list)
    for i in range(len(comps)): groups[root(i)].append(comps[i])
    out = []
    for g in groups.values():
        if len(g) == 1: out.append(g[0]); continue
        L_ = max(g, key=lambda c: c[4] - c[3]); w = np.array([c[4] - c[3] for c in g]) + 1e-3; n = sum(c[6] for c in g)
        out.append([L_[0], L_[1], float(np.dot(w, [c[2] for c in g]) / w.sum()), min(c[3] for c in g), max(c[4] for c in g), sum(c[5] * c[6] for c in g) / n, n])
    comps = out
    return comps

class LineFinder(L.LineReader):
    def __init__(s, d=128, nb=4, hs=L.HS, fc=32, size="medium"):
        super().__init__(d, nb, hs, size)
        s.find = nn.Sequential(nn.Conv2d(s.w[0], fc, 3, padding=1), nn.Hardswish(), nn.Conv2d(fc, fc, 3, padding=1, groups=fc), nn.Hardswish(), nn.Conv2d(fc, 5, 1))
        nn.init.constant_(s.find[-1].bias, 0.0); s.find[-1].bias.data[0] = -4.0
    def forward(s, x, G):
        fa, fc, cl, rg = s.trunk(x); fd = s.find(fa); idx = torch.nonzero(G[:, :, 5] > 0); zs = []
        for i in idx[:, 0].unique().tolist():
            gi = G[i][G[i, :, 5] > 0]; zs.append(s.strips(fa[i:i + 1], fc[i:i + 1], gi, x.shape[-2:]))
        if not zs: return cl, rg, None, None, idx, fd
        Tm = max(int(z[2].max()) for z in zs); pad = lambda t: F.pad(t, (0, Tm - t.shape[-1]))
        za = torch.cat([pad(z[0]) for z in zs]); zc = torch.cat([pad(z[1]) for z in zs]); T = torch.cat([z[2] for z in zs])
        return cl, rg, s.head(za, zc, T), T, idx, fd

def load(path, dev="cuda", which="ema"):
    return from_checkpoint(C.load_checkpoint(path), dev, which)


def from_checkpoint(ck, dev, which):
    model = LineFinder(**ck.get("cfg", {}))
    model.load_state_dict(ck[which])
    return model.to(dev).eval()

def init_from_lr(m, path, which="ema"):
    ck = torch.load(path, map_location="cpu"); r = m.load_state_dict(ck[which], strict=False)
    assert not r.unexpected_keys and all(k.startswith("find.") for k in r.missing_keys), r; return r.missing_keys

@torch.no_grad()
def page_maps(m, a, dev="cuda", half=True):
    H, W = a.shape; x = torch.from_numpy(np.pad(a, ((0, (-H) % 32), (0, (-W) % 32)), constant_values=255)).to(dev)[None, None]
    x = (x.half() if half else x.float()) / 255
    with torch.autocast("cuda", dtype=torch.float16, enabled=half and dev == "cuda"):
        fa, fc = m.trunk_lite(x); fd = m.find(fa).float()
    return fa, fc, torch.sigmoid(fd[0, 0]).cpu().numpy(), fd[0, 1:].cpu().numpy(), x.shape[-2:]

@torch.no_grad()
def read_maps(m, fa, fc, lines, dev="cuda", half=True, chunk=256, space_bias=0.0):
    out = []
    for s in range(0, len(lines), chunk):
        g = []
        for l in lines[s:s + chunk]: aa, b, h, x0, x1 = l[:5]; pad = 0.25 * h; g.append((aa, b, h, x0 - pad, x1 + pad, L.steps(h, x0, x1, pad)))
        G = torch.tensor(g, dtype=torch.float32, device=dev); za, zc, T = m.strips(fa, fc, G, None)
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and dev == "cuda"): lg = m.head(za, zc, T)
        out += L.decode(lg, T, space_bias)
    return out

def read_page(m, a, dev="cuda", half=True, thr=0.5, space_bias=0.0):
    fa, fc, P, Rg, _ = page_maps(m, a, dev, half); lines = decode_lines(P, Rg, a, thr)
    return lines, (read_maps(m, fa, fc, lines, dev, half, space_bias=space_bias) if lines else [])

def reading_rows(lines, num=None, words=None):
    idx = list(range(len(lines)))
    box = lambda i: (lines[i][3], lines[i][0] + lines[i][1] * (lines[i][3] + lines[i][4]) / 2 - lines[i][2] / 2, lines[i][4], lines[i][0] + lines[i][1] * (lines[i][3] + lines[i][4]) / 2 + lines[i][2] / 2)
    B = {i: box(i) for i in idx}; yc = lambda i: (B[i][1] + B[i][3]) / 2
    prose = None
    if num is not None and idx:
        X0, Y0, X1, Y1 = np.array([B[i] for i in idx], np.float64).T; H = Y1 - Y0; C = (Y0 + Y1) / 2; lng = ((X1 - X0) > TABLE_PROSE * H) & (np.ones(len(idx), bool) if words is None else np.array(words, bool))
        near = (np.abs(C[:, None] - C[None]) <= 1.6 * np.maximum(H[:, None], H[None])) & (np.abs(X0[:, None] - X0[None]) <= np.maximum(H[:, None], H[None]))
        prose = lng | (near & lng[None]).any(1)
    same = lambda i, j: abs(yc(i) - yc(j)) <= TABLE_Y * min(B[i][3] - B[i][1], B[j][3] - B[j][1])
    def gaps(ids, lo, hi):
        iv = sorted((B[i][lo], B[i][hi]) for i in ids); g = []; end = iv[0][1]
        for s0, e0 in iv[1:]:
            if s0 > end: g.append((s0 - end, (end + s0) / 2))
            end = max(end, e0)
        return g
    def place(rows, loose, at, mated):
        mated = sorted(mated, key=yc); where = lambda row: next(k for k, q in enumerate(rows) if q is row); y = lambda row: yc(row[-1])
        for row in loose:
            below = [i for i in mated if yc(i) > y(row)]
            if below: rows.insert(where(at[below[0]]), row)
        for row in reversed(loose):
            if not any(yc(i) > y(row) for i in mated): rows.insert(where(at[mated[-1]]) + 1, row)
        for row in rows: row.sort(key=lambda c: -1e18 if c is None else B[c][0])
        return rows
    def table(l, r):
        if num is None or sum(bool(num[i]) for i in r) < TABLE_NUM * len(r): return None
        mate = {}
        for i in r:
            m = [j for j in l if same(i, j)]
            if m and not prose[i]: mate[i] = max(m, key=lambda j: B[j][2])
        if len(mate) < TABLE_MATE * len(r) or len(set(mate.values())) < 2: return None
        if sum(bool(real[i]) for i in r) < TABLE_NUM * len(r):
            m = list(set(mate.values()))
            if np.median([B[j][2] - B[j][0] for j in m]) > TABLE_LABEL * np.median([B[j][3] - B[j][1] for j in m]): return None
        rows = cut(l); at = {c: row for row in rows for c in row if c is not None}; loose = []
        for i in sorted(r, key=lambda i: (yc(i), B[i][0])):
            if i in mate: at[mate[i]].append(i); at[i] = at[mate[i]]; continue
            row = next((q for q in loose if same(i, q[1])), None)
            if row is None: row = [None]; loose.append(row)
            row.append(i)
        for row in loose:
            if len(row) == 2 and not real[row[1]]: row.pop(0)
        return place(rows, loose, at, mate)
    def cut(ids):
        if len(ids) <= 1: return [[i] for i in ids]
        gy = gaps(ids, 1, 3); gx = gaps(ids, 0, 2); hmed = float(np.median([lines[i][2] for i in ids]))
        if gx and max(gx)[0] > hmed:
            at = max(gx)[1]; l = [i for i in ids if B[i][2] <= at]; r = [i for i in ids if B[i][0] >= at]
            if l and r and len(l) + len(r) == len(ids):
                return table(l, r) or cut(l) + cut(r)
        if gy:
            at = max(gy)[1]; t = [i for i in ids if B[i][3] <= at]; b_ = [i for i in ids if B[i][1] >= at]
            if t and b_ and len(t) + len(b_) == len(ids): return cut(t) + cut(b_)
        return leaf(sorted(ids, key=lambda i: (B[i][1], B[i][0])))
    def leaf(ids):
        if num is None: return [[i] for i in ids]
        rows = []; at = {}
        for i in ids:
            row = next((q for q in rows if same(i, q[0]) and all(B[i][0] >= B[c][2] or B[i][2] <= B[c][0] for c in q)), None)
            if row is None: row = []; rows.append(row)
            row.append(i)
        for q in rows:
            q.sort(key=lambda c: B[c][0]); n = max((k for k, c in enumerate(q) if real[c]), default=0)
            if any(prose[c] for c in q[1:n + 1]): n = 0
            for k, c in enumerate(q): at[c] = q[:n + 1] if k <= n > 0 else [c]
        return [at[i] for i in ids if i == min(at[i], key=ids.index)]
    real = num; rows = cut(idx)
    while num is not None:
        more = {c for q in rows if len(q) > 1 for c in q if c is not None and not num[c]}
        if not more: break
        num = [bool(n) or i in more for i, n in enumerate(num)]; rows = cut(idx)
    return rows

TABLE_PROSE = 15
TABLE_NUM, TABLE_MATE, TABLE_Y, TABLE_LABEL = 0.6, 0.45, 0.3, 15

def reading_order(lines):
    return [i for row in reading_rows(lines) for i in row]

def match(found, lab, ignore=None):
    tl = [(rows, L.geom(lab, rows)) for rows, _ in L.lines_of(lab)]
    ok = lab[:, 0] >= 0; cx = (lab[:, 1] + lab[:, 3]) / 2; cy = (lab[:, 2] + lab[:, 4]) / 2
    owner = np.full(len(lab), -1)
    if found:
        a, b, h, x0, x1 = (np.array([f[k] for f in found])[None] for k in range(5))
        dy = np.abs(cy[:, None] - (a + b * cx[:, None])) / h; inn = (dy < 0.5) & (cx[:, None] >= x0 - 0.25 * h) & (cx[:, None] <= x1 + 0.25 * h)
        dy = np.where(inn, dy, np.inf); j = dy.argmin(1); owner = np.where(np.isfinite(dy.min(1)) & ok, j, -1)
    T = []; held = collections.defaultdict(collections.Counter)
    for t, (rows, g) in enumerate(tl):
        rows = [r for r in rows if ok[r]]
        if not rows: continue
        c = collections.Counter(owner[rows].tolist()); c.pop(-1, None)
        for f, q in c.items(): held[f][t] = q
        best = max(c, key=c.get) if c else -1; T.append((t, g[2], len(rows), best, c[best] / len(rows) if c else 0.0, sum(q >= 0.2 * len(rows) for q in c.values())))
    sizes = {t: n for t, _, n, *_ in T}; gm = {t: g for t, (rows, g) in enumerate(tl)}
    Fo = []
    for f in range(len(found)):
        c = held.get(f, {}); tot = sum(c.values()); big = [t for t, q in c.items() if q >= 0.5 * sizes[t]]
        ymid = [gm[t][0] + gm[t][1] * (gm[t][3] + gm[t][4]) / 2 for t in big]; hs = [gm[t][2] for t in big]
        vert = len(big) >= 2 and (max(ymid) - min(ymid)) > 0.5 * float(np.median(hs))
        Fo.append((len(big), (max(c.values()) / tot) if tot else 0.0, tot, vert))
    return T, Fo

class Pages(L.Pages):
    def __iter__(s):
        import io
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
                a, l = C.augment(im.convert("L"), L._lab(np.asarray(labs[i], np.float32)), size=s.size, rng=rng, **s.kw); cm, rg = C.targets(l, *a.shape)
                G, S, N, short = L.crop_lines(l, *a.shape, rng=rng); ft = find_targets(l, *a.shape)
                yield torch.from_numpy(a)[None], torch.from_numpy(cm), torch.from_numpy(rg), torch.from_numpy(G), torch.from_numpy(S), torch.from_numpy(N), torch.tensor(short), torch.from_numpy(ft)

def val_set(files, n=48, size=(1024, 1280)):
    import io
    from PIL import Image
    rng = random.Random(0); out = []
    while len(out) < n:
        for f in files:
            z = np.load(f, allow_pickle=True); i = rng.randrange(len(z["imgs"])); im = Image.open(io.BytesIO(np.asarray(z["imgs"][i], dtype=np.uint8).tobytes())).convert("L"); lab = L._lab(np.asarray(z["labs"][i], np.float32))
            H, W = size; ok = lab[lab[:, 0] >= 0]
            if not len(ok): continue
            j = rng.randrange(len(ok)); x0 = int(min(max(ok[j, 1] - W / 2, 0), max(im.width - W, 0))); y0 = int(min(max(ok[j, 2] - H / 2, 0), max(im.height - H, 0)))
            c = Image.new("L", (W, H), 255); c.paste(im, (-x0, -y0)); l = lab.copy(); l[:, [1, 3]] -= x0; l[:, [2, 4]] -= y0
            cx = (l[:, 1] + l[:, 3]) / 2; cy = (l[:, 2] + l[:, 4]) / 2; l = l[(cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)]
            G, S, N, _ = L.crop_lines(l, H, W); out.append((np.asarray(c, np.float32)[None] / 255, G, S, N, l, os.path.basename(f)))
            if len(out) >= n: break
    return [torch.from_numpy(np.stack([o[k] for o in out])) for k in range(4)] + [[o[4] for o in out], [o[5] for o in out]]

def geo_stats(found, G):
    o = []
    for a, b, h, x0p, x1p, T in G:
        if T <= 0: continue
        x0, x1 = x0p + 0.25 * h, x1p - 0.25 * h; xm = (x0 + x1) / 2; best = None
        for f in found:
            d = abs(f[0] + f[1] * xm - (a + b * xm))
            if d < 0.5 * h and f[3] < x1 and f[4] > x0 and (best is None or d < best[0]): best = (d, f)
        if best: f = best[1]; o.append((f[2] / h, (f[0] + f[1] * xm - (a + b * xm)) / h, (f[3] - x0) / h, (f[4] - x1) / h))
    return o

@torch.no_grad()
def quick_eval(m, ev, dev):
    m.eval(); e = n = ok = lines = 0; loss = 0.0; S_ = collections.Counter(); geo = []
    for i in range(0, len(ev[0]), 8):
        x, G, S, N = (t[i:i + 8].to(dev) for t in ev[:4])
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): _, _, lg, T, idx, fd = m(x, G)
        fd = fd.float()
        for k in range(len(x)):
            lab = ev[4][i + k]; P = torch.sigmoid(fd[k, 0]).cpu().numpy(); found = decode_lines(P, fd[k, 1:].cpu().numpy(), (x[k, 0].cpu().numpy() * 255).astype(np.uint8))
            Tt, Fo = match(found, lab); S_["true"] += len(Tt); S_["found"] += len(found); S_["t90"] += sum(t[4] >= 0.9 for t in Tt); S_["split"] += sum(t[5] >= 2 for t in Tt)
            S_["merge"] += sum(f[0] >= 2 for f in Fo); S_["vmerge"] += sum(f[3] for f in Fo); S_["empty"] += sum(f[2] == 0 for f in Fo); geo += geo_stats(found, G[k].cpu().numpy())
        if lg is None: continue
        loss += float(L.ctc(lg, T, S, N, idx)) * len(idx)
        for t, (b, l) in zip(L.decode(lg, T), idx.tolist()):
            g = L.text_of(S[b, l, :N[b, l]].tolist()); e += L.edits(t, g); n += len(g); ok += t == g; lines += 1
    g = np.array(geo) if geo else np.zeros((0, 4)); q = lambda c: [round(float(v), 3) for v in np.percentile(g[:, c], [10, 50, 90])] if len(g) else None
    m.train()
    return {"eval_ctc": loss / max(lines, 1), "eval_cer": e / max(n, 1), "eval_lines_exact": ok / max(lines, 1), "eval_lines": lines,
            "find_recall90": S_["t90"] / max(S_["true"], 1), "find_true": S_["true"], "find_found": S_["found"], "find_split": S_["split"], "find_merge": S_["merge"], "find_vmerge": S_["vmerge"], "find_empty": S_["empty"],
            "geo_n": len(g), "h_ratio p10/50/90": q(0), "centre/h": q(1), "x0/h": q(2), "x1/h": q(3)}

def train(data, out, steps, batch=16, workers=14, lr=7e-4, only=None, boost=None, init=None, log=None, saved=None, cell=1.0, find=1.0, dev="cuda", size=(1024, 1280), trunk="medium",
          resume=None, every=2000, stop_at=None, **aug):
    files = sorted(glob.glob(f"{data}/train/*.npz"))
    if only: files = [f for f in files if re.search(only, os.path.basename(f))]
    files, weights, keep = L._exclude().select(files)
    for rule in [r for r in (boost or "").split(",") if r]:
        pat, k = rule.split("="); weights = [w * float(k) if re.search(pat, os.path.basename(f)) else w for f, w in zip(files, weights)]
    print(len(files), "documents", flush=True)
    dl = iter(torch.utils.data.DataLoader(L._kept(keep, Pages(files, weights, size, **aug)), batch_size=batch, num_workers=workers, persistent_workers=workers > 0, prefetch_factor=4 if workers else None))
    m = LineFinder(size=trunk)
    if init: print("new:", init_from_lr(m, init), flush=True)
    m = m.to(dev); ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda"); vf = sorted(glob.glob(f"{data}/val/*.npz"))
    if only: vf = [f for f in vf if re.search(only, os.path.basename(f))]
    ev = val_set(vf, size=size); t0 = time.time(); run = None; nshort = nlines = 0; start = 0
    print("params", sum(p.numel() for p in m.parameters()), "find head", sum(p.numel() for p in m.find.parameters()), flush=True)
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location="cpu")
        if ck.get("steps") != steps or "opt" not in ck: raise RuntimeError(f"cannot resume from {resume}: steps {ck.get('steps')} != {steps} or no optimizer state")
        m.load_state_dict(ck["state"]); ema.load_state_dict(ck["ema_full"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); start = ck["step"]; del ck
        print(json.dumps({"resumed_from": start, "ema_n": int(ema.n_averaged), "lr": sched.get_last_lr()[0]}), flush=True)
    else:
        r = {"step": 0, **quick_eval(ema.module, ev, dev)}; print(json.dumps(r), flush=True); log and log(json.dumps(r))
    for step in range(start + 1, steps + 1):
        x, cm, rg, G, S, N, short, ft = (t.to(dev) for t in next(dl)); nshort += int(short.sum()); nlines += int((N > 0).sum())
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): cl, reg, lg, T, idx, fd = m(x, G)
        lc, parts = C.loss_fn(cl, reg, cm, rg); lt = L.ctc(lg, T, S, N, idx) if lg is not None else lc * 0; lb, lr_ = find_loss(fd, ft)
        loss = cell * lc + lt + find * (lb + lr_)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); ema.update_parameters(m)
        cur = (float(lt), float(lc), float(lb), float(lr_)); run = cur if run is None else tuple(0.98 * a + 0.02 * b for a, b in zip(run, cur))
        if step % 1000 == 0 or step == steps or (step % 50 == 0 and step <= 200):
            r = {"step": step, "train_ctc": run[0], "train_cell": run[1], "train_band": run[2], "train_reg": run[3], "short_lines": nshort / max(nlines, 1), "minutes": (time.time() - t0) / 60, "it_s": (step - start) / (time.time() - t0), "lr": sched.get_last_lr()[0]}
            if step % 1000 == 0 or step == steps: r.update({"ema_" + k: v for k, v in quick_eval(ema.module, ev, dev).items()})
            print(json.dumps(r), flush=True)
            if log: log(json.dumps(r))
        if step % every == 0 or step == steps or step == stop_at:
            torch.save({"cfg": {"size": trunk} if trunk != "medium" else {}, "R": L.R, "HS": L.HS, "state": m.state_dict(), "ema": ema.module.state_dict(), "step": step, "vocab": list(C.VOCAB),
                        "steps": steps, "ema_full": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}, out)
            if saved: saved(out)
            if step == stop_at: print("stopped at", step, flush=True); return out
    return out
