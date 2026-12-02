import os, sys, time, ctypes, glob, random, json, collections
import numpy as np, pypdfium2 as pdfium, pypdfium2.raw as raw
from scipy import ndimage as ndi
DIFF_MIN, DARK = 12, 200
_L, _R, _B, _T = (ctypes.c_double() for _ in range(4)); _F = raw.FPDFText_GetCharBox

def _g(page):
    a = page.render(scale=1.0, grayscale=True, may_draw_forms=True).to_numpy(); return (a if a.ndim == 2 else a[:, :, 0]).astype(np.int16)

def check(d1, d2, pg):
    t0 = time.perf_counter(); p1 = d1[pg]; rot = bool(p1.get_rotation() % 360); full = _g(p1); p2 = d2[pg]
    for o in p2.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], max_depth=12): raw.FPDFPageObj_SetIsActive(o.raw, False)
    notext = _g(p2)
    if notext.shape != full.shape: return {"text_ok": False, "error": "shape"}
    diff = np.abs(full - notext) >= DIFF_MIN; hh, ww = full.shape; l0, b0, r0, t0_ = p1.get_cropbox()
    tp = p1.get_textpage(); n = tp.count_chars(); allt = tp.get_text_range(); h = tp.raw
    if len(allt) != n: return {"text_ok": False, "error": "astral"}
    bx = np.empty((n, 4));
    for i in range(n): _F(h, i, _L, _R, _B, _T); bx[i] = (_L.value, _B.value, _R.value, _T.value)
    code = np.frombuffer(allt.encode("utf-32-le"), np.uint32); keep = np.array([c.strip() != "" and c.isprintable() for c in allt]) if n else np.zeros(0, bool)
    a, b, c, d = bx[:, 0], bx[:, 1], bx[:, 2], bx[:, 3]; keep &= (c - a >= 0.2) & (d - b >= 0.2); idx = np.nonzero(keep)[0]; a, b, c, d, code = a[idx], b[idx], c[idx], d[idx], code[idx]
    offm = (c <= l0) | (a >= r0) | (d <= b0) | (b >= t0_); off = int(offm.sum()); on = ~offm
    x0 = np.clip(((a - l0) - 1).astype(int), 0, ww); x1 = np.clip(((c - l0) + 2).astype(int), 0, ww); y0 = np.clip(((t0_ - d) - 1).astype(int), 0, hh); y1 = np.clip(((t0_ - b) + 2).astype(int), 0, hh)
    I = np.zeros((hh + 1, ww + 1), np.int32); I[1:, 1:] = np.cumsum(np.cumsum(diff, 0, dtype=np.int32), 1)
    cnt = I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]; valid = on & (x1 > x0) & (y1 > y0); noink = int((valid & (cnt == 0)).sum())
    stacked = 0; m = np.nonzero(on)[0]
    if len(m) > 1:
        A, B_, C_, D_, K, IX = a[m], b[m], c[m], d[m], code[m], idx[m]; ar = (C_ - A) * (D_ - B_); gx = ((A + C_) / 12).astype(np.int64); gy = ((B_ + D_) / 12).astype(np.int64); hit = np.zeros(len(m), bool)
        key0 = gx * 100003 + gy; order = np.argsort(key0, kind="stable"); ks = key0[order]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = (gx + dx) * 100003 + (gy + dy); lo = np.searchsorted(ks, q, "left"); hi = np.searchsorted(ks, q, "right"); span = int((hi - lo).max()) if len(lo) else 0
                for j in range(span):
                    v = lo + j < hi; i1 = np.nonzero(v)[0]; i2 = order[(lo + j)[v]]; e = IX[i2] < IX[i1]; i1, i2 = i1[e], i2[e]
                    ow = np.minimum(C_[i1], C_[i2]) - np.maximum(A[i1], A[i2]); oh = np.minimum(D_[i1], D_[i2]) - np.maximum(B_[i1], B_[i2])
                    ov = (ow > 0) & (oh > 0) & (ow * oh > 0.6 * np.minimum(ar[i1], ar[i2])) & (K[i1] != K[i2])
                    lig = (IX[i1] - IX[i2] <= 2) & (np.abs(A[i1] - A[i2]) + np.abs(B_[i1] - B_[i2]) + np.abs(C_[i1] - C_[i2]) + np.abs(D_[i1] - D_[i2]) < 0.2)
                    hit[i1[ov & ~lig]] = True
        stacked = int(hit.sum())
    dark = notext < DARK; blobs = 0
    if dark.any():
        L = 12; cs = np.cumsum(dark, 1, dtype=np.int32); run = np.zeros_like(dark); run[:, L:] = (cs[:, L:] - cs[:, :-L]) == L; cs = np.cumsum(dark, 0, dtype=np.int32); runv = np.zeros_like(dark); runv[L:, :] = (cs[L:, :] - cs[:-L, :]) == L
        if run.any(): dark &= ~ndi.maximum_filter1d(run, 2 * L + 1, axis=1, mode="constant")
        if runv.any(): dark &= ~ndi.maximum_filter1d(runv, 2 * L + 1, axis=0, mode="constant")
        lab, k = ndi.label(dark) if dark.any() else (None, 0)
        if k:
            for sl in ndi.find_objects(lab):
                if sl[0].stop - sl[0].start >= 3 and sl[1].stop - sl[1].start >= 2: blobs += 1
    ann = 0
    for i in range(raw.FPDFPage_GetAnnotCount(p1.raw)):
        an = raw.FPDFPage_GetAnnot(p1.raw, i); st = raw.FPDFAnnot_GetSubtype(an); raw.FPDFPage_CloseAnnot(an); ann += st not in (raw.FPDF_ANNOT_LINK, raw.FPDF_ANNOT_POPUP)
    return {"text_ok": not (noink or stacked or off or rot or ann), "needs_region_ocr": blobs >= 1, "text_without_ink": noink, "stacked": stacked, "off_page": off, "rotated": rot, "annotations": ann, "ms": 1000 * (time.perf_counter() - t0)}
