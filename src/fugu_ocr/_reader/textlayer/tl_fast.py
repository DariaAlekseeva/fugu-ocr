import collections
import ctypes
import math
import random
import re
import time
import unicodedata

import numpy as np
from pypdfium2 import PdfiumError
import pypdfium2.raw as raw
from tl_paint import inspect_and_hide_text

DIFF_MIN = 12
SCALE = 2.0 * 115.2 / 72.0
K_SAMPLE = 12
SPACES = {0x20, 0xA0, 0x09, 0x3000} | set(range(0x2000, 0x200C))
WORD_GAP = 0.15
LINE_RISE = 0.6
LINE_GAP = 2.0
DUP = 0.15

_L, _R, _B, _T = (ctypes.c_double() for _ in range(4))
_LB = raw.FS_RECTF()
_F_TIGHT = raw.FPDFText_GetCharBox
_F_LOOSE = raw.FPDFText_GetLooseCharBox
_F_GEN = raw.FPDFText_IsGenerated

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_TRUE_HYPHEN_AMT_RE = re.compile(
    r"(?<![A-Za-z])[\u2010\u2011\u2012\u2013\u2014\u2212\ufe63\uff0d](?=\s*[\d$€£¥(])"
    r"|[\u2010\u2011\u2212\ufe63\uff0d](?=\d)|(?<=\d)[\u2010\u2011\u2212\ufe63\uff0d]"
)
_SOFT_HYPHEN_SOLE_NUM_RE = re.compile(r"^([$€£¥]?)\u00ad(\d.*)$")
_ORNATE_PARENS = str.maketrans({"\ufd3e": "(", "\ufd3f": ")"})


def _render_72(page):
    a = page.render(scale=1.0, grayscale=True, may_draw_forms=True).to_numpy()
    return (a if a.ndim == 2 else a[:, :, 0]).astype(np.int16)


def is_cjk_text(s):
    if not s:
        return False
    n_cjk = len(_CJK_RE.findall(s))
    if n_cjk >= 8:
        return True
    if n_cjk >= 3:
        n_alpha = sum(ch.isalpha() for ch in s)
        return n_alpha > 0 and (n_cjk / float(n_alpha)) > 0.1
    return False


def band_has_minus_ink(band):
    if band is None or band.size == 0 or band.shape[0] < 3 or band.shape[1] < 2:
        return False
    h, _ = band.shape[:2]
    y0, y1 = max(0, int(0.18 * h)), min(h, max(int(0.82 * h), int(0.18 * h) + 1))
    mid = band[y0:y1, :]
    dark = mid < 200
    n_dark = int(dark.sum())
    if n_dark < 2:
        return False
    ys, xs = np.nonzero(dark)
    span_x = int(xs.max() - xs.min() + 1)
    span_y = int(ys.max() - ys.min() + 1)
    return span_x >= 2 and span_x >= 0.7 * span_y and (n_dark / float(mid.size)) >= 0.01


def normalize_word(w, soft_hyphen_has_ink=None):
    if not w:
        return w
    w = w.translate(_ORNATE_PARENS)
    w = _TRUE_HYPHEN_AMT_RE.sub("-", w)
    if "\u00ad" in w:
        m = _SOFT_HYPHEN_SOLE_NUM_RE.match(w)
        if m and not any(ch in w for ch in "-+("):
            if soft_hyphen_has_ink is not None and soft_hyphen_has_ink():
                w = m.group(1) + "-" + m.group(2)
            else:
                w = m.group(1) + m.group(2)
        w = w.replace("\u00ad", "")
    return w


def norm_token(w):
    w = normalize_word(w, soft_hyphen_has_ink=lambda: True)
    w = w.replace("\u2019", "'").replace("\u2018", "'")
    w = re.sub(r"[\u2212\u2013\u2014\u2010\u2011]", "-", w).strip("\"'“”‘’")
    return re.sub(r"[,.;:]+$", "", w)


def fast_tokens(s, n_chars, n_min=3):
    if len(s) != n_chars:
        return None
    out = []
    for m in re.finditer(r"\S+", s):
        tok = m.group()
        if len(tok) > 24:
            continue
        nd = len(re.sub(r"\D", "", tok))
        nl = len(re.sub(r"[\W\d_]", "", tok))
        if nd >= n_min or nl >= 4:
            out.append((m.start(), tok))
    return out


_LIG_CODES = np.array([ord(c) for c in "filtcsFIL"], dtype=np.uint32)
_PUNCT_CODES = np.array([ord(c) for c in ".,_-–—'\"’‘/\u2044|"], dtype=np.uint32)


def _check_stacked(a, b, c, d, code, idx, on, text_page=None):
    m = np.nonzero(on)[0]
    if len(m) <= 1:
        return 0
    A, B_, C_, D_, K_, IX = a[m], b[m], c[m], d[m], code[m], idx[m]
    ar = (C_ - A) * (D_ - B_)
    gx = ((A + C_) / 12.0).astype(np.int64)
    gy = ((B_ + D_) / 12.0).astype(np.int64)
    hit = np.zeros(len(m), bool)
    key0 = gx * 100003 + gy
    order = np.argsort(key0, kind="stable")
    ks = key0[order]
    is_comb = ((K_ >= 0x0300) & (K_ <= 0x036F)) | ((K_ >= 0x1AB0) & (K_ <= 0x1AFF)) | ((K_ >= 0xFE20) & (K_ <= 0xFE2F))
    is_ligc = np.isin(K_, _LIG_CODES)
    is_punc = np.isin(K_, _PUNCT_CODES)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            q = (gx + dx) * 100003 + (gy + dy)
            lo = np.searchsorted(ks, q, "left")
            hi = np.searchsorted(ks, q, "right")
            span = int((hi - lo).max()) if len(lo) else 0
            for j in range(span):
                v = lo + j < hi
                i1 = np.nonzero(v)[0]
                i2 = order[(lo + j)[v]]
                e = IX[i2] < IX[i1]
                i1, i2 = i1[e], i2[e]
                ow = np.minimum(C_[i1], C_[i2]) - np.maximum(A[i1], A[i2])
                oh = np.minimum(D_[i1], D_[i2]) - np.maximum(B_[i1], B_[i2])
                ov = (ow > 0) & (oh > 0) & (ow * oh > 0.6 * np.minimum(ar[i1], ar[i2])) & (K_[i1] != K_[i2])
                if not ov.any():
                    continue
                bdiff = np.abs(A[i1] - A[i2]) + np.abs(B_[i1] - B_[i2]) + np.abs(C_[i1] - C_[i2]) + np.abs(D_[i1] - D_[i2])
                ixd = IX[i1] - IX[i2]
                lig = (ixd <= 2) & is_ligc[i1] & is_ligc[i2]
                comb = is_comb[i1] | is_comb[i2]
                punc = (ixd == 1) & (is_punc[i1] | is_punc[i2]) & (bdiff >= 0.5)
                exempt = lig | comb | punc
                if text_page is not None:
                    for jx in np.flatnonzero(ov & exempt):
                        lhs = raw.FPDFText_GetTextObject(text_page, int(IX[i1[jx]]))
                        rhs = raw.FPDFText_GetTextObject(text_page, int(IX[i2[jx]]))
                        exempt[jx] = bool(lhs and rhs and ctypes.addressof(lhs.contents) == ctypes.addressof(rhs.contents))
                hit[i1[ov & ~exempt]] = True
    return int(hit.sum())


def _tight_ink_retry(p1, p2, bounds, cropbox):
    if len(bounds) > 64:
        return False
    l, b, r, t = cropbox
    x0, y0 = np.floor(bounds[:, :2].min(axis=0) - (l, b)) - 1
    x1, y1 = np.ceil(bounds[:, 2:].max(axis=0) - (l, b)) + 1
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(r - l, x1), min(t - b, y1)
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > 300_000:
        return False
    crop = (x0, y0, r - l - x1, t - b - y1)
    full, bare = (pg.render(scale=2, crop=crop, grayscale=True).to_numpy()
                  for pg in (p1, p2))
    diff = np.abs(full.astype(np.int16) - bare) >= DIFF_MIN
    for a, bottom, c, top in bounds:
        xx0, xx1 = math.floor(2 * (a-l-x0)), math.ceil(2 * (c-l-x0))
        yy0, yy1 = math.floor(2 * (y1-top+b)), math.ceil(2 * (y1-bottom+b))
        if not diff[max(yy0, 0):yy1, max(xx0, 0):xx1].any():
            return False
    return True


def _text_like_blobs(dark):
    from scipy import ndimage as ndi
    h, w = dark.shape
    if h < 3 or w < 2:
        return 0
    d = dark.copy()
    L = 12
    if w > L:
        cs = np.cumsum(d, axis=1, dtype=np.int32)
        run = np.zeros_like(d)
        run[:, L:] = (cs[:, L:] - cs[:, :-L]) == L
        if run.any():
            d &= ~ndi.maximum_filter1d(run, 2 * L + 1, axis=1, mode="constant")
    if h > L:
        cs = np.cumsum(d, axis=0, dtype=np.int32)
        runv = np.zeros_like(d)
        runv[L:, :] = (cs[L:, :] - cs[:-L, :]) == L
        if runv.any():
            d &= ~ndi.maximum_filter1d(runv, 2 * L + 1, axis=0, mode="constant")
    if not d.any():
        return 0
    lab, k = ndi.label(d)
    if not k:
        return 0
    n_blobs = 0
    for sl in ndi.find_objects(lab):
        bh = sl[0].stop - sl[0].start
        bw = sl[1].stop - sl[1].start
        if 3 <= bh <= 26 and 2 <= bw <= 26:
            n_blobs += 1
    return n_blobs


def _text_like_blobs_sub(sub):
    if sub.size < 6:
        return 0
    n_dark = _text_like_blobs(sub < 200)
    med = float(np.median(sub))
    if med < 140.0 and float(np.percentile(sub, 95)) >= med + 35.0:
        n_light = _text_like_blobs(sub > min(210.0, med + 35.0))
        return max(n_dark, n_light)
    return n_dark


def _merge_adjacent_unverified(unverified, pad=2.5):
    imgs = [[l, b, r, t, k] for l, b, r, t, k in unverified if k in ("image", "shading")]
    others = [u for u in unverified if u[4] not in ("image", "shading")]
    if len(imgs) > 1:
        changed = True
        while changed and len(imgs) > 1:
            changed = False
            out = []
            for box in sorted(imgs, key=lambda u: (u[1], u[0])):
                l, b, r, t, k = box
                for o in out:
                    if l <= o[2] + pad and r >= o[0] - pad and b <= o[3] + pad and t >= o[1] - pad:
                        o[0] = min(o[0], l); o[1] = min(o[1], b)
                        o[2] = max(o[2], r); o[3] = max(o[3], t)
                        changed = True
                        break
                else:
                    out.append(list(box))
            imgs = out
    return [tuple(u) for u in imgs] + others


def _check_unverified_ink(notext, unverified, ak, bk, ck, dk, codek, cropbox):
    if not unverified:
        return None, [], None
    unverified = _merge_adjacent_unverified(unverified)
    l0, b0, r0, t0_ = cropbox
    W_pt, H_pt = max(1.0, float(r0 - l0)), max(1.0, float(t0_ - b0))
    page_area = W_pt * H_pt
    hh, ww = notext.shape
    is_dig = (codek >= 48) & (codek <= 57) if len(codek) else np.zeros(0, dtype=bool)
    da, db, dc, dd = ak[is_dig], bk[is_dig], ck[is_dig], dk[is_dig]
    short_rules = [(l, b, r, t, (r - l) >= (t - b)) for l, b, r, t, k in unverified if k == "short_rule"]
    vec_blobs_total = 0
    img_leftover = []
    img_area_total = 0.0
    for l, b, r, t, kind in unverified:
        px0 = max(0, min(ww, int(math.floor(l - l0))))
        px1 = max(0, min(ww, int(math.ceil(r - l0))))
        py0 = max(0, min(hh, int(math.floor(t0_ - t))))
        py1 = max(0, min(hh, int(math.ceil(t0_ - b))))
        if px1 <= px0 or py1 <= py0:
            continue
        sub = notext[py0:py1, px0:px1]
        dark = sub < 200
        has_dark = int(dark.sum()) >= 2
        has_light_on_dark = False
        if not has_dark and int((sub > 200).sum()) >= 2:
            surr = notext[max(0, py0 - 2):min(hh, py1 + 2), max(0, px0 - 2):min(ww, px1 + 2)]
            has_light_on_dark = bool(surr.size and int(surr.min()) < 140)
        if not (has_dark or has_light_on_dark):
            continue
        w_pt, h_pt = r - l, t - b
        if kind == "short_rule":
            at_digit_side = False
            if len(da):
                yc_bar = 0.5 * (b + t)
                dh = np.maximum(dd - db, 1.0)
                same_y = (yc_bar >= db + 0.10 * dh) & (yc_bar <= dd + 1.0)
                beside_x = (r <= da + 4.0) & (r >= da - 20.0) | (l >= dc - 4.0) & (l <= dc + 20.0)
                at_digit_side = bool((same_y & beside_x).any())
            if at_digit_side:
                return "short_mark", [], None
            is_h = (w_pt >= h_pt)
            near_ortho = sum(
                1 for ol, ob, or_, ot, o_is_h in short_rules
                if o_is_h != is_h
                and ol < r + 6.0 and or_ > l - 6.0 and ob < t + 12.0 and ot > b - 12.0
            )
            if near_ortho >= 1:
                return "short_mark", [], None
            continue
        if kind == "path" and w_pt <= 24.0 and h_pt <= 24.0:
            if len(da):
                yc_bar = 0.5 * (b + t)
                dh = np.maximum(dd - db, 1.0)
                at_midline = ((yc_bar >= db + 0.20 * dh) & (yc_bar <= db + 0.85 * dh)
                              & (da < r + 15.0) & (dc > l - 15.0)).any()
                if at_midline and ((w_pt >= 2.0 * h_pt and h_pt <= 3.0) or _text_like_blobs(dark) >= 2):
                    return "mark_near_text", [], None
        in_margin = (b >= b0 + 0.85 * H_pt) or (t <= b0 + 0.15 * H_pt)
        if kind in ("image", "shading"):
            if _text_like_blobs_sub(sub) >= 1:
                if h_pt <= 36.0 and len(ak) and ((bk < t + 4.0) & (dk > b - 4.0)).any():
                    return "raster_text", [], None
                img_area_total += w_pt * h_pt
                if img_area_total >= 0.35 * page_area or len(img_leftover) >= 6:
                    return "raster_text", [], None
                img_leftover.append((max(0, px0 - 6), max(0, py0 - 6), min(ww, px1 + 6), min(hh, py1 + 6)))
        else:
            med = float(np.median(sub))
            if med < 140.0 and float(np.percentile(sub, 95)) >= med + 35.0:
                if _text_like_blobs(sub > min(210.0, med + 35.0)) >= 1:
                    if h_pt <= 36.0 and len(ak) and ((bk < t + 4.0) & (dk > b - 4.0)).any():
                        return "vector_text", [], None
                    if len(img_leftover) < 6 and (img_area_total + w_pt * h_pt) < 0.35 * page_area:
                        img_area_total += w_pt * h_pt
                        img_leftover.append((max(0, px0 - 6), max(0, py0 - 6), min(ww, px1 + 6), min(hh, py1 + 6)))
                    else:
                        return "vector_text", [], None
                    continue
            if in_margin and (w_pt * h_pt) < 0.08 * page_area:
                continue
            vec_blobs_total += _text_like_blobs_sub(sub)
    if img_leftover:
        return None, img_leftover, "raster_text"
    if vec_blobs_total >= 20:
        _, vboxes = _find_leftover_regions_fast(notext)
        if not vboxes:
            return None, [], None
        if len(vboxes) > 6:
            return "vector_text", [], None
        return None, vboxes, "vector_text"
    return None, [], None


def prepare_page(d1, d2, pg_idx, B_mod=None, page_img=None):
    try:
        return _prepare_page(d1, d2, pg_idx, B_mod, page_img)
    except PdfiumError:
        return {"reject": "ink_check:pdfium_error", "pg_idx": pg_idx}


def _prepare_page(d1, d2, pg_idx, B_mod, page_img):
    p1 = d1[pg_idx]
    if p1.get_rotation() % 360 != 0:
        return {"reject": "rotated", "pg_idx": pg_idx}

    ann_hard = 0
    ann_widget = 0
    for i in range(raw.FPDFPage_GetAnnotCount(p1.raw)):
        an = raw.FPDFPage_GetAnnot(p1.raw, i)
        st = raw.FPDFAnnot_GetSubtype(an)
        if st == raw.FPDF_ANNOT_LINK:
            if raw.FPDFAnnot_HasKey(an, b"AP"):
                ann_hard += 1
        elif st == raw.FPDF_ANNOT_WIDGET:
            ann_widget += 1
        else:
            ann_hard += 1
        raw.FPDFPage_CloseAnnot(an)
    if ann_hard:
        return {"reject": "ink_check:annotations", "pg_idx": pg_idx}
    if ann_widget:
        if getattr(d1, "formenv", None) is None:
            try:
                d1.init_forms()
            except Exception:
                return {"reject": "ink_check:annotations", "pg_idx": pg_idx}
        p1_f = d1[pg_idx]
        a_on = p1_f.render(scale=1.0, grayscale=True, may_draw_forms=True, draw_annots=True).to_numpy()
        a_on = (a_on if a_on.ndim == 2 else a_on[:, :, 0]).astype(np.int16)
        a_off = p1_f.render(scale=1.0, grayscale=True, may_draw_forms=False, draw_annots=False).to_numpy()
        a_off = (a_off if a_off.ndim == 2 else a_off[:, :, 0]).astype(np.int16)
        if a_on.shape != a_off.shape or int(np.abs(a_on - a_off).max()) >= 4:
            return {"reject": "ink_check:annotations", "pg_idx": pg_idx, "draw_forms": True}

    tp = p1.get_textpage()
    n = tp.count_chars()
    allt = tp.get_text_range()
    cand = fast_tokens(allt, n)
    if cand is None:
        return {"reject": "astral_chars", "pg_idx": pg_idx}
    if any(unicodedata.bidirectional(ch) in ("R", "AL", "AN", "RLO", "RLE", "RLI") for ch in set(allt)):
        return {"reject": "rtl_fallback", "pg_idx": pg_idx}
    if is_cjk_text(allt):
        return {"reject": "cjk_fallback", "pg_idx": pg_idx}
    if len(cand) < K_SAMPLE:
        return {"reject": "under_12_tokens", "pg_idx": pg_idx}

    l0, b0, r0, t0_ = p1.get_cropbox()
    W, H = float(r0 - l0), float(t0_ - b0)
    h_tp = tp.raw
    code = np.frombuffer(allt.encode("utf-32-le"), np.uint32)
    keep_char = (code > 32) & (code != 160) & (code != 0x7F) & (code != 0x3000) & ~((code >= 0x2000) & (code < 0x200C))
    nz = np.nonzero(keep_char)[0]
    m_nz = len(nz)
    bx_nz = np.empty((m_nz, 4), dtype=np.float64)
    F_TIGHT = _F_TIGHT
    L_c, R_c, B_c, T_c = _L, _R, _B, _T
    for k_i, i in enumerate(nz.tolist()):
        if not F_TIGHT(h_tp, i, L_c, R_c, B_c, T_c):
            return {"reject": "ink_check:bad_box", "pg_idx": pg_idx}
        bx_nz[k_i, 0] = L_c.value
        bx_nz[k_i, 1] = B_c.value
        bx_nz[k_i, 2] = R_c.value
        bx_nz[k_i, 3] = T_c.value

    a_, b_, c_, d_ = bx_nz[:, 0], bx_nz[:, 1], bx_nz[:, 2], bx_nz[:, 3]
    sz_ok = (c_ - a_ >= 0.2) & (d_ - b_ >= 0.2)
    idx = nz[sz_ok]
    ak, bk, ck, dk, codek = a_[sz_ok], b_[sz_ok], c_[sz_ok], d_[sz_ok], code[idx]

    offm = (ck <= l0) | (ak >= r0) | (dk <= b0) | (bk >= t0_)
    off = int(offm.sum())
    if off:
        return {"reject": "ink_check:off_page", "pg_idx": pg_idx}

    on = ~offm
    stacked = _check_stacked(ak, bk, ck, dk, codek, idx, on, h_tp)
    if stacked:
        return {"reject": "ink_check:stacked", "pg_idx": pg_idx}

    p2 = d2[pg_idx]
    if W * H > 2_500_000.0:
        return {"reject": "ink_check:work_limit", "pg_idx": pg_idx}
    char_boxes = np.column_stack((ak, bk, ck, dk)) if len(ak) else np.zeros((0, 4), dtype=np.float64)
    paint, unverified, later_overlaps = inspect_and_hide_text(p2, char_boxes=char_boxes)
    if paint:
        return {"reject": "ink_check:" + paint, "pg_idx": pg_idx}
    full = _render_72(p1)
    notext = _render_72(p2)
    if notext.shape != full.shape:
        return {"reject": "ink_check:error", "pg_idx": pg_idx}

    diff = np.abs(full - notext) >= DIFF_MIN
    hh, ww = full.shape
    for ol, ob, or_, ot in later_overlaps:
        px0 = max(0, min(ww, int(math.floor(ol - l0))))
        px1 = max(0, min(ww, int(math.ceil(or_ - l0))))
        py0 = max(0, min(hh, int(math.floor(t0_ - ot))))
        py1 = max(0, min(hh, int(math.ceil(t0_ - ob))))
        if px1 > px0 and py1 > py0 and not diff[py0:py1, px0:px1].any():
            return {"reject": "ink_check:later_paint", "pg_idx": pg_idx}
    x0 = np.clip(np.floor(ak - l0).astype(np.int32), 0, ww)
    x1 = np.clip(np.ceil(ck - l0).astype(np.int32), 0, ww)
    y0 = np.clip(np.floor(t0_ - dk).astype(np.int32), 0, hh)
    y1 = np.clip(np.ceil(t0_ - bk).astype(np.int32), 0, hh)
    I = np.zeros((hh + 1, ww + 1), dtype=np.int32)
    I[1:, 1:] = np.cumsum(np.cumsum(diff, axis=0, dtype=np.int32), axis=1)
    cnt = I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]
    missed = cnt == 0
    if missed.any() and not _tight_ink_retry(p1, p2, np.column_stack((ak[missed], bk[missed], ck[missed], dk[missed])),
                                             (l0, b0, r0, t0_)):
        return {"reject": "ink_check:text_without_ink", "pg_idx": pg_idx}

    unv_err, leftover_boxes, leftover_kind = _check_unverified_ink(notext, unverified, ak, bk, ck, dk, codek, (l0, b0, r0, t0_))
    if unv_err:
        return {"reject": "ink_check:" + unv_err, "pg_idx": pg_idx}

    if math.ceil(W * SCALE) * math.ceil(H * SCALE) > 24_000_000:
        return {"reject": "reader_check:page_size", "pg_idx": pg_idx}
    if page_img is None:
        page_img = p1.render(scale=SCALE, grayscale=True).to_numpy()
    if page_img.ndim == 3:
        page_img = page_img[..., 0]
    prep = {
        "reject": None, "pg_idx": pg_idx, "allt": allt, "tp": tp,
        "cropbox": (l0, b0, r0, t0_), "p1": p1, "p2": p2, "page_img": page_img,
        "leftover_boxes": leftover_boxes, "leftover_kind": leftover_kind,
    }
    if B_mod is None:
        import lineB as B_mod
    fields = []
    prep["pdf_lines"] = build_lines_fast(prep, B_mod, fields)
    amounts = [field for field in fields if _financial_field(field[0], page_img=page_img, box=field[1])]
    source_marks = collections.Counter(c for c in _strict_token(allt, {})
                                       if c.isdigit() or c in "+-%()[]" or unicodedata.category(c) == "Sc")
    output_marks = collections.Counter(c for word, *_ in fields for c in _strict_token(word, {})
                                       if c.isdigit() or c in "+-%()[]" or unicodedata.category(c) == "Sc")
    if "\u00ad" in allt:
        source_marks["-"] = max(source_marks["-"], output_marks["-"])
    if source_marks != output_marks:
        prep["reject"] = "amount_check:missing_glyphs"
        return prep
    cells = _aligned_value_cells(fields, W)
    cell_set = set(cells)
    words = [field for field in fields if field not in cell_set and len(field[0]) <= 24
             and sum(c.isalpha() for c in field[0]) >= 4 and not _financial_field(field[0])]
    if len(words) + len(amounts) + len(cells) < K_SAMPLE or not prep["pdf_lines"][0]:
        prep["reject"] = "under_12_tokens"
        return prep
    rng = random.Random(pg_idx * 1000003 + len(allt))
    sampled = rng.sample(words, min(len(words), max(3, K_SAMPLE - len(amounts))))
    prep["amount_count"] = len(amounts)
    prep["cell_count"] = len(cells)
    prep["fields"] = amounts + cells + sampled
    return prep


def build_lines_fast(prep, B_mod, verification_fields=None):
    allt = prep["allt"]
    h_tp = prep["tp"].raw
    l0, b0, r0, t0_ = prep["cropbox"]
    W, H = float(r0 - l0), float(t0_ - b0)
    p1 = prep["p1"]
    n = len(allt)

    lb = _LB
    runs = []
    cur = None
    for i in range(n):
        if _F_GEN(h_tp, i) == 1:
            continue
        ch = allt[i]
        u = ord(ch)
        if u in (0, 10, 13):
            continue
        is_sp = u in SPACES
        if is_sp:
            if cur is not None:
                cur[0].append((" ", cur[5], cur[2] - 0.5 * cur[3], cur[5], cur[2] + 0.5 * cur[3], cur[3]))
            continue
        _F_LOOSE(h_tp, i, lb)
        x0 = lb.left - l0; y0 = t0_ - lb.top; x1 = lb.right - l0; y1 = t0_ - lb.bottom
        h = max(y1 - y0, 1.0); yc = 0.5 * (y0 + y1)
        if cur is not None:
            s = max(h, cur[3])
            join = (abs(yc - cur[2]) <= LINE_RISE * s and max(x0 - cur[5], cur[4] - x1) <= LINE_GAP * s)
            if join and not is_sp:
                dup = False
                rc = cur[0]
                for prev_i in range(len(rc) - 1, max(-1, len(rc) - 41), -1):
                    pc = rc[prev_i]
                    if pc[0] == ch and abs(pc[1] - x0) + abs(pc[2] - y0) < DUP * s:
                        dup = True
                        break
                if dup:
                    continue
        else:
            join = False
        if not join:
            if is_sp:
                continue
            cur = [[], i, yc, h, x0, x1]
            runs.append(cur)
        cur[0].append((" " if is_sp else ch, x0, y0, x1, y1, h))
        cur[2] = yc
        cur[3] = h
        if x0 < cur[4]: cur[4] = x0
        if x1 > cur[5]: cur[5] = x1

    def _soft_ink(wx0, wy0, wx1, wy1, sh_box):
        cx0, cy0, cx1, cy1 = sh_box
        pad_x = max(0.5, 0.15 * max(cy1 - cy0, 4.0)) if (cx1 - cx0) < 2.0 else 0.0
        X0 = max(0.0, cx0 - pad_x); X1 = min(W, cx1 + pad_x)
        Yb = max(0.0, H - cy1); Yt = min(H, H - cy0)
        if X1 - X0 < 1.0 or Yt - Yb < 1.0:
            return False
        if prep.get("page_img") is not None:
            band = prep["page_img"][int((H - Yt) * SCALE):math.ceil((H - Yb) * SCALE),
                                    int(X0 * SCALE):math.ceil(X1 * SCALE)]
        else:
            arr = p1.render(scale=SCALE, crop=(X0, Yb, W - X1, H - Yt), grayscale=True).to_numpy()
            band = arr[..., 0] if arr.ndim == 3 else arr
        return band_has_minus_ink(band)

    L_pdf = []
    for run in runs:
        C = sorted(run[0], key=lambda c: c[1])
        sp_ratios = []
        last_ns = None
        saw_sp = False
        for c in C:
            if c[0] == " ":
                saw_sp = True
                continue
            if saw_sp and last_ns is not None:
                g = c[1] - last_ns[3]
                s_ = max(c[5], last_ns[5])
                if g > 0 and s_ > 0:
                    sp_ratios.append(g / s_)
            last_ns = c
            saw_sp = False
        if sp_ratios:
            sp_ratios.sort()
            med_sp = sp_ratios[len(sp_ratios) // 2]
            line_gap_ratio = min(WORD_GAP, max(0.05, 0.85 * med_sp))
        else:
            line_gap_ratio = WORD_GAP

        words_txt = []
        cur_w = []
        prev = None
        space = True
        lx0 = ly0 = math.inf
        lx1 = ly1 = -math.inf
        for c in C:
            if c[0] == " ":
                space = True
                continue
            if prev is not None:
                gap = c[1] - prev[3]
                if gap > line_gap_ratio * max(c[5], prev[5]):
                    space = True
                elif prev[0] in ")]}\ufd3f" and c[0] in "([{\ufd3e$€£¥":
                    space = True
            if space and cur_w:
                words_txt.append(cur_w)
                cur_w = []
            cur_w.append(c)
            if c[1] < lx0: lx0 = c[1]
            if c[2] < ly0: ly0 = c[2]
            if c[3] > lx1: lx1 = c[3]
            if c[4] > ly1: ly1 = c[4]
            prev = c
            space = False
        if cur_w:
            words_txt.append(cur_w)

        if lx1 - lx0 < 0.5 or ly1 - ly0 < 0.5 or not words_txt:
            continue

        norm_ws = []
        word_boxes = []
        for cw in words_txt:
            raw_w = "".join(c[0] for c in cw)
            if "\u00ad" in raw_w:
                sh_c = next((c for c in cw if c[0] == "\u00ad"), None)
                sh_box = (sh_c[1], sh_c[2], sh_c[3], sh_c[4]) if sh_c else None
                nw = normalize_word(
                    raw_w,
                    soft_hyphen_has_ink=(lambda sb=sh_box: _soft_ink(lx0, ly0, lx1, ly1, sb)) if sh_box else None,
                )
                if re.fullmatch(r"[$€£¥]?\u00ad", raw_w) and _soft_ink(lx0, ly0, lx1, ly1, sh_box):
                    nw = raw_w.replace("\u00ad", "-")
            else:
                nw = normalize_word(raw_w)
            if nw:
                norm_ws.append(nw)
                if verification_fields is not None:
                    word_boxes.append((min(c[1] for c in cw), min(c[2] for c in cw),
                                       max(c[3] for c in cw), max(c[4] for c in cw)))
        raw_line_idx = len(L_pdf)
        if verification_fields is not None:
            for j, (word, box) in enumerate(zip(norm_ws, word_boxes)):
                left = 0.0 if j == 0 else (word_boxes[j - 1][2] + box[0]) / 2
                right = W if j + 1 == len(word_boxes) else (box[2] + word_boxes[j + 1][0]) / 2
                verification_fields.append((word, box, min(left, box[0]), max(right, box[2]), (raw_line_idx, j)))
        if norm_ws:
            L_pdf.append((" ".join(norm_ws), (lx0, ly0, lx1, ly1)))

    if not L_pdf:
        return [], "empty"

    st_tree = raw.FPDF_StructTree_GetForPage(p1.raw)
    is_tagged = bool(st_tree)
    if st_tree:
        raw.FPDF_StructTree_Close(st_tree)
    if is_tagged:
        order = list(range(len(L_pdf)))
        ord_name = "stored"
    else:
        order = B_mod.reading_order([[(b[1] + b[3]) / 2.0, 0.0, b[3] - b[1], b[0], b[2], 0, 0] for _, b in L_pdf])
        ord_name = "reading_order"

    if verification_fields is not None:
        inv_order = {raw_i: out_i for out_i, raw_i in enumerate(order)}
        for k_vf, vf in enumerate(verification_fields):
            raw_li, w_j = vf[4]
            verification_fields[k_vf] = (vf[0], vf[1], vf[2], vf[3], (inv_order.get(raw_li), w_j))

    out_lines = [
        {
            "text": L_pdf[i_l][0],
            "conf": 1.0,
            "box": [round(float(v), 2) for v in L_pdf[i_l][1]],
            "source": "pdf",
        }
        for i_l in order
    ]
    return out_lines, ord_name


_FINANCIAL_MARKS = frozenset("+-−‐‑‒–—﹣－.,()[]%‰‱٫٬")


def _financial_mark(c):
    return c in _FINANCIAL_MARKS or unicodedata.category(c) == "Sc"


def _financial_field(token, page_img=None, box=None):
    if not token:
        return False
    if len(token) >= 3 and set(token) == {"."}:
        if len(token) >= 5:
            return False
        if page_img is not None and box is not None:
            x0, y0, x1, y1 = box
            ix0 = max(0, int(math.floor(x0 * SCALE)))
            ix1 = min(page_img.shape[1], int(math.ceil(x1 * SCALE)))
            iy0 = max(0, int(math.floor(y0 * SCALE)))
            iy1 = min(page_img.shape[0], int(math.ceil(y1 * SCALE)))
            sub = page_img[iy0:iy1, ix0:ix1]
            if sub.size:
                rows = np.flatnonzero((sub < 180).any(axis=1))
                if len(rows) >= 2 and (rows[-1] - rows[0] + 1) > 0.40 * max(1.0, float(iy1 - iy0)):
                    return True
        return False
    return any(c.isdigit() for c in token) or all(_financial_mark(c) for c in token)


def _aligned_value_cells(fields, page_width):
    if not fields:
        return []
    boxes = np.asarray([f[1] for f in fields])
    yc = (boxes[:, 1] + boxes[:, 3]) / 2
    height = boxes[:, 3] - boxes[:, 1]
    standalone = np.asarray([f[2] == 0 and f[3] == page_width for f in fields])
    isolated = standalone | np.asarray([
        min(f[1][0] - f[2], f[3] - f[1][2]) >= 0.22 * h for f, h in zip(fields, height)
    ])
    number = np.asarray([any(c.isdigit() for c in f[0]) for f in fields])
    columns = []
    for edge in (0, 2):
        order = np.argsort(boxes[:, edge])
        columns.append((boxes[order, edge], order, edge))

    cells = []
    for i, field in enumerate(fields):
        if not isolated[i] or _financial_field(field[0]):
            continue
        h = height[i]
        tol = min(3.0, max(1.25, 0.25 * h))
        for edges, order, edge in columns:
            x = boxes[i, edge]
            ids = order[np.searchsorted(edges, x - tol):np.searchsorted(edges, x + tol, side="right")]
            rows = ids[isolated[ids] & (np.abs(yc[ids] - yc[i]) > h)]
            if number[rows].any():
                cells.append(field)
                break
            if not standalone[i]:
                continue
            peers = rows[standalone[rows]]
            if len(peers) < 2 or np.ptp(yc[peers]) <= h:
                continue
            if edge == 2 or np.any((np.abs(yc - yc[i]) < 0.45 * h) & (boxes[:, 2] < boxes[i, 0] - h)):
                cells.append(field)
                break
    return cells


def _strict_token(token, folding):
    token = re.sub(r"\s+", "", token).translate(_ORNATE_PARENS)
    token = re.sub(r"[\u2212\u2010-\u2014\ufe63\uff0d]", "-", token)
    return "".join(folding.get(c, c) for c in token)


def _field_band(prep, field, retry=False):
    _, (x0, y0, x1, y1), left, right = field[:4]
    img = prep["page_img"]
    h = (y1 - y0) * SCALE
    if h <= 0 or x1 <= x0:
        return None
    x0, x1 = x0 * SCALE, x1 * SCALE
    y0, y1 = y0 * SCALE, y1 * SCALE
    l = max(0, math.floor(max(left * SCALE, x0 - 0.55 * h)))
    r = min(img.shape[1], math.ceil(min(right * SCALE, x1 + 0.55 * h)))
    t = max(0, math.floor(y0 - 0.45 * h))
    b = min(img.shape[0], math.ceil(y1 + 0.45 * h))
    if b <= t or r <= l or b - t > 384 or r - l > 1536:
        return None
    band = img[t:b, l:r]
    if band.size and float(np.median(band)) < 128.0:
        band = (255 - band).astype(np.uint8)
    yc = (y1 + y0) / 2 - t
    if not retry:
        top = max(0, int(y0 - t))
        inner = band[top:math.ceil(y1 - t), max(0, int(x0 - l)):math.ceil(x1 - l)]
        rows = np.flatnonzero((inner < 160).any(axis=1))
        if len(rows) >= 2 and rows[-1] - rows[0] >= 0.35 * h:
            yc = top + (rows[-1] + rows[0] + 1) / 2
            h = max(4.0, 1.10 * (rows[-1] - rows[0] + 1))
    return band, (yc, 0.0, h, x0 - l, x1 - l)


def _read_fields(requests, preps, reader, retry=False, pad_gpu=False):
    W_TARGET = 1024
    X_PAD = 12
    Y_PAD = 8

    def flush(batch):
        shelves = []
        y_cur = 4
        max_w = 0
        placed = []
        for item in batch:
            key, band, (yc, slp, h, x0, x1) = item
            bh, bw = band.shape
            for sh in shelves:
                if sh[2] + bw + X_PAD <= W_TARGET and bh <= sh[1]:
                    px, py = sh[2], sh[0]
                    sh[2] += bw + X_PAD
                    if sh[2] > max_w:
                        max_w = sh[2]
                    placed.append((key, band, (yc, slp, h, x0, x1), px, py))
                    break
            else:
                px, py = 6, y_cur
                shelves.append([y_cur, bh, px + bw + X_PAD])
                if px + bw + X_PAD > max_w:
                    max_w = px + bw + X_PAD
                y_cur += bh + Y_PAD
                placed.append((key, band, (yc, slp, h, x0, x1), px, py))
        h_raw = y_cur + 4
        w_raw = max_w + 6
        if pad_gpu:
            h_pad = 512 if h_raw <= 512 else 1024 if h_raw <= 1024 else ((h_raw + 255) // 256) * 256
            w_pad = 1024 if w_raw <= 1024 else ((w_raw + 255) // 256) * 256
        else:
            h_pad, w_pad = h_raw, w_raw
        canvas = np.full((h_pad, w_pad), 255, dtype=np.uint8)
        geo = []
        for key, band, (yc, slp, h, x0, x1), px, py in placed:
            bh, bw = band.shape
            canvas[py:py + bh, px:px + bw] = band
            geo.append((py + yc, slp, h, px + x0, px + x1))
        reads = reader(canvas, geo)
        if len(reads) != len(placed):
            return
        for (key, _, _, _, _), read in zip(placed, reads):
            results[key] = read

    results = {}
    pending = []
    for pi, fi in requests:
        item = _field_band(preps[pi], preps[pi]["fields"][fi], retry)
        if item is not None:
            pending.append(((pi, fi), *item))
    pending.sort(key=lambda item: item[1].shape[1])
    batch = []
    area_est = 0
    for item in pending:
        bh, bw = item[1].shape
        item_area = (bh + Y_PAD) * (bw + X_PAD)
        if batch and (len(batch) >= 128 or area_est + item_area > 900_000):
            flush(batch)
            batch = []
            area_est = 0
        batch.append(item)
        area_est += item_area
    if batch:
        flush(batch)
    return results


def _field_band_2x(prep, field):
    p1 = prep.get("p1")
    cropbox = prep.get("cropbox")
    if p1 is None or cropbox is None:
        return None
    _, (x0, y0, x1, y1), left, right = field[:4]
    l0, b0, r0, t0_ = cropbox
    W, H = float(r0 - l0), float(t0_ - b0)
    h_pt = y1 - y0
    if h_pt <= 0 or x1 <= x0:
        return None
    X0 = max(0.0, max(left, x0 - 0.55 * h_pt))
    X1 = min(W, min(right, x1 + 0.55 * h_pt))
    Y0 = max(0.0, y0 - 0.45 * h_pt)
    Y1 = min(H, y1 + 0.45 * h_pt)
    if X1 <= X0 or Y1 <= Y0:
        return None
    sc2 = 2.0 * SCALE
    bw_est, bh_est = int(math.ceil((X1 - X0) * sc2)), int(math.ceil((Y1 - Y0) * sc2))
    if bh_est < 4 or bw_est < 4 or bh_est > 512 or bw_est > 2048:
        return None
    crop = (X0, max(0.0, H - Y1), max(0.0, W - X1), max(0.0, Y0))
    arr = p1.render(scale=sc2, crop=crop, grayscale=True).to_numpy()
    band = arr[..., 0] if arr.ndim == 3 else arr
    if band.size == 0 or band.shape[0] < 4 or band.shape[1] < 4:
        return None
    if float(np.median(band)) < 128.0:
        band = (255 - band).astype(np.uint8)
    bx0, bx1 = (x0 - X0) * sc2, (x1 - X0) * sc2
    by0, by1 = (y0 - Y0) * sc2, (y1 - Y0) * sc2
    h = max(4.0, by1 - by0)
    yc = 0.5 * (by0 + by1)
    top = max(0, int(by0))
    inner = band[top:math.ceil(by1), max(0, int(bx0)):math.ceil(bx1)]
    if inner.size:
        rows = np.flatnonzero((inner < 160).any(axis=1))
        if len(rows) >= 2 and rows[-1] - rows[0] >= 0.35 * h:
            yc = top + (rows[-1] + rows[0] + 1) / 2
            h = max(4.0, 1.10 * (rows[-1] - rows[0] + 1))
    return band, (yc, 0.0, h, bx0, bx1)


def _read_fields_2x(requests, preps, reader):
    if not requests:
        return {}
    by_page = collections.defaultdict(list)
    for pi, fi in requests:
        by_page[pi].append(fi)

    pending = []
    sc2 = 2.0 * SCALE
    for pi, fis in by_page.items():
        prep = preps[pi]
        p1 = prep.get("p1")
        cropbox = prep.get("cropbox")
        if p1 is None or cropbox is None:
            continue
        l0, b0, r0, t0_ = cropbox
        W, H = float(r0 - l0), float(t0_ - b0)
        f_rects = []
        for fi in fis:
            _, (x0, y0, x1, y1), left, right = prep["fields"][fi][:4]
            h_pt = y1 - y0
            if h_pt <= 0 or x1 <= x0:
                continue
            X0 = max(0.0, max(left, x0 - 0.55 * h_pt))
            X1 = min(W, min(right, x1 + 0.55 * h_pt))
            Y0 = max(0.0, y0 - 0.45 * h_pt)
            Y1 = min(H, y1 + 0.45 * h_pt)
            if X1 > X0 and Y1 > Y0:
                f_rects.append((fi, x0, y0, x1, y1, X0, Y0, X1, Y1))
        if not f_rects:
            continue
        uX0 = min(r[5] for r in f_rects)
        uY0 = min(r[6] for r in f_rects)
        uX1 = max(r[7] for r in f_rects)
        uY1 = max(r[8] for r in f_rects)
        use_union = ((uX1 - uX0) * sc2) * ((uY1 - uY0) * sc2) <= 4_000_000
        union_img = None
        if use_union:
            crop = (uX0, max(0.0, H - uY1), max(0.0, W - uX1), max(0.0, uY0))
            arr = p1.render(scale=sc2, crop=crop, grayscale=True).to_numpy()
            union_img = arr[..., 0] if arr.ndim == 3 else arr
        for fi, x0, y0, x1, y1, X0, Y0, X1, Y1 in f_rects:
            if union_img is not None:
                px0 = max(0, int(math.floor((X0 - uX0) * sc2)))
                px1 = min(union_img.shape[1], int(math.ceil((X1 - uX0) * sc2)))
                py0 = max(0, int(math.floor((Y0 - uY0) * sc2)))
                py1 = min(union_img.shape[0], int(math.ceil((Y1 - uY0) * sc2)))
                band = union_img[py0:py1, px0:px1]
                ox, oy = uX0 + px0 / sc2, uY0 + py0 / sc2
            else:
                item = _field_band_2x(prep, prep["fields"][fi])
                if item is not None:
                    pending.append(((pi, fi), *item))
                continue
            if band.size == 0 or band.shape[0] < 4 or band.shape[1] < 4 or band.shape[0] > 512 or band.shape[1] > 2048:
                continue
            if float(np.median(band)) < 128.0:
                band = (255 - band).astype(np.uint8)
            bx0, bx1 = (x0 - ox) * sc2, (x1 - ox) * sc2
            by0, by1 = (y0 - oy) * sc2, (y1 - oy) * sc2
            h = max(4.0, by1 - by0)
            yc = 0.5 * (by0 + by1)
            top = max(0, int(by0))
            inner = band[top:math.ceil(by1), max(0, int(bx0)):math.ceil(bx1)]
            if inner.size:
                rows = np.flatnonzero((inner < 160).any(axis=1))
                if len(rows) >= 2 and rows[-1] - rows[0] >= 0.35 * h:
                    yc = top + (rows[-1] + rows[0] + 1) / 2
                    h = max(4.0, 1.10 * (rows[-1] - rows[0] + 1))
            pending.append(((pi, fi), band, (yc, 0.0, h, bx0, bx1)))
    if not pending:
        return {}
    results = {}
    pending.sort(key=lambda item: item[1].shape[1])

    def flush(batch, width, height):
        h_pad = ((height + 255) // 256) * 256
        w_pad = 512 if width <= 512 else 1024 if width <= 1024 else ((width + 255) // 256) * 256
        canvas = np.full((h_pad, w_pad), 255, dtype=np.uint8)
        geo = []
        y = 6
        for key, band, (yc, slp, h, x0, x1) in batch:
            bh, bw = band.shape
            canvas[y:y + bh, 8:8 + bw] = band
            geo.append((y + yc, slp, h, x0 + 8, x1 + 8))
            y += bh + 10
        reads = reader(canvas, geo)
        if len(reads) != len(batch):
            return
        for (key, _, _), read in zip(batch, reads):
            results[key] = read

    batch, width, height = [], 0, 6
    for item in pending:
        bh, bw = item[1].shape
        if batch and (len(batch) >= 32 or max(width, bw + 16) * (height + bh + 10) > 600_000):
            flush(batch, width, height)
            batch, width, height = [], 0, 6
        batch.append(item)
        width, height = max(width, bw + 16), height + bh + 10
    if batch:
        flush(batch, width, height)
    return results


def _tokens_agree_strict(want, got, folding):
    if got is None:
        return False
    w = _strict_token(want, folding)
    g = _strict_token(got, folding)
    if w == g:
        return True
    def _strip_trail(s):
        if len(s) >= 2 and s[-1] in ",;:":
            s = s[:-1]
        if len(s) >= 3 and s.endswith(")."):
            s = s[:-1]
        return s
    w2, g2 = _strip_trail(w), _strip_trail(g)
    if w2 == g2 and (w != w2 or g != g2):
        return True
    if len(w) >= 2 and w.endswith(",") and g.endswith(".") and w[:-1] == g[:-1]:
        return True
    return False


def _has_systematic_digit_map(contradictions, folding):
    sub_counts = collections.Counter()
    for want, got in contradictions:
        w = _strict_token(want, folding)
        g = _strict_token(got or "", folding)
        if len(w) == len(g) and w != g:
            seen_in_tok = set()
            for cw, cg in zip(w, g):
                if cw != cg and (cw.isdigit() or (cw.isalpha() and cg.isdigit())):
                    seen_in_tok.add((cw, cg))
            for pair in seen_in_tok:
                sub_counts[pair] += 1
                if sub_counts[pair] >= 2:
                    return True
    return False


_CERT_AMT_CHARS = frozenset("0123456789.,-+%$€£¥()")


def _is_certified_repair(want, got1, got2, folding):
    if not (got1 and got2):
        return False
    g1s, g2s = got1.strip(), got2.strip()
    if not g1s or not g2s or "\ufffd" in g1s or "\ufffd" in g2s:
        return False
    if not _tokens_agree_strict(g1s, g2s, folding):
        return False
    ws = _strict_token(want, folding)
    gs = _strict_token(g2s, folding)
    if not ws or not gs:
        return False
    if not (all(c in _CERT_AMT_CHARS for c in ws) and all(c in _CERT_AMT_CHARS for c in gs)):
        return False
    w_skel = "".join("D" if c.isdigit() else c for c in ws)
    g_skel = "".join("D" if c.isdigit() else c for c in gs)
    if w_skel != g_skel or sum(c.isdigit() for c in ws) < 1:
        return False
    return True


def _substitute_token_in_lines(prep, field, replacement):
    pdf_lines = prep.get("pdf_lines")
    if not pdf_lines or not pdf_lines[0]:
        return False
    want, (fx0, fy0, fx1, fy1), _, _ = field[:4]
    span = field[4] if len(field) >= 5 else None
    if span is not None and span[0] is not None:
        line_idx, word_idx = span
        if not (0 <= line_idx < len(pdf_lines[0])):
            return False
        ln = pdf_lines[0][line_idx]
        toks = ln["text"].split()
        if not (0 <= word_idx < len(toks)) or toks[word_idx] != want:
            return False
        toks[word_idx] = replacement.strip()
        ln["text"] = " ".join(toks)
        ln["source"] = "pdf+ocr_fix"
        prep.setdefault("ocr_fixes", []).append((want, replacement.strip()))
        return True
    fxc, fyc = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
    best_i = None
    best_d = 1e9
    for idx_l, ln in enumerate(pdf_lines[0]):
        lx0, ly0, lx1, ly1 = ln["box"]
        if ly0 - 4.0 <= fyc <= ly1 + 4.0 and lx0 - 6.0 <= fxc <= lx1 + 6.0:
            toks = ln["text"].split()
            if toks.count(want) == 1:
                d = abs(0.5 * (ly0 + ly1) - fyc)
                if d < best_d:
                    best_d = d
                    best_i = idx_l
    if best_i is None:
        return False
    ln = pdf_lines[0][best_i]
    toks = ln["text"].split()
    pos = toks.index(want)
    toks[pos] = replacement.strip()
    ln["text"] = " ".join(toks)
    ln["source"] = "pdf+ocr_fix"
    prep.setdefault("ocr_fixes", []).append((want, replacement.strip()))
    return True


def _check_one_page(prep, reader, pad_gpu, folding):
    preps1 = [prep]
    fields = [(0, fi) for fi in range(len(prep["fields"]))]
    reads = _read_fields(fields, preps1, reader, pad_gpu=pad_gpu)
    strict_count = prep["amount_count"] + prep.get("cell_count", 0)
    retry = [(0, fi) for _, fi in fields if fi < strict_count
             and (0, fi) in reads and not reads[0, fi].strip(" \t\r\n\ufffd")]
    if retry:
        reads.update(_read_fields(retry, preps1, reader, retry=True, pad_gpu=pad_gpu))

    contra_fis = []
    for fi in range(strict_count):
        want = prep["fields"][fi][0]
        got = reads.get((0, fi))
        if not _tokens_agree_strict(want, got, folding):
            contra_fis.append(fi)
    cap_2x = min(24, max(8, int(0.15 * max(1, strict_count))))
    reread_2x_reqs = [(0, fi) for fi in contra_fis] if (0 < len(contra_fis) <= cap_2x and prep.get("p1") is not None) else []
    reads_2x = _read_fields_2x(reread_2x_reqs, preps1, reader) if reread_2x_reqs else {}

    matched = 0
    amt_contras = []
    cell_contras = []
    amt_n = prep["amount_count"]
    cell_n = prep.get("cell_count", 0)
    for fi, (want, *_) in enumerate(prep["fields"]):
        got1 = reads.get((0, fi))
        got = got1
        got2 = reads_2x.get((0, fi))
        if fi < strict_count:
            same = _tokens_agree_strict(want, got1, folding)
            if not same and got2 is not None:
                if _tokens_agree_strict(want, got2, folding):
                    same = True
                elif got2 and got2.strip():
                    got = got2
            if not same:
                if fi < amt_n:
                    amt_contras.append((fi, want, got1, got2 if got2 is not None else got1))
                else:
                    cell_contras.append((fi, want, got))
        else:
            same = (got1 is not None and _strict_token(norm_token(got1), folding)
                    == _strict_token(norm_token(want), folding))
        matched += int(same)

    all_contras = [(w, g2 or g1) for _, w, g1, g2 in amt_contras] + [(w, g) for _, w, g in cell_contras]
    if cell_contras:
        def _is_multi_digit_num(s):
            s2 = _strict_token(s or "", folding)
            return sum(ch.isdigit() for ch in s2) >= 2 and all(ch.isdigit() or ch in ".,-+%$€£¥()" for ch in s2)
        def _is_numeric_read(s):
            s2 = _strict_token(s or "", folding)
            nd = sum(ch.isdigit() for ch in s2)
            return nd >= 1 and nd >= 0.5 * len(s2)
        multi_num = [c for c in cell_contras if _is_multi_digit_num(c[2])]
        num_cell_contras = [c for c in cell_contras if _is_numeric_read(c[2])]
        if multi_num or len(num_cell_contras) >= 2 or (cell_n <= 4 and num_cell_contras) or _has_systematic_digit_map(all_contras, folding):
            prep["reject"] = f"cell_check:{len(multi_num) or len(num_cell_contras) or len(cell_contras)}/{cell_n}_mismatch"
        else:
            matched += len(cell_contras)

    if prep["reject"] is None and amt_contras:
        n_c = len(amt_contras)
        max_fix = max(2, min(16, int(0.06 * amt_n)))
        if _has_systematic_digit_map(all_contras, folding):
            prep["reject"] = f"amount_check:systematic_map_{n_c}/{amt_n}"
        elif n_c > max_fix or amt_n <= 10 or (n_c / float(amt_n)) > 0.10 or not prep.get("pdf_lines"):
            prep["reject"] = f"amount_check:{n_c}/{amt_n}_mismatch"
        else:
            for fi, want, got1, got2 in amt_contras:
                if not (_is_certified_repair(want, got1, got2, folding)
                        and _substitute_token_in_lines(prep, prep["fields"][fi], got2)):
                    prep["reject"] = f"amount_check:uncertified_{n_c}/{amt_n}"
                    break
    return (matched, len(prep["fields"]))


def batch_reader_check(preps, net, lm, dev, half, a, read_bands_fn):
    import fastpipe
    folding = {**fastpipe.SAME, **fastpipe.SAME_I}

    def reader(canvas, geo):
        return read_bands_fn(net, lm, canvas, geo, dev, half, a)[0]

    pad_gpu = (str(dev) != "cpu")
    return [_check_one_page(prep, reader, pad_gpu, folding) for prep in preps]


DARK = 200


def _find_leftover_regions_fast(notext):
    from scipy import ndimage as ndi
    H_im, W_im = notext.shape[:2]
    page_area = float(max(1, H_im * W_im))
    dark_raw = notext < DARK
    if not dark_raw.any():
        return False, []
    dark = dark_raw.copy()
    L = 12
    cs = np.cumsum(dark, 1, dtype=np.int32)
    run = np.zeros_like(dark)
    run[:, L:] = (cs[:, L:] - cs[:, :-L]) == L
    cs = np.cumsum(dark, 0, dtype=np.int32)
    runv = np.zeros_like(dark)
    runv[L:, :] = (cs[L:, :] - cs[:-L, :]) == L
    if run.any():
        dark &= ~ndi.maximum_filter1d(run, 2 * L + 1, axis=1, mode="constant")
    if runv.any():
        dark &= ~ndi.maximum_filter1d(runv, 2 * L + 1, axis=0, mode="constant")
    raw_boxes = []
    if dark.any():
        lab, k = ndi.label(dark)
        if k:
            for sl in ndi.find_objects(lab):
                if sl is None:
                    continue
                h_ = sl[0].stop - sl[0].start
                w_ = sl[1].stop - sl[1].start
                if h_ >= 3 and w_ >= 2:
                    raw_boxes.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    merged = []
    for bx in sorted(raw_boxes, key=lambda r: (r[1], r[0])):
        x0, y0, x1, y1 = bx
        placed = False
        for i, (mx0, my0, mx1, my1) in enumerate(merged):
            if x0 <= mx1 + 24 and x1 >= mx0 - 24 and y0 <= my1 + 12 and y1 >= my0 - 12:
                merged[i] = (min(mx0, x0), min(my0, y0), max(mx1, x1), max(my1, y1))
                placed = True
                break
        if not placed:
            merged.append(bx)
    cand_boxes = []
    for x0, y0, x1, y1 in merged:
        w_, h_ = x1 - x0, y1 - y0
        if w_ < 10 or h_ < 4:
            continue
        area = float(w_ * h_)
        if area > 0.35 * page_area:
            continue
        if area > 40000 and float((notext[y0:y1, x0:x1] < DARK).mean()) > 0.50:
            continue
        cand_boxes.append((max(0, x0 - 8), max(0, y0 - 6), min(W_im, x1 + 8), min(H_im, y1 + 6)))

    dark_fill = notext < 140
    if int(dark_fill.sum()) >= 720:
        dlab, dk = ndi.label(dark_fill)
        if dk:
            for sl in ndi.find_objects(dlab):
                if sl is None:
                    continue
                y0, y1 = sl[0].start, sl[0].stop
                x0, x1 = sl[1].start, sl[1].stop
                w_, h_ = x1 - x0, y1 - y0
                if w_ < 36 or h_ < 20:
                    continue
                if float(w_ * h_) > 0.45 * page_area:
                    continue
                sub = notext[y0:y1, x0:x1]
                med = float(np.median(sub))
                if med < 140.0 and float(np.percentile(sub, 95)) >= med + 35.0:
                    if _text_like_blobs(sub > min(210.0, med + 35.0)) >= 4:
                        cand_boxes.append((max(0, x0 - 6), max(0, y0 - 6), min(W_im, x1 + 6), min(H_im, y1 + 6)))

    if not cand_boxes:
        return bool(raw_boxes), []
    return True, cand_boxes


def _cluster_leftover_boxes(cand_boxes, pad_x=36, pad_y=28, max_regions=6):
    boxes = [list(b) for b in cand_boxes]
    changed = True
    while changed and len(boxes) > 1:
        changed = False
        out = []
        for b in sorted(boxes, key=lambda r: (r[1], r[0])):
            for o in out:
                if b[0] <= o[2] + pad_x and b[2] >= o[0] - pad_x and b[1] <= o[3] + pad_y and b[3] >= o[1] - pad_y:
                    o[0] = min(o[0], b[0]); o[1] = min(o[1], b[1])
                    o[2] = max(o[2], b[2]); o[3] = max(o[3], b[3])
                    changed = True
                    break
            else:
                out.append(list(b))
        boxes = out
    boxes.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
    return [tuple(b) for b in boxes[:max_regions]]


def ocr_leftover_regions_fast(prep, cand_boxes, read_region_fn):
    if not cand_boxes:
        return []
    p2 = prep["p2"]
    l0, b0, r0, t0_ = prep["cropbox"]
    W, H = float(r0 - l0), float(t0_ - b0)
    regions = _cluster_leftover_boxes(cand_boxes)
    out = []
    for ux0, uy0, ux1, uy1 in regions:
        Yb = max(0.0, H - uy1)
        Yt = min(H, H - uy0)
        if ux1 - ux0 < 10 or Yt - Yb < 4:
            continue
        sc = SCALE * 0.75 if (ux1 - ux0) * (Yt - Yb) > 250_000 else SCALE
        arr = p2.render(scale=sc, crop=(ux0, Yb, W - ux1, H - Yt), grayscale=True).to_numpy()
        im_crop = np.ascontiguousarray(arr[..., 0] if arr.ndim == 3 else arr)
        if im_crop.size == 0 or im_crop.shape[0] < 8 or im_crop.shape[1] < 8:
            continue
        if float(np.median(im_crop)) < 128.0:
            im_crop = np.ascontiguousarray(255 - im_crop)
        lines_in = read_region_fn(im_crop)
        scale_ratio = SCALE / sc
        ox_pt, oy_pt = ux0, H - Yt
        for pl in lines_in:
            txt = pl["text"]
            if any(ch.isdigit() for ch in txt) or sum(ch.isalnum() for ch in txt) >= 3:
                bx = pl["box"]
                out.append({
                    "text": txt,
                    "conf": pl["conf"],
                    "box": [
                        round(ox_pt + bx[0] * scale_ratio, 2),
                        round(oy_pt + bx[1] * scale_ratio, 2),
                        round(ox_pt + bx[2] * scale_ratio, 2),
                        round(oy_pt + bx[3] * scale_ratio, 2),
                    ],
                    "source": "pixels",
                })
    return out


def prepare_page_fast(d1, d2, pg_idx):
    try:
        p1 = d1[pg_idx]
        if p1.get_rotation() % 360 != 0:
            return {"reject": "rotated", "pg_idx": pg_idx}

        ann = 0
        for i in range(raw.FPDFPage_GetAnnotCount(p1.raw)):
            an = raw.FPDFPage_GetAnnot(p1.raw, i)
            st = raw.FPDFAnnot_GetSubtype(an)
            raw.FPDFPage_CloseAnnot(an)
            ann += st not in (raw.FPDF_ANNOT_LINK, raw.FPDF_ANNOT_POPUP)
        if ann:
            return {"reject": "ink_check:annotations", "pg_idx": pg_idx}

        tp = p1.get_textpage()
        n = tp.count_chars()
        allt = tp.get_text_range()
        cand = fast_tokens(allt, n)
        if cand is None:
            return {"reject": "astral_chars", "pg_idx": pg_idx}
        if is_cjk_text(allt):
            return {"reject": "cjk_fallback", "pg_idx": pg_idx}
        if len(cand) < K_SAMPLE:
            return {"reject": "under_12_tokens", "pg_idx": pg_idx}

        l0, b0, r0, t0_ = p1.get_cropbox()
        W, H = float(r0 - l0), float(t0_ - b0)
        h_tp = tp.raw
        code = np.frombuffer(allt.encode("utf-32-le"), np.uint32)
        keep_char = (code > 32) & (code != 160) & (code != 0x7F) & (code != 0x3000) & ~((code >= 0x2000) & (code < 0x200C))
        nz = np.nonzero(keep_char)[0]
        m_nz = len(nz)
        bx_nz = np.empty((m_nz, 4), dtype=np.float64)
        for k_i, i in enumerate(nz.tolist()):
            _F_TIGHT(h_tp, i, _L, _R, _B, _T)
            bx_nz[k_i, 0] = _L.value
            bx_nz[k_i, 1] = _B.value
            bx_nz[k_i, 2] = _R.value
            bx_nz[k_i, 3] = _T.value

        a_, b_, c_, d_ = bx_nz[:, 0], bx_nz[:, 1], bx_nz[:, 2], bx_nz[:, 3]
        sz_ok = (c_ - a_ >= 0.2) & (d_ - b_ >= 0.2)
        idx = nz[sz_ok]
        ak, bk, ck, dk, codek = a_[sz_ok], b_[sz_ok], c_[sz_ok], d_[sz_ok], code[idx]

        offm = (ck <= l0) | (ak >= r0) | (dk <= b0) | (bk >= t0_)
        if int(offm.sum()):
            return {"reject": "ink_check:off_page", "pg_idx": pg_idx}

        on = ~offm
        if _check_stacked(ak, bk, ck, dk, codek, idx, on):
            return {"reject": "ink_check:stacked", "pg_idx": pg_idx}

        full = _render_72(p1)
        p2 = d2[pg_idx]
        for o in p2.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], max_depth=12):
            raw.FPDFPageObj_SetIsActive(o.raw, False)
        notext = _render_72(p2)
        if notext.shape != full.shape:
            return {"reject": "ink_check:error", "pg_idx": pg_idx}

        diff = np.abs(full - notext) >= DIFF_MIN
        hh, ww = full.shape
        x0 = np.clip(((ak - l0) - 1.0).astype(np.int32), 0, ww)
        x1 = np.clip(((ck - l0) + 2.0).astype(np.int32), 0, ww)
        y0 = np.clip(((t0_ - dk) - 1.0).astype(np.int32), 0, hh)
        y1 = np.clip(((t0_ - bk) + 2.0).astype(np.int32), 0, hh)
        I = np.zeros((hh + 1, ww + 1), dtype=np.int32)
        I[1:, 1:] = np.cumsum(np.cumsum(diff, axis=0, dtype=np.int32), axis=1)
        cnt = I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]
        valid = on & (x1 > x0) & (y1 > y0)
        if int((valid & (cnt == 0)).sum()):
            return {"reject": "ink_check:text_without_ink", "pg_idx": pg_idx}

        notext_for_leftover = notext if notext.size <= 2_500_000 else None

        rng = random.Random(pg_idx * 1000003 + len(allt))
        wd = [t for t in cand if len(re.sub(r"[\W\d_]", "", t[1])) >= 4]
        nm = [t for t in cand if t not in wd]
        kw = min(len(wd), max(K_SAMPLE // 2, K_SAMPLE - len(nm)))
        pick = rng.sample(wd, kw) + rng.sample(nm, K_SAMPLE - kw)

        bands, geo, toks = [], [], []
        y = 4
        MW = 0
        upright = 0
        for start, tok in pick:
            end = start + len(tok)
            lb = _LB
            l = b_t = math.inf
            r = t_t = -math.inf
            for j in range(start, end):
                _F_LOOSE(h_tp, j, lb)
                if lb.left < l: l = lb.left
                if lb.bottom < b_t: b_t = lb.bottom
                if lb.right > r: r = lb.right
                if lb.top > t_t: t_t = lb.top
            l -= l0; r -= l0; b_t -= b0; t_t -= b0
            h_t = max(t_t - b_t, 2.0)
            upright += (r - l) >= 0.8 * h_t * min(len(tok), 3) / 3.0
            X0 = min(max(0.0, l - 0.8 * h_t), W)
            X1 = max(min(W, r + 0.8 * h_t), 0.0)
            Yb = min(max(0.0, b_t - 0.55 * h_t), H)
            Yt = max(min(H, t_t + 0.55 * h_t), 0.0)
            if X1 - X0 < 3.0 or Yt - Yb < 3.0:
                upright = -99
                break
            arr = p1.render(scale=SCALE, crop=(X0, Yb, W - X1, H - Yt), grayscale=True).to_numpy()
            band = np.ascontiguousarray(arr[..., 0] if arr.ndim == 3 else arr)
            bands.append((y, band))
            geo.append((y + (Yt - (b_t + t_t) / 2.0) * SCALE, 0.0, h_t * SCALE, (l - X0) * SCALE + 6.0, (r - X0) * SCALE + 6.0))
            toks.append(norm_token(tok))
            y += band.shape[0] + 4
            MW = max(MW, band.shape[1])

        if upright < 0:
            return {"reject": "reader_check:bad_boxes", "pg_idx": pg_idx}
        if upright < K_SAMPLE - 2:
            return {"reject": "reader_check:rotated", "pg_idx": pg_idx}

        canvas = np.full((y, MW + 12), 255, dtype=np.uint8)
        for yy, band in bands:
            canvas[yy:yy + band.shape[0], 6:6 + band.shape[1]] = band

        return {
            "reject": None,
            "fast": True,
            "pg_idx": pg_idx,
            "canvas": canvas,
            "geo": geo,
            "toks": toks,
            "allt": allt,
            "tp": tp,
            "cropbox": (l0, b0, r0, t0_),
            "notext_for_leftover": notext_for_leftover,
            "p1": p1,
            "p2": p2,
        }
    except PdfiumError:
        return {"reject": "ink_check:pdfium_error", "pg_idx": pg_idx}


def batch_reader_check_fast(preps, net, lm, dev, half, a, read_bands_fn):
    if not preps:
        return []
    import fastpipe
    FOLD = {**fastpipe.SAME, **fastpipe.SAME_I}
    fold = lambda t_: "".join(FOLD.get(ch, ch) for ch in t_)

    out = []
    for p in preps:
        reads, _ = read_bands_fn(net, lm, p["canvas"], p["geo"], dev, half, a)
        toks = p["toks"]
        ok = sum(fold(norm_token(re.sub(r"\s+", "", rd))) == fold(tk) for tk, rd in zip(toks, reads))
        out.append((ok, len(toks)))
    return out
