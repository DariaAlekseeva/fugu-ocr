import re
import numpy as np

LEAD = re.compile(r"[…‥.．・·:：]{3,}")

def strip_leaders(t, bx=None, tl=None):
    if not LEAD.search(t): return t
    if tl is not None:
        n_tl = sum(1 for x, y in tl if bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]); n_rd = sum(1 for c in t if not c.isspace())
        if n_tl >= 0.7 * n_rd: return t
    return LEAD.sub("", t)

def line_box(l):
    a, b, h, x0, x1 = l[:5]; yc = a + b * (x0 + x1) / 2; return [x0, yc - h / 2, x1, yc + h / 2]

def cover(bx, boxes):
    x0, y0, x1, y1 = bx; w, h = max(int((x1 - x0) / 2) + 1, 1), max(int((y1 - y0) / 2) + 1, 1); m = np.zeros((h, w), bool)
    for b in boxes:
        if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1: continue
        m[max(int((b[1] - y0) / 2), 0):max(int((b[3] - y0) / 2) + 1, 0), max(int((b[0] - x0) / 2), 0):max(int((b[2] - x0) / 2) + 1, 0)] = True
    return m.mean()

def image_drop(bx, images, tl_centres, thr=0.5):
    if not images or cover(bx, images) < thr: return False
    return not any(bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3] for x, y in tl_centres)

def read_page(trunk, head, V, R, a, pdf=None, dev="cuda"):
    import lineB as B, cjk_head as H
    fa, fc, P, Rg, _ = B.page_maps(trunk, a, dev, dev == "cuda")
    found = [tuple(float(v) for v in x[:5]) for x in B.decode_lines(P, Rg, a, 0.5, ink="band")]
    if not found: return []
    g = H.route_p(trunk, fa, fc, found, R, dev).argmax(1)
    ci = [i for i in range(len(found)) if g[i] == 1]; li = [i for i in range(len(found)) if g[i] != 1]
    text = {}
    for i, t in zip(ci, H.read_true(trunk, head, a, [found[i] for i in ci], V, dev) if ci else []): text[i] = t
    for i, t in zip(li, B.read_maps(trunk, fa, fc, [found[i] for i in li], dev, dev == "cuda", space_bias=1.0) if li else []): text[i] = t
    redo = [i for i in li if "�" in text[i]]
    for i, t in zip(redo, H.read_true(trunk, head, a, [found[i] for i in redo], V, dev) if redo else []): text[i] = t
    out = []
    for i, l in enumerate(found):
        drop = pdf is not None and image_drop(line_box(l), pdf["images"], pdf["tl"])
        out.append((l, None if drop else strip_leaders(text[i], line_box(l), pdf["tl"] if pdf is not None else None)))
    return out
