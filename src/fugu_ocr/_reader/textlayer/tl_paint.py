import ctypes

import numpy as np
import pypdfium2.raw as pdf


def _opaque_color(obj, getter):
    rgba = [ctypes.c_uint() for _ in range(4)]
    if getter(obj, *rgba) and rgba[3].value == 255:
        return tuple(c.value for c in rgba[:3])
    return None


def _mul_mat(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _apply_pt(m, x, y):
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _obj_matrix(obj):
    m = obj.get_matrix()
    return (m.a, m.b, m.c, m.d, m.e, m.f)


def _obj_bounds(obj, parent_m):
    l, b, r, t = obj.get_bounds()
    if parent_m is None:
        return (l, b, r, t)
    pts = [
        _apply_pt(parent_m, l, b),
        _apply_pt(parent_m, r, b),
        _apply_pt(parent_m, r, t),
        _apply_pt(parent_m, l, t),
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _clip_rect_for_obj(obj, parent_m=None):
    clip = pdf.FPDFPageObj_GetClipPath(obj)
    if not clip:
        return None
    n_paths = pdf.FPDFClipPath_CountPaths(clip)
    if n_paths <= 0:
        return None
    cl, cb, cr, ct = -1e9, -1e9, 1e9, 1e9
    for pi in range(n_paths):
        n_seg = pdf.FPDFClipPath_CountPathSegments(clip, pi)
        if n_seg not in (4, 5):
            return "complex"
        pts = []
        for si in range(n_seg):
            seg = pdf.FPDFClipPath_GetPathSegment(clip, pi, si)
            stype = pdf.FPDFPathSegment_GetType(seg)
            if stype != (pdf.FPDF_SEGMENT_LINETO if si else pdf.FPDF_SEGMENT_MOVETO):
                return "complex"
            x, y = ctypes.c_float(), ctypes.c_float()
            if not pdf.FPDFPathSegment_GetPoint(seg, x, y):
                return "complex"
            px, py = (x.value, y.value) if parent_m is None else _apply_pt(parent_m, x.value, y.value)
            pts.append((px, py))
        if len(pts) == 5 and abs(pts[-1][0] - pts[0][0]) < 1e-3 and abs(pts[-1][1] - pts[0][1]) < 1e-3:
            pts.pop()
        if len(pts) != 4:
            return "complex"
        if any(abs(x1 - x0) > 0.05 and abs(y1 - y0) > 0.05
               for (x0, y0), (x1, y1) in zip(pts, pts[1:] + [pts[0]])):
            return "complex"
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cl = max(cl, min(xs))
        cr = min(cr, max(xs))
        cb = max(cb, min(ys))
        ct = min(ct, max(ys))
    return (cl, cb, cr, ct)


def _classify_path(obj, parent_m):
    path = obj.raw
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    if not pdf.FPDFPath_GetDrawMode(path, fill, stroke):
        return _obj_bounds(obj, parent_m), True, True, False, None
    has_fill = bool(fill.value)
    has_stroke = bool(stroke.value)
    if not has_fill and not has_stroke:
        return _obj_bounds(obj, parent_m), False, False, True, None

    bounds = _obj_bounds(obj, parent_m)
    size = pdf.FPDFPath_CountSegments(path)
    if size not in (2, 4, 5) or pdf.FPDFPageObj_HasTransparency(path):
        return bounds, True, has_fill, False, None
    clip = pdf.FPDFPageObj_GetClipPath(path)
    if clip and pdf.FPDFClipPath_CountPaths(clip) > 0:
        return bounds, True, has_fill, False, None
    m = _obj_matrix(obj)
    if parent_m is not None:
        m = _mul_mat(parent_m, m)
    pts = []
    for i in range(size):
        seg = pdf.FPDFPath_GetPathSegment(path, i)
        if pdf.FPDFPathSegment_GetType(seg) != (pdf.FPDF_SEGMENT_LINETO if i else pdf.FPDF_SEGMENT_MOVETO):
            return bounds, True, has_fill, False, None
        x, y = ctypes.c_float(), ctypes.c_float()
        if not pdf.FPDFPathSegment_GetPoint(seg, x, y):
            return bounds, True, has_fill, False, None
        pts.append(_apply_pt(m, x.value, y.value))
    if size == 2:
        if not has_stroke:
            return bounds, True, has_fill, False, None
    else:
        if abs(pts[-1][0] - pts[0][0]) < 1e-3 and abs(pts[-1][1] - pts[0][1]) < 1e-3:
            pts.pop()
        if len(pts) != 4 or len(set((round(x, 2), round(y, 2)) for x, y in pts)) != 4:
            return bounds, True, has_fill, False, None
        pts.append(pts[0])
    if any(abs(x1 - x0) > 0.05 and abs(y1 - y0) > 0.05
           for (x0, y0), (x1, y1) in zip(pts, pts[1:])):
        return bounds, True, has_fill, False, None

    if has_fill and _opaque_color(path, pdf.FPDFPageObj_GetFillColor) is None:
        return bounds, True, has_fill, False, None
    if has_stroke:
        if _opaque_color(path, pdf.FPDFPageObj_GetStrokeColor) is None:
            return bounds, True, has_fill, False, None
        if pdf.FPDFPageObj_GetDashCount(path) != 0:
            return bounds, True, has_fill, False, None

    l, b, r, t = bounds
    w, h = r - l, t - b
    if has_fill and not has_stroke and w >= 24.0 and h >= 8.0:
        return bounds, True, True, True, ("fill_rect", bounds)
    if has_stroke and not has_fill and size >= 4 and w >= 24.0 and h >= 8.0:
        return bounds, True, False, True, ("stroke_rect", bounds)
    if h <= 6.1 and (w >= h or (w < 1.0 and h < 1.0)):
        return bounds, True, has_fill, False, ("horizontal", round(b, 2), round(t, 2), l, r)
    if w <= 2.0 and h >= w:
        return bounds, True, has_fill, False, ("vertical", round(l, 2), round(r, 2), b, t)
    return bounds, True, has_fill, False, None


def _verified_long_rule_keys(rules):
    ok = set()
    for key, spans in rules.items():
        axis, lo, hi = key
        h_span = hi - lo
        if axis == "horizontal" and h_span <= 2.0:
            length = max(12.0, 8.0 * h_span)
        elif axis == "vertical" and h_span <= 1.5:
            length = max(18.0, 8.0 * h_span)
        else:
            length = max(36.0 if axis == "horizontal" else 100.0, 8.0 * h_span)
        spans.sort()
        left, right = spans[0]
        good = True
        for a, b in spans[1:]:
            if a <= right + 0.05:
                right = max(right, b)
            else:
                if right - left < length:
                    good = False
                    break
                left, right = a, b
        if good and (right - left) >= length:
            ok.add(key)
    return ok


def inspect_and_hide_text(page, char_boxes=None):
    text_objs = []
    text_bounds = []
    text_clips = []
    paths = []
    images = []
    work = [0, 0]
    MAX_PAGE_OBJS = 12_000
    MAX_PATH_SEGS = 50_000

    def _walk(obj_iter, parent_m, depth):
        if depth > 10:
            return "deep_form"
        for obj in obj_iter:
            work[0] += 1
            if work[0] > MAX_PAGE_OBJS:
                return "work_limit"
            otype = obj.type
            if otype == pdf.FPDF_PAGEOBJ_TEXT:
                tm = _obj_matrix(obj)
                if parent_m is not None:
                    tm = _mul_mat(parent_m, tm)
                if abs(tm[1]) > 0.02 * max(abs(tm[0]), 1.0) or tm[0] <= 0 or tm[3] <= 0:
                    return "rotated_run"
                mode = pdf.FPDFTextObj_GetTextRenderMode(obj)
                if mode not in (pdf.FPDF_TEXTRENDERMODE_FILL, pdf.FPDF_TEXTRENDERMODE_STROKE,
                                pdf.FPDF_TEXTRENDERMODE_FILL_STROKE):
                    return "text_render_mode"
                if pdf.FPDFPageObj_HasTransparency(obj):
                    return "transparent_text"
                if mode != pdf.FPDF_TEXTRENDERMODE_STROKE and _opaque_color(obj, pdf.FPDFPageObj_GetFillColor) is None:
                    return "text_color"
                if mode != pdf.FPDF_TEXTRENDERMODE_FILL and _opaque_color(obj, pdf.FPDFPageObj_GetStrokeColor) is None:
                    return "text_color"
                b = _obj_bounds(obj, parent_m)
                cr = _clip_rect_for_obj(obj, parent_m)
                if cr == "complex":
                    return "clipped_text"
                if cr is not None:
                    text_clips.append((b, cr))
                text_objs.append(obj)
                text_bounds.append(b)
            elif otype == pdf.FPDF_PAGEOBJ_FORM:
                fm = _obj_matrix(obj)
                comp_m = fm if parent_m is None else _mul_mat(parent_m, fm)
                n_sub = pdf.FPDFFormObj_CountObjects(obj.raw)
                from pypdfium2 import PdfObject
                sub_objs = []
                for si in range(n_sub):
                    raw_sub = pdf.FPDFFormObj_GetObject(obj.raw, si)
                    if raw_sub:
                        sub_objs.append(PdfObject(raw_sub, page=page, level=depth + 1))
                err = _walk(sub_objs, comp_m, depth + 1)
                if err:
                    return err
            elif otype == pdf.FPDF_PAGEOBJ_PATH:
                work[1] += max(0, int(pdf.FPDFPath_CountSegments(obj)))
                if work[1] > MAX_PATH_SEGS:
                    return "work_limit"
                bounds, visible, has_fill, is_decor, rule_info = _classify_path(obj, parent_m)
                if visible:
                    paths.append((len(text_bounds), bounds, has_fill, is_decor, rule_info))
            else:
                bounds = _obj_bounds(obj, parent_m)
                kind = "image" if otype == pdf.FPDF_PAGEOBJ_IMAGE else "shading"
                images.append((len(text_bounds), bounds, kind))
        return None

    err = _walk(page.get_objects(max_depth=1), None, 0)
    if err:
        return err, [], []

    t_arr = np.asarray(text_bounds, dtype=np.float64).reshape(-1, 4)
    has_cb = char_boxes is not None and len(char_boxes) > 0

    for (bl, bb, br, bt), (cl, cb, cr, ct) in text_clips:
        if cl <= bl + 0.5 and cr >= br - 0.5 and cb <= bb + 0.5 and ct >= bt - 0.5:
            continue
        if has_cb:
            cx = 0.5 * (char_boxes[:, 0] + char_boxes[:, 2])
            cy = 0.5 * (char_boxes[:, 1] + char_boxes[:, 3])
            in_obj = (cx >= bl - 0.5) & (cx <= br + 0.5) & (cy >= bb - 0.5) & (cy <= bt + 0.5)
            if in_obj.any():
                sub = char_boxes[in_obj]
                if ((sub[:, 0] < cl - 0.5) | (sub[:, 2] > cr + 0.5) |
                        (sub[:, 1] < cb - 0.5) | (sub[:, 3] > ct + 0.5)).any():
                    return "clipped_text", [], []
                continue
        return "clipped_text", [], []

    unverified = []
    for count, (l, b, r, t), kind in images:
        if len(t_arr):
            if ((t_arr[:, 0] < r) & (t_arr[:, 1] < t) & (t_arr[:, 2] > l) & (t_arr[:, 3] > b)).any():
                return "covered_text", [], []
        unverified.append((l, b, r, t, kind))

    cb_cx = 0.5 * (char_boxes[:, 0] + char_boxes[:, 2]) if has_cb else None
    cb_cy = 0.5 * (char_boxes[:, 1] + char_boxes[:, 3]) if has_cb else None
    later_overlaps = []
    rules = {}
    rule_paths = []
    for count, (l, b, r, t), has_fill, is_decor, rule_info in paths:
        if has_fill and count > 0:
            left, bottom, right, top = t_arr[:count].T
            ov_obj = (left < r) & (bottom < t) & (right > l) & (top > b)
            if ov_obj.any():
                if has_cb:
                    hit_objs = t_arr[:count][ov_obj]
                    in_earlier = np.zeros(len(char_boxes), dtype=bool)
                    for ol, ob, or_, ot in hit_objs:
                        in_earlier |= (cb_cx >= ol - 0.5) & (cb_cx <= or_ + 0.5) & (cb_cy >= ob - 0.5) & (cb_cy <= ot + 0.5)
                    if in_earlier.any():
                        sub = char_boxes[in_earlier]
                        xl = np.maximum(sub[:, 0], l)
                        yb = np.maximum(sub[:, 1], b)
                        xr = np.minimum(sub[:, 2], r)
                        yt = np.minimum(sub[:, 3], t)
                        ow = xr - xl
                        oh = yt - yb
                        ca = np.maximum((sub[:, 2] - sub[:, 0]) * (sub[:, 3] - sub[:, 1]), 1e-6)
                        m_ov = (ow > 0) & (oh > 0) & (ow * oh > 0.10 * ca)
                        if m_ov.any():
                            for xi in np.flatnonzero(m_ov):
                                later_overlaps.append((float(xl[xi]), float(yb[xi]), float(xr[xi]), float(yt[xi])))
                else:
                    return "later_paint", [], []
        if is_decor:
            continue
        if rule_info is not None and rule_info[0] in ("horizontal", "vertical"):
            key = rule_info[:3]
            rules.setdefault(key, []).append((rule_info[3], rule_info[4]))
            rule_paths.append((key, (l, b, r, t)))
        else:
            unverified.append((l, b, r, t, "path"))

    ok_rules = _verified_long_rule_keys(rules)
    short_segs = [
        (l, b, r, t, key[0] == "horizontal")
        for key, (l, b, r, t) in rule_paths
        if max(r - l, t - b) < 24.0
    ]
    for key, (l, b, r, t) in rule_paths:
        exempt = key in ok_rules
        if exempt and key[0] == "horizontal" and (r - l) < 24.0 and has_cb:
            yc_bar = 0.5 * (b + t)
            cb_h = np.maximum(char_boxes[:, 3] - char_boxes[:, 1], 1.0)
            same_y = (yc_bar >= char_boxes[:, 1] + 0.10 * cb_h) & (yc_bar <= char_boxes[:, 3] + 1.0)
            beside_x = (char_boxes[:, 0] <= r + 20.0) & (char_boxes[:, 2] >= l - 20.0)
            if bool((same_y & beside_x).any()):
                exempt = False
        if exempt and max(r - l, t - b) < 24.0:
            is_h = (key[0] == "horizontal")
            if any(
                o_is_h != is_h and ol < r + 4.0 and or_ > l - 4.0 and ob < t + 4.0 and ot > b - 4.0
                for ol, ob, or_, ot, o_is_h in short_segs
            ):
                exempt = False
        if not exempt:
            unverified.append((l, b, r, t, "short_rule"))

    for obj in text_objs:
        if not pdf.FPDFPageObj_SetIsActive(obj, False):
            return "text_disable_failed", [], []
    return None, unverified, later_overlaps
