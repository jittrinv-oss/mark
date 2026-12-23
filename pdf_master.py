#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pdf_master.py v8.5 — โหลด Master จาก PDF แล้ว "หามาร์ค + zoom + หมุน + กลับด้าน" อัตโนมัติ
v8.5: แก้ "SNI / QR code หายจาก Master" (เช่น OK9 C857 Order screen)
      - ตัวกรอง dot pattern เดิม (กว้าง≈สูง + ทึบ ≥55%) ลบ "สี่เหลี่ยมทึบ" ทิ้งด้วย
        -> โมดูล QR และชิ้นส่วนโลโก้ SNI หาย. ใหม่: ลบเฉพาะ "จุดกลม" (ทึบ 60–90% ของกรอบ)
        สี่เหลี่ยมทึบ (~100%) เก็บไว้
      - ไม่ต้องติด "ตัวอักษร" ก่อนถึงจะเก็บ: ทุกชิ้นหมึกในกรอบมาร์ค (รวมโลโก้ / QR / SNI) ถูกเก็บ
      - render เผื่อขอบ 20% กันชิ้นที่ชิดขอบกรอบแดงถูกตัด
v8.4: ตัดลายแรเงา (hatch) / ต้องมีตัวอักษรจริง / กรอบเส้นประแดงได้คะแนนพิเศษ
v8.3: แผ่นดำกระจกไม่ถูกมองเป็นตาราง / ไม่นับเส้นสีเป็นหมึก / ตัดเฉพาะกลุ่มที่ต่อกับมาร์ค
v8.2: แก้ error ndarray.ptp (numpy 2.x)
v8.1: ไม่ต้องใช้ Pillow
v8  : รองรับ PDF แบบ Screen / APP Film
"""
import argparse
import math
import numpy as np
import cv2
try:
    import pymupdf as fitz
except Exception:
    import fitz


def _render(path, long_side, clip=None, page_no=0):
    doc = fitz.open(path)
    try:
        page = doc[page_no]
        r = page.rect if clip is None else (fitz.Rect(clip) & page.rect)
        if r.is_empty or r.width < 1 or r.height < 1:
            raise ValueError("empty clip")
        s = long_side / max(r.width, r.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(s, s), clip=r, alpha=False)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n).copy()
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_GRAY2BGR)
        return img, s, (r.x0, r.y0)
    finally:
        doc.close()


def load_pdf_page(path, page_no=0, target_long_side=3000):
    """Render the entire PDF page, preserving content for manual cropping."""
    image, scale, origin = _render(path, target_long_side, page_no=page_no)
    return image, dict(page_no=page_no, render_scale=scale, origin=origin,
                       method="full_page_manual_crop")


def _red_mask(bgr, diff=40):
    b, g, r = [c.astype(np.int16) for c in cv2.split(bgr)]
    return ((r - np.maximum(g, b)) > diff).astype(np.uint8)


def _ink(bgr):
    """หมึกโทนเทา/ดำ — ไม่รวมเส้นสี (แดง เขียว ฟ้า)"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    ink = ((g < 150) & (chroma < 70)).astype(np.uint8)
    ink[cv2.dilate(_red_mask(bgr), np.ones((3, 3), np.uint8)) > 0] = 0
    return ink


def _red_boxes_pt(path, page_no=0):
    doc = fitz.open(path)
    try:
        page = doc[page_no]
        pw, ph = page.rect.width, page.rect.height
        boxes, segs = [], []
        for d in page.get_drawings():
            c = d.get("color")
            if not (c and len(c) >= 3 and c[0] > 0.7 and c[1] < 0.4 and c[2] < 0.4 and d.get("fill") is None):
                continue
            r = d["rect"]
            dash = str(d.get("dashes") or "").replace(" ", "")
            if dash not in ("", "[]0") and min(r.width, r.height) > 10:
                if r.width < pw * 0.3 and r.height < ph * 0.3:
                    boxes.append((r.x0, r.y0, r.x1, r.y1))
            elif max(r.width, r.height) < 60:
                segs.append([r.x0, r.y0, r.x1, r.y1, 1])
    finally:
        doc.close()
    gap = 6.0
    near = lambda a, b: not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])
    groups = []
    for s in segs:
        hit = [g for g in groups if near(g, s)]
        if not hit:
            groups.append(list(s))
            continue
        base = hit[0]
        for g in [s] + hit[1:]:
            base[0], base[1] = min(base[0], g[0]), min(base[1], g[1])
            base[2], base[3] = max(base[2], g[2]), max(base[3], g[3])
            base[4] += g[4]
            if g is not s:
                groups.remove(g)
    boxes += [(g[0], g[1], g[2], g[3]) for g in groups
              if g[4] >= 8 and 10 < g[2] - g[0] < pw * 0.3 and 10 < g[3] - g[1] < ph * 0.3]
    return boxes


def _table_zones(img):
    ink = _ink(img)
    H, W = ink.shape
    L = max(40, int(max(W, H) * 0.02))
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    grid = cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(grid, 8)
    zones = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w * h > 0.4 * W * H or w < L or h < L:
            continue
        if w > W * 0.2 or h > H * 0.25:
            continue
        if ink[y:y + h, x:x + w].mean() > 0.3:
            continue
        nh = cv2.connectedComponents(hl[y:y + h, x:x + w])[0] - 1
        nv = cv2.connectedComponents(vl[y:y + h, x:x + w])[0] - 1
        if nh >= 3 and nv >= 2:
            zones.append((x, y, x + w, y + h))
    return zones


def _near_table(x, y, w, h, tables):
    for tx0, ty0, tx1, ty1 in tables:
        m = 1.5 * max(tx1 - tx0, ty1 - ty0)
        if not (x + w < tx0 - m or x > tx1 + m or y + h < ty0 - m * 0.5 or y > ty1 + m * 0.5):
            return True
    return False


def _text_clusters(img, max_cand=15):
    ink = _ink(img)
    H, W = ink.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    a, w, h = st[:, 4], st[:, 2], st[:, 3]
    big = max(W, H) * 0.012
    ok = np.zeros(n, bool)
    ok[1:] = (a[1:] >= 6) & (w[1:] < big) & (h[1:] < big) & (np.maximum(w, h)[1:] >= 4)
    dot = (np.abs(w - h) <= 2) & (a >= 0.55 * w * h) & (np.maximum(w, h) < big * 0.6)
    ok &= ~dot
    mask = np.where(ok[lab], 255, 0).astype(np.uint8)
    k = max(5, int(max(W, H) * 0.005)) | 1
    blob = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m2, l2, s2, _ = cv2.connectedComponentsWithStats(blob, 8)
    out = []
    for i in range(1, m2):
        x, y, ww, hh, _ = s2[i]
        if max(ww, hh) > max(W, H) * 0.2 or min(ww, hh) < 8:
            continue
        cnt = len(np.unique(lab[(l2 == i) & (mask > 0)]))
        if cnt >= 8:
            out.append((cnt, (int(x), int(y), int(ww), int(hh))))
    out.sort(key=lambda c: -c[0])
    return [b for _, b in out[:max_cand]]


def _glyphs(ink, min_h=6):
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    if n <= 1:
        return [], lab
    hs = st[1:, 3]
    med = float(np.median(hs[hs >= min_h])) if (hs >= min_h).any() else 0
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < min_h or a < 10:
            continue
        if med and (h > med * 2.2 or h < med * 0.45):
            continue
        if w > h * 3:
            continue
        out.append((int(x), int(y), int(w), int(h), int(a), i))
    return out, lab


def _is_table(ink):
    H, W = ink.shape
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(W * 0.45)), 1)))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(H * 0.45)))))
    return hl.sum() > 0 and vl.sum() > 0 and (cv2.connectedComponents(hl)[0] - 1) >= 2


def _round_dot(w, h, a):
    """v8.5: จุดกลมของ dot pattern = กว้าง≈สูง และเนื้อ 60–90% ของกรอบ (วงกลม ≈ 78%)
    สี่เหลี่ยมทึบ (โมดูล QR / ชิ้นส่วน SNI) ≈ 100% -> ไม่ใช่จุด
    จุดเล็กมาก (<5 px) วัดความกลมไม่ได้ -> ใช้เกณฑ์เดิม"""
    w, h, a = int(w), int(h), int(a)
    if abs(w - h) > 2:
        return False
    fill = a / float(max(1, w * h))
    if max(w, h) < 5:
        return fill >= 0.55
    return 0.55 <= fill <= 0.90


def _remove_dots(mark):
    g, _ = _glyphs(mark)
    gh = float(np.median([q[3] for q in g])) if g else 20.0
    for erode in (0, 1, 2):
        m = cv2.erode(mark, np.ones((3, 3), np.uint8), iterations=erode) if erode else mark
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        dots = [i for i in range(1, n)
                if _round_dot(st[i, 2], st[i, 3], st[i, 4])          # v8.5: เฉพาะจุดกลม
                and 3 <= max(st[i, 2], st[i, 3]) < gh * 1.2]
        if len(dots) < 10:
            continue
        sz = np.array([max(st[i, 2], st[i, 3]) for i in dots], float)
        med = np.median(sz)
        same = [i for i, z in zip(dots, sz) if abs(z - med) <= max(2, 0.15 * med)]
        if len(same) >= 10:
            kill = np.isin(lab, same).astype(np.uint8)
            kill = cv2.dilate(kill, np.ones((3, 3), np.uint8), iterations=erode + 1)
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(mark, 8)
            ids = np.unique(lab2[(kill > 0) & (mark > 0)])
            ids = ids[ids > 0]
            out = mark.copy()
            for i in ids:
                # v8.5: ชิ้นที่เป็นสี่เหลี่ยมทึบ (QR / SNI) ไม่ลบ แม้อยู่ใกล้จุด
                x, y, w, h, a = st2[i]
                if a >= 0.92 * w * h and max(w, h) >= 5:
                    continue
                comp = lab2 == i
                if (kill[comp] > 0).mean() > 0.5:
                    out[comp] = 0
            return out
    return mark


# ---------------------------------------------------------------- ตัวอักษรจริง (v8.4)
_TPL = None


def _norm(g):
    g = cv2.resize(g.astype(np.float32), (20, 28), interpolation=cv2.INTER_AREA)
    g -= g.mean()
    n = np.linalg.norm(g)
    return g / n if n > 0 else g


def _templates():
    global _TPL
    if _TPL is not None:
        return _TPL
    chars = "ABCDEGHILMNOPRSTUV0123456789"
    fonts = [(cv2.FONT_HERSHEY_SIMPLEX, 4), (cv2.FONT_HERSHEY_DUPLEX, 4), (cv2.FONT_HERSHEY_SIMPLEX, 7)]
    tpl = []
    for face, th in fonts:
        for ch in chars:
            im = np.zeros((140, 120), np.uint8)
            cv2.putText(im, ch, (10, 110), face, 3.0, 255, th, cv2.LINE_AA)
            ys, xs = np.nonzero(im > 100)
            if len(xs) == 0:
                continue
            g = (im[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 100).astype(np.uint8)
            tpl.append((ch, _norm(g)))
    _TPL = tpl
    return tpl


def _textlike_count(ink, g, lab, thr=0.55):
    """จำนวนชิ้นที่ "หน้าตาเหมือนตัวอักษรจริง" (ทิศใดทิศหนึ่ง) — ลายแรเงา/ขีดสั้น ได้คะแนนต่ำ"""
    tpl = _templates()
    T = np.stack([t for _, t in tpl]).reshape(len(tpl), -1)
    c = 0
    for (x, y, w, h, a, i) in g:
        if h < 8 or w < 3 or w > h * 1.6:
            continue
        crop = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        best = 0.0
        for v in (crop, cv2.flip(crop, 1), cv2.flip(crop, 0), cv2.flip(crop, -1),
                  cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            best = max(best, float(np.max(T @ _norm(v).ravel())))
        if best >= thr:
            c += 1
    return c


def _hatch_ratio(ink):
    """สัดส่วนชิ้นที่เป็นขีดสั้นบาง ๆ ทิศเดียวกัน (ลายแรเงา hatch)"""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    angs = []
    for i in range(1, n):
        w, h, a = st[i, 2], st[i, 3], st[i, 4]
        if a < 6 or max(w, h) < 5:
            continue
        diag = math.hypot(w, h)
        if a < 0.35 * diag * 3 and abs(w - h) < 0.5 * max(w, h):     # ขีดเฉียงบาง
            angs.append(1)
        else:
            angs.append(0)
    return float(np.mean(angs)) if angs else 0.0


def _score_region(path, clip_pt, page_no=0):
    try:
        img, s, off = _render(path, 1600, clip_pt, page_no)
    except ValueError:
        return -1, None
    ink = _ink(img)
    if _is_table(ink):
        return -1, None
    ink = _remove_dots(ink)
    g, lab = _glyphs(ink)
    if len(g) < 10:
        return len(g), (img, s, off)
    if _hatch_ratio(ink) > 0.5:                        # v8.4: ลายแรเงา ไม่ใช่มาร์ค
        return 1, (img, s, off)
    real = _textlike_count(ink, g, lab)
    if real < 6:                                       # v8.4: ต้องมีตัวอักษรจริงอย่างน้อย 6 ตัว
        return real, (img, s, off)
    hs = np.array([q[3] for q in g], float)
    uniform = float(np.mean(np.abs(hs - np.median(hs)) < 0.35 * np.median(hs)))
    return real * (1 + uniform), (img, s, off)


def _box_gap(a, b):
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def _isolate_mark(img):
    ink = _remove_dots(_ink(img))
    H, W = ink.shape
    g, _ = _glyphs(ink)
    if len(g) < 5:
        return None
    gh = float(np.median([q[3] for q in g]))
    link = 2.5 * gh
    boxes = [(q[0], q[1], q[0] + q[2], q[1] + q[3]) for q in g]
    par = list(range(len(boxes)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _box_gap(boxes[i], boxes[j]) < link:
                par[find(i)] = find(j)
    roots = [find(i) for i in range(len(boxes))]
    main = max(set(roots), key=roots.count)
    kept = [boxes[i] for i in range(len(boxes)) if roots[i] == main]
    n, lab2, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    cand = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) > gh * 8:                         # v8.5: 5 -> 8 (QR ทั้งก้อน / โลโก้ใหญ่)
            continue
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        cand.append((i, (x, y, x + w, y + h)))
    out = np.zeros_like(ink)
    taken = set()
    for _ in range(4):
        grown = False
        for i, bb in cand:
            if i in taken:
                continue
            if any(_box_gap(bb, k) < link for k in kept):
                taken.add(i)
                kept.append(bb)
                grown = True
        if not grown:
            break
    # v8.5: เก็บ "ทุกชิ้นหมึก" ที่อยู่ในกรอบของมาร์ค (โลโก้ SNI / โมดูล QR ที่ไม่ได้ต่อกับตัวอักษร)
    if taken:
        bx0 = min(st[i, 0] for i in taken); by0 = min(st[i, 1] for i in taken)
        bx1 = max(st[i, 0] + st[i, 2] for i in taken); by1 = max(st[i, 1] + st[i, 3] for i in taken)
        p = 0.3 * gh
        for i, (x0, y0, x1, y1) in cand:
            if i in taken:
                continue
            if x0 >= bx0 - p and y0 >= by0 - p and x1 <= bx1 + p and y1 <= by1 + p:
                taken.add(i)
    for i in taken:
        out[lab2 == i] = 1
    return out


def _deskew_angle(mark):
    g, _ = _glyphs(mark)
    if len(g) < 4:
        return 0.0
    pts = np.array([[q[0] + q[2] / 2, q[1] + q[3] / 2] for q in g], np.float32)
    gh = float(np.median([q[3] for q in g]))
    angs = []
    for i, p in enumerate(pts):
        d = np.hypot(*(pts - p).T)
        d[i] = 1e9
        j = int(np.argmin(d))
        if d[j] < gh * 2.0:
            v = pts[j] - p
            a = math.degrees(math.atan2(v[1], v[0]))
            angs.append((a + 90) % 180 - 90)
    if not angs:
        return 0.0
    angs = np.array(angs)
    hist, edges = np.histogram(angs, bins=36, range=(-90, 90))
    k = int(np.argmax(hist))
    sel = angs[(angs >= edges[k] - 5) & (angs <= edges[k + 1] + 5)]
    return float(np.median(sel)) if sel.size else 0.0


def _rotate(img, ang, border=0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=border)


def _orient_score(mark):
    tpl = _templates()
    g, lab = _glyphs(mark)
    if len(g) < 4 or not tpl:
        return [0, 0, 0, 0]
    T = np.stack([t for _, t in tpl]).reshape(len(tpl), -1)
    sc = np.zeros(4)
    cnt = 0
    for (x, y, w, h, a, i) in g:
        if w < 3 or h < 8 or w > h * 1.6:
            continue
        crop = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        for k, v in enumerate((crop, cv2.flip(crop, 1), cv2.flip(crop, 0), cv2.flip(crop, -1))):
            sc[k] += float(np.max(T @ _norm(v).ravel()))
        cnt += 1
    return list(sc / max(cnt, 1))


def load_pdf_mark(path, page_no=0, target_long_side=1000):
    page, s, off = _render(path, 7000, None, page_no)
    tables = _table_zones(page)
    cands_pt = []
    for (x, y, w, h) in _text_clusters(page, 25):
        if _near_table(x, y, w, h, tables):
            continue
        pad = 0.6 * max(w, h)
        cands_pt.append((off[0] + (x - pad) / s, off[1] + (y - pad) / s,
                         off[0] + (x + w + pad) / s, off[1] + (y + h + pad) / s))
    del page
    n_text = len(cands_pt)
    red = _red_boxes_pt(path, page_no)
    for (x0, y0, x1, y1) in red:
        pw, ph = (x1 - x0) * 0.3, (y1 - y0) * 0.3
        cands_pt.append((x0 - pw, y0 - ph, x1 + pw, y1 + ph))
    best = None
    for k, c in enumerate(cands_pt):
        sc, data = _score_region(path, c, page_no)
        if k >= n_text and (data is None or sc < 6):
            x0, y0, x1, y1 = red[k - n_text]
            c2 = (x0 + 1, y0 + 1, x1 - 1, y1 - 1)
            sc2, data2 = _score_region(path, c2, page_no)
            if data2 is not None and sc2 > sc:
                sc, data, c = sc2, data2, c2
        if k >= n_text and sc >= 12:
            sc *= 2.0
        if data is not None and (best is None or sc > best[0]):
            best = (sc, c, data)
    if best is None or best[0] < 10:
        raise RuntimeError("หามาร์คใน PDF ไม่เจอ — ใช้การลากกรอบครอบตัดเองแทน")
    # v8.5: เผื่อขอบ 20% กันชิ้นที่ชิดขอบ (SNI / QR) ถูกตัดแล้วโดนทิ้งเพราะติดขอบภาพ
    cx0, cy0, cx1, cy1 = best[1]
    ex, ey = 0.2 * (cx1 - cx0), 0.2 * (cy1 - cy0)
    img, _, _ = _render(path, 3100, (cx0 - ex, cy0 - ey, cx1 + ex, cy1 + ey), page_no)
    mark = _isolate_mark(img)
    if mark is None or mark.sum() < 50:
        raise RuntimeError("หามาร์คใน PDF ไม่เจอ — ใช้การลากกรอบครอบตัดเองแทน")
    a0 = _deskew_angle(mark)
    best_o = None
    for ang in (a0, a0 + 90):
        m = _rotate(mark, ang)
        sc = _orient_score(m)
        k = int(np.argmax(sc))
        if best_o is None or sc[k] > best_o[0]:
            best_o = (sc[k], ang, k, sc, m)
    _, ang, k, sc, mark = best_o
    mark = [mark, cv2.flip(mark, 1), cv2.flip(mark, 0), cv2.flip(mark, -1)][k]
    mark = _remove_dots(mark)
    ys, xs = np.nonzero(mark)
    if len(xs) == 0:
        raise RuntimeError("หามาร์คใน PDF ไม่เจอ — ใช้การลากกรอบครอบตัดเองแทน")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = int(0.04 * max(x1 - x0, y1 - y0))
    mark = mark[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    out = cv2.cvtColor(np.where(mark > 0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    f = target_long_side / max(h, w)
    out = cv2.resize(out, (max(1, int(w * f)), max(1, int(h * f))),
                     interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    names = ["ปกติ", "กลับด้าน", "กลับหัว", "หมุน 180°"]
    info = dict(method="PDF-auto v8.5", n_boxes=len(cands_pt), page=page_no,
                deskew=round(ang, 1), orient=names[k], orient_scores=[round(x, 3) for x in sc])
    return out, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf"); ap.add_argument("--out", default="master_mark.png")
    a = ap.parse_args()
    mark, info = load_pdf_mark(a.pdf)
    cv2.imencode(".png", mark)[1].tofile(a.out)
    print("OK", info, "->", a.out, mark.shape)
