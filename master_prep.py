#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
master_prep.py v1 — เตรียม Master ที่เป็น "แบบ CAD / ภาพจาก PDF" ให้เหลือเฉพาะมาร์คก่อนตรวจ  (ไฟล์ใหม่)

ปัญหาที่แก้ (จากภาพหน้าจอ 15/12/2026 — ผล NG หายทั้งชิ้น 25 ทั้งที่ชิ้นงานดี):
  Master เป็นภาพแบบงาน (CAD) ที่มีของที่ "ไม่ได้พิมพ์บนกระจก" ปนอยู่
    - เส้นสีส้ม (ขอบลายพิมพ์), เส้นชมพู, กรอบเส้นประแดง
    - ข้อความ/เส้นบอกตำแหน่ง "Point a", เส้นบอกระยะ "±5.0", ลูกศร, เส้นต่อ
    - รหัสวันที่ (1 2 4 8 สองแถว) ซึ่งบนกระจกจริงจะถูกลบบางตัวตามเดือน/ปีผลิต
  ของเหล่านี้ถูกนับเป็น "ชิ้นส่วนมาร์ค" -> หาไม่เจอใน Test -> ขึ้นแดง/ส้ม (NG ผิด)

วิธีทำ (ขนาดภาพคงเดิม -> โซน IGNORE ที่ลากไว้ยังใช้ได้):
  1) ใช้เฉพาะ Master ที่เป็น "กระดาษ/พื้นขาว" (ภาพถ่ายกระจก/สกรีนสี ไม่แตะ)
  2) หากรอบเส้นประแดง -> ใช้เป็นพื้นที่มาร์ค (ขยายขอบ ~1.5 เท่าความสูงตัวอักษร เผื่อตัวที่คร่อมกรอบ เช่น T00-T4)
  3) ลบเส้นสีทั้งหมด (ส้ม/แดง/ชมพู/เขียว/ฟ้า) เหลือเฉพาะหมึกดำ/เทา
  4) ลบเส้นตรงยาวบาง (เส้นบอกระยะ/ลูกศร/เส้นชี้) และชิ้นที่ส่วนใหญ่อยู่นอกพื้นที่มาร์ค
  5) ลบรหัสวันที่ (แถวตัวเลขห่าง ๆ 2 แถวที่ตรงกัน) — รองรับมาร์คที่หมุนเอียง
  ผล = ภาพขาว + หมึกดำเฉพาะมาร์ค (ขนาดเท่าเดิม)

ใช้งาน:  from master_prep import clean_master
         clean, info = clean_master(master_bgr)       # info["msg"] = สรุปสิ่งที่ทำ
ทดสอบ:   python master_prep.py master.png --out master_clean.png
"""
import math

import numpy as np
import cv2

VERSION = "master_prep v1"

DEFAULT = dict(
    enabled=True,
    paper_min=0.45,          # สัดส่วนพื้นขาว ขั้นต่ำ ที่ถือว่าเป็น "แบบ/กระดาษ"
    use_red_frame=True,
    frame_margin_h=1.5,      # ขยายกรอบแดงออก (เท่าของความสูงตัวอักษร)
    remove_color=True,
    remove_lines=True,
    line_len_h=4.0,          # เส้นยาว ≥ 4 เท่าความสูงตัวอักษร ...
    line_thick_h=0.30,       # ... และหนาเฉลี่ย ≤ 0.30 เท่า = เส้นแบบงาน (ไม่ใช่ตัวอักษร)
    skip_date_code=True,
)

_cache = {}


def _gray(bgr):
    return bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img[:, :, :3]


def is_paper(bgr, thr=0.45):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 40)).mean()) >= thr


def color_mask(bgr):
    """เส้น/พื้นที่สี (ไม่ใช่ดำ เทา ขาว)"""
    b = bgr.astype(np.int16)
    chroma = b.max(axis=2) - b.min(axis=2)
    return ((chroma >= 45) & (b.max(axis=2) >= 110)).astype(np.uint8)


def black_ink(bgr):
    g = _gray(bgr)
    b = bgr.astype(np.int16)
    chroma = b.max(axis=2) - b.min(axis=2)
    return ((g < 160) & (chroma < 60)).astype(np.uint8)


def _text_height(ink, region=None):
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hs = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 8 or h < 4:
            continue
        if region is not None and not region[y + h // 2, x + w // 2]:
            continue
        if max(w, h) > 0.2 * max(ink.shape):
            continue
        hs.append(max(w, h) if max(w, h) < 2.5 * min(w, h) else min(max(w, h), 3 * min(w, h)))
    return float(np.median(hs)) if hs else 12.0


# ---------------------------------------------------------------- กรอบเส้นประแดง
def red_frame(bgr):
    """คืน (สี่เหลี่ยมหมุน ((cx,cy),(w,h),angle), จำนวนขีด) หรือ (None, 0)"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = (((h <= 8) | (h >= 170)) & (s >= 80) & (v >= 110)).astype(np.uint8)
    if red.sum() < 50:
        return None, 0
    H, W = red.shape
    diag = math.hypot(H, W)
    n, lab, st, cen = cv2.connectedComponentsWithStats(red, 8)
    dashes = []
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        L = math.hypot(w, hh)
        if a < 4 or L > 0.12 * diag:                 # เส้นยาวต่อเนื่อง (เส้นชมพู/ขอบ) ไม่ใช่ขีดประ
            continue
        dashes.append((cen[i][0], cen[i][1], L, i))
    if len(dashes) < 8:
        return None, 0
    Ls = np.array([d[2] for d in dashes])
    medL = float(np.median(Ls))
    dashes = [d for d in dashes if 0.3 * medL <= d[2] <= 3.0 * medL]
    if len(dashes) < 8:
        return None, 0
    # จัดกลุ่มขีดที่อยู่ใกล้กัน (หน้าที่มีหลายกรอบ)
    pts = np.array([[d[0], d[1]] for d in dashes], np.float32)
    link = 4.0 * medL
    par = list(range(len(pts)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for i in range(len(pts)):
        d = np.hypot(*(pts - pts[i]).T)
        for j in np.nonzero(d < link)[0]:
            if j > i:
                par[find(i)] = find(int(j))
    groups = {}
    for i in range(len(pts)):
        groups.setdefault(find(i), []).append(i)
    ink = black_ink(bgr)
    best = None
    for idx in groups.values():
        if len(idx) < 8:
            continue
        sel = np.zeros_like(red)
        for k in idx:
            sel[lab == dashes[k][3]] = 1
        ys, xs = np.nonzero(sel)
        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        (rw, rh) = rect[1]
        if rw < 10 or rh < 10:
            continue
        poly = np.zeros_like(red)
        cv2.fillConvexPoly(poly, cv2.boxPoints(rect).astype(np.int32), 1)
        # ขีดต้องอยู่บน "ขอบ" ของสี่เหลี่ยม (กรอบจริง) ไม่ใช่กระจายทั่ว
        edge = cv2.morphologyEx(poly, cv2.MORPH_GRADIENT, np.ones((max(3, int(medL)) | 1,) * 2, np.uint8))
        on_edge = float((edge[ys, xs] > 0).mean())
        score = int((ink & poly).sum())
        if on_edge < 0.7 or score < 50:
            continue
        if best is None or score > best[0]:
            best = (score, rect, len(idx))
    if best is None:
        return None, 0
    return best[1], best[2]



# ---------------------------------------------------------------- เส้นตรงแบบงาน
def _segments(sub, th, min_len_h):
    m = sub.astype(np.uint8) * 255
    return cv2.HoughLinesP(m, 1, np.pi / 180, threshold=max(10, int(1.5 * th)),
                           minLineLength=max(10, int(min_len_h * th)), maxLineGap=2)


def _has_long_line(sub, th):
    """มีเส้นตรงยาว ≥ 3.5 เท่าความสูงตัวอักษร (ยาวกว่าโลโก้/ตัวอักษรทุกตัว) = มีเส้นแบบงานมาแตะ"""
    seg = _segments(sub, th, 3.5)
    return seg is not None and len(seg) > 0


def _strip_lines(sub, th):
    """ลบส่วนที่เป็นเส้นตรงยาวออกจากชิ้น -> คืนส่วนที่เหลือที่ใหญ่พอเป็นตัวอักษร"""
    seg = _segments(sub, th, 2.0)
    m = sub.astype(np.uint8)
    if seg is not None:
        er = np.zeros_like(m)
        t = max(3, int(round(0.22 * th)))
        for x1, y1, x2, y2 in seg[:, 0]:
            cv2.line(er, (int(x1), int(y1)), (int(x2), int(y2)), 1, t)
        m = m & (1 - er)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros(sub.shape, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) >= 0.6 * th and a >= 0.12 * th * th and max(w, h) <= 2.5 * th:
            out |= lab == i
    return out

# ---------------------------------------------------------------- รหัสวันที่ (หมุนเอียงได้)
def _deskew_angle(ink, text_h):
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    pts = [cen[i] for i in range(1, n)
           if st[i, 4] >= 8 and 0.4 * text_h <= max(st[i, 2], st[i, 3]) <= 2.0 * text_h]
    if len(pts) < 5:
        return 0.0
    pts = np.array(pts, np.float32)
    angs = []
    for i, p in enumerate(pts):
        d = np.hypot(*(pts - p).T)
        d[i] = 1e9
        j = int(np.argmin(d))
        if d[j] < 2.0 * text_h:
            v = pts[j] - p
            angs.append((math.degrees(math.atan2(v[1], v[0])) + 90) % 180 - 90)
    if not angs:
        return 0.0
    angs = np.array(angs)
    hist, edges = np.histogram(angs, bins=36, range=(-90, 90))
    k = int(np.argmax(hist))
    sel = angs[(angs >= edges[k] - 5) & (angs <= edges[k + 1] + 5)]
    return float(np.median(sel)) if sel.size else 0.0


def date_code_components(ink, text_h, angle_deg):
    """
    รหัสวันที่ = 2 แถวติดกัน แต่ละแถวมีตัวเลขเดี่ยว ≥3 ตัวเว้นระยะห่าง ๆ และตำแหน่งตรงกัน ≥2 ตัว
    คืน list ของ label ที่ควรลบ, labels image
    """
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    comps = []
    for i in range(1, n):
        if st[i, 4] < 6:
            continue
        ys, xs = np.nonzero(lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i)
        xs = xs + st[i, 0]
        ys = ys + st[i, 1]
        u = xs * ca + ys * sa                 # แกนตามบรรทัด
        v = -xs * sa + ys * ca                # แกนตั้งฉาก
        w_, h_ = u.max() - u.min() + 1, v.max() - v.min() + 1
        if not (0.45 * text_h <= h_ <= 1.6 * text_h and w_ <= 1.3 * text_h):
            continue
        comps.append(dict(i=i, u0=u.min(), u1=u.max(), vc=(v.min() + v.max()) / 2, uc=(u.min() + u.max()) / 2))
    if len(comps) < 6:
        return []
    comps.sort(key=lambda c: c["vc"])
    rows, cur = [], []
    for c in comps:
        if cur and abs(c["vc"] - np.mean([q["vc"] for q in cur])) > 0.5 * text_h:
            rows.append(cur)
            cur = []
        cur.append(c)
    if cur:
        rows.append(cur)
    # ทุกชิ้นหมึก (รวมตัวอักษรอื่น) ใช้หา "ระยะห่างจากเพื่อนบ้าน" ในแถว
    cand = []
    for r in rows:
        r = sorted(r, key=lambda c: c["u0"])
        iso = []
        for k, c in enumerate(r):
            gl = c["u0"] - r[k - 1]["u1"] if k > 0 else 1e9
            gr = r[k + 1]["u0"] - c["u1"] if k + 1 < len(r) else 1e9
            iso.append(gl >= 0.9 * text_h and gr >= 0.9 * text_h)
        runs, run = [], []
        for k, c in enumerate(r):
            if iso[k]:
                run.append(c)
            else:
                if len(run) >= 3:
                    runs.append(run)
                run = []
        if len(run) >= 3:
            runs.append(run)
        for run in runs:
            cand.append((float(np.mean([c["vc"] for c in run])), run))
    cand.sort(key=lambda t: t[0])
    kill = []
    used = set()
    for k in range(len(cand) - 1):
        (v1, r1), (v2, r2) = cand[k], cand[k + 1]
        if abs(v2 - v1) > 2.5 * text_h:
            continue
        x1 = [c["uc"] for c in r1]
        x2 = [c["uc"] for c in r2]
        match = sum(1 for p in x1 if min(abs(p - q) for q in x2) < 0.6 * text_h)
        if match >= 2:
            for c in r1 + r2:
                if c["i"] not in used:
                    used.add(c["i"])
                    kill.append(c["i"])
    return kill, lab


# ---------------------------------------------------------------- หลัก
def clean_master(master_bgr, cfg=None):
    """
    คืน (ภาพ Master ที่สะอาด ขนาดเท่าเดิม, info)
    info: changed(bool), msg(str), frame(rect|None), n_lines, n_date, n_outside
    """
    p = dict(DEFAULT)
    p.update(cfg or {})
    info = dict(changed=False, msg="", frame=None, n_lines=0, n_date=0, n_outside=0, version=VERSION)
    if master_bgr is None or not p["enabled"]:
        return master_bgr, info
    key = (id(master_bgr), master_bgr.shape, int(master_bgr[::17, ::17].sum()), tuple(sorted(p.items())))
    if key in _cache:
        img, inf = _cache[key]
        return img.copy(), dict(inf)
    bgr = _bgr(master_bgr)
    if not is_paper(bgr, p["paper_min"]):
        info["msg"] = "Master ไม่ใช่แบบ/กระดาษพื้นขาว — ไม่ปรับ"
        return master_bgr, info
    H, W = bgr.shape[:2]
    col = color_mask(bgr)
    ink = black_ink(bgr)
    msgs = []

    # --- 2) กรอบแดง -> พื้นที่มาร์ค
    region = np.ones((H, W), np.uint8)
    rect = None
    if p["use_red_frame"]:
        rect, nd = red_frame(bgr)
        if rect is not None:
            poly = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(poly, cv2.boxPoints(rect).astype(np.int32), 1)
            th = _text_height(ink, poly)
            (cx, cy), (rw, rh), ang = rect
            m = p["frame_margin_h"] * th
            rect2 = ((cx, cy), (rw + 2 * m, rh + 2 * m), ang)
            region = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(region, cv2.boxPoints(rect2).astype(np.int32), 1)
            info["frame"] = [list(map(float, rect[0])), list(map(float, rect[1])), float(rect[2])]
            msgs.append(f"ใช้พื้นที่ในกรอบเส้นประแดง ({nd} ขีด)")
    th = _text_height(ink, region if rect is not None else None)

    # --- 3/4) เลือกชิ้นหมึกดำที่เป็นมาร์ค
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros(n, bool)
    n_line = n_out = 0
    region_b = region > 0
    rescue = np.zeros((H, W), bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 3:
            continue
        sub = lab[y:y + h, x:x + w] == i
        inside = float(region_b[y:y + h, x:x + w][sub].mean())
        bad = None
        if inside < 0.5:
            bad = "out"
        elif p["remove_lines"]:
            ys, xs = np.nonzero(sub)
            if len(xs) >= 5:
                (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
                L = max(rw, rh)
                if L >= p["line_len_h"] * th and a / max(L, 1.0) <= p["line_thick_h"] * th:
                    bad = "line"
                elif L >= 3.5 * th and _has_long_line(sub, th):
                    bad = "line"          # ตัวอักษรที่มีเส้นชี้/ลูกศรมาแตะ
        if bad is None:
            keep[i] = True
            continue
        if bad == "out":
            n_out += 1
        else:
            n_line += 1
        # กู้ตัวอักษรที่ "ติด" เส้นแบบงาน (เช่น E ของ AUTOMOTIVE ที่เส้นชี้ Point a มาแตะ)
        if bad == "line" and (region_b[y:y + h, x:x + w] & sub).any():
            rest = _strip_lines(sub, th)
            rest &= region_b[y:y + h, x:x + w]
            rescue[y:y + h, x:x + w] |= rest
    mark = keep[lab] | rescue

    # --- 5) รหัสวันที่
    n_date = 0
    if p["skip_date_code"]:
        try:
            m8 = mark.astype(np.uint8)
            ang = float(rect[2]) if rect is not None else 0.0
            # มุมจากกรอบอาจเป็น ±90 -> ใช้มุมบรรทัดจริง (ใกล้ศูนย์ที่สุด)
            a_txt = _deskew_angle(m8, th)
            ang = a_txt
            kill, lab2 = date_code_components(m8, th, ang)
            if kill:
                mark[np.isin(lab2, kill)] = False
                n_date = len(kill)
                msgs.append(f"ไม่ตรวจรหัสวันที่ ({n_date} ตัว)")
        except Exception as ex:                                 # ไม่ให้ระบบล้มเพราะส่วนนี้
            msgs.append(f"หารหัสวันที่ไม่ได้ ({ex})")

    if n_line:
        msgs.append(f"ลบเส้นแบบงาน/ลูกศร {n_line} เส้น")
    if rect is not None and n_out:
        msgs.append(f"ลบข้อความนอกกรอบ {n_out} ชิ้น")
    if p["remove_color"] and col.any():
        msgs.append("ลบเส้นสี (ส้ม/แดง/ชมพู)")

    if not mark.any():
        info["msg"] = "ไม่พบหมึกมาร์คหลังปรับ — ใช้ Master เดิม"
        return master_bgr, info

    # ภาพผล: พื้นขาว + หมึกเดิม (คงขอบ antialias)
    keep_px = cv2.dilate(mark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    g = _gray(bgr)
    out = np.full((H, W), 255, np.uint8)
    out[keep_px] = g[keep_px]
    out[keep_px & (col > 0)] = 255                 # ขอบเส้นสีที่ติดตัวอักษร
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    info.update(changed=True, n_lines=n_line, n_date=n_date, n_outside=n_out, text_h=round(th, 1),
                msg="Master (แบบ CAD): " + ", ".join(msgs) if msgs else "Master: ปรับพื้นขาว")
    if len(_cache) > 8:
        _cache.clear()
    _cache[key] = (out, dict(info))
    return out.copy(), info


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("master")
    ap.add_argument("--out", default="master_clean.png")
    a = ap.parse_args()
    img = cv2.imdecode(np.fromfile(a.master, np.uint8), cv2.IMREAD_COLOR)
    out, info = clean_master(img)
    cv2.imencode(".png", out)[1].tofile(a.out)
    print(info["msg"])
    print({k: v for k, v in info.items() if k != "msg"})
