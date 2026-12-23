#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prealign.py v4 — ส่วนเสริม: จัดภาพ Test ให้ตรงกับ Master "ก่อน" ส่งเข้าการตรวจเดิม + ตรวจคุณภาพภาพ

v1: แผนที่หมึก (ไม่สนสี) + SIFT ลองทั้งปกติ/กลับด้าน + หมุน/ย่อขยาย/เลื่อน + ด่านคุณภาพ
v2: MASK_OUTSIDE — นอกพื้นที่มาร์คของ Master ใน Test เป็นสีพื้น (ลายจุด/แผ่นดำ/เส้นบอกระยะ ไม่ขึ้นหมึกเกิน)
v3: CLEAN_COLOR_LINES — ลบเส้นสี (กรอบเส้นประแดง, เส้นบอกระยะเขียว/ฟ้า) ที่ "ทับ" ตัวอักษรใน Test
    โดยเติมพิกเซลจากรอบข้าง (inpaint) แทนการลบเป็นสีขาว
    -> ตัว V / เลข 2 ที่มีเส้นแดงหรือเส้นเขียวพาดผ่าน ไม่ขึ้น "จางขาดหาย" (สีส้ม) อีก
    ใช้เฉพาะเมื่อสีเป็นเส้นบาง ๆ ส่วนน้อยของภาพ (สกรีนเขียวทั้งแผ่นไม่ถูกแตะ)
v4: - จัดภาพแบบ "มุมมองเอียง" (homography) เหมือน sharp_final — กล้องไม่ตั้งฉากกับกระจกก็ตรงทั้งมาร์ค
      + ด่านตรวจความสมเหตุสมผล (ไม่บิดกลับหัว/ไม่ยืดผิดรูป) ถ้าไม่ผ่านใช้แบบเดิม (หมุน/ย่อ/เลื่อน)
    - เลือกช่องสีของ Master/Test ให้สอดคล้องกัน (ลองทั้ง "ช่องเดียวกัน" และ "ช่องที่ดีที่สุดของแต่ละภาพ"
      แล้วใช้คู่ที่ได้จุดอ้างอิงมากที่สุด)
    - prealign(..., source="pdf"|"camera") บอกที่มาของ Test ตรง ๆ (ไม่เดาจากความคม)
"""
import math

import numpy as np
import cv2

MARGIN = 0.10
MIN_INLIERS = 15
MIN_MARK_PX = 450
BLUR_RATIO = 0.25
MASK_OUTSIDE = True        # v2
CLEAN_COLOR_LINES = True   # v3


def clean_color_lines(bgr, max_frac=0.08):
    """
    v3: เติมทับเส้นสีบาง ๆ ด้วยสีรอบข้าง (inpaint) — คืน (ภาพ, ลบไปกี่ %)
    ไม่ทำถ้าพื้นที่สีมากเกิน max_frac (เช่น สกรีนเขียว / ภาพถ่ายสี)
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    col = ((hsv[:, :, 1] > 70) & (chroma >= 50) & (hsv[:, :, 2] > 60)).astype(np.uint8)
    frac = float(col.mean())
    if frac == 0 or frac > max_frac:
        return bgr, 0.0
    # เฉพาะ "เส้นบาง": ส่วนที่หายไปเมื่อ erode = เส้น / ก้อนสีหนา ๆ (โลโก้สี) ไม่ลบ
    thick = cv2.dilate(cv2.erode(col, np.ones((7, 7), np.uint8)), np.ones((9, 9), np.uint8))
    lines = col & (1 - thick)
    if lines.sum() == 0:
        return bgr, 0.0
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    out = cv2.inpaint(bgr, lines * 255, 3, cv2.INPAINT_TELEA)
    return out, float(lines.mean())


CHANNELS = ("L", "R", "B")


def _ink_maps(bgr, long_side=900):
    """แผนที่หมึกของทุกช่อง (L, R, B) -> (list[(ภาพ, contrast)], scale)"""
    h, w = bgr.shape[:2]
    s = long_side / float(max(h, w))
    img = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    k = max(15, (min(img.shape[:2]) // 8) | 1)
    maps = []
    for ch in (lab[:, :, 0], img[:, :, 2], img[:, :, 0]):
        c = cv2.GaussianBlur(ch, (3, 3), 0).astype(np.float32)
        d = np.abs(c - cv2.medianBlur(ch, k).astype(np.float32))
        contrast = float(np.percentile(d, 99)) - float(np.percentile(d, 50))
        lo = float(np.percentile(d, 50))
        hi = max(float(np.percentile(d, 99.3)), lo + 6.0)
        ink = np.clip((d - lo) / (hi - lo), 0, 1)
        maps.append(((255 * (1 - ink)).astype(np.uint8), contrast))
    return maps, s


def ink_map(bgr, long_side=900, channel=None):
    """แผนที่หมึก (ตัวดำพื้นขาว) — channel=None เลือกช่องคอนทราสต์สูงสุด, หรือระบุ 0=L 1=R 2=B"""
    maps, s = _ink_maps(bgr, long_side)
    if channel is None:
        channel = int(np.argmax([c for _, c in maps]))
    return maps[channel][0], s


def _sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _detector():
    try:
        return cv2.SIFT_create(nfeatures=6000), cv2.NORM_L2
    except Exception:
        return cv2.ORB_create(6000), cv2.NORM_HAMMING


def _sane_h(H, src_shape, dst_shape, max_edge_ratio=2.0):
    """homography ที่ "เป็นไปได้จริง" สำหรับกล้องมองชิ้นงานแบน:
    ภาพ Master ที่ฉายไปต้องเป็นสี่เหลี่ยมนูน ไม่กลับหัว ขนาดสมเหตุสมผล และด้านตรงข้ามยาวต่างกันไม่เกิน 2 เท่า"""
    try:
        h, w = src_shape[:2]
        c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2),
                                     H).reshape(-1, 2)
    except cv2.error:
        return False
    if not np.isfinite(c).all() or not cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2)):
        return False
    # การวนมุมต้องเป็นทิศเดิม (ไม่กลับด้าน — การกลับด้านจัดการแยกด้วย flip)
    if cv2.contourArea(c.astype(np.float32), oriented=True) * cv2.contourArea(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]), oriented=True) <= 0:
        return False
    area = abs(cv2.contourArea(c.astype(np.float32)))
    dh, dw = dst_shape[:2]
    if not (0.002 * dh * dw < area < 6.0 * dh * dw):
        return False
    e = [float(np.linalg.norm(c[(i + 1) % 4] - c[i])) for i in range(4)]
    if min(e) < 1e-3:
        return False
    return max(e[0], e[2]) / min(e[0], e[2]) <= max_edge_ratio and max(e[1], e[3]) / min(e[1], e[3]) <= max_edge_ratio


def _match(a, b, det, norm, ratio=0.78):
    """จับคู่ a (Master) -> b (Test)  คืน (H 3x3, จุดอ้างอิง, วิธี) หรือ (None, 0, "")
    ใช้ homography (รองรับกล้องเอียง) ถ้าผ่านด่านความสมเหตุสมผลและได้จุดอ้างอิงไม่น้อยกว่าแบบเดิมมาก
    ไม่งั้นใช้แบบเดิม (หมุน/ย่อขยาย/เลื่อน)"""
    ka, da = det.detectAndCompute(a, None)
    kb, db = det.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0, ""
    good = [p[0] for p in cv2.BFMatcher(norm).knnMatch(da, db, k=2)
            if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 8:
        return None, 0, ""
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    best = (None, 0, "")
    A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0,
                                         maxIters=5000, confidence=0.999)
    if A is not None and inl is not None and math.hypot(A[0, 0], A[1, 0]) >= 1e-3:
        best = (np.vstack([A, [0, 0, 1]]).astype(np.float64), int(inl.sum()), "affine")
    if len(good) >= 12:
        Hh, inh = cv2.findHomography(src, dst, cv2.RANSAC, 4.0, maxIters=5000, confidence=0.999)
        if Hh is not None and inh is not None and _sane_h(Hh, a.shape, b.shape):
            nh = int(inh.sum())
            # homography มีอิสระมากกว่า -> ต้องได้จุดอ้างอิงอย่างน้อยเท่าแบบเดิม (และ ≥ 12) ถึงใช้
            if nh >= max(12, best[1]):
                best = (Hh.astype(np.float64), nh, "homography")
    return best


def mark_region(master_bgr, grow=0.035):
    g = cv2.cvtColor(master_bgr, cv2.COLOR_BGR2GRAY)
    ink = (g < 128).astype(np.uint8)
    if (g > 200).mean() < 0.6:
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 6
    pts = np.column_stack(np.nonzero(keep[lab]))[:, ::-1]
    if len(pts) < 20:
        return None
    hull = cv2.convexHull(pts.astype(np.int32))
    m = np.zeros(g.shape, np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    r = max(3, int(grow * max(g.shape)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if m.mean() / 255 > 0.97:
        return None
    return m


def prealign(master_bgr, test_bgr, margin=MARGIN, source=None):
    """จัดภาพ Test ให้ตรง Master
    source: "pdf" = Test มาจาก PDF (คมอยู่แล้ว ไม่เตือนขนาดมาร์ค), "camera" = ภาพกล้อง/ภาพถ่าย,
            None = ไม่ทราบ (เดาแบบเดิม: คมกว่า Master ≥ 1.5 เท่า ถือว่าเป็น PDF)"""
    cleaned = 0.0
    if CLEAN_COLOR_LINES:
        test_bgr, cleaned = clean_color_lines(test_bgr)
        master_for_match, _ = clean_color_lines(master_bgr)
    else:
        master_for_match = master_bgr
    mh, mw = master_bgr.shape[:2]
    m_maps, ms = _ink_maps(master_for_match)
    t_maps, ts = _ink_maps(test_bgr)
    cm = int(np.argmax([c for _, c in m_maps]))          # ช่องที่ดีที่สุดของ Master
    ct = int(np.argmax([c for _, c in t_maps]))          # ช่องที่ดีที่สุดของ Test
    pairs = [(cm, ct)] + ([(cm, cm)] if ct != cm else [])  # ลองช่องเดียวกันด้วย -> ใช้คู่ที่จับคู่ได้ดีที่สุด
    det, norm = _detector()
    best = None
    for pc_m, pc_t in pairs:
        mi_c, ti_c = m_maps[pc_m][0], t_maps[pc_t][0]
        for mirrored in (False, True):
            a = cv2.flip(mi_c, 1) if mirrored else mi_c
            H, n, kind = _match(a, ti_c, det, norm)
            if H is not None and (best is None or n > best[2]):
                best = (mirrored, H, n, kind, pc_m, pc_t)
    mi = m_maps[cm][0]
    out = dict(ok=False, test=None, mirrored=False, angle=0.0, inliers=0, mark_px=0,
               sharp_ratio=1.0, problems=[], masked=False, color_cleaned=cleaned, method="", channels="")
    if best is None or best[2] < MIN_INLIERS:
        out["inliers"] = 0 if best is None else best[2]
        out["problems"].append("จับคู่ Test กับ Master ไม่ได้ — คนละโมเดล / ภาพเบลอมาก / มาร์คไม่อยู่ในภาพ")
        return out
    mirrored, Hs, n, kind, pc_m, pc_t = best
    mi = m_maps[pc_m][0]
    W_small = mi.shape[1]
    F = np.array([[-1, 0, W_small - 1], [0, 1, 0], [0, 0, 1]], np.float64) if mirrored else np.eye(3)
    S_m = np.diag([ms, ms, 1.0])
    S_t = np.diag([1 / ts, 1 / ts, 1.0])
    M = S_t @ Hs @ F @ S_m                                 # Master (เต็ม) -> Test (เต็ม)
    mx, my = int(round(mw * margin)), int(round(mh * margin))
    T = np.array([[1, 0, -mx], [0, 1, -my], [0, 0, 1]], np.float64)
    Minv = np.linalg.inv(M @ T)
    warped = cv2.warpPerspective(test_bgr, Minv, (mw + 2 * mx, mh + 2 * my),
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # ขนาดมาร์คในภาพ Test = ความยาวเฉลี่ยของขอบบน/ล่างของ Master ที่ฉายไป
    c = cv2.perspectiveTransform(np.float32([[0, 0], [mw, 0], [mw, mh], [0, mh]]).reshape(-1, 1, 2), M).reshape(-1, 2)
    mark_px = int(0.5 * (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])))
    # มุมหมุน: ทิศของขอบบน Master (ในพิกัดที่กลับด้านแล้ว ถ้ากลับด้าน) — แบบเดียวกับเวอร์ชันเดิม
    e = cv2.perspectiveTransform(np.float32([[0, 0], [W_small, 0]]).reshape(-1, 1, 2), Hs).reshape(-1, 2)
    angle = round(math.degrees(math.atan2(e[1][1] - e[0][1], e[1][0] - e[0][0])), 1)
    wi, _ = ink_map(warped[my:my + mh, mx:mx + mw], long_side=max(mi.shape), channel=pc_t)
    sharp_ratio = _sharpness(wi) / max(_sharpness(mi), 1e-6)

    masked = False
    if MASK_OUTSIDE:
        reg = mark_region(master_for_match)
        if reg is not None:
            full = np.zeros(warped.shape[:2], np.uint8)
            full[my:my + mh, mx:mx + mw] = reg
            inside = warped[full > 0]
            bg = np.median(inside[inside.sum(axis=1) >= np.percentile(inside.sum(axis=1), 60)], axis=0)
            warped = warped.copy()
            warped[full == 0] = bg.astype(np.uint8)
            masked = True

    problems = []
    # ภาพจาก PDF คมชัดอยู่แล้ว -> ไม่เตือนเรื่องขนาดมาร์ค (เตือนเฉพาะภาพกล้อง/ภาพถ่าย)
    if source is None:
        is_pdf = sharp_ratio >= 1.5            # ไม่ทราบที่มา: เดาแบบเดิม
    else:
        is_pdf = str(source).lower() == "pdf"
    if mark_px < MIN_MARK_PX and not is_pdf:
        problems.append(f"มาร์คในภาพเล็กเกินไป ({mark_px}px < {MIN_MARK_PX}px) — ขยับกล้องเข้าใกล้ / ใช้กล้องความละเอียดสูงขึ้น")
    if sharp_ratio < BLUR_RATIO:
        problems.append(f"ภาพเบลอ (คม {sharp_ratio:.0%} ของ Master) — ปรับโฟกัส / ไฟ / กล้องนิ่ง")
    out.update(ok=True, test=warped, mirrored=mirrored, angle=angle,
               inliers=n, mark_px=mark_px, sharp_ratio=round(sharp_ratio, 2), problems=problems, masked=masked,
               method=kind, channels=f"{CHANNELS[pc_m]}/{CHANNELS[pc_t]}")
    return out
