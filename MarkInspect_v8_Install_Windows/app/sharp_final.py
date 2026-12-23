#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sharp_final.py v1 — ตัวตัดสินสุดท้ายของตัวตรวจคมชัด  *ไม่แก้ sharp_check / sharp_fix / sharp_loose / sharp_guard*
ถูกเรียกจาก mark_ui_sharp.py v1.8 / web_sharp.py v1.7 (บรรทัด import sharp_final)

แก้ 3 เรื่อง (ทดสอบกับภาพจริงชุด 56-62):
 1) ชิ้นงานดียังขึ้นส้ม/แดง
    สาเหตุหลัก (จากภาพ 58): กรอบที่ขึ้นส้ม/แดง = "ขีดเส้นประของกรอบ" ใน Master ที่เป็นรูปถ่ายกระดาษ
      (ขีดเทาซ้าย "A", ซ้าย "6", ขวา "5.0") — Test บนกระจกไม่มีกรอบประ -> หาไม่เจอ -> แดง
      + ภาพผลที่ Pi ส่งกลับมาเป็นภาพขาวดำที่ผ่าน CLAHE (มีลาย) -> guard v1 จับคู่ไม่ได้ ("ภาพไม่ตรงกับ Master พอ")
    แก้: - จัดภาพเอง (SIFT บน "แผนที่หมึก" ที่กลับขั้วแล้ว -> ตัวขาวบนเขียว / ตัวดำบนขาว จับคู่กันได้)
         - ตัดสินทุกชิ้นใหม่ด้วยการเทียบ "แผนที่หมึก" แบบล็อกตำแหน่งจากตัวอักษรรอบข้าง (ไม่ใช้ผลส้ม/แดงเดิม)
           ขึ้น NG เฉพาะส่วนที่หาย "เป็นก้อนใหญ่" (≥20% ของชิ้น และยาว ≥45%) / เส้นขาด ≥35% / หายทั้งชิ้น ≥70%
         - ขีดเส้นตรงบาง ๆ ที่อยู่ "นอกขอบเขตตัวอักษร" (กรอบประของ Master) -> ข้าม
         - ชิ้นเล็ก (จุด "." ขีด "-") ต้องหาย ≥90% ถึงจะนับ, จุดฝุ่นเล็กมาก / QR / รหัสวันที่ 1 2 4 8 -> ไม่ตรวจ
         - บริเวณที่ภาพรบกวนสูง (noise ≥ 0.35 ของคอนทราสต์ เช่น ภาพจาง/ลายจอ) -> ไม่ตัดสินชิ้นนั้น + แจ้งเตือน
         - แยกชิ้นส่วนจาก Master เอง (ไม่พึ่งรายการของตัวตรวจเดิม ที่บางครั้งไม่มีขีดล่าง SNI)
 2) ภาพผลมีแต่ลาย (polarity)
    แก้: ภาพผลสร้างใหม่จากภาพ Test ที่จัดตำแหน่งเอง: พื้นขาวสะอาด + ตัวดำ (ตัดลาย/จุดรบกวนออก)
 3) ครอบรูปแล้ว ALIGN FAIL + ภาพผลเล็ก
    แก้: จัดภาพเอง (ขยายภาพเล็ก / ลดภาพใหญ่ก่อนจับคู่ ทนภาพจาง) แล้วส่งภาพที่จัดแล้วให้ตัวตรวจเดิม
         ถ้าตัวตรวจเดิมยังจับคู่ไม่ได้ -> ใช้การจัดภาพของ final ตัดสินต่อเอง (ไม่ ALIGN FAIL)
         ถ้าจับคู่ไม่ได้จริง ๆ -> ภาพผลแสดงภาพ Test เต็มกรอบ + แถบแดง (ไม่ใช่ภาพเล็ก)

ปรับได้ใน sharp_config.json: final_on, f_present, f_part_area (= ช่อง "NG เมื่อหาย ≥ %"), f_part_extent,
                              f_line_extent, f_missing, f_small_missing, f_noise_max, f_clean_view
ปิด final (กลับไปใช้ loose v3 + guard v1): "final_on": false
"""
import time
import numpy as np
import cv2
import sharp_check as SC
from mi_log import log_exc
# sharp_final เป็น "จุดเริ่มต้นเดียว" ของตัวตรวจ: UI/เว็บ import แค่ sharp_final ไฟล์เดียว
# sharp_fix = จำเป็น (remove_master_color_frame / find_qr แบบเข้มงวดที่ final ใช้) -> ถ้าโหลดไม่ได้ให้ error ทันที
import sharp_fix  # noqa: F401,E402
# sharp_loose / sharp_guard = ใช้เฉพาะโหมดเดิม ("final_on": false) + ค่าใน config เดิม -> ไม่บังคับ
try:
    import sharp_loose  # noqa: F401
except Exception:
    log_exc("sharp_final: import sharp_loose")
try:
    import sharp_guard  # noqa: F401
except Exception:
    log_exc("sharp_final: import sharp_guard")

FINAL_VERSION = "final v1.24"
FINAL_DEFAULT = {
    "final_on": True,
    "quadrant_check": True,
    "quadrant_min_score": 0.80,
    "material_check": False,
    "qr_detail_on": False,
    "qr_max_bad_modules": 0,
    "auto_exposure": True,
    "enhance_display": True,
    "f_present": 0.30,        # ความเข้มหมึก (เทียบหมึกรอบข้าง) ที่ถือว่า "มีหมึก"
    "f_part_area": 0.20,      # ส่วนที่หายต่อเนื่อง ≥ สัดส่วนนี้ของชิ้น
    "f_part_extent": 0.45,    # และยาว ≥ สัดส่วนนี้ของความกว้าง/สูงของชิ้น
    "f_line_extent": 0.35,    # เส้นตรงบาง (ขีดล่าง SNI ฯลฯ): ส่วนที่หายยาว ≥ สัดส่วนนี้
    "f_line_area": 0.12,
    "f_missing": 0.70,        # หาย ≥ = หายทั้งชิ้น (แดง)
    "f_small_missing": 0.90,  # ชิ้นเล็ก: ต้องหาย ≥ นี้ถึงนับ
    "f_cover_area": 0.04,
    "f_cover_min_pixels": 6,
    "f_fine_part_area": 0.08,
    "f_fine_part_extent": 0.20,
    "f_shift_px": 2,
    "f_noise_max": 0.35,      # บริเวณที่ภาพรบกวนสูง (สัญญาณ/noise ต่ำ) -> ไม่ตัดสินชิ้นนั้น (ไม่ขึ้นส้มผิด)
    "f_clean_view": True,     # ภาพผลพื้นขาวสะอาด (ตัวอ่อน/พื้นสี)
    "show_ok_boxes": True,     # กรอบเขียวที่ชิ้น OK (เดิมมาจาก sharp_loose)
    "master_prep_on": False,  # v1.1: Master แบบ CAD/PDF -> ตัดเหลือเฉพาะมาร์ค (master_prep.py) — ค่าเริ่มเท่ากับ sharp_config.json ที่ส่งมอบ
}
# ค่าเริ่มต้นต้องตรงกับ sharp_config.json ที่ส่งมอบ: ลบไฟล์ config แล้วผลตรวจต้องเหมือนเดิม
SC.DEFAULT["skip_date_code"] = False   # ตรวจรหัสวันที่ด้วย (ตัวเลขลูกค้าแถวล่างต้องเจอเมื่อหาย)
COLOR ={"OK": (255, 255, 0), "PARTIAL": (0, 165, 255), "MISSING": (255, 0, 255), "SKIP": (150, 150, 150)}


def _cfg():
    """config เต็มทุก key (ค่าเริ่มต้นมาจาก SC.DEFAULT + FINAL_DEFAULT ที่เดียว) — ใช้ cfg[key] ได้เลย"""
    try:
        c = SC.load_config()
    except Exception:
        log_exc("sharp_final: load_config")
        c = dict(SC.DEFAULT)
    out = dict(c)
    for k, v in FINAL_DEFAULT.items():
        out.setdefault(k, v)
    return out


def _bgr(img):
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _chans(bgr):
    b = _bgr(bgr)
    lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB)
    return [lab[:, :, 0]] + list(cv2.split(b))


def _bg(c, k, close):
    H, W = c.shape
    s = 4
    small = cv2.resize(c, (max(8, W // s), max(8, H // s)), interpolation=cv2.INTER_AREA)
    ks = max(3, (k // s) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE if close else cv2.MORPH_OPEN, se)
    bg = cv2.GaussianBlur(bg, (0, 0), ks / 4.0)
    return cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR)


def normalize_exposure(bgr):
    """Recover usable exposure without changing geometry or painting strokes."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    small = cv2.resize(hsv, (max(1, hsv.shape[1] // 4), max(1, hsv.shape[0] // 4)),
                       interpolation=cv2.INTER_AREA)
    values = small[:, :, 2]
    coloured = (small[:, :, 1] > 40) & (values > 3)
    selected = values[coloured] if coloured.mean() >= 0.15 else values.reshape(-1)
    low, high = np.percentile(selected, (2, 98))
    mid = float(np.percentile(selected, 85))
    info = dict(changed=False, low=float(low), high=float(high), gain=1.0, offset=0.0)
    # Quantised or clipped frames contain no recoverable stroke information.
    if high - low < 5 or high < 8:
        return bgr, info
    gain, offset = 1.0, 0.0
    if mid < 115:
        gain = min(6.0, 170.0 / max(mid, 1.0))
    elif low > 170 and high - low >= 12:
        gain = min(4.0, 150.0 / float(high - low))
        offset = 55.0 - gain * float(low)
    if gain == 1.0 and offset == 0.0:
        return bgr, info
    out = hsv.copy()
    out[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)
    info.update(changed=True, gain=float(gain), offset=float(offset))
    return cv2.cvtColor(out, cv2.COLOR_HSV2BGR), info


def exposure_display(bgr):
    """Luminance-only display enhancement; never used to invent inspection evidence."""
    adjusted, _ = normalize_exposure(bgr)
    lab = cv2.cvtColor(adjusted, cv2.COLOR_BGR2LAB)
    local = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    lab[:, :, 0] = cv2.addWeighted(lab[:, :, 0], 0.35, local, 0.65, 0)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def photo_mark_region(bgr):
    """Restrict green glass photos to the screen interior, preserving coordinates.

    A large solid green panel is required; small CAD annotations do not qualify.
    This excludes panel borders and camera timestamps from feature matching.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Separate the saturated panel from tinted glass under current lighting.
    sat_otsu = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_OTSU)[0]
    sat_min = min(90, max(45, sat_otsu + 12))
    mask = ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) &
            (hsv[:, :, 1] >= sat_min) & (hsv[:, :, 2] > 35)).astype(np.uint8)
    h, w = mask.shape
    scale = min(1.0, 700.0 / max(h, w))
    small = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(small, 8)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, rw, rh, area = stats[idx]
    if area < 0.10 * small.size or area < 0.70 * rw * rh:
        return None
    region = cv2.resize((labels == idx).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    margin = max(5, int(0.018 * min(rw, rh) / scale)) | 1
    region = cv2.erode(region, np.ones((margin, margin), np.uint8))
    return region > 0


def ink_map(bgr, k=None, polarity=None):
    """ภาพสี -> แผนที่หมึก 0..1 (ค่าสูง = หมึก)  เลือกช่องสี+ขั้วอัตโนมัติ (ตัวเข้มบนพื้นอ่อน / ตัวอ่อนบนพื้นสี)"""
    H, W = bgr.shape[:2]
    k = k or max(31, int(0.06 * max(H, W)))
    region = photo_mark_region(bgr)
    best = None
    for ch in _chans(bgr):
        c = cv2.GaussianBlur(ch.astype(np.float32) / 255.0, (3, 3), 0.7)
        cands = []
        if polarity in (None, "dark"):
            cands.append(("dark", _bg(c, k, True) - c))
        if polarity in (None, "light"):
            cands.append(("light", c - _bg(c, k, False)))
        for pol, d in cands:
            values = d[region] if region is not None else d
            contrast = float(np.percentile(values, 99.5))
            sc = contrast if region is not None else contrast / (float(np.std(values)) + 1e-6)
            if best is None or sc > best[0]:
                best = (sc, pol, d)
    _, pol, d = best
    d = np.clip(d, 0, None)
    if region is not None:
        d = np.where(region, d, 0)
    values = d[region] if region is not None else d
    d = d / max(float(np.percentile(values, 99.7)), 1e-4)
    return np.clip(d, 0, 1).astype(np.float32), pol


def _sift():
    try:
        return cv2.SIFT_create(nfeatures=8000), cv2.NORM_L2
    except Exception:
        return cv2.ORB_create(8000), cv2.NORM_HAMMING


def _sane(H, test_shape, frame_shape):
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False
    fh, fw = frame_shape[:2]
    c = cv2.perspectiveTransform(np.float32([[0, 0], [fw, 0], [fw, fh], [0, fh]]).reshape(-1, 1, 2), Hi).reshape(-1, 2)
    if not np.isfinite(c).all() or not cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2)):
        return False
    th, tw = test_shape[:2]
    a = abs(cv2.contourArea(c.astype(np.float32)))
    return 0.01 * th * tw < a < 6.0 * th * tw


def register(master_frame, test_bgr, use_gray=False, test_polarity=None, invert_gray=False, sensitive=False):
    """จัดภาพ Test ให้ทับ Master (ขนาด master_frame)  คืน (H: test->frame, จุดอ้างอิง, กลับด้าน) หรือ (None, n, False)"""
    fh, fw = master_frame.shape[:2]
    mi, _ = ink_map(master_frame)
    mg = (255 * (1 - mi)).astype(np.uint8)
    th, tw = test_bgr.shape[:2]
    s = 1.0
    if max(th, tw) > 1800:
        s = 1800.0 / max(th, tw)
    elif max(th, tw) < 1000:
        s = min(3.0, 1200.0 / max(th, tw))
    ts = cv2.resize(test_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if s != 1 else test_bgr
    ti, _ = ink_map(ts, polarity=test_polarity)
    tg = (255 * (1 - ti)).astype(np.uint8)
    if use_gray:
        clahe = cv2.createCLAHE(2.0, (8, 8))
        mg = clahe.apply(cv2.cvtColor(master_frame, cv2.COLOR_BGR2GRAY))
        tg = clahe.apply(cv2.cvtColor(ts, cv2.COLOR_BGR2GRAY))
        if invert_gray:
            tg = 255 - tg
    det, norm = _sift()
    if sensitive:
        try:
            det = cv2.SIFT_create(nfeatures=14000, contrastThreshold=0.008, edgeThreshold=20, sigma=1.2)
            norm = cv2.NORM_L2
        except AttributeError:
            pass
    km, dm = det.detectAndCompute(mg, None)
    if dm is None or len(km) < 8:
        return None, 0, False
    best = None
    for mir in (False, True):
        t = cv2.flip(tg, 1) if mir else tg
        kt, dt = det.detectAndCompute(t, None)
        if dt is None or len(kt) < 8:
            continue
        good = [p[0] for p in cv2.BFMatcher(norm).knnMatch(dt, dm, k=2)
                if len(p) == 2 and p[0].distance < 0.80 * p[1].distance]
        if len(good) < 8:
            continue
        pt = np.float32([kt[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
        pm = np.float32([km[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
        Hh, inl = cv2.findHomography(pt, pm, cv2.RANSAC, 5.0)
        if Hh is None or inl is None:
            continue
        n = int(inl.sum())
        transform = np.diag([s, s, 1.0])
        if mir:
            transform = np.array([[-1, 0, tg.shape[1] - 1], [0, 1, 0], [0, 0, 1]], np.float64) @ transform
        if not _sane(Hh @ transform, test_bgr.shape, master_frame.shape):
            continue
        if best is None or n > best[1]:
            best = (Hh, n, mir)
    if best is None or best[1] < 10:
        return None, 0 if best is None else best[1], False
    Hh, n, mir = best
    S = np.diag([s, s, 1.0])
    if mir:
        S = np.array([[-1, 0, tg.shape[1] - 1], [0, 1, 0], [0, 0, 1]], np.float64) @ S
    Ht = Hh @ S
    if not _sane(Ht, test_bgr.shape, master_frame.shape):
        return None, n, mir
    if use_gray:
        return Ht, n, mir
    # ECC ละเอียด (บนแผนที่หมึก ครึ่งขนาด)
    try:
        ti_full, _ = ink_map(test_bgr, polarity=test_polarity)
        w = cv2.warpPerspective(ti_full, Ht, (fw, fh), flags=cv2.INTER_LINEAR)
        a = cv2.GaussianBlur(cv2.resize(mi, (fw // 2, fh // 2)), (0, 0), 1.2)
        b = cv2.GaussianBlur(cv2.resize(w, (fw // 2, fh // 2)), (0, 0), 1.2)
        _, E = cv2.findTransformECC(a, b, np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 3)
        S2 = np.diag([0.5, 0.5, 1.0])
        E = np.linalg.inv(S2) @ E.astype(np.float64) @ S2
        if np.abs(E - np.eye(3)).max() < 0.1:
            Ht = np.linalg.inv(E) @ Ht
    except Exception:
        log_exc("sharp_final.py:register")
    return Ht, n, mir


# ------------------------------------------------------------------ แผนที่หมึก Test ในกรอบ Master
def _signed_flat(ch, k):
    f = ch.astype(np.float32) + 1.0
    return f / cv2.GaussianBlur(f, (0, 0), k) - 1.0


def test_ink(photo, mb, k):
    """photo = Test ที่จัดตำแหน่งแล้ว -> หมึก (สูง = หมึก) เลือกช่อง/ขั้วที่ตรงกับ Master"""
    valid = np.ones(mb.shape, bool)
    sel = cv2.dilate(mb, np.ones((25, 25), np.uint8)) > 0
    if sel.sum() < 100:
        sel = valid
    mv = mb[sel].astype(np.float32)
    mv -= mv.mean()
    best = None
    for ch in _chans(photo):
        f = _signed_flat(cv2.GaussianBlur(ch, (3, 3), 0.7), k)
        v = f[sel] - f[sel].mean()
        r = float((v * mv).sum() / (np.sqrt((v * v).sum() * (mv * mv).sum()) + 1e-9))
        if best is None or abs(r) > abs(best[0]):
            best = (r, f)
    r, f = best
    return (f if r > 0 else -f), abs(r), r < 0


def master_ink(master_frame):
    m = _bgr(master_frame)
    b = m.astype(np.int16)
    col = ((b.max(axis=2) - b.min(axis=2)) >= 40) & (b.max(axis=2) >= 120)    # เส้นสี (กรอบประแดง)
    mi, _ = ink_map(m)
    # CAD annotations may be removed only on white paper. Photo marks can
    # themselves be yellow/white on green glass and must retain their colour.
    hsv = cv2.cvtColor(m, cv2.COLOR_BGR2HSV)
    paper = float(((hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 40)).mean()) >= 0.45
    if paper:
        # PDF/CAD has dark ink on white paper. Auto polarity can select white
        # halos around thick vector glyphs, reversing the expected stroke mask.
        mi, _ = ink_map(m, polarity="dark")
        mi[col] = 0
    _, mb = cv2.threshold((mi * 255).astype(np.uint8), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mb = cv2.morphologyEx(mb, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mi, mb.astype(np.uint8)


def spec_frame_mask(mb, text_h):
    """Find paired dashed drawing borders; retain glyphs touching the border."""
    band = np.zeros_like(mb)
    length = max(8, int(1.3 * text_h))
    vertical = cv2.morphologyEx(mb, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    n, _, stats, centres = cv2.connectedComponentsWithStats(vertical, 8)
    segments = [(float(centres[i, 0]), int(stats[i, 1]), int(stats[i, 3]), int(stats[i, 2]))
                for i in range(1, n) if stats[i, 2] <= 0.20 * text_h]
    segments.sort()
    groups = []
    for segment in segments:
        if not groups or segment[0] - groups[-1][-1][0] > 0.30 * text_h:
            groups.append([])
        groups[-1].append(segment)
    sides = []
    for group in groups:
        if len(group) < 4:
            continue
        top = min(g[1] for g in group)
        bottom = max(g[1] + g[2] for g in group)
        if bottom - top < 8 * text_h:
            continue
        sides.append((float(np.median([g[0] for g in group])), top, bottom, group))
    pairs = [(left, right) for left in sides for right in sides
             if right[0] - left[0] >= 5 * text_h
             and abs(left[1] - right[1]) <= text_h
             and abs(left[2] - right[2]) <= text_h]
    if not pairs:
        return band
    left, right = max(pairs, key=lambda pair: pair[1][0] - pair[0][0])
    # Trim only the thin line path. Do not discard connected components:
    # the last letter/digit can share pixels with a border segment.
    for _, top, bottom, group in (left, right):
        ys = np.array([g[1] + 0.5 * g[2] for g in group])
        xs = np.array([g[0] for g in group])
        slope, intercept = np.polyfit(ys, xs, 1)
        radius = max(2, int(np.ceil(np.median([g[3] for g in group]) / 2)) + 1)
        for y in range(max(0, top - 2), min(mb.shape[0], bottom + 2)):
            x = int(round(slope * y + intercept))
            band[y, max(0, x-radius):min(mb.shape[1], x+radius+1)] = 1
    horizontal = cv2.morphologyEx(mb, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(horizontal, 8)
    top, bottom = min(left[1], right[1]), max(left[2], right[2])
    for x, y, w, h, area in stats[1:]:
        if h > 0.18 * text_h or x < left[0] - text_h or x+w > right[0] + text_h:
            continue
        at_top = abs(y - top) < 0.25 * text_h
        at_bottom = abs(y+h - bottom) < 0.25 * text_h
        near_side = x < left[0] + 2 * text_h or x+w > right[0] - 2 * text_h
        if at_bottom or (at_top and near_side):
            band[max(0,y-1):min(mb.shape[0],y+h+1), max(0,x-1):min(mb.shape[1],x+w+1)] = 1
    return band


def residual_frame_mask(mi, mb, confirmed_border, text_h):
    """Remove faint slivers beside an already established paper drawing border."""
    result = confirmed_border.copy()
    if not confirmed_border.any() or not (mb > 0).any():
        return result
    remaining = mb.copy()
    remaining[confirmed_border > 0] = 0
    radius = max(2, int(.12 * text_h))
    vertical_near = cv2.dilate(confirmed_border, np.ones((1, 2*radius+1), np.uint8))
    horizontal_near = cv2.dilate(confirmed_border, np.ones((2*radius+1, 1), np.uint8))
    strength = float(np.percentile(mi[mb > 0], 75))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(remaining, 8)
    for i in range(1, n):
        x,y,w,h,area = map(int, stats[i])
        if min(w,h) > max(1, int(.06*text_h)) or max(w,h) < .65*text_h:
            continue
        if max(w,h) < 12*min(w,h):
            continue
        mask = labels[y:y+h,x:x+w] == i
        near = vertical_near if h>w else horizontal_near
        if float(near[y:y+h,x:x+w][mask].mean()) < .90:
            continue
        if float(mi[y:y+h,x:x+w][mask].mean()) >= .85*strength:
            continue
        result[y:y+h,x:x+w][mask] = 1
    return result


def frame_band(mb, text_h):
    """กรอบเส้นประของ Master (รูปถ่ายกระดาษ): ขีดบาง ๆ ≥3 ขีด เรียงแนวเดียวกัน และอยู่ "ด้านนอกสุด" -> แถบ mask"""
    H, W = mb.shape
    band = np.zeros_like(mb)
    vk = max(5, int(0.4 * text_h))
    tol = max(3.0, 0.25 * text_h)
    for vert in (True, False):
        m = mb if vert else mb.T
        b = band if vert else band.T
        v = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((vk, 1), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(v, 8)
        segs = [(cen[i][0], st[i, 1], st[i, 1] + st[i, 3], st[i, 2]) for i in range(1, n)
                if st[i, 2] <= 0.3 * text_h and st[i, 3] >= vk]
        segs.sort()
        grp = []
        for sgm in segs + [None]:
            if sgm is not None and (not grp or sgm[0] - grp[-1][0] <= tol):
                grp.append(sgm)
                continue
            if len(grp) >= 3:
                gx = float(np.median([g[0] for g in grp]))
                th = float(np.median([g[3] for g in grp]))
                y0, y1 = min(g[1] for g in grp), max(g[2] for g in grp)
                if y1 - y0 >= 3 * text_h:
                    a0 = int(gx - th / 2 - 3)
                    a1 = int(gx + th / 2 + 4)
                    out_r = int(m[y0:y1, max(0, a1 + 2):].sum())
                    out_l = int(m[y0:y1, :max(0, a0 - 2)].sum())
                    if min(out_r, out_l) <= 3 * text_h:
                        b[max(0, y0 - 2):y1 + 2, max(0, a0):a1] = 1
            grp = [sgm] if sgm is not None else []
    return band


def segment(mb, min_area=10):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mb, 8)
    els = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a >= min_area:
            els.append(dict(id=len(els) + 1, kind="TEXT", status="OK", note="", x=x, y=y, w=w, h=h, area=a,
                            cov=None, vfrac=None, hfrac=None, dx=0, dy=0))
            yy, xx = np.argwhere(lab[y:y+h,x:x+w] == i)[0]
            els[-1]["component_seeds"] = [[int(x+xx), int(y+yy)]]
    return els


# ------------------------------------------------------------------ ตัดสินรายชิ้น
def quadrant_scores(expected, present, box, minimum=0.80):
    """Four geometric quarters; coverage counts only expected Master strokes."""
    x,y,w,h=map(int,box)
    xm,ym=x+w//2,y+h//2
    bounds=(("TL",x,y,xm,ym),("TR",xm,y,x+w,ym),
            ("BL",x,ym,xm,y+h),("BR",xm,ym,x+w,y+h))
    scores=[]
    for name,x0,y0,x1,y1 in bounds:
        ink=expected[y0:y1,x0:x1].astype(bool)
        measured=present[y0:y1,x0:x1].astype(bool)
        total=int(ink.sum())
        matched=int((ink&measured).sum())
        score=matched/total if total else None
        scores.append(dict(name=name,weight=0.25,expected_pixels=total,matched_pixels=matched,
                           score=score,passed=(score is None or score+1e-12>=minimum)))
    return scores


def background_noise(values, background):
    """Estimate texture noise after removing smooth illumination variation."""
    residual = values.astype(np.float32) - cv2.GaussianBlur(values.astype(np.float32), (0, 0), 2.0)
    samples = residual[background]
    if samples.size < 10:
        return 0.0
    centre = float(np.median(samples))
    return 1.4826 * float(np.median(np.abs(samples - centre)))


def glyph_contrast(values, mask, background, context_contrast, deviation):
    """Normalize faint measured ink locally, never infer or fill missing strokes."""
    samples = values[mask]
    if samples.size < 6:
        return context_contrast
    measured = float(np.percentile(samples, 85)) - background
    # A flat erased patch/noise must not become ink after normalization.
    floor = max(5.0 * deviation, .15 * context_contrast, 1e-4)
    if floor < measured < context_contrast:
        return measured
    return context_contrast


def coherent_internal_gap(gaps, own, core_pixels):
    """Find separated deficits forming one internal break across several strokes."""
    ys,xs=np.nonzero(own)
    if len(xs)==0:return None
    left,top=int(xs.min()),int(ys.min())
    width,height=int(xs.max()-left+1),int(ys.max()-top+1)
    n,_,stats,_=cv2.connectedComponentsWithStats(gaps.astype(np.uint8),8)
    pieces=[]
    for x,y,w,h,area in stats[1:]:
        if area>=3 and x-left>=.08*width and y-top>=.08*height and left+width-x-w>=.08*width and top+height-y-h>=.08*height:
            pieces.append(tuple(map(int,(x,y,w,h,area))))
    for horizontal in (True,False):
        along=width if horizontal else height
        across=height if horizontal else width
        for anchor in pieces:
            centre=anchor[1]+anchor[3]/2 if horizontal else anchor[0]+anchor[2]/2
            selected=[p for p in pieces if abs((p[1]+p[3]/2 if horizontal else p[0]+p[2]/2)-centre)<=max(1,.06*across)]
            if len(selected)<2:continue
            x0=min(p[0] for p in selected);y0=min(p[1] for p in selected)
            x1=max(p[0]+p[2] for p in selected);y1=max(p[1]+p[3] for p in selected)
            span=(x1-x0) if horizontal else (y1-y0)
            thickness=(y1-y0) if horizontal else (x1-x0)
            area=sum(p[4] for p in selected)
            if span>=.35*along and thickness<=max(3,.12*across) and area>=max(12,.03*core_pixels):
                return dict(pixels=area,extent=span/along,pieces=len(selected))
    return None


def _judge_channel(e, mi, mb, tink, text_h, gcon, cfg, small, pad=0, ink_candidates=None, occluded=None):
    H, W = mb.shape
    x, y, w, h = int(e["x"]) + pad, int(e["y"]) + pad, int(e["w"]), int(e["h"])
    p = 3
    X0, Y0, X1, Y1 = max(0, x - p), max(0, y - p), min(W, x + w + p), min(H, y + h + p)
    sub = mb[Y0:Y1, X0:X1]
    n, lab, st, cen = cv2.connectedComponentsWithStats(sub, 8)
    own = np.zeros_like(sub, bool)
    seeds = e.get("component_seeds")
    if seeds:
        for sx, sy in seeds:
            lx, ly = int(sx) + pad - X0, int(sy) + pad - Y0
            if 0 <= lx < sub.shape[1] and 0 <= ly < sub.shape[0]:
                label = int(lab[ly, lx])
                if label: own |= lab == label
    else:
        for i in range(1, n):
            cx, cy = cen[i][0] + X0, cen[i][1] + Y0
            if x - 1 <= cx <= x + w + 1 and y - 1 <= cy <= y + h + 1 and st[i, 4] >= 3:
                own |= lab == i
    if own.sum() < 6:
        return None
    c = int(1.2 * text_h)
    # Global registration is already verified. A wide search can jump from
    # a faint date digit onto a neighbouring stroke or panel boundary.
    R = int(max(3, min(6, 0.10 * text_h)))
    wx0, wy0, wx1, wy1 = max(0, x - c), max(0, y - c), min(W, x + w + c), min(H, y + h + c)
    sx0, sy0, sx1, sy1 = max(0, wx0 - R), max(0, wy0 - R), min(W, wx1 + R), min(H, wy1 + R)
    # Lighting can reverse the apparent stroke polarity within one glass panel.
    # Choose a channel/polarity from the surrounding pattern, never by ink mass.
    if ink_candidates:
        reference = mi[wy0:wy1, wx0:wx1]
        reference = reference - reference.mean()
        best_channel = None
        for candidate in ink_candidates:
            values = candidate[wy0:wy1, wx0:wx1]
            values = values - values.mean()
            correlation = float((reference * values).sum() / (
                np.sqrt((reference * reference).sum() * (values * values).sum()) + 1e-9))
            if best_channel is None or abs(correlation) > best_channel[0]:
                best_channel = (abs(correlation), candidate if correlation >= 0 else -candidate)
        if best_channel[0] >= 0.15:
            tink = best_channel[1]
    # A cover is positive evidence of absent visible print, not background noise.
    # Require a substantial material change over the expected stroke pixels.
    if occluded is not None and cfg["material_check"]:
        covered = own & (occluded[Y0:Y1, X0:X1] > 0)
        fraction = float(covered.sum()) / max(1, int(own.sum()))
        if fraction >= cfg["f_cover_area"] and int(covered.sum()) >= cfg["f_cover_min_pixels"]:
            status = "MISSING" if fraction >= cfg["f_missing"] else "PARTIAL"
            return dict(dx=0, dy=0, status=status, unclear=False,
                        why=f"มาร์คถูกบัง/พื้นเปลี่ยน {fraction:.0%}", miss=fraction, ncc=0.0)
    tpl = cv2.GaussianBlur(mi[wy0:wy1, wx0:wx1], (0, 0), 1.5)
    srch = cv2.GaussianBlur(tink[sy0:sy1, sx0:sx1], (0, 0), 1.5)
    if tpl.std() < 1e-3 or srch.shape[0] < tpl.shape[0] or srch.shape[1] < tpl.shape[1]:
        return None
    res = cv2.matchTemplate(srch, tpl, cv2.TM_CCOEFF_NORMED)
    _, ctx, _, loc = cv2.minMaxLoc(res)
    # A completely erased word has no local template correlation. Keep the
    # verified global alignment in that case so absence is still inspected.
    dx, dy = (loc[0] - (wx0 - sx0), loc[1] - (wy0 - sy0)) if ctx >= 0.25 else (0, 0)
    s = int(cfg["f_shift_px"])
    hh, ww = Y1 - Y0, X1 - X0
    best = None
    for ddy in range(-s, s + 1):
        for ddx in range(-s, s + 1):
            ox0, oy0 = X0 + dx + ddx, Y0 + dy + ddy
            if ox0 < 0 or oy0 < 0 or ox0 + ww > W or oy0 + hh > H:
                continue
            v = float(tink[oy0:oy0 + hh, ox0:ox0 + ww][own].mean())
            if best is None or v > best[0]:
                best = (v, dx + ddx, dy + ddy)
    if best is None:
        return None
    _, dx, dy = best
    ox0, oy0 = X0 + dx, Y0 + dy
    if wy0 + dy < 0 or wx0 + dx < 0 or wy1 + dy > H or wx1 + dx > W:
        return dict(dx=int(dx), dy=int(dy), status=None, unclear=True, why="ชิดขอบภาพ — ไม่ตัดสิน", miss=0.0)
    tw = tink[wy0 + dy:wy1 + dy, wx0 + dx:wx1 + dx]
    mbw = mb[wy0:wy1, wx0:wx1] > 0
    bgm = cv2.dilate(mbw.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    inkm = cv2.erode(mbw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if bgm.sum() < 30:
        return None
    bg = float(np.median(tw[bgm]))
    ink_ref = float(np.percentile(tw[inkm], 85)) if inkm.sum() >= 20 else bg
    con = max(ink_ref - bg, 0.6 * gcon)
    if con <= 1e-4:
        return None
    # Median deviation rejects isolated dust and neighbouring stroke leakage.
    bg_values = tw[bgm]
    noise = float(1.4826 * np.median(np.abs(bg_values - np.median(bg_values)))) / con
    thr = float(min(0.6, max(cfg["f_present"], 2.5 * noise)))
    tp = tink[oy0:oy0 + hh, ox0:ox0 + ww]
    absolute_noise = noise * con
    con = glyph_contrast(tp, own, bg, con, absolute_noise)
    noise = absolute_noise / con
    thr = float(min(0.6, max(cfg["f_present"], 2.5 * noise)))
    cmap = (tp - bg) / con
    # Only remove illumination noise when the measured glyph itself agrees.
    # Erased letters must retain the conservative absence threshold.
    support = cv2.dilate(own.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    expected_shape = cv2.GaussianBlur(own.astype(np.float32), (0, 0), 1.5)[support]
    measured_shape = cv2.GaussianBlur(np.clip(cmap, 0, 1.5).astype(np.float32), (0, 0), 1.5)[support]
    expected_shape -= expected_shape.mean()
    measured_shape -= measured_shape.mean()
    agreement = float((expected_shape * measured_shape).sum() / (
        np.sqrt((expected_shape**2).sum() * (measured_shape**2).sum()) + 1e-6))
    if agreement >= .75:
        noise = background_noise(tw, bgm) / con
        thr = float(min(0.6, max(cfg["f_present"], 2.5 * noise)))
    cmax = cv2.dilate(cmap.astype(np.float32), np.ones((5, 5), np.uint8))
    miss = own & (cmax < thr)
    miss = cv2.morphologyEx(miss.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    area = int(own.sum())
    tot = float(miss.sum()) / area
    zone = cv2.dilate(own.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    a_ = cv2.GaussianBlur(own.astype(np.float32), (0, 0), 1.5)[zone]
    b_ = cv2.GaussianBlur(np.clip(cmap, 0, 1.5).astype(np.float32), (0, 0), 1.5)[zone]
    a_ = a_ - a_.mean()
    b_ = b_ - b_.mean()
    ncc = float((a_ * b_).sum() / (np.sqrt((a_ * a_).sum() * (b_ * b_).sum()) + 1e-6))
    if noise >= cfg["f_noise_max"] and not (ncc >= 0.75 and tot <= 0.10):
        return dict(dx=int(dx), dy=int(dy), status=None, unclear=True,
                    why=f"ภาพไม่ชัดบริเวณนี้ (noise {noise:.2f}) — ไม่ตัดสิน", miss=0.0)
    ys, xs = np.nonzero(own)
    ew, eh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    line = max(ew, eh) >= 3 * min(ew, eh)
    status, why = None, f"ครบ (หาย {tot:.0%})"
    if small:
        if tot >= cfg["f_small_missing"]:
            status, why = "PARTIAL", f"ชิ้นเล็กหาย {tot:.0%}"
    elif tot >= cfg["f_missing"]:
        status, why = "MISSING", f"หาย {tot:.0%}"
    else:
        nm, _, sm, _ = cv2.connectedComponentsWithStats(miss.astype(np.uint8), 8)
        for j in range(1, nm):
            a = sm[j, 4] / area
            fx, fy = sm[j, 2] / ew, sm[j, 3] / eh
            if line:
                along = fx if ew >= eh else fy
                if along >= cfg["f_line_extent"] and a >= cfg["f_line_area"]:
                    status, why = "PARTIAL", f"เส้นขาด {along:.0%} ของความยาว"
                    break
            elif a >= cfg["f_part_area"] and max(fx, fy) >= cfg["f_part_extent"]:
                status, why = "PARTIAL", f"ส่วนที่หาย {a:.0%} ยาว {max(fx, fy):.0%}"
                break
    # Verify the printed stroke/background pattern, not the presence of a
    # bright or coloured object. A flat patch is not an intact glyph.
    blank_zone = zone & (cv2.dilate(own.astype(np.uint8), np.ones((3,3),np.uint8)) == 0)
    fill = float((cmap[blank_zone] > max(0.6, thr)).mean()) if blank_zone.sum() >= 10 else 0.0
    if status is None and min(w,h) >= 3 and noise < 0.25 and ncc < 0.55 and fill >= 0.65:
        status = "MISSING" if ncc < 0.25 else "PARTIAL"
        why = f"Printed stroke shape lost (shape {ncc:.2f}, background fill {fill:.0%})"
    # Inspect the stroke interior with a one-pixel tolerance. The coarse
    # comparison tolerates two pixels for blur; it can hide short stroke gaps.
    if status is None and not small and noise < cfg["f_noise_max"]:
        distance = cv2.distanceTransform(own.astype(np.uint8), cv2.DIST_L2, 5)
        core = own & (distance >= max(1.4, 0.60 * float(np.percentile(distance[own], 90))))
        tight = cv2.dilate(cmap.astype(np.float32), np.ones((3, 3), np.uint8))
        gaps = core & (tight < max(cfg["f_present"], min(0.45, 2.0 * noise)))
        count, _, stats, _ = cv2.connectedComponentsWithStats(gaps.astype(np.uint8), 8)
        for j in range(1, count):
            gap_area = int(stats[j, cv2.CC_STAT_AREA])
            extent = max(float(stats[j, 2]) / ew, float(stats[j, 3]) / eh)
            gx,gy,gw,gh=map(int,stats[j,:4])
            left,top=int(xs.min()),int(ys.min())
            interior=(gx-left >= .08*ew and gy-top >= .08*eh and
                      left+ew-(gx+gw) >= .08*ew and top+eh-(gy+gh) >= .08*eh)
            narrow_internal=(interior and ncc >= .75 and noise < .12 and
                             gap_area >= max(8,.03*int(core.sum())) and
                             max(gw,gh) >= 2*min(gw,gh) and extent >= .20)
            if narrow_internal or (gap_area >= max(6, cfg["f_fine_part_area"] * int(core.sum())) and extent >= cfg["f_fine_part_extent"]):
                status, why = "PARTIAL", f"Stroke gap {gap_area}/{int(core.sum())} core pixels, extent {extent:.0%}"
                break
    if status is None and not small and ncc >= .75 and noise < min(.12,cfg["f_noise_max"]):
        coherent=coherent_internal_gap(gaps,own,int(core.sum()))
        if coherent:
            status="PARTIAL"
            why=f"Coherent internal stroke gap: {coherent['pixels']} pixels across {coherent['pieces']} strokes"
    quadrants=[]
    if cfg["quadrant_check"]:
        measured=cmax >= thr
        quadrants=quadrant_scores(own,measured,(x-X0,y-Y0,w,h),float(cfg["quadrant_min_score"]))
        failed=[q for q in quadrants if not q["passed"]]
        if failed:
            if status!="MISSING":
                status="PARTIAL"
            scores_text=", ".join(q["name"]+"="+(f"{q['score']:.1%}" if q["score"] is not None else "N/A") for q in quadrants)
            why=f"Quarter below {cfg['quadrant_min_score']:.0%}: {scores_text}"
    component_checks=[]
    if e.get("grouped") and cfg["quadrant_check"]:
        for box in e.get("component_boxes", []):
            bx,by,bw,bh=box
            scores=quadrant_scores(own,cmax >= thr,(bx+pad-X0,by+pad-Y0,bw,bh),float(cfg["quadrant_min_score"]))
            support_pixels=sum(q["expected_pixels"] for q in scores)
            # Tiny contour fragments are evidence within the whole logo, not
            # independent glyphs with unstable single-digit denominators.
            if support_pixels >= max(64, .12 * text_h * text_h):
                component_checks.append(dict(box=box,quadrants=scores))
        if any(not q["passed"] for c in component_checks for q in c["quadrants"]):
            if status != "MISSING": status="PARTIAL"
            why="Grouped mark: original component has missing strokes"
    return dict(dx=int(dx), dy=int(dy), status=status, why=f"{why} (noise {noise:.2f})", miss=tot, ncc=ncc, quadrants=quadrants, component_checks=component_checks)


def _judge(e, mi, mb, tink, text_h, gcon, cfg, small, pad=0, ink_candidates=None, occluded=None):
    baseline = _judge_channel(e, mi, mb, tink, text_h, gcon, cfg, small, pad, None, occluded)
    if baseline is not None and not baseline.get("unclear") and baseline["status"] is None:
        return baseline
    # Rescue illumination errors only with strong evidence of the same shape.
    # A different channel cannot override positive evidence of a physical cover.
    if ink_candidates and not (baseline and cfg["material_check"] and baseline.get("ncc") == 0.0 and baseline.get("miss", 0) >= cfg["f_cover_area"]):
        local = _judge_channel(e, mi, mb, tink, text_h, gcon, cfg, small, pad, ink_candidates, occluded)
        if local and local["status"] is None and not local.get("unclear") and local.get("ncc", 0) >= 0.65:
            return local
    return baseline


def _frame_parts(els, text_h, mb):
    """ขีดบาง ๆ ที่อยู่นอกขอบเขตตัวอักษร และเรียงแนวเดียวกัน ≥2 ขีด (กรอบประของ Master) / จุดเล็กนอกขอบเขต"""
    def thin(w, h):
        return min(w, h) <= 0.35 * text_h and max(w, h) >= 2.5 * min(w, h)
    n, _, st, _ = cv2.connectedComponentsWithStats(mb, 8)
    core = [st[i] for i in range(1, n) if not thin(st[i, 2], st[i, 3]) and max(st[i, 2], st[i, 3]) >= 0.5 * text_h]
    if not core:
        return set()
    bx0 = min(c[0] for c in core); by0 = min(c[1] for c in core)
    bx1 = max(c[0] + c[2] for c in core); by1 = max(c[1] + c[3] for c in core)
    m = 0.15 * text_h
    outside = []
    for e in els:
        cx, cy = e["x"] + e["w"] / 2, e["y"] + e["h"] / 2
        if cx < bx0 - m or cx > bx1 + m or cy < by0 - m or cy > by1 + m:
            outside.append(e)
    out = set()
    tol = 0.3 * text_h
    for e in outside:
        if max(e["w"], e["h"]) < 0.5 * text_h:
            out.add(id(e))
            continue
        if not thin(e["w"], e["h"]):
            continue
        vert = e["h"] > e["w"]
        key = (e["x"] + e["w"] / 2) if vert else (e["y"] + e["h"] / 2)
        mates = [o for o in outside if o is not e and thin(o["w"], o["h"]) and (o["h"] > o["w"]) == vert
                 and abs(((o["x"] + o["w"] / 2) if vert else (o["y"] + o["h"] / 2)) - key) <= tol]
        if mates:
            out.add(id(e))
    return out


def binary_stroke_view(mi, mb, candidates, elements, text_h, pad, qr_zones=None):
    """Render measured Test contrast locally; never draw Master strokes."""
    height,width=mb.shape
    output=np.full((height,width),255,np.uint8)
    mi_pad=cv2.copyMakeBorder(mi,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=0)
    mb_pad=cv2.copyMakeBorder(mb,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=0)
    for e in elements:
        if e["status"]=="SKIP" and not e.get("unclear"):
            continue
        x,y,w,h=[int(e[k]) for k in ("x","y","w","h")]
        context=int(1.2*text_h)
        a,b=max(0,x+pad-context),max(0,y+pad-context)
        c,d=min(mi_pad.shape[1],x+pad+w+context),min(mi_pad.shape[0],y+pad+h+context)
        reference=mi_pad[b:d,a:c]
        reference=reference-reference.mean()
        best=None
        for candidate in candidates:
            values=candidate[b:d,a:c]
            centred=values-values.mean()
            correlation=float((reference*centred).sum()/(np.sqrt((reference*reference).sum()*(centred*centred).sum())+1e-9))
            if best is None or abs(correlation)>best[0]:
                best=(abs(correlation),candidate if correlation>=0 else -candidate)
        if best is None:
            continue
        signal=best[1]
        local=signal[b:d,a:c]
        local_mask=mb_pad[b:d,a:c]
        background=cv2.dilate(local_mask,np.ones((7,7),np.uint8))==0
        ink=local_mask>0
        if not background.any() or not ink.any():
            continue
        bg=float(np.median(local[background]))
        contrast=max(1e-4,float(np.percentile(local[ink],85))-bg)
        deviation=background_noise(local,background)
        gx0,gy0=x+pad,y+pad
        glyph=signal[gy0:gy0+h,gx0:gx0+w]
        expected=mb_pad[gy0:gy0+h,gx0:gx0+w]>0
        contrast=glyph_contrast(glyph,expected,bg,contrast,deviation)
        threshold=bg+max(0.28*contrast,2.5*deviation)
        margin=max(3,int(.15*text_h))
        x0,y0=max(0,x-margin),max(0,y-margin)
        x1,y1=min(width,x+w+margin),min(height,y+h+margin)
        measured=signal[y0+pad:y1+pad,x0+pad:x1+pad]>threshold
        output[y0:y1,x0:x1]=np.minimum(output[y0:y1,x0:x1],np.where(measured,0,255).astype(np.uint8))
    # QR remains visible but is explicitly excluded from the verdict.
    for (x0,y0,x1,y1),name in qr_zones or []:
        if name!="QR":
            continue
        x0,y0=max(0,int(x0)),max(0,int(y0))
        x1,y1=min(width,int(x1)),min(height,int(y1))
        if x1<=x0 or y1<=y0:
            continue
        signal=candidates[0][y0+pad:y1+pad,x0+pad:x1+pad]
        reference=mi[y0:y1,x0:x1]
        corr=float(((signal-signal.mean())*(reference-reference.mean())).sum())
        if corr<0:
            signal=-signal
        v=np.clip((signal-signal.min())/max(1e-6,float(np.ptp(signal)))*255,0,255).astype(np.uint8)
        _,black=cv2.threshold(v,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        output[y0:y1,x0:x1]=black
    return cv2.cvtColor(output,cv2.COLOR_GRAY2BGR)


def clean_view(tink, mb, light, text_h=30.0):
    """ภาพผลพื้นขาวสะอาด ตัวดำ (นอกบริเวณมาร์คเป็นขาว)"""
    sel = cv2.dilate(mb, np.ones((5, 5), np.uint8)) > 0
    bgz = cv2.dilate(mb, np.ones((15, 15), np.uint8)) == 0
    bg = float(np.median(tink[bgz])) if bgz.sum() > 100 else float(np.median(tink))
    full = float(np.percentile(tink[sel], 90)) if sel.sum() > 100 else float(np.percentile(tink, 99))
    con = max(full - bg, 1e-4)
    noise = float(1.4826 * np.median(np.abs(tink[bgz] - bg))) if bgz.sum() > 100 else 0.0
    lo = bg + max(0.25 * con, 2.0 * noise)
    hi = bg + 0.75 * con
    v = np.clip((cv2.GaussianBlur(tink, (0, 0), 0.8) - lo) / max(hi - lo, 1e-4), 0, 1)
    out = (255 * (1 - v)).astype(np.uint8)
    dark = (out < 170).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    a_min = max(8, int(0.00002 * out.size))
    small = np.zeros(n, bool)
    small[1:] = st[1:, 4] < a_min
    out[small[lab]] = 255
    k = int(1.5 * text_h) | 1
    near = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    out[~near] = 255
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def draw(view, els, show_ok=True):
    R = _bgr(view).copy()
    for e in els:
        st = e.get("status", "OK")
        bad = st in ("MISSING", "PARTIAL")
        if (st == "SKIP" and not e.get("unclear")) or (not bad and not e.get("unclear") and not show_ok):
            continue
        x, y = int(e["x"] + e.get("dx", 0)), int(e["y"] + e.get("dy", 0))
        p0, p1 = (x - 3, y - 3), (x + int(e["w"]) + 3, y + int(e["h"]) + 3)
        width = 3 if bad else 2
        cv2.rectangle(R, p0, p1, (25, 25, 25), width + 2)
        cv2.rectangle(R, p0, p1, COLOR[st], width)
        if e.get("kind") == "QR":
            detail=e.get("qr_detail", {})
            for cell in detail.get("bad_modules", []):
                cv2.polylines(R, [np.int32(cell["polygon"])], True, (0,0,255), 1)
            label=f"QR {detail.get('mismatch_modules','?')}/{detail.get('checked_modules','?')}"
            cv2.putText(R,label,(x,max(14,y-8)),cv2.FONT_HERSHEY_SIMPLEX,0.5,COLOR[st],2)
        if e.get("unclear"):
            cv2.putText(R, "?", (x, max(14, y-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR["SKIP"], 2)
    return R


def fail_view(test_bgr, text="ALIGN FAIL - check model / focus / crop"):
    t = _bgr(test_bgr).copy()
    h, w = t.shape[:2]
    bh = max(30, h // 18)
    cv2.rectangle(t, (0, 0), (w - 1, bh), (40, 40, 200), -1)
    cv2.putText(t, text, (8, int(bh * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, bh / 45.0, (255, 255, 255),
                max(1, bh // 20), cv2.LINE_AA)
    return t


def _fail(test_bgr, notes):
    v = fail_view(test_bgr)
    rep = dict(verdict="RETAKE", align_method="จับคู่ไม่ได้", align_inliers=0, n_elements=0, n_ok=0, n_missing=0,
               n_partial=0, n_skip=0, n_blur=0, n_dash=0, n_extra=0, elements=[], extras=[],
               engine=FINAL_VERSION, notes=notes, note=" | ".join(notes), inspection_valid=False, retry_required=True)
    return dict(verdict="RETAKE", report=rep, overlay=v, aligned=v, notes=notes, debug_dir=None, test=test_bgr)


# ------------------------------------------------------------------ หลัก
def final_inspect(master_bgr, test_bgr, cfg=None, ignore_zones=None, debug_dir=None, force_continue=None,
                  base=None):
    t0 = time.time()
    c = _cfg()
    if cfg:
        c.update(cfg)
    cfg = c
    master_bgr, test_bgr = _bgr(master_bgr), _bgr(test_bgr)
    raw_test = test_bgr
    exposure = dict(master=dict(changed=False), test=dict(changed=False))
    if cfg["auto_exposure"]:
        master_bgr, exposure["master"] = normalize_exposure(master_bgr)
        test_bgr, exposure["test"] = normalize_exposure(test_bgr)

    prep_note = ""
    if cfg["master_prep_on"]:                 # v1.1: Master แบบ CAD -> เหลือเฉพาะมาร์ค
        try:
            from master_prep import clean_master
            mp_img, mp_info = clean_master(master_bgr, {"skip_date_code": cfg["skip_date_code"]})
            if mp_info.get("changed"):
                master_bgr = _bgr(mp_img)
                prep_note = mp_info.get("msg", "")
        except Exception as ex:
            prep_note = f"master_prep ใช้ไม่ได้ ({ex})"
    m0 = master_bgr
    try:
        m0, _ = SC.remove_master_color_frame(master_bgr)
    except Exception:
        log_exc("sharp_final.py:final_inspect")
    L = int(cfg["proc_long_side"])
    frame, _ = SC._resize_long(m0, L)
    notes = [prep_note] if prep_note else []
    if exposure["test"].get("changed"):
        notes.append(f"Exposure compensation: gain {exposure['test']['gain']:.2f}, offset {exposure['test']['offset']:.1f}")
    Ht, n_reg, mir = register(frame, test_bgr)
    # A plausible transform supported by very few matches can still shift
    # intact characters. Compare an independent representation before judging.
    if Ht is not None and n_reg < 60:
        alternate, alternate_count, alternate_mirror = register(frame, test_bgr, use_gray=True)
        if alternate is not None and alternate_count >= max(40, int(1.5*n_reg)):
            Ht, n_reg, mir = alternate, alternate_count, alternate_mirror
            notes.append("Low-support alignment replaced by independently verified grayscale matching")
    if Ht is None:
        # Use the same luminance representation on both raw images. The
        # homography always warps the original photo, never a legacy preview.
        Ht, n_reg, mir = register(frame, test_bgr, use_gray=True)
        if Ht is not None:
            notes.append("จัดแนวสำรองจากภาพต้นฉบับช่องความสว่างเดียวกัน")
    if Ht is None:
        Ht, n_reg, mir = register(frame, test_bgr, use_gray=True, invert_gray=True)
        if Ht is not None:
            notes.append("Alignment verified with inverted grayscale for light-on-dark printing")
    if Ht is None:
        Ht, n_reg, mir = register(frame, test_bgr, use_gray=True, invert_gray=True, sensitive=True)
        if Ht is not None:
            notes.append("Low-contrast alignment verified with sensitive inverted-grayscale features")
    if Ht is None:
        # Dark quantised frames can confuse automatic ink polarity. Explicit
        # alternatives retain the same geometric and correlation checks.
        for polarity in ("light", "dark"):
            Ht, n_reg, mir = register(frame, test_bgr, test_polarity=polarity)
            if Ht is not None:
                notes.append(f"Exposure alignment fallback: {polarity} strokes")
                break
    t_al = None
    valid = np.full(frame.shape[:2], 255, np.uint8)
    if Ht is not None:
        t_al = cv2.warpPerspective(test_bgr, Ht, (frame.shape[1], frame.shape[0]), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpPerspective(np.full(test_bgr.shape[:2], 255, np.uint8), Ht,
                                    (frame.shape[1], frame.shape[0]), flags=cv2.INTER_NEAREST)
        valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
        notes.append(f"{FINAL_VERSION}: จัดภาพเอง จุดอ้างอิง {n_reg}{' กลับด้าน' if mir else ''}")
    r = None
    if t_al is None:
        return _fail(test_bgr, notes +
                     [f"จับคู่ภาพต้นฉบับไม่ได้ (จุดอ้างอิง {n_reg}) — ตรวจ Master / แสง / โฟกัส / กรอบภาพ"])
    mi, mb = master_ink(frame)
    n0, _, st0, _ = cv2.connectedComponentsWithStats(mb, 8)
    hs0 = np.array([st0[i, 3] for i in range(1, n0) if st0[i, 4] >= 20])
    text_h = float(np.percentile(hs0, 60)) if len(hs0) else 20.0
    fb = frame_band(mb, text_h)
    master_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    paper_master = float(((master_hsv[:, :, 2] > 160) & (master_hsv[:, :, 1] < 90)).mean()) >= 0.60
    if paper_master:
        drawing_frame = spec_frame_mask(mb, text_h)
        fb = np.maximum(fb, drawing_frame)
        fb = residual_frame_mask(mi, mb, fb, text_h)
        if drawing_frame.any():
            notes.append("Spec drawing border excluded; touching glyphs retained")
    if fb.any():
        mb = mb.copy()
        mi = mi.copy()
        mb[fb > 0] = 0
        mi[fb > 0] = 0
    qr_refs = []
    qr_unknown = []
    if cfg["qr_detail_on"]:
        import qr_inspect as QI
        qr_refs = QI.references(m0)
        qr_scale = frame.shape[1] / float(m0.shape[1])
        for reference in qr_refs:
            reference["quad"] = (reference["quad"] * qr_scale).astype(np.float32)
        if not qr_refs:
            qr_unknown = SC.find_qr(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), mb * 255,
                                    dict(cfg, qr_margin_frac=0.0))
    els = segment(mb, max(10, int(0.004 * text_h * text_h)))
    from master_groups import group_overlapping
    els = group_overlapping(els, text_h)
    areas = sorted(e["area"] for e in els if e["h"] >= 0.6 * text_h)
    med_a = float(np.median(areas)) if areas else 100.0
    # โซนที่ไม่ตรวจ: QR / รหัสวันที่ (1 2 4 8) / IGNORE / จุดฝุ่นเล็กมาก
    skips = []
    try:
        if cfg["skip_qr"] and not cfg["qr_detail_on"]:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = SC.find_qr(g, mb * 255, dict(cfg, qr_margin_frac=0.0))
            if not boxes:
                native_gray = cv2.cvtColor(m0, cv2.COLOR_BGR2GRAY)
                native_mask = cv2.resize(mb * 255, (m0.shape[1],m0.shape[0]), interpolation=cv2.INTER_NEAREST)
                native_boxes = SC.find_qr(native_gray, native_mask, dict(cfg,qr_margin_frac=0.0))
                ratio = frame.shape[1] / float(m0.shape[1])
                boxes = [tuple(float(v)*ratio for v in box) for box in native_boxes]
            for bx in boxes:
                skips.append((bx, "QR"))
    except Exception:
        log_exc("sharp_final.py:final_inspect")
    try:
        if cfg["skip_date_code"]:
            dc = SC.find_date_code(mb * 255)
            if dc:
                skips.append((dc, "รหัสวันที่"))
    except Exception:
        log_exc("sharp_final.py:final_inspect")
    scz = frame.shape[1] / float(master_bgr.shape[1])
    for z in ignore_zones or []:
        skips.append(((z["x"] * scz, z["y"] * scz, (z["x"] + z["w"]) * scz, (z["y"] + z["h"]) * scz),
                      z.get("name", "IGNORE")))
    for e in els:
        cx, cy = e["x"] + e["w"] / 2, e["y"] + e["h"] / 2
        for (x0, y0, x1, y1), nm in skips:
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                e["status"], e["note"] = "SKIP", f"{nm} — ไม่ตรวจ"
                break
        if e["status"] != "SKIP" and e["area"] < 0.06 * med_a and max(e["w"], e["h"]) < 0.35 * text_h:
            e["status"], e["note"] = "SKIP", "จุดเล็กมาก (ฝุ่น) — ไม่ตรวจ"
    for e in els:
        centre = (e["x"] + e["w"] / 2, e["y"] + e["h"] / 2)
        if any(cv2.pointPolygonTest(ref["quad"], centre, False) >= 0 for ref in qr_refs):
            e["status"], e["note"] = "SKIP", "QR: inspected by module and payload comparison"
    if paper_master:
        strong = float(np.percentile(mi[mb>0],75)) if (mb>0).any() else 1.0
        for e in els:
            if e["status"]=="SKIP" or min(e["w"],e["h"])>3 or max(e["w"],e["h"])>0.65*text_h:
                continue
            sub=mb[e["y"]:e["y"]+e["h"],e["x"]:e["x"]+e["w"]]>0
            strength=mi[e["y"]:e["y"]+e["h"],e["x"]:e["x"]+e["w"]]
            if sub.any() and e["area"]<=max(30,0.10*med_a) and float(strength[sub].mean())<0.60*strong:
                e["status"],e["note"]="SKIP","Faint thin drawing fragment - excluded from printed mark"
    active = [e for e in els if e["status"] != "SKIP"]
    if (not active and not qr_refs and not qr_unknown) or int(mb.sum()) < 50:
        return _fail(test_bgr, notes + ["Master ไม่มีตัวอักษรเพียงพอ — ครอบเฉพาะมาร์ค / ตรวจสีและโฟกัส"])
    coverage = float((valid[mb > 0] > 0).mean())
    if coverage < 0.98:
        return _fail(test_bgr, notes + [f"มาร์คอยู่ในภาพเพียง {coverage:.1%} — จัดกล้องให้เห็นมาร์คครบแล้วถ่ายใหม่"])
    rep = dict(align_method="final", align_inliers=n_reg, n_blur=0, n_dash=0, engine=FINAL_VERSION)
    base_notes = list((r or {}).get("notes", []))
    if skips:
        base_notes.append("ไม่ตรวจ: " + ", ".join(sorted(set(nm for _, nm in skips))))
    tink, corr, _ = test_ink(t_al, mb, max(15.0, 2.0 * text_h))
    if corr < 0.25:                                    # จัดภาพผิด -> ไม่ตัดสินรายชิ้น (กัน NG มั่ว)
        return _fail(test_bgr, notes + base_notes +
                     [f"⚠ จับคู่ไม่ได้ (ภาพไม่ตรงกับ Master: {corr:.2f}) — ตรวจโมเดล / โฟกัส / แสง / ครอบรูปให้เห็นมาร์คทั้งหมด"])
    tmed = float(np.median(tink[valid > 0])) if (valid > 0).any() else 0.0
    if (valid == 0).any():
        tink = tink.copy()
        tink[valid == 0] = tmed
    PAD = int(1.6 * text_h) + 10                      # ขอบภาพ: ค้นหาตำแหน่งได้ทุกทิศ
    tinkP = cv2.copyMakeBorder(tink, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=tmed)
    ink_candidates = []
    for channel in _chans(t_al):
        local_ink = _signed_flat(cv2.GaussianBlur(channel, (3, 3), 0.7), max(15.0, 2.0 * text_h))
        ink_candidates.append(cv2.copyMakeBorder(local_ink, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT))
    mhsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    thsv = cv2.cvtColor(t_al, cv2.COLOR_BGR2HSV).astype(np.float32)
    # White covers on coloured glass and very dark covers have a different
    # surface from the Master. Normal exposure changes retain saturation.
    white_cover = ((mhsv[:, :, 1] > 65) & (thsv[:, :, 1] < 35) &
                   (thsv[:, :, 1] < 0.45 * mhsv[:, :, 1]) &
                   (thsv[:, :, 2] > mhsv[:, :, 2] + 35))
    # A paper Spec has no glass colour. Estimate the expected Test surface
    # locally so small white covers are detected without a photo Master.
    tiny_hsv = cv2.resize(thsv.astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    median_size = max(5, int(text_h) | 1)
    surface = cv2.resize(cv2.medianBlur(tiny_hsv, median_size),
                         (frame.shape[1], frame.shape[0])).astype(np.float32)
    local_cover = ((thsv[:, :, 1] < 60) & (thsv[:, :, 2] > 180) &
                   (thsv[:, :, 2] > surface[:, :, 2] + 25))
    # A coloured sticker can look like ink. Detect material brighter than
    # both the normal printed strokes and the surrounding glass surface.
    expected_ink_values = thsv[:, :, 2][mb > 0]
    ordinary_ink = float(np.percentile(expected_ink_values, 85)) if expected_ink_values.size else 255.0
    coloured_cover = ((thsv[:, :, 2] > ordinary_ink + 35) &
                      (thsv[:, :, 2] > surface[:, :, 2] + 35))
    white_cover |= local_cover | coloured_cover
    dark_cover = (thsv[:, :, 2] < 0.30 * mhsv[:, :, 2]) & (mhsv[:, :, 2] > 65)
    cover = (white_cover | dark_cover).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cover, 8)
    keep = np.zeros(count, np.uint8)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= max(20, 0.06 * text_h * text_h):
            keep[i] = 1
    occluded = cv2.copyMakeBorder(keep[labels], PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
    miP = cv2.copyMakeBorder(mi, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
    mbP = cv2.copyMakeBorder(mb, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
    sel = mb > 0
    selb = cv2.dilate(mb, np.ones((7, 7), np.uint8)) == 0
    gcon = float(np.percentile(tink[sel], 85) - np.median(tink[selb])) if sel.sum() > 50 and selb.sum() > 50 else 0.0
    frame_ids = _frame_parts(els, text_h, mb)
    n_bad, n_frame, n_clear, n_out, n_unclear = 0, 0, 0, 0, 0
    n_required_unclear = 0
    for e in els:
        prev = e.get("status")
        if prev == "SKIP":
            continue
        vb = valid[max(0, e["y"] - 4):e["y"] + e["h"] + 4, max(0, e["x"] - 4):e["x"] + e["w"] + 4]
        if vb.size and (vb == 0).any():
            e["status"], e["note"] = "SKIP", f'{e.get("note", "")} | {FINAL_VERSION}: อยู่นอก/ชิดขอบภาพถ่าย — ไม่ตรวจ'
            n_out += 1
            continue
        ob = mb[e["y"]:e["y"] + e["h"], e["x"]:e["x"] + e["w"]]
        if fb.any() and ob.size and ob.sum() < 0.3 * max(1, e.get("area", ob.size)):
            e["status"], e["note"] = "SKIP", f'{e.get("note", "")} | {FINAL_VERSION}: เส้นกรอบประของ Master — ไม่ตรวจ'
            n_frame += 1
            continue
        if id(e) in frame_ids:
            e["status"], e["note"] = "SKIP", f'{e.get("note", "")} | {FINAL_VERSION}: เส้นกรอบประของ Master — ไม่ตรวจ'
            n_frame += 1
            continue
        small = max(e["w"], e["h"]) < 0.6 * text_h or e.get("area", e["w"] * e["h"]) < 0.25 * med_a
        required = (e["h"] >= 0.6 * text_h and min(e["w"], e["h"]) >= 0.15 * text_h
                    and max(e["w"], e["h"]) <= 4 * min(e["w"], e["h"])
                    and e["area"] >= 0.10 * med_a)
        try:
            g = _judge(e, miP, mbP, tinkP, text_h, gcon, cfg, small, PAD, ink_candidates, occluded)
        except Exception as ex:
            g = dict(dx=0, dy=0, status=None, unclear=True, why=f"error {ex}")
        if g is None:
            e["status"], e["note"] = "SKIP", "ข้อมูลไม่พอตัดสิน — ถ่ายใหม่"
            e["unclear"] = True
            n_unclear += 1
            n_required_unclear += bool(required)
            continue
        e["dx"], e["dy"] = g["dx"], g["dy"]
        e["quadrants"] = g.get("quadrants", [])
        e["component_checks"] = g.get("component_checks", [])
        e["unclear"] = bool(g.get("unclear"))
        n_unclear += bool(g.get("unclear"))
        n_required_unclear += bool(required and g.get("unclear"))
        e["status"] = g["status"] or ("SKIP" if g.get("unclear") else "OK")
        e["note"] = f'{e.get("note", "")} | {FINAL_VERSION}: {g["why"]}'
        n_bad += e["status"] != "OK"
    qr_results = []
    for ref in qr_refs:
        source_reference = dict(ref)
        source_reference["quad"] = cv2.perspectiveTransform(ref["quad"].reshape(-1,1,2), np.linalg.inv(Ht)).reshape(-1,2)
        detail = QI.inspect(source_reference, raw_test, cfg)
        # Sampling uses native camera pixels; display coordinates stay in the
        # Master frame shared by glyph inspection and the result table.
        for cell in detail.get("bad_modules", []):
            polygon = np.asarray(cell["polygon"], np.float32).reshape(-1,1,2)
            cell["polygon"] = cv2.perspectiveTransform(polygon,Ht).reshape(-1,2).tolist()
        detail["quad"] = ref["quad"].tolist()
        detail["source_resolution"] = [int(raw_test.shape[1]), int(raw_test.shape[0])]
        qr_results.append(detail)
        quad = np.asarray(ref["quad"])
        x,y = np.floor(quad.min(axis=0)).astype(int)
        x1,y1 = np.ceil(quad.max(axis=0)).astype(int)
        els.append(dict(id=max((v["id"] for v in els), default=0)+1, kind="QR", status=detail["status"], note=detail["reason"],
                        x=int(x), y=int(y), w=int(x1-x), h=int(y1-y), area=int((x1-x)*(y1-y)),
                        dx=0, dy=0, cov=1.0-detail.get("mismatch_modules",0)/max(1,detail.get("checked_modules",1)),
                        vfrac=None, hfrac=None, unclear=detail["unclear"], qr_detail=detail))
        n_unclear += bool(detail["unclear"])
        n_required_unclear += bool(detail["unclear"])
    for x,y,x1,y1 in qr_unknown:
        detail=dict(status="SKIP",unclear=True,reason="Master QR is not readable; use a sharper Spec",bad_modules=[])
        qr_results.append(detail)
        els.append(dict(id=max((v["id"] for v in els), default=0)+1,kind="QR",status="SKIP",note=detail["reason"],x=int(x),y=int(y),
                        w=int(x1-x),h=int(y1-y),area=int((x1-x)*(y1-y)),dx=0,dy=0,cov=None,vfrac=None,hfrac=None,unclear=True,qr_detail=detail))
        n_unclear += 1
        n_required_unclear += 1
    bad = [e for e in els if e["status"] in ("MISSING", "PARTIAL")]
    judged_count = sum(e["status"] != "SKIP" for e in els) + n_unclear
    if n_out or judged_count == 0 or n_unclear > 0.30 * max(1, judged_count):
        return _fail(test_bgr, notes + base_notes +
                     [f"ภาพยังไม่พร้อมตรวจ: นอกภาพ {n_out}, ไม่ชัด {n_unclear}/{judged_count} — ปรับโฟกัส / แสง / ตำแหน่งแล้วถ่ายใหม่"])
    # Preserve confirmed defects even if a different glyph is inconclusive.
    # An inconclusive glyph can never turn a defect-free image into OK.
    verdict = "NG" if bad else ("RETAKE" if n_required_unclear else "OK")
    light = _test_is_light(test_bgr)
    # Production results always show the actual aligned camera image.
    # Thresholded previews must never conceal strokes from the operator.
    view = cv2.warpPerspective(raw_test, Ht, (frame.shape[1], frame.shape[0]),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    display = exposure_display(view) if cfg["enhance_display"] else view
    if cfg["f_clean_view"]:
        display = binary_stroke_view(mi, mb, ink_candidates, els, text_h, PAD, skips)

    processed_preview = display.copy() if cfg["f_clean_view"] else None
    show_ok = bool(cfg["show_ok_boxes"])
    overlay = draw(display, els, show_ok)
    rep.update(verdict=verdict, inspection_valid=not bool(n_required_unclear),
               inspection_complete=not bool(n_required_unclear), retry_required=bool(n_required_unclear),
               n_unclear=n_unclear, n_required_unclear=n_required_unclear, elements=els, extras=[], n_elements=len(els), n_ok=sum(e["status"] == "OK" for e in els),
               n_missing=sum(e["status"] == "MISSING" for e in els),
               n_partial=sum(e["status"] == "PARTIAL" for e in els),
               n_skip=sum(e["status"] == "SKIP" for e in els), n_extra=0)
    rep["align_method"] = f'{rep.get("align_method", "")} | {FINAL_VERSION}'
    note = (f"{FINAL_VERSION}: NG {len(bad)} ชิ้น จาก {len(els)} | "
            f"ข้ามกรอบประ {n_frame} | นอกภาพ {n_out} | {time.time() - t0:.1f}s")
    judged = max(1, sum(e["status"] != "SKIP" for e in els))
    if n_unclear:
        note += f" | ภาพไม่ชัด ไม่ตัดสิน {n_unclear} ชิ้น"
        if n_unclear > 0.3 * judged:
            notes.insert(0, f"⚠ ภาพไม่ชัด {n_unclear}/{judged} ชิ้น — ผล OK อาจไม่ครบ: ปรับโฟกัส / ลดแสง / ขยับกล้องเข้าใกล้")
    if n_required_unclear:
        notes.insert(0, f"Confirmed defects: {len(bad)}; inconclusive regions: {n_required_unclear}. Retake to complete inspection.")
    all_notes = [note] + notes + base_notes
    rep["notes"] = all_notes
    rep["exposure"] = exposure
    rep["qr_results"] = qr_results
    rep["quadrant_check_enabled"] = bool(cfg["quadrant_check"])
    rep["quadrant_min_score"] = float(cfg["quadrant_min_score"])
    rep["qr_inspection_enabled"] = bool(cfg["qr_detail_on"])
    rep["inspection_mode"] = "legacy_material" if cfg["material_check"] else "stroke_integrity"
    return dict(verdict=verdict, report=rep, overlay=overlay, aligned=view, notes=all_notes,
                debug_dir=(r or {}).get("debug_dir"), test=raw_test, view=view, display=display, processed_preview=processed_preview)


def _test_is_light(test_bgr):
    try:
        _, pol = ink_map(cv2.resize(test_bgr, None, fx=0.5, fy=0.5) if max(test_bgr.shape[:2]) > 1200 else test_bgr)
        hsv = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2HSV)
        colored = float(((hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 40)).mean()) > 0.25
        return pol == "light" or colored
    except Exception:
        return False


if not getattr(SC, "_FINAL1", False):
    SC._FINAL1 = True
    _chain = SC.inspect

    _base_load_config = SC.load_config

    def load_config():
        """config ครบทุก key ของ final ด้วย (ลบ sharp_config.json แล้วไฟล์ใหม่ = ค่าเดียวกับที่ส่งมอบ)"""
        cfg = _base_load_config()
        missing = [k for k in FINAL_DEFAULT if k not in cfg]
        for k in missing:
            cfg[k] = FINAL_DEFAULT[k]
        if missing:
            SC.save_config(cfg)
        return cfg

    def inspect(master_bgr, test_bgr, cfg=None, ignore_zones=None, debug_dir=None, force_continue=None):
        eff = _cfg()
        if cfg:
            eff.update(cfg)
        if not eff["final_on"]:          # โหมดเดิม (loose v3 + guard) — ต้องตั้งใจปิด final เองใน config
            return _chain(master_bgr, test_bgr, cfg, ignore_zones, debug_dir, force_continue)
        try:
            return final_inspect(master_bgr, test_bgr, cfg, ignore_zones, debug_dir, force_continue)
        except Exception as ex:
            # ตัวตรวจหลักพัง -> "ถ่ายใหม่" เสมอ  ไม่ถอยไปใช้ตัวตรวจเดิม (เคยให้ส้ม/แดงผิด และอาจให้ OK ผิด)
            import traceback
            traceback.print_exc()
            log_exc("sharp_final.inspect")
            return _fail(test_bgr, [f"⚠ {FINAL_VERSION} error: {type(ex).__name__}: {ex} — ไม่ตัดสินผล ถ่ายใหม่ / ส่ง logs ให้ผู้ดูแล"])

    SC.load_config = load_config
    SC.inspect = inspect
    SC.FINAL_VERSION = FINAL_VERSION
    SC.final_draw = draw
    SC.final_fail_view = fail_view
    SC.VERSION = f"{getattr(SC, 'VERSION', 'sharp_check')} + {FINAL_VERSION}"
    print(f"[sharp_final] {FINAL_VERSION} ติดตั้งแล้ว")
