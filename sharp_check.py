#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sharp_check.py v1.2 — ตัวตรวจมาร์คแบบ "ทนภาพเบลอ / กล้องความละเอียดต่ำ"  (ไฟล์เสริม)
ไม่แก้ไฟล์เดิม: mark_ui.py, glyph_check.py (v9), mark_match.py, mark_ui_plus.py ทำงานเหมือนเดิม

v1.2 (แก้จากผลทดสอบหน้างาน):
  1) ภาพผลตรวจ "ชัด": วาดกรอบบนภาพถ่ายจริงที่จัดตำแหน่งแล้ว (สี) แทนภาพที่ผ่านการประมวลผล
     ตัด bilateral denoise ที่ทำให้เบลอ
  2) ตัว H / โลโก้ทึบ "ไม่จาง": ลบพื้นหลังด้วย morphology ขนาดใหญ่ (ไม่ดึงเนื้อโลโก้ไปเป็นพื้น)
     + เติมรูภายในชิ้นทึบ (Sauvola ทำโลโก้กลวง) -> ไม่ขึ้นหมึกเกินที่โลโก้อีก
     + ปิดการปรับคอนทราสต์เฉพาะที่ (local norm) ที่ทำให้พื้นทึบกลายเป็นขาว
  3) ขีดใต้ SNI หาย ต้องเจอ: ตัด "หมึกจาง (loose)" ที่ไปนับเงา/พื้นเทาเป็นหมึก
     ใช้ hysteresis แบบต้องต่อกับหมึกเข้มเท่านั้น
  4) ติ๊ก "ตรวจต่อแม้ภาพเบลอ" = ไม่ขึ้น "ถ่ายใหม่" จากภาพเบลอ / แสงสะท้อน / จุดอ้างอิงน้อย (ถ้าจับคู่ได้)
  5) ไม่ตรวจรอยปากกา (น้ำเงิน/ม่วง) ที่ขีดเขียนบนชิ้นงาน
  6) ไม่ตรวจรหัสวันที่ "1 2 4 8" (2 แถวล่าง ตัวเลขเรียงห่าง ๆ — ตัวเลขหาย/จุดปากกา = ปกติ)
"""
from mi_log import log_exc
import json
import math
import os
import time

import numpy as np
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE, "sharp_config.json")
VERSION = "sharp_check v1.2"

DEFAULT = {
    "_note": "ค่าทั้งหมดของตัวตรวจคมชัด แก้ที่นี่ที่เดียว (ลบไฟล์นี้ = กลับค่าเริ่มต้น)",
    "_version": "1.2",
    "proc_long_side": 1400,
    # ---- 0) quality gate
    "blur_check": True,
    "blur_lap_min": 25.0,
    "blur_ratio_min": 0.20,
    "min_mark_px": 350,
    "continue_if_blur": False,
    # ---- 1) preprocess
    "channel": "auto",
    "gamma": 0.85,
    "bg_method": "morph",             # v1.2: morph = ลบพื้นหลังแบบไม่ทำให้โลโก้ทึบจาง / gaussian = แบบ v1.1
    "bg_kernel_frac": 0.15,           # ขนาด kernel ลบพื้นหลัง (สัดส่วนด้านยาว) ต้องใหญ่กว่าโลโก้ทึบ
    "bg_sigma_frac": 0.04,            # ใช้กับ gaussian
    "clahe_clip": 2.0,
    "clahe_grid": 8,
    "denoise": "none",                # v1.2: none (เดิม bilateral = ทำให้เบลอ) / gaussian
    "denoise_strength": 0,
    "unsharp_radius": 1.2,
    "unsharp_amount": 0.7,
    # ---- 1b) แสงสะท้อน / แผ่นสกรีน / ปากกา
    "glare_mask": True,
    "glare_v_min": 245,
    "glare_rel": 35,
    "glare_s_max": 45,
    "glare_blob_frac": 0.018,
    "glare_min_frac": 0.0015,
    "glare_retake_frac": 0.05,
    "screen_patch": True,
    "patch_erode_frac": 0.008,
    "pen_mask": True,                 # v1.2: ไม่ตรวจรอยปากกาสีน้ำเงิน/ม่วง
    "pen_hue_min": 95,                # OpenCV hue 0-179 (น้ำเงิน ~100-130, ม่วง ~130-150)
    "pen_hue_max": 155,
    "pen_s_min": 55,
    "pen_v_min": 35,
    "pen_dilate_px": 4,
    # ---- 2) threshold
    "threshold": "sauvola",
    "sauvola_window_frac": 0.035,
    "sauvola_k": 0.20,
    "fill_solid": True,               # v1.2: เติมรูภายในชิ้นทึบ (โลโก้) ที่ Sauvola ทำกลวง
    "test_threshold": "match_master",
    "test_local_norm": False,         # v1.2: ปิด (ทำให้พื้นทึบจาง)
    "local_norm_win_h": 3.0,
    "local_norm_min_range": 30,
    "hysteresis": True,               # หมึกจางที่ "ต่อกับหมึกเข้ม" นับเป็นหมึก (เส้นบาง)
    "hyst_weak": 0.85,
    "min_blob_frac": 0.00001,
    # ---- 3) align
    "min_inliers": 15,                # v1.2: 25 -> 15 (ภาพสกรีนเขียว/ปากกา จุดอ้างอิงน้อยแต่ยังตรง)
    "min_inliers_force": 10,          # เมื่อติ๊ก "ตรวจต่อแม้ภาพเบลอ"
    "subpixel": True,
    "global_ecc": True,
    "block_refine": True,
    "block_max_shift_frac": 0.012,
    # ---- 4) ROI
    "roi_auto": True,
    "drop_dashed_frame": True,
    "frame_removal": "band",
    "frame_band_px": 4,
    "roi_margin_frac": 0.02,
    "skip_date_code": True,           # v1.2: ไม่ตรวจรหัสวันที่ (1 2 4 8)
    # ---- 5) QR
    "skip_qr": True,
    "qr_margin_frac": 0.02,
    # ---- 6) compare
    "compare": "dilate",
    "tol_px": 2,
    "local_shift": True,
    "local_shift_frac": 0.20,
    "cover_min": 0.70,
    "missing_blob_letter_frac": 0.30,
    "shape_ncc_min": 0.50,
    "min_missing_area_frac": 0.00006,
    "extra_area_frac": 0.00012,
    "check_extra": True,
    # ---- 7) debug / อื่น ๆ
    "debug_save": True,
    "multi_frames": 5,
    "frame_mode": "best",
    "ocr": False,
}


# ===================================================================== config
def load_config():
    cfg = dict(DEFAULT)
    try:
        with open(CONFIG_FILE, encoding="utf-8") as f:
            user = json.load(f)
        if str(user.get("_version", "")) != DEFAULT["_version"]:
            # config เก่า (v1/v1.1): ใช้ค่าใหม่ของ v1.2 สำหรับค่าที่เปลี่ยนความหมาย, เก็บค่าที่ผู้ใช้ปรับไว้อื่น ๆ
            for k in ("bg_method", "denoise", "denoise_strength", "test_local_norm", "min_inliers", "_version", "_note"):
                user.pop(k, None)
            cfg.update(user)
            save_config(cfg)
        else:
            cfg.update(user)
    except Exception:
        save_config(cfg)
    for k, v in DEFAULT.items():
        cfg.setdefault(k, v)
    cfg["unsharp_amount"] = float(min(1.0, max(0.0, cfg["unsharp_amount"])))
    cfg["unsharp_radius"] = float(min(2.0, max(0.5, cfg["unsharp_radius"])))
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        log_exc("sharp_check.py:save_config")


# ===================================================================== utils
def lap_var(gray, mask=None):
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    return float(lap[mask > 0].var()) if mask is not None and mask.any() else float(lap.var())


def _resize_long(img, long_side):
    h, w = img.shape[:2]
    s = long_side / float(max(h, w))
    if abs(s - 1) < 1e-3:
        return img, 1.0
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), s


def _channels(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    b, g, r = cv2.split(bgr)
    return {"L": lab[:, :, 0], "R": r, "G": g, "B": b}


def glare_mask(bgr, cfg):
    """แสงสะท้อน = สว่างจ้า + สีจาง + เป็นก้อนใหญ่กว่าเส้นตัวอักษร"""
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    sat = hsv[:, :, 1]
    v_ref = float(np.percentile(v, 75))
    cand = ((v >= max(v_ref + cfg["glare_rel"], 200)) & (sat <= cfg["glare_s_max"])) | \
           ((v >= cfg["glare_v_min"]) & (sat <= 70))
    m = cand.astype(np.uint8) * 255
    k = max(9, int(cfg["glare_blob_frac"] * max(H, W)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if not m.any():
        return m
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] >= cfg["glare_min_frac"] * m.size
    m = np.where(keep[lab], 255, 0).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) if m.any() else m


def pen_mask(bgr, cfg):
    """v1.2: รอยปากกาน้ำเงิน/ม่วง (สีจัด) -> 255  (หมึกพิมพ์ดำ/เทา และพื้นเขียว ไม่ถูกนับ)"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    m = ((h >= cfg["pen_hue_min"]) & (h <= cfg["pen_hue_max"]) &
         (s >= cfg["pen_s_min"]) & (v >= cfg["pen_v_min"])).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    d = int(cfg["pen_dilate_px"])
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))) if m.any() else m


def screen_patch(bgr, cfg):
    """แผ่นสกรีนสี (เช่น เขียว) -> mask ด้านในแผ่น / None ถ้าไม่ใช่ภาพสกรีนสี"""
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    col = ((hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 40) & ((hue < cfg["pen_hue_min"]) | (hue > cfg["pen_hue_max"])))
    col = col.astype(np.uint8) * 255
    if col.mean() / 255 < 0.15:
        return None
    k = max(9, int(0.03 * max(H, W)) | 1)
    col = cv2.morphologyEx(col, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(col, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    ys, xs = np.nonzero(lab == i)
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    e = max(3, int(cfg["patch_erode_frac"] * max(H, W)))
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))


# ===================================================================== 1) preprocess
def _bg_morph(c, k, dark_text):
    """พื้นหลังด้วย morphology บนภาพย่อ 1/4 (เร็ว) : ตัวเข้ม -> closing / ตัวสว่าง -> opening"""
    H, W = c.shape
    small = cv2.resize(c, (max(8, W // 4), max(8, H // 4)), interpolation=cv2.INTER_AREA)
    ks = max(3, (k // 4) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE if dark_text else cv2.MORPH_OPEN, se)
    bg = cv2.GaussianBlur(bg, (0, 0), ks / 4.0)
    return cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR)


def preprocess(bgr, cfg, sharpen=True, exclude=None):
    """คืน (ภาพเทา: หมึก=ดำ พื้น=ขาว, ข้อมูล)  exclude = mask ที่ไม่ใช้คำนวณ (แสงสะท้อน/ปากกา)"""
    H, W = bgr.shape[:2]
    big = max(H, W)
    use = None if exclude is None or not exclude.any() else (exclude == 0)
    chans = _channels(bgr)
    order = list(chans) if cfg["channel"] == "auto" else [cfg["channel"]]
    best = None
    for name in order:
        c = chans[name].astype(np.float32) / 255.0
        c = np.power(np.clip(c, 1e-4, 1), cfg["gamma"])
        if cfg["bg_method"] == "morph":
            k = max(31, int(cfg["bg_kernel_frac"] * big))
            cands = (("dark", _bg_morph(c, k, True) - c), ("light", c - _bg_morph(c, k, False)))
        else:
            sig = max(5.0, cfg["bg_sigma_frac"] * big)
            small = cv2.resize(c, (max(8, W // 4), max(8, H // 4)), interpolation=cv2.INTER_AREA)
            bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), sig / 4), (W, H), interpolation=cv2.INTER_LINEAR)
            cands = (("dark", bg - c), ("light", c - bg))
        for pol, d in cands:
            dv = d if use is None else d[use]
            hi = float(np.percentile(dv, 99.5))
            score = hi / (float(np.std(dv)) + 1e-6)
            if best is None or score > best[0]:
                best = (score, name, pol, d)
    _, name, pol, ink = best
    ink = np.clip(ink, 0, None)
    if use is not None:
        ink = ink.copy()
        ink[~use] = 0
    top = max(float(np.percentile(ink if use is None else ink[use], 99.7)), 1e-3)
    g = (255 * (1 - np.clip(ink / top, 0, 1))).astype(np.uint8)
    g = cv2.createCLAHE(cfg["clahe_clip"], (cfg["clahe_grid"],) * 2).apply(g)
    if cfg["denoise"] == "bilateral" and cfg["denoise_strength"] > 0:
        g = cv2.bilateralFilter(g, 5, cfg["denoise_strength"] * 6, 3)
    elif cfg["denoise"] == "gaussian":
        g = cv2.GaussianBlur(g, (3, 3), 0.6)
    before = g.copy()
    if sharpen and cfg["unsharp_amount"] > 0:
        f = g.astype(np.float32)
        bl = cv2.GaussianBlur(f, (0, 0), cfg["unsharp_radius"])
        g = np.clip(f + cfg["unsharp_amount"] * (f - bl), 0, 255).astype(np.uint8)
    return g, dict(channel=name, light_text=(pol == "light"), before_sharpen=before)


# ===================================================================== 2) threshold
def _keep_blobs(m, cfg):
    H, W = m.shape
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] >= max(6, cfg["min_blob_frac"] * H * W)
    return np.where(keep[lab], 255, 0).astype(np.uint8)


def fill_dark_holes(m, gray):
    """v1.2: เติมรูภายในชิ้นหมึกที่ "เข้มเหมือนหมึก" (โลโก้ทึบที่ Sauvola ทำกลวง) — รูสว่าง (O, 0, 6) ไม่เติม"""
    inv = cv2.bitwise_not(m)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 4)
    if n <= 2:
        return m
    H, W = m.shape
    ink = gray[m > 0]
    if ink.size < 20:
        return m
    paper = float(np.percentile(gray[m == 0], 50))
    inkv = float(np.percentile(ink, 50))
    thr = inkv + 0.5 * (paper - inkv)
    out = m.copy()
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:      # พื้นหลังด้านนอก
            continue
        if float(gray[lab == i].mean()) < thr:
            out[lab == i] = 255
    return out


def binarize(gray, cfg):
    H, W = gray.shape
    win = max(15, int(cfg["sauvola_window_frac"] * max(H, W)) | 1)
    if cfg["threshold"] == "adaptive":
        m = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, win, 12)
    else:
        f = gray.astype(np.float32)
        mean = cv2.boxFilter(f, -1, (win, win))
        sq = cv2.boxFilter(f * f, -1, (win, win))
        std = np.sqrt(np.maximum(sq - mean * mean, 0))
        T = mean * (1 + cfg["sauvola_k"] * (std / 128.0 - 1))
        m = ((f < T) & (f < 200)).astype(np.uint8) * 255
    m = _keep_blobs(m, cfg)
    if cfg.get("fill_solid"):
        m = fill_dark_holes(m, gray)
    return m


def local_normalize(gray, txt_h, cfg):
    k = max(15, int(cfg["local_norm_win_h"] * txt_h) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    lo = cv2.blur(cv2.erode(gray, se).astype(np.float32), (k, k))
    hi = cv2.blur(cv2.dilate(gray, se).astype(np.float32), (k, k))
    rng = hi - lo
    out = np.clip((gray.astype(np.float32) - lo) / np.maximum(rng, 1.0), 0, 1) * 255
    out[rng < cfg["local_norm_min_range"]] = gray[rng < cfg["local_norm_min_range"]]
    return out.astype(np.uint8)


def binarize_matched(test_gray, mink, check, cfg):
    """ตัดหมึก Test ให้ปริมาณใกล้ Master + hysteresis (หมึกจางต้องต่อกับหมึกเข้ม)"""
    reg = check > 0
    if reg.sum() < 100:
        return binarize(test_gray, cfg)
    if cfg.get("test_local_norm"):
        hs = cv2.connectedComponentsWithStats(mink, 8)[2][1:, 3]
        test_gray = local_normalize(test_gray, float(np.median(hs[hs > 3])) if (hs > 3).any() else 20.0, cfg)
    frac = float((mink[reg] > 0).mean())
    vals = test_gray[reg]
    thr = float(np.percentile(vals, min(60.0, max(0.5, 100 * frac))))
    m = ((test_gray <= thr) & reg).astype(np.uint8) * 255
    if cfg.get("hysteresis"):
        otsu, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        weak_t = thr + cfg["hyst_weak"] * max(0.0, float(otsu) - thr)
        weak = ((test_gray <= weak_t) & reg).astype(np.uint8)
        nw, lw = cv2.connectedComponents(weak, 8)
        keep = np.zeros(nw, bool)
        keep[np.unique(lw[(m > 0) & (weak > 0)])] = True
        keep[0] = False
        m = np.where(keep[lw], 255, 0).astype(np.uint8)
    return _keep_blobs(m, cfg)


# ===================================================================== 4) ROI / 5) QR / รหัสวันที่
def find_qr(gray, binm, cfg):
    boxes = []
    try:
        ok, pts = cv2.QRCodeDetector().detect(gray)
        if ok and pts is not None:
            p = pts.reshape(-1, 2)
            boxes.append((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
    except Exception:
        log_exc("sharp_check.py:find_qr")
    if not boxes:
        cnts, hier = cv2.findContours(binm, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        if hier is not None:
            hier = hier[0]
            for i, c in enumerate(cnts):
                x, y, w, h = cv2.boundingRect(c)
                if w < 8 or h < 8 or not (0.75 < w / h < 1.33):
                    continue
                k, depth = hier[i][2], 0
                while k != -1 and depth < 3:
                    depth += 1
                    k = hier[k][2]
                if depth >= 2 and cv2.contourArea(c) > 0.8 * w * h:
                    ap = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
                    if len(ap) == 4:
                        cands.append((x, y, w, h))
        if len(cands) >= 3:
            cands.sort(key=lambda b: -b[2] * b[3])
            ref = cands[0][2]
            same = [b for b in cands if 0.6 < b[2] / ref < 1.6]
            pick = None
            for a_ in same:
                near = [b for b in same if abs(b[0] - a_[0]) < 8 * ref and abs(b[1] - a_[1]) < 8 * ref]
                if len(near) >= 3:
                    pick = near[:3]
                    break
            if pick:
                xs = [b[0] for b in pick] + [b[0] + b[2] for b in pick]
                ys = [b[1] for b in pick] + [b[1] + b[3] for b in pick]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
    H, W = binm.shape
    m = int(cfg["qr_margin_frac"] * max(H, W))
    return [(max(0, int(a) - m), max(0, int(b) - m), min(W, int(c) + m), min(H, int(d) + m)) for a, b, c, d in boxes]


def find_date_code(mink):
    """
    v1.2: รหัสวันที่ (เช่น 1 2 4 8 สองแถว) = แถวล่าง ๆ ที่มีตัวเลขเดี่ยว 3-6 ตัว เว้นระยะห่าง ๆ
    และอย่างน้อย 2 แถวมีตำแหน่ง x ตรงกัน -> คืนกรอบ (x0,y0,x1,y1) หรือ None
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(mink, 8)
    if n < 6:
        return None
    hs = st[1:, 3]
    txt_h = float(np.median(hs[hs > 3])) if (hs > 3).any() else 10.0
    comps = [s for s in st[1:] if 0.6 * txt_h <= s[3] <= 1.6 * txt_h and s[2] <= 1.3 * txt_h]
    comps.sort(key=lambda s: s[1] + s[3] / 2)
    rows, cur = [], []
    for s in comps:
        if cur and abs((s[1] + s[3] / 2) - (cur[-1][1] + cur[-1][3] / 2)) > 0.5 * txt_h:
            rows.append(cur)
            cur = []
        cur.append(s)
    if cur:
        rows.append(cur)

    def spaced(r):
        r = sorted(r, key=lambda s: s[0])
        if not 3 <= len(r) <= 6:
            return None
        gaps = [r[i + 1][0] - (r[i][0] + r[i][2]) for i in range(len(r) - 1)]
        if min(gaps) < 1.0 * txt_h:
            return None
        return [s[0] + s[2] / 2 for s in r]

    cand = []
    for r in rows:
        xs = spaced(r)
        if xs:
            cand.append((r, xs))
    for i in range(len(cand) - 1):
        (r1, x1), (r2, x2) = cand[i], cand[i + 1]
        y1 = np.mean([s[1] for s in r1])
        y2 = np.mean([s[1] for s in r2])
        if abs(y2 - y1) > 2.5 * txt_h:
            continue
        match = sum(1 for a in x1 if min(abs(a - b) for b in x2) < 0.6 * txt_h)
        if match >= 2:
            allc = r1 + r2
            x0 = min(s[0] for s in allc) - txt_h
            y0 = min(s[1] for s in allc) - 0.4 * txt_h
            xe = max(s[0] + s[2] for s in allc) + txt_h
            ye = max(s[1] + s[3] for s in allc) + 0.4 * txt_h
            # แถวรหัสวันที่ต้องเป็นแถวล่างสุดของมาร์ค
            if ye >= max(s[1] + s[3] for s in st[1:] if s[4] > 10) - 0.5 * txt_h:
                return int(x0), int(y0), int(xe), int(ye)
    return None


def _dashed_lines(st, txt_h):
    thin_t = max(3, 0.35 * txt_h)
    hs = [s for s in st[1:] if s[3] <= thin_t and s[2] >= 2.5 * s[3]]
    vs = [s for s in st[1:] if s[2] <= thin_t and s[3] >= 2.5 * s[2]]
    lines = []
    for kind, arr, key in (("h", hs, lambda s: s[1] + s[3] / 2), ("v", vs, lambda s: s[0] + s[2] / 2)):
        arr = sorted(arr, key=key)
        grp = []
        for s in arr + [None]:
            if s is not None and (not grp or abs(key(s) - key(grp[-1])) <= 0.3 * txt_h):
                grp.append(s)
                continue
            if len(grp) >= 4:
                c = float(np.median([key(g) for g in grp]))
                t = float(np.median([g[3] if kind == "h" else g[2] for g in grp]))
                if kind == "h":
                    lines.append(("h", c, min(g[0] for g in grp), max(g[0] + g[2] for g in grp), t))
                else:
                    lines.append(("v", c, min(g[1] for g in grp), max(g[1] + g[3] for g in grp), t))
            grp = [s] if s is not None else []
    return lines


def mark_roi(mbin, cfg):
    H, W = mbin.shape
    band = np.zeros((H, W), np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mbin, 8)
    if n <= 1:
        return np.full((H, W), 255, np.uint8), mbin, band
    hs = st[1:, 3]
    txt_h = float(np.median(hs[hs > 3])) if (hs > 3).any() else 10.0
    keep = mbin.copy()
    lines = _dashed_lines(st, txt_h) if cfg["drop_dashed_frame"] else []
    if lines and cfg["frame_removal"] == "band":
        for kind, c, a0, a1, t in lines:
            hw = int(round(t / 2 + cfg["frame_band_px"]))
            ext = int(txt_h)
            if kind == "h":
                cv2.rectangle(band, (int(a0) - ext, int(c) - hw), (int(a1) + ext, int(c) + hw), 255, -1)
            else:
                cv2.rectangle(band, (int(c) - hw, int(a0) - ext), (int(c) + hw, int(a1) + ext), 255, -1)
        keep[band > 0] = 0
        band = cv2.dilate(band, np.ones((5, 5), np.uint8))
    elif lines:
        tol = max(4, 0.35 * txt_h)
        for kind, c, a0, a1, t in lines:
            for i in range(1, n):
                x, y, w, h, area = st[i]
                if max(w, h) > 2.5 * txt_h:
                    continue
                if kind == "h" and y - tol <= c <= y + h + tol and x + w >= a0 - txt_h and x <= a1 + txt_h:
                    keep[lab == i] = 0
                if kind == "v" and x - tol <= c <= x + w + tol and y + h >= a0 - txt_h and y <= a1 + txt_h:
                    keep[lab == i] = 0
    ys, xs = np.nonzero(keep)
    roi = np.zeros((H, W), np.uint8)
    if len(xs):
        mg = int(cfg["roi_margin_frac"] * max(H, W))
        hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
        cv2.fillConvexPoly(roi, hull, 255)
        roi = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mg + 1,) * 2))
    return roi, keep, band


# ===================================================================== 3) align
def _detector():
    try:
        return cv2.SIFT_create(nfeatures=6000), cv2.NORM_L2
    except Exception:
        return cv2.ORB_create(6000), cv2.NORM_HAMMING


def _match(a, b, det, norm, subpix):
    ka, da = det.detectAndCompute(a, None)
    kb, db = det.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0
    good = [p[0] for p in cv2.BFMatcher(norm).knnMatch(da, db, k=2)
            if len(p) == 2 and p[0].distance < 0.78 * p[1].distance]
    if len(good) < 10:
        return None, len(good)
    pa = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pb = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    if subpix:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        try:
            pa = cv2.cornerSubPix(a, pa.copy(), (4, 4), (-1, -1), crit)
            pb = cv2.cornerSubPix(b, pb.copy(), (4, 4), (-1, -1), crit)
        except cv2.error:
            pass
    H, inl = cv2.findHomography(pb, pa, cv2.RANSAC, 3.0)
    if H is None or inl is None:
        return None, 0
    return H, int(inl.sum())


def _ecc(ref, mov, warp, mode, iters=60):
    a = cv2.GaussianBlur(ref, (0, 0), 1.5).astype(np.float32) / 255
    b = cv2.GaussianBlur(mov, (0, 0), 1.5).astype(np.float32) / 255
    try:
        _, w = cv2.findTransformECC(a, b, warp.astype(np.float32), mode,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5), None, 3)
        return w
    except cv2.error:
        return None


def _text_bands(mink):
    H = mink.shape[0]
    prof = (mink > 0).sum(axis=1)
    on = prof > max(2, 0.01 * prof.max())
    bands, s = [], None
    for y in range(H):
        if on[y] and s is None:
            s = y
        elif not on[y] and s is not None:
            if y - s > 4:
                bands.append((s, y))
            s = None
    if s is not None:
        bands.append((s, H))
    return bands


def align(mpre, tpre, mink, cfg):
    Hm, Wm = mpre.shape
    det, norm = _detector()
    best = None
    for mir in (False, True):
        t = cv2.flip(tpre, 1) if mir else tpre
        Hh, n = _match(mpre, t, det, norm, cfg["subpixel"])
        if Hh is not None and (best is None or n > best[2]):
            best = (mir, Hh, n)
    if best is None or best[2] < 8:
        return None, None, dict(ok=False, inliers=0 if best is None else best[2])
    mir, Hh, n = best
    if mir:
        F = np.array([[-1, 0, tpre.shape[1] - 1], [0, 1, 0], [0, 0, 1]], np.float64)
        Hh = Hh @ F
    Htot = Hh.copy()
    warped = cv2.warpPerspective(tpre, Hh, (Wm, Hm), flags=cv2.INTER_CUBIC, borderValue=255)
    valid = cv2.warpPerspective(np.full(tpre.shape, 255, np.uint8), Hh, (Wm, Hm), flags=cv2.INTER_NEAREST)
    method = "SIFT+subpix" if cfg["subpixel"] else "SIFT"
    if cfg["global_ecc"]:
        S = np.diag([0.5, 0.5, 1.0]).astype(np.float32)
        w = _ecc(cv2.resize(mpre, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                 cv2.resize(warped, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                 np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY)
        if w is not None:
            w = np.linalg.inv(S) @ w @ S
        if w is not None and np.abs(w - np.eye(3)).max() < 0.08:
            warped = cv2.warpPerspective(warped, w, (Wm, Hm), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=255)
            valid = cv2.warpPerspective(valid, w, (Wm, Hm), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            Htot = np.linalg.inv(w) @ Htot
            method += "+ECC"
    shifts, remap = [], None
    if cfg["block_refine"]:
        lim = cfg["block_max_shift_frac"] * max(Hm, Wm)
        dy_map = np.zeros(Hm, np.float32)
        dx_map = np.zeros(Hm, np.float32)
        wt = np.zeros(Hm, np.float32)
        for (y0, y1) in _text_bands(mink):
            pad = max(4, (y1 - y0) // 2)
            a0, a1 = max(0, y0 - pad), min(Hm, y1 + pad)
            ref, mov = mpre[a0:a1], warped[a0:a1]
            w = _ecc(ref, mov, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION, 40)
            if w is not None:
                dx, dy = float(w[0, 2]), float(w[1, 2])
            else:
                (dx, dy), _ = cv2.phaseCorrelate(np.float32(ref), np.float32(mov))
            if abs(dx) <= lim and abs(dy) <= lim:
                dx_map[a0:a1] += dx
                dy_map[a0:a1] += dy
                wt[a0:a1] += 1
                shifts.append((y0, y1, round(dx, 2), round(dy, 2)))
        if shifts:
            ok = wt > 0
            dx_map[ok] /= wt[ok]
            dy_map[ok] /= wt[ok]
            idx = np.arange(Hm)
            if (~ok).any():
                dx_map[~ok] = np.interp(idx[~ok], idx[ok], dx_map[ok])
                dy_map[~ok] = np.interp(idx[~ok], idx[ok], dy_map[ok])
            if Hm > 8:
                dx_map = cv2.GaussianBlur(dx_map.reshape(-1, 1), (1, 0), 4).ravel()
                dy_map = cv2.GaussianBlur(dy_map.reshape(-1, 1), (1, 0), 4).ravel()
            gx, gy = np.meshgrid(np.arange(Wm, dtype=np.float32), np.arange(Hm, dtype=np.float32))
            remap = (gx + dx_map[:, None], gy + dy_map[:, None])
            warped = cv2.remap(warped, remap[0], remap[1], cv2.INTER_CUBIC, borderValue=255)
            valid = cv2.remap(valid, remap[0], remap[1], cv2.INTER_NEAREST, borderValue=0)
            method += f"+block({len(shifts)})"
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
    return warped, valid, dict(ok=True, inliers=n, mirrored=mir, method=method, block_shifts=shifts,
                               H=Hh, Htot=Htot, remap=remap)


def warp_like(img, ainfo, shape, interp=cv2.INTER_LINEAR, border=0):
    Hm, Wm = shape
    out = cv2.warpPerspective(img, ainfo["Htot"], (Wm, Hm), flags=interp, borderValue=border)
    if ainfo.get("remap") is not None:
        out = cv2.remap(out, ainfo["remap"][0], ainfo["remap"][1], interp, borderValue=border)
    return out


# ===================================================================== 6) compare
def _best_shift(mz, tz, s):
    if s <= 0:
        return 0, 0
    pad = cv2.copyMakeBorder(tz, s, s, s, s, cv2.BORDER_CONSTANT, value=0).astype(np.float32)
    res = cv2.matchTemplate(pad, mz.astype(np.float32), cv2.TM_CCORR)
    yy, xx = np.mgrid[-s:s + 1, -s:s + 1]
    res = res - 1e-3 * (np.abs(xx) + np.abs(yy)) * res.max()
    iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
    return int(ix - s), int(iy - s)


def compare(mink, tink, check_mask, cfg):
    H, W = mink.shape
    tol = int(cfg["tol_px"])
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1,) * 2)
    hs0 = cv2.connectedComponentsWithStats(mink, 8)[2][1:, 3]
    med0 = float(np.median(hs0[hs0 > 3])) if (hs0 > 3).any() else 10.0
    s_ex = max(2, int(round(cfg["local_shift_frac"] * med0))) if cfg.get("local_shift") else 0
    te = tol + s_ex
    if cfg["compare"] == "distance":
        dt_m = cv2.distanceTransform(255 - mink, cv2.DIST_L2, 3)
        extra = ((tink > 0) & (dt_m > te)).astype(np.uint8) * 255
    else:
        ke = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * te + 1,) * 2)
        extra = cv2.bitwise_and(tink, cv2.bitwise_not(cv2.dilate(mink, ke)))
    e_in = max(4, int(0.4 * med0))
    extra = cv2.bitwise_and(extra, cv2.erode(check_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e_in + 1,) * 2)))
    extra = cv2.morphologyEx(extra, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    miss_all = np.zeros((H, W), np.uint8)

    mchk = cv2.bitwise_and(mink, check_mask)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mchk, 8)
    areas = st[1:, 4]
    letter = float(np.median(areas[areas >= 10])) if (areas >= 10).any() else 100.0
    hs_ = st[1:, 3][areas >= 10]
    med_h = float(np.median(hs_)) if len(hs_) else 10.0
    min_area = max(8, cfg["min_missing_area_frac"] * H * W)
    big_blob = max(min_area, cfg["missing_blob_letter_frac"] * letter)
    s = max(2, int(round(cfg["local_shift_frac"] * med_h))) if cfg.get("local_shift") else 0
    rows = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 10:
            continue
        p = 2 * tol + 3 + s
        X0, Y0, X1, Y1 = max(0, x - p), max(0, y - p), min(W, x + w + p), min(H, y + h + p)
        mz = (lab[Y0:Y1, X0:X1] == i).astype(np.uint8)
        tz_raw = (tink[Y0:Y1, X0:X1] > 0).astype(np.uint8)
        dx, dy = _best_shift(mz, tz_raw, s) if s else (0, 0)
        if dx or dy:
            Mt = np.float32([[1, 0, -dx], [0, 1, -dy]])
            tz_raw = cv2.warpAffine(tz_raw, Mt, (tz_raw.shape[1], tz_raw.shape[0]), flags=cv2.INTER_NEAREST)
        tzd = cv2.dilate(tz_raw, k)
        chk = check_mask[Y0:Y1, X0:X1] > 0
        lost_m = (mz > 0) & (tzd == 0) & chk
        lost_m = cv2.morphologyEx(lost_m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        miss_all[Y0:Y1, X0:X1][lost_m] = 255
        lost = int(lost_m.sum())
        cover = 1 - lost / max(a, 1)
        nl, _, sl, _ = cv2.connectedComponentsWithStats(lost_m.astype(np.uint8), 8)
        biggest = int(sl[1:, 4].max()) if nl > 1 else 0
        zone = cv2.dilate(mz, np.ones((2 * (2 * tol + 3) + 1,) * 2, np.uint8))
        tz = ((tz_raw > 0) & (zone > 0)).astype(np.float32)
        a_ = cv2.GaussianBlur(mz.astype(np.float32), (0, 0), 1.5)
        b_ = cv2.GaussianBlur(tz, (0, 0), 1.5)
        a_ -= a_.mean()
        b_ -= b_.mean()
        ncc = float((a_ * b_).sum() / (np.sqrt((a_ * a_).sum() * (b_ * b_).sum()) + 1e-6))
        shape_bad = h >= 0.5 * med_h and ncc < cfg["shape_ncc_min"]
        if (lost >= min_area and cover < cfg["cover_min"]) or biggest >= big_blob or shape_bad:
            status = "MISSING" if cover < 0.25 else "PARTIAL"
            note = f"หาย {1 - cover:.0%} ({lost}px) รูปร่าง {ncc:.2f}"
        else:
            status, note = "OK", f"ครบ {cover:.0%} รูปร่าง {ncc:.2f}"
        rows.append(dict(id=len(rows) + 1, kind="TEXT", status=status, note=note, x=x, y=y, w=w, h=h,
                         area=a, cov=round(cover, 3), vfrac=None, hfrac=None, dx=dx, dy=dy))
    extras = []
    if cfg["check_extra"]:
        ea = max(20, cfg["extra_area_frac"] * H * W)
        n2, _, st2, _ = cv2.connectedComponentsWithStats(extra, 8)
        extras = [dict(x=int(st2[i, 0]), y=int(st2[i, 1]), w=int(st2[i, 2]), h=int(st2[i, 3]), area=int(st2[i, 4]))
                  for i in range(1, n2) if st2[i, 4] >= ea]
    return rows, extras, miss_all, extra


# ===================================================================== หลายเฟรม / OCR
def best_frame(frames, mode="best"):
    frames = [f for f in frames if f is not None]
    if not frames:
        return None, []
    scores = [lap_var(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames]
    i = int(np.argmax(scores))
    if mode != "average" or len(frames) < 2:
        return frames[i], scores
    ref = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
    acc = frames[i].astype(np.float32)
    cnt = 1
    for j, f in enumerate(frames):
        if j == i or scores[j] < 0.6 * scores[i]:
            continue
        w = _ecc(ref, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, 50)
        if w is None:
            continue
        acc += cv2.warpAffine(f, w, (f.shape[1], f.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        cnt += 1
    return (acc / cnt).astype(np.uint8), scores


def ocr_text(gray):
    try:
        import pytesseract
        return " ".join(pytesseract.image_to_string(gray, config="--psm 6").split())
    except Exception:
        return None


def before_after(before, after, zoom=3):
    g = 255 - before
    k = max(40, min(before.shape) // 4)
    s = cv2.boxFilter(g.astype(np.float32), -1, (k, k))
    y, x = np.unravel_index(int(np.argmax(s)), s.shape)
    y0, x0 = max(0, y - k // 2), max(0, x - k // 2)
    a = cv2.resize(before[y0:y0 + k, x0:x0 + k], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    b = cv2.resize(after[y0:y0 + k, x0:x0 + k], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    pa = cv2.copyMakeBorder(a, 30, 0, 0, 8, cv2.BORDER_CONSTANT, value=255)
    pb = cv2.copyMakeBorder(b, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(pa, "BEFORE sharpen", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    cv2.putText(pb, "AFTER sharpen", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    return np.hstack([pa, pb])


# ===================================================================== หลัก
COLOR = {"OK": (0, 170, 0), "PARTIAL": (0, 165, 255), "MISSING": (0, 0, 255), "SKIP": (150, 150, 150)}


def draw(base, rows, extras, skips, show_ok=False, glare=None, labels=None):
    """v1.2: base = ภาพถ่ายจริงที่จัดตำแหน่งแล้ว (สี) -> ภาพผลชัด"""
    R = base.copy() if base.ndim == 3 else cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if glare is not None and glare.any():
        ov = R.copy()
        ov[glare > 0] = (255, 220, 160)
        R = cv2.addWeighted(ov, 0.35, R, 0.65, 0)
    for i, (x0, y0, x1, y1) in enumerate(skips):
        cv2.rectangle(R, (x0, y0), (x1, y1), (160, 160, 160), 2)
        lab = labels[i] if labels and i < len(labels) else "skip"
        cv2.putText(R, lab, (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1, cv2.LINE_AA)
    for r in rows:
        bad = r["status"] != "OK"
        if bad or show_ok:
            x, y = r["x"] + r.get("dx", 0), r["y"] + r.get("dy", 0)
            cv2.rectangle(R, (x - 3, y - 3), (x + r["w"] + 3, y + r["h"] + 3), COLOR[r["status"]], 3 if bad else 1)
    for e in extras:
        cv2.rectangle(R, (e["x"] - 3, e["y"] - 3), (e["x"] + e["w"] + 3, e["y"] + e["h"] + 3), (255, 0, 255), 3)
    return R


def _imw(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)


def inspect(master_bgr, test_bgr, cfg=None, ignore_zones=None, debug_dir=None, force_continue=None):
    cfg = cfg or load_config()
    t0 = time.time()
    notes = []
    cont = cfg["continue_if_blur"] if force_continue is None else bool(force_continue)
    m, sc = _resize_long(master_bgr, cfg["proc_long_side"])
    mpre, minfo = preprocess(m, cfg)

    graw = glare_mask(test_bgr, cfg) if cfg.get("glare_mask") else None
    praw = pen_mask(test_bgr, cfg) if cfg.get("pen_mask") else None
    excl = None
    for mk in (graw, praw):
        if mk is not None and mk.any():
            excl = mk if excl is None else cv2.bitwise_or(excl, mk)
    tpre, tinfo = preprocess(test_bgr, cfg, exclude=excl)
    tpre_soft, _ = preprocess(test_bgr, cfg, sharpen=False, exclude=excl)
    notes.append(f"Master ช่อง {minfo['channel']}{' (ตัวสว่าง)' if minfo['light_text'] else ''} | "
                 f"Test ช่อง {tinfo['channel']}{' (ตัวสว่าง)' if tinfo['light_text'] else ''}")
    mbin = binarize(mpre, cfg)
    roi = np.full(mbin.shape, 255, np.uint8)
    mink, band = mbin, np.zeros(mbin.shape, np.uint8)
    if cfg["roi_auto"]:
        roi, mink, band = mark_roi(mbin, cfg)
        if band.any():
            notes.append("ไม่ตรวจแนวกรอบเส้นประของ Master")
    skips, skip_labels = [], []
    if cfg["skip_qr"]:
        q = find_qr(mpre, mbin, cfg)
        skips += q
        skip_labels += ["QR skip"] * len(q)
        if q:
            notes.append(f"ข้าม QR code {len(q)} จุด")
    if cfg.get("skip_date_code"):
        dc = find_date_code(mink)
        if dc:
            skips.append(dc)
            skip_labels.append("date code skip")
            notes.append("ไม่ตรวจรหัสวันที่ (1 2 4 8)")

    aligned_g, valid, ainfo = align(mpre, tpre, mink, cfg)
    need = cfg["min_inliers_force"] if cont else cfg["min_inliers"]
    if aligned_g is None or ainfo["inliers"] < need:
        return dict(verdict="RETAKE", report=None, overlay=None, aligned=None, debug_dir=None,
                    test=test_bgr, notes=notes + [f"จับคู่ Test กับ Master ไม่ได้ (จุดอ้างอิง {ainfo.get('inliers', 0)}) "
                                                  "— คนละโมเดล / เบลอมาก / มาร์คไม่อยู่ในภาพ"])
    soft = warp_like(tpre_soft, ainfo, mpre.shape, cv2.INTER_LINEAR, 255)
    photo = warp_like(test_bgr, ainfo, mpre.shape, cv2.INTER_CUBIC, (255, 255, 255))   # v1.2: ภาพชัดสำหรับแสดงผล
    notes.append(f"จัดภาพ: {ainfo['method']} จุดอ้างอิง {ainfo['inliers']}{' กลับด้าน' if ainfo['mirrored'] else ''}")

    glare = warp_like(graw, ainfo, mpre.shape, cv2.INTER_NEAREST, 0) if graw is not None and graw.any() else np.zeros(mpre.shape, np.uint8)
    pen = warp_like(praw, ainfo, mpre.shape, cv2.INTER_NEAREST, 0) if praw is not None and praw.any() else np.zeros(mpre.shape, np.uint8)
    if cfg.get("screen_patch"):
        pm = screen_patch(test_bgr, cfg)
        if pm is not None:
            valid = cv2.bitwise_and(valid, warp_like(pm, ainfo, mpre.shape, cv2.INTER_NEAREST, 0))

    area = cv2.bitwise_and(roi, valid)
    lv_t = lap_var(soft, area)
    lv_m = lap_var(cv2.GaussianBlur(mpre, (0, 0), 0.8), roi)
    ratio = lv_t / max(lv_m, 1e-6)
    det = abs(np.linalg.det(ainfo["H"][:2, :2]))
    mark_px = int(mpre.shape[1] / math.sqrt(det)) if det > 1e-9 else 0
    notes.append(f"ความคม Test {lv_t:.0f} ({ratio:.0%} ของ Master) | มาร์คในภาพต้นฉบับกว้าง ~{mark_px}px")
    blurry = cfg["blur_check"] and (lv_t < cfg["blur_lap_min"] or ratio < cfg["blur_ratio_min"])
    if mark_px and mark_px < cfg["min_mark_px"]:
        notes.append(f"⚠ ความละเอียดต่ำ: มาร์คกว้าง {mark_px}px < {cfg['min_mark_px']}px — ขยับกล้องเข้าใกล้")

    check = cv2.bitwise_and(roi, valid)
    check[band > 0] = 0
    for (x0, y0, x1, y1) in skips:
        check[y0:y1, x0:x1] = 0
    for z in ignore_zones or []:
        zx, zy = int(z["x"] * sc), int(z["y"] * sc)
        check[zy:zy + int(z["h"] * sc), zx:zx + int(z["w"] * sc)] = 0
    tot = max(1, int((check > 0).sum()))
    glare_retake = False
    if glare.any():
        g_in = float((cv2.bitwise_and(glare, check) > 0).sum()) / tot
        check[glare > 0] = 0
        if g_in > 0.001:
            notes.append(f"แสงสะท้อน {g_in:.0%} ของพื้นที่มาร์ค — ไม่ตรวจบริเวณนั้น")
        glare_retake = g_in > cfg["glare_retake_frac"]
    if pen.any():
        p_in = float((cv2.bitwise_and(pen, check) > 0).sum()) / tot
        check[pen > 0] = 0
        if p_in > 0.001:
            notes.append(f"รอยปากกา {p_in:.0%} ของพื้นที่มาร์ค — ไม่ตรวจบริเวณนั้น")

    if cfg.get("test_threshold") == "match_master":
        tbin = binarize_matched(aligned_g, mink, check, cfg)
    else:
        tbin = binarize(aligned_g, cfg)
    rows, extras, miss, extra = compare(mink, tbin, check, cfg)
    bad = [r for r in rows if r["status"] != "OK"]
    verdict = "NG" if (bad or extras) else "OK"
    if glare_retake:
        if cont:
            notes.append("⚠ แสงสะท้อนมาก — ตรวจต่อตามที่ติ๊กไว้")
        else:
            verdict = "RETAKE"
            notes.append("⚠ แสงสะท้อนบังมาร์คมากเกินไป ถ่ายใหม่ (เปลี่ยนมุมกล้อง/ไฟ)")
    if blurry:
        if cont:
            notes.append("⚠ ภาพเบลอ — ตรวจต่อตามที่ติ๊กไว้ (ผลอาจคลาดเคลื่อน)")
        elif verdict != "RETAKE":
            verdict = "RETAKE"
            notes.append("⚠ ภาพเบลอ ถ่ายใหม่ (ไม่ตัดสิน NG) — หรือติ๊ก 'ตรวจต่อแม้ภาพเบลอ'")
    if cfg["ocr"]:
        a, b = ocr_text(mpre), ocr_text(aligned_g)
        notes.append("OCR: ไม่มี pytesseract — ข้าม" if a is None else f"OCR Master: {a[:60]} | Test: {b[:60]}")
    overlay = draw(photo, rows, extras, skips, glare=glare, labels=skip_labels)
    report = dict(verdict=verdict, align_method=ainfo["method"], align_inliers=ainfo["inliers"],
                  n_elements=len(rows), n_ok=len(rows) - len(bad),
                  n_missing=sum(r["status"] == "MISSING" for r in rows),
                  n_partial=sum(r["status"] == "PARTIAL" for r in rows),
                  n_skip=len(skips), n_blur=int(bool(blurry)), n_dash=0, n_extra=len(extras),
                  elements=rows, extras=extras, engine=VERSION, notes=notes,
                  secs=round(time.time() - t0, 2))
    dd = None
    if cfg["debug_save"] and debug_dir:
        dd = debug_dir
        os.makedirs(dd, exist_ok=True)
        _imw(os.path.join(dd, "d1_master_pre.png"), mpre)
        _imw(os.path.join(dd, "d2_test_pre_before_sharpen.png"), soft)
        _imw(os.path.join(dd, "d3_test_pre_after_sharpen_aligned.png"), aligned_g)
        _imw(os.path.join(dd, "d4_master_threshold.png"), 255 - mink)
        _imw(os.path.join(dd, "d5_test_threshold.png"), 255 - tbin)
        dm = np.full(mpre.shape + (3,), 255, np.uint8)
        dm[mink > 0] = (200, 200, 200)
        dm[check == 0] = (235, 235, 245)
        dm[band > 0] = (210, 240, 210)
        dm[glare > 0] = (255, 225, 180)
        dm[pen > 0] = (250, 210, 210)
        dm[miss > 0] = (0, 0, 255)
        dm[extra > 0] = (255, 0, 255)
        _imw(os.path.join(dd, "d6_diff_map.png"), dm)
        _imw(os.path.join(dd, "d7_result.png"), overlay)
        _imw(os.path.join(dd, "d8_before_after_sharpen.png"), before_after(tinfo["before_sharpen"], tpre))
        with open(os.path.join(dd, "d0_info.json"), "w", encoding="utf-8") as f:
            json.dump(dict(verdict=verdict, notes=notes, block_shifts=ainfo["block_shifts"], config=cfg),
                      f, indent=2, ensure_ascii=False)
    return dict(verdict=verdict, report=report, overlay=overlay, aligned=photo,
                notes=notes, debug_dir=dd, before=tinfo["before_sharpen"], after=tpre, test=test_bgr)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="sharp_debug")
    ap.add_argument("--force", action="store_true", help="ตรวจต่อแม้ภาพเบลอ")
    a = ap.parse_args()
    rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    r = inspect(rd(a.master), rd(a.test), debug_dir=a.out, force_continue=a.force)
    print("RESULT", r["verdict"])
    for n_ in r["notes"]:
        print("  •", n_)
