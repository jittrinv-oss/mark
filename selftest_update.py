#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selftest_update.py — ตรวจว่าอัปเดต v8 ติดตั้งครบและทำงานได้ (ไม่ต้องใช้กล้อง/หน้าจอ)
รัน:  python selftest_update.py
ผลที่ต้องได้: ทุกบรรทัดขึ้น [ผ่าน] และบรรทัดสุดท้าย "ทั้งหมดผ่าน"
"""
import os
import sys
import traceback

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
os.chdir(BASE)

ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'ผ่าน' if cond else 'ไม่ผ่าน'}] {name}" + (f"  — {detail}" if detail else ""))


# 1) ไลบรารี
try:
    import numpy as np
    import cv2
    check("OpenCV", True, cv2.__version__)
    try:
        cv2.SIFT_create()
        check("SIFT (ใช้จัดภาพกลับด้าน)", True)
    except Exception:
        check("SIFT (ใช้จัดภาพกลับด้าน)", False, "ใช้ ORB แทนได้ แต่แนะนำ pip install -U opencv-python")
except Exception as ex:
    check("OpenCV / numpy", False, str(ex))
    sys.exit(1)
try:
    try:
        import pymupdf  # noqa: F401
    except Exception:
        import fitz  # noqa: F401
    check("PyMuPDF (อ่าน PDF)", True)
except Exception:
    check("PyMuPDF (อ่าน PDF)", False, "pip install pymupdf")

# 2) เวอร์ชันไฟล์
EXPECT = {
    "master_prep.py": "master_prep v1",
    "mark_match.py": "v8",
    "glyph_check.py": "v11",
    "mark_ui.py": "(v8)",
    "mark_ui_plus.py": "plus v8",
    "mark_ui_kiosk.py": "kiosk.py v4",
    "test_polarity.py": "v4",
    "sharp_final.py": "final v1.1",
    "web_app.py": "web_app.py v2",
}
for f, key in EXPECT.items():
    p = os.path.join(BASE, f)
    if not os.path.exists(p):
        check(f"ไฟล์ {f}", False, "ไม่พบไฟล์ในโฟลเดอร์นี้")
        continue
    txt = open(p, encoding="utf-8").read()
    check(f"ไฟล์ {f}", key in txt, "เวอร์ชันใหม่" if key in txt else "ยังเป็นไฟล์เก่า — คัดลอกทับใหม่")


# 3) ทดสอบจำลอง: Master แบบ CAD (กรอบประแดง + เส้นส้ม + Point a) vs Test ถ่ายผ่านกระจก (กลับด้าน + หมุน)
def make_master():
    img = np.full((700, 900, 3), 255, np.uint8)
    lines = ["AGC AUTOMOTIVE", "E6 43R-008574", "DOT-207 M173S AS2", "TIS 2602-2556  11T"]
    for i, s in enumerate(lines):
        cv2.putText(img, s, (250, 200 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3, cv2.LINE_AA)
    for i, s in enumerate(["1   2   4   8", "1   2   4   8"]):
        cv2.putText(img, s, (300, 500 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    x0, y0, x1, y1 = 220, 140, 640, 590
    for x in range(x0, x1, 22):
        cv2.line(img, (x, y0), (min(x + 12, x1), y0), (0, 0, 230), 2)
        cv2.line(img, (x, y1), (min(x + 12, x1), y1), (0, 0, 230), 2)
    for y in range(y0, y1, 22):
        cv2.line(img, (x0, y), (x0, min(y + 12, y1)), (0, 0, 230), 2)
        cv2.line(img, (x1, y), (x1, min(y + 12, y1)), (0, 0, 230), 2)
    cv2.line(img, (0, 330), (900, 260), (0, 140, 255), 2)                 # เส้นส้ม
    cv2.putText(img, "Point a", (690, 110), cv2.FONT_HERSHEY_COMPLEX, 1.4, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.line(img, (700, 120), (560, 190), (0, 0, 0), 2)                   # เส้นชี้
    cv2.arrowedLine(img, (120, 690), (215, 420), (0, 0, 0), 2, tipLength=0.08)
    cv2.putText(img, "5.0", (60, 650), cv2.FONT_HERSHEY_COMPLEX, 1.4, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def make_test(master, erase=None):
    """ภาพกระจกจริง: เฉพาะมาร์ค (ไม่มีเส้นแบบงาน) + รหัสวันที่บางตัว + กลับด้าน + หมุน + เทา"""
    g = np.full((700, 900, 3), (205, 215, 210), np.uint8)
    lines = ["AGC AUTOMOTIVE", "E6 43R-008574", "DOT-207 M173S AS2", "TIS 2602-2556  11T"]
    for i, s in enumerate(lines):
        cv2.putText(g, s, (250, 200 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 60), 3, cv2.LINE_AA)
    cv2.putText(g, "    2   4", (300, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.putText(g, "        4   8", (300, 545), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2, cv2.LINE_AA)
    if erase:
        cv2.rectangle(g, erase[0], erase[1], (205, 215, 210), -1)
    g = cv2.flip(g, 1)
    M = cv2.getRotationMatrix2D((450, 350), 12, 0.9)
    g = cv2.warpAffine(g, M, (900, 700), borderValue=(40, 40, 40))
    return cv2.GaussianBlur(g, (3, 3), 0)


try:
    from master_prep import clean_master
    import glyph_check as gc
    master = make_master()
    mc, info = clean_master(master)
    check("ตัด Master แบบ CAD", info.get("changed") and info.get("frame") is not None, info.get("msg", ""))
    rep, *_ = gc.inspect_glyph(mc, make_test(master), [], None)
    check("ชิ้นงานดี (กลับด้าน+หมุน) -> OK", rep["verdict"] == "OK",
          f"{rep['verdict']} | {rep['align_method']} | หาย {rep['n_missing']} จาง {rep['n_partial']}")
    rep, *_ = gc.inspect_glyph(mc, make_test(master, ((300, 255), (380, 290))), [], None)
    check("ตัวอักษรหาย (43R) -> NG", rep["verdict"] == "NG",
          f"{rep['verdict']} | หาย {rep['n_missing']} จาง {rep['n_partial']}")
    junk = (np.random.RandomState(1).rand(500, 400, 3) * 255).astype(np.uint8)
    rep, *_ = gc.inspect_glyph(mc, junk, [], None)
    check("ภาพไม่ใช่มาร์ค -> ถ่ายใหม่ (RETAKE)", rep["verdict"] == "RETAKE", rep["align_method"])
except Exception as ex:
    traceback.print_exc()
    check("ทดสอบจำลอง", False, str(ex))

print("\n" + ("ทั้งหมดผ่าน ✔  ใช้งานได้" if ok_all else "มีรายการไม่ผ่าน ✘  ดูบรรทัด [ไม่ผ่าน] ด้านบน"))
sys.exit(0 if ok_all else 1)
