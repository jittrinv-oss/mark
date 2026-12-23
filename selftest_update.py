#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selftest_update.py — ตรวจว่าติดตั้ง v8 ครบและทำงานได้ (ไม่ต้องใช้กล้อง)  รัน: python selftest_update.py"""
import os, sys, traceback
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BASE); os.chdir(BASE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'ผ่าน' if cond else 'ไม่ผ่าน'}] {name}" + (f"  — {detail}" if detail else ""))


try:
    import numpy as np, cv2
    check("OpenCV", True, cv2.__version__)
    try:
        cv2.SIFT_create(); check("SIFT (จัดภาพกลับด้าน)", True)
    except Exception:
        check("SIFT (จัดภาพกลับด้าน)", False, "pip install -U opencv-python")
except Exception as ex:
    check("OpenCV / numpy", False, str(ex)); sys.exit(1)
try:
    try:
        import pymupdf  # noqa
    except Exception:
        import fitz  # noqa
    check("PyMuPDF (อ่าน PDF)", True)
except Exception:
    check("PyMuPDF (อ่าน PDF)", False, "pip install pymupdf")
try:
    import tkinter  # noqa
    check("tkinter (หน้าจอโปรแกรม)", True)
except Exception:
    check("tkinter (หน้าจอโปรแกรม)", False, "ติดตั้ง Python ใหม่จาก python.org (ติ๊ก tcl/tk)")

EXPECT = {"qr_inspect.py": "Detailed QR payload", "master_prep.py": "master_prep v1", "mark_match.py": "v8", "glyph_check.py": "v11",
          "mark_ui.py": "(v8)", "mark_ui_plus.py": "plus v8", "mark_ui_kiosk.py": "kiosk.py v4",
          "polarity.py": "v4", "sharp_final.py": "final v1.24", "web_app.py": "web_app.py v2",
          "prealign.py": "prealign.py v4", "mi_log.py": "log_exc"}
for f, key in EXPECT.items():
    p = os.path.join(BASE, f)
    if not os.path.exists(p):
        check(f"ไฟล์ {f}", False, "ไม่พบไฟล์"); continue
    check(f"ไฟล์ {f}", key in open(p, encoding="utf-8").read())

LINES = ["AGC AUTOMOTIVE", "E6 43R-008574", "DOT-207 M173S AS2", "TIS 2602-2556  11T"]


def make_master():
    img = np.full((700, 900, 3), 255, np.uint8)
    for i, s in enumerate(LINES):
        cv2.putText(img, s, (250, 200 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3, cv2.LINE_AA)
    for i in range(2):
        cv2.putText(img, "1   2   4   8", (300, 500 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    x0, y0, x1, y1 = 220, 140, 640, 590
    for x in range(x0, x1, 22):
        cv2.line(img, (x, y0), (min(x + 12, x1), y0), (0, 0, 230), 2)
        cv2.line(img, (x, y1), (min(x + 12, x1), y1), (0, 0, 230), 2)
    for y in range(y0, y1, 22):
        cv2.line(img, (x0, y), (x0, min(y + 12, y1)), (0, 0, 230), 2)
        cv2.line(img, (x1, y), (x1, min(y + 12, y1)), (0, 0, 230), 2)
    cv2.line(img, (0, 330), (900, 260), (0, 140, 255), 2)
    cv2.putText(img, "Point a", (690, 110), cv2.FONT_HERSHEY_COMPLEX, 1.4, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.line(img, (700, 120), (560, 190), (0, 0, 0), 2)
    cv2.arrowedLine(img, (120, 690), (215, 420), (0, 0, 0), 2, tipLength=0.08)
    cv2.putText(img, "5.0", (60, 650), cv2.FONT_HERSHEY_COMPLEX, 1.4, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def make_test(erase=None):
    g = np.full((700, 900, 3), (205, 215, 210), np.uint8)
    for i, s in enumerate(LINES):
        cv2.putText(g, s, (250, 200 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 60), 3, cv2.LINE_AA)
    cv2.putText(g, "    2   4", (300, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.putText(g, "        4   8", (300, 545), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 60), 2, cv2.LINE_AA)
    if erase:
        cv2.rectangle(g, erase[0], erase[1], (205, 215, 210), -1)
    g = cv2.flip(g, 1)
    g = cv2.warpAffine(g, cv2.getRotationMatrix2D((450, 350), 12, 0.9), (900, 700), borderValue=(40, 40, 40))
    return cv2.GaussianBlur(g, (3, 3), 0)


try:
    from master_prep import clean_master
    import glyph_check as gc
    mc, info = clean_master(make_master())
    check("ตัด Master แบบ CAD", info.get("changed") and info.get("frame") is not None, info.get("msg", ""))
    rep, *_ = gc.inspect_glyph(mc, make_test(), [], None)
    check("ชิ้นงานดี (กลับด้าน+หมุน) -> OK", rep["verdict"] == "OK", f"{rep['verdict']} | {rep['align_method']}")
    rep, *_ = gc.inspect_glyph(mc, make_test(((300, 255), (380, 290))), [], None)
    check("ตัวอักษรหาย -> NG", rep["verdict"] == "NG", f"หาย {rep['n_missing']} จาง {rep['n_partial']}")
    junk = (np.random.RandomState(1).rand(500, 400, 3) * 255).astype(np.uint8)
    rep, *_ = gc.inspect_glyph(mc, junk, [], None)
    check("ภาพไม่ใช่มาร์ค -> ถ่ายใหม่", rep["verdict"] == "RETAKE", rep["align_method"])
except Exception as ex:
    traceback.print_exc(); check("ทดสอบจำลอง", False, str(ex))

# ---- ตัวตรวจหลักที่ใช้งานจริง (sharp_final ผ่าน mark_ui_sharp / web_sharp) + จัดภาพล่วงหน้า (kiosk)
try:
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        import sharp_final as F
    from master_prep import clean_master
    mc, _ = clean_master(make_master())
    cfg = dict(F.SC.load_config(), debug_save=False)
    r = F.SC.inspect(mc, make_test(), cfg, None, None, True)
    check("ตัวตรวจหลัก: ชิ้นงานดี -> OK", r["verdict"] == "OK", r["notes"][0] if r.get("notes") else "")
    r = F.SC.inspect(mc, make_test(((300, 255), (380, 290))), cfg, None, None, True)
    check("ตัวตรวจหลัก: ตัวอักษรหาย -> NG", r["verdict"] == "NG", r["notes"][0] if r.get("notes") else "")
    junk = (np.random.RandomState(1).rand(500, 400, 3) * 255).astype(np.uint8)
    r = F.SC.inspect(mc, junk, cfg, None, None, True)
    check("ตัวตรวจหลัก: ภาพไม่ใช่มาร์ค -> ถ่ายใหม่", r["verdict"] == "RETAKE")
    import prealign as P
    pr = P.prealign(mc, make_test(), source="camera")
    check("จัดภาพล่วงหน้า (กลับด้าน+หมุน)", pr["ok"] and pr["mirrored"], f"{pr.get('method')} หมุน {pr.get('angle')}°")
except Exception as ex:
    traceback.print_exc(); check("ตัวตรวจหลัก (sharp_final)", False, str(ex))

print("\n" + ("ทั้งหมดผ่าน ✔  ใช้งานได้" if ok_all else "มีรายการไม่ผ่าน ✘  ดูบรรทัด [ไม่ผ่าน]"))
sys.exit(0 if ok_all else 1)
