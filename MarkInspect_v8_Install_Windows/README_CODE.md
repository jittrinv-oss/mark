# MarkInspect v8 — โครงสร้างโค้ด (สำหรับผู้ดูแลโปรแกรม)

ระบบตรวจมาร์คกระจก AATH: เทียบภาพชิ้นงาน (Test) กับต้นแบบ (Master) แล้วตัดสิน **OK / NG / RETAKE (ถ่ายใหม่)**
Python + OpenCV + NumPy + PyMuPDF, หน้าจอ Tkinter, ใช้ได้บน Windows / Raspberry Pi และผ่านเว็บ (iPad/มือถือ)

คู่มือติดตั้งสำหรับผู้ใช้หน้างานอยู่ที่ `README_INSTALL.txt`

## โฟลเดอร์

```
MarkInspect_v8_Install_Windows/
├─ 1_INSTALL.bat        ติดตั้ง -> C:\MarkInspect (คัดลอก app\*.py, สร้าง .venv, รัน selftest, สร้าง Shortcut)
├─ 2_RUN.bat            เปิดโปรแกรม (ไม่ใส่อะไร / full / plus / kiosk / web)
├─ run_tests.bat        ทดสอบทั้งชุด (ผู้ดูแล) — selftest + unit test
├─ requirements.txt
├─ README_INSTALL.txt   คู่มือผู้ใช้หน้างาน
├─ README_CODE.md       ไฟล์นี้
└─ app/
   ├─ *.py              โปรแกรม (ถูกคัดลอกไป C:\MarkInspect ตอนติดตั้ง)
   ├─ sharp_config.json ค่าตั้งของตัวตรวจ (ติดตั้งให้เฉพาะเครื่องใหม่ — ค่าที่ปรับหน้างานไม่ถูกทับ)
   └─ tests/            unit test (ไม่ถูกคัดลอกไปเครื่องหน้างาน)
```

ข้างนอกชุดติดตั้ง (ในโฟลเดอร์โปรเจกต์): `samples/` (PDF, ภาพถ่าย, `fixtures/` = ผลตรวจจริงที่ test ใช้),
`test_images/` (ภาพจำลองชิ้นงานเสีย), `verification/` (ผลยืนยันรุ่นล่าสุด)

## เปิดโปรแกรมแล้วเกิดอะไรขึ้น

```
2_RUN.bat ──► mark_ui_sharp.py   (หน้าจอหลัก)                 2_RUN.bat web ──► web_sharp.py (เว็บ :8080)
                 │ สืบทอดหน้าจอ 4 ชั้น                                              │ ใช้หน้าเว็บของ web_app.py
                 ▼                                                                  ▼
   mark_ui.App ► mark_ui_plus.AppPlus ► mark_ui_kiosk.KioskApp ► mark_ui_sharp.SharpApp
                                                 │
                                    กด "ตรวจ" ──► SC.inspect()  ═══►  sharp_final.final_inspect()
```

### ตัวตรวจ (engine)

`sharp_final.py` คือ **จุดเริ่มต้นเดียว** ของตัวตรวจ: หน้าจอ/เว็บ `import sharp_final` แล้วเรียก `sharp_check.inspect`
(ซึ่ง sharp_final แทนที่ด้วยของตัวเองตอน import) ลำดับการโหลด:

| ไฟล์ | บทบาท | ใช้ตอนไหน |
|---|---|---|
| `sharp_check.py` | ฐาน: config (`load_config`), ฟังก์ชันพื้นฐาน, `find_qr`, `find_date_code` | เสมอ |
| `sharp_fix.py` | แพตช์: ลบกรอบเส้นสีของ Master, `find_qr` แบบเข้มงวด | เสมอ (จำเป็น — sharp_final ใช้) |
| `sharp_loose.py`, `sharp_guard.py` | ตัวตัดสินรุ่นก่อน final | เฉพาะเมื่อ `"final_on": false` |
| **`sharp_final.py`** | **ตัวตัดสินจริง**: จัดภาพ (SIFT+homography) -> แยกชิ้นตัวอักษร -> ตัดสินทีละชิ้น (เกณฑ์ 4 ส่วน ≥ 80%) | เสมอ |

ขั้นตอนใน `final_inspect` (ดูคอมเมนต์ในโค้ด):
1. ปรับแสง Master/Test (`auto_exposure`), ตัด Master แบบ CAD (`master_prep_on`)
2. จัดภาพ `register()` — ลองหลายแบบจนได้ (แผนที่หมึก, ภาพเทา, กลับสี, ตัวอ่อน/ตัวเข้ม)
3. แยกหมึก Master เป็นชิ้น, ข้าม QR / รหัสวันที่ / IGNORE / ฝุ่น / เส้นกรอบประ
4. จัดภาพผิด (correlation < 0.25) หรือมาร์คไม่อยู่ในภาพครบ -> **RETAKE**
5. ตัดสินทีละชิ้น `_judge()` -> OK / PARTIAL / MISSING / ไม่ชัด
6. มีชิ้นเสีย -> **NG**, มีชิ้นสำคัญที่ไม่ชัด -> **RETAKE**, ไม่งั้น **OK**

**ความปลอดภัย:** ถ้าตัวตรวจ error ผลเป็น RETAKE เสมอ (ไม่ถอยไปใช้ตัวตรวจรุ่นเก่า) และบันทึกลง `logs/markinspect.log`

### ตัวตรวจแบบเดิม (ยังเก็บไว้เป็นทางเลือก)

| ไฟล์ | ใช้ตอนไหน |
|---|---|
| `glyph_check.py`, `mark_match.py` | ปิดติ๊ก "ใช้ตัวตรวจคมชัด" ในหน้าจอ / `web_app.py` แบบเดิม / selftest ส่วนแรก |

### โมดูลเสริม

| ไฟล์ | หน้าที่ |
|---|---|
| `camera.py` | เปิดกล้อง USB ความละเอียดสูงสุด (2K -> 1080p -> 720p) |
| `pdf_master.py` | โหลด Master จาก PDF: หามาร์ค + zoom + หมุน + กลับด้าน |
| `pdf_autofind.py` | หามาร์คใน PDF (Order screen / APP Film) เพื่อใช้เป็น Test |
| `master_prep.py` | ล้าง Master แบบ CAD (เส้นสี, เส้นบอกระยะ, ลูกศร, รหัสวันที่) |
| `prealign.py` | จัดภาพ Test ให้ตรง Master ก่อนตรวจ (โหมด kiosk / เว็บเดิม) — รองรับกล้องเอียง |
| `polarity.py` | มาร์คบนสกรีนสี -> ตัวดำพื้นขาว |
| `qr_inspect.py` | ตรวจ QR ทั้งข้อมูลและรายโมดูล (`qr_detail_on`, ปิดอยู่) |
| `master_groups.py` | รวมชิ้นที่ซ้อนกันเป็นชิ้นเดียว |
| `modern_ui.py`, `quadrant_detail.py` | หน้าตาหน้าจอ / คลิกดูคะแนน 4 ส่วนของแต่ละตัวอักษร |
| `mi_log.py` | `log_exc()` บันทึก error ลง `logs/markinspect.log`, `unique_path()` ชื่อโฟลเดอร์ผลไม่ซ้ำ |
| `selftest_update.py` | ตรวจหลังติดตั้ง (ไลบรารี, ไฟล์, ตัวตรวจเดิม + ตัวตรวจหลัก + prealign) |

## ค่าตั้ง (`sharp_config.json`)

- ค่าเริ่มต้นอยู่ในโค้ดที่เดียว: `sharp_check.DEFAULT` + `sharp_fix.FIX_DEFAULT` + `sharp_loose` + `sharp_final.FINAL_DEFAULT`
  และต้อง **เท่ากับไฟล์ที่ส่งมอบ** (มี test ตรวจ: ลบไฟล์แล้วสร้างใหม่ได้ค่าเดิม)
- ค่าที่สำคัญ: `f_part_area` (ช่อง "NG เมื่อหาย ≥ %"), `quadrant_min_score` (0.80), `skip_date_code` (false = ตรวจรหัสวันที่),
  `material_check` (false = **ไม่ตรวจ**สติกเกอร์/วัตถุสีปิดตัวอักษร — นโยบายหน้างาน 21/12/2026), `final_on` (true)

## ผลตรวจ / log / เว็บ

- ผล: `C:\MarkInspect\results\<โมเดล>\<YYYYMMDD>\<HHMMSS>_<OK|NG|RETAKE>\` (ซ้ำในวินาทีเดียวกัน -> `_2`, `_3`)
- log: `C:\MarkInspect\logs\markinspect.log` (หมุนไฟล์ทุก 1 MB)
- PIN หน้าเว็บ: `web_pin.txt` หรือตัวแปร `MARKINSPECT_PIN` (ว่าง = ไม่ใช้ PIN)

## ทดสอบ

```
run_tests.bat          selftest + unit test ทั้งหมด (~4 นาที, ต้องมี samples\fixtures)
run_tests.bat quick    ไม่ใช้ภาพตัวอย่างจริง
```
หรือในโฟลเดอร์ `app`: `python -m unittest discover -s tests -t .`  /  ไฟล์เดียว: `python -m unittest tests.test_prealign`

- `tests/fixtures.py` หาภาพตัวอย่างจริงจาก `MARKINSPECT_FIXTURES` -> `samples/fixtures` -> `C:\MarkInspect\results`
- เพิ่ม test ที่ใช้ภาพจริง: คัดลอกโฟลเดอร์ผลตรวจไว้ใน `samples/fixtures/` แล้วใช้ `fixtures.find("HHMMSS_NG")`

## แก้โค้ดแล้วส่งเข้าเครื่องหน้างาน

1. แก้ใน `app/` -> `run_tests.bat` ต้องขึ้น `[OK] ผ่านทั้งหมด`
2. Windows: รัน `1_INSTALL.bat` (สำรอง .py เดิมไว้ใน `C:\MarkInspect\backup_<วันเวลา>` ให้เอง)
3. Raspberry Pi: คัดลอก `app/*.py` ไปทับ (รวมไฟล์ใหม่ `mi_log.py`, `polarity.py`)
