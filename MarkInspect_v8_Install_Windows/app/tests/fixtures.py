"""fixtures.py — หาภาพตัวอย่างจริง (ผลตรวจที่บันทึกไว้) สำหรับ unit test

เดิม test อ่านจาก C:/MarkInspect/results ตรง ๆ -> เครื่องที่ไม่มีโฟลเดอร์นั้น test ถูกข้าม (skip) เงียบ ๆ
ตอนนี้ค้นตามลำดับ:
  1) ตัวแปรแวดล้อม MARKINSPECT_FIXTURES
  2) <โปรเจกต์>/samples/fixtures            (ชุดอ้างอิงที่เก็บไว้กับโปรเจกต์ — ใช้เป็นหลัก)
  3) <app>/fixtures                          (ถ้าคัดลอกไปไว้ข้างโปรแกรม)
  4) C:/MarkInspect/results                  (ผลตรวจจริงบนเครื่องหน้างาน)

ตั้ง MARKINSPECT_REQUIRE_FIXTURES=1 (run_tests.bat ตั้งให้) -> ถ้าไม่พบ fixture จะ "ล้ม" แทน "ข้าม"
"""
import json
import os
from pathlib import Path

APP = Path(__file__).resolve().parent.parent      # โฟลเดอร์ app (ไฟล์นี้อยู่ใน app/tests)
LOCAL_MASTER = "_fixture_master"   # สำเนาไฟล์ Master ที่ report.json อ้างถึง (เก็บในโฟลเดอร์ fixture เอง)
LOCAL_TEST = "_fixture_test"


def roots():
    out = []
    env = os.environ.get("MARKINSPECT_FIXTURES", "").strip()
    if env:
        out.append(Path(env))
    out += [APP.parent.parent / "samples" / "fixtures", APP / "fixtures", Path("C:/MarkInspect/results")]
    return [r for r in out if r.is_dir()]


def find(pattern):
    """เหมือน Path(root).rglob(pattern) แต่ค้นทุก root ตามลำดับ และคืนผลของ root แรกที่เจอ"""
    for r in roots():
        hits = list(r.rglob(pattern))      # ลำดับเดียวกับโค้ด test เดิม (matches[0])
        if hits:
            return hits
    if os.environ.get("MARKINSPECT_REQUIRE_FIXTURES") == "1":
        raise FileNotFoundError(f"ไม่พบ fixture '{pattern}' ใน {[str(r) for r in roots()]}")
    return []


def _local(folder, stem, original):
    ext = Path(str(original)).suffix or ".png"
    p = folder / (stem + ext)
    return p if p.exists() else None


def load_report(path):
    """อ่าน report.json ของ fixture — master_file / test_file ชี้ไปสำเนาในโฟลเดอร์ fixture ถ้ามี"""
    path = Path(path)
    if path.is_dir():
        path = path / "report.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    folder = path.parent
    for key, stem in (("master_file", LOCAL_MASTER), ("test_file", LOCAL_TEST)):
        if saved.get(key):
            local = _local(folder, stem, saved[key])
            if local is not None:
                saved[key] = str(local)
    return saved
