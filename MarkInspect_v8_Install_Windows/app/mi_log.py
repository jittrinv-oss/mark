# -*- coding: utf-8 -*-
"""mi_log.py — บันทึก error ที่ถูกจับไว้ (เดิม except: pass เงียบ ๆ) ลง logs/markinspect.log

ใช้:  from mi_log import log_exc
      try: ...
      except Exception:
          log_exc("ชื่อจุดที่พลาด")

ไม่เปลี่ยนการทำงานของโปรแกรม: แค่เขียน traceback ลงไฟล์ (หมุนไฟล์ทุก 1 MB เก็บ 3 ไฟล์)
ถ้าเขียน log ไม่ได้ (โฟลเดอร์อ่านอย่างเดียว ฯลฯ) จะไม่ทำให้โปรแกรมพัง
"""
import logging
import os
import sys
from logging.handlers import RotatingFileHandler

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LOG_FILE = os.path.join(LOG_DIR, "markinspect.log")

_logger = logging.getLogger("markinspect")
if not _logger.handlers:
    _logger.setLevel(logging.INFO)
    _logger.propagate = False
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        _h = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        _logger.addHandler(_h)
    except Exception:  # log เองพังต้องไม่ทำให้โปรแกรมพัง
        _logger.addHandler(logging.NullHandler())


def log_exc(where, level=logging.WARNING):
    """บันทึก exception ที่กำลังจัดการอยู่ พร้อม traceback"""
    try:
        _logger.log(level, "caught exception at %s", where, exc_info=sys.exc_info()[0] is not None)
    except Exception:
        pass


def unique_path(path):
    """ชื่อโฟลเดอร์/ไฟล์ที่ยังไม่มี: path, path_2, path_3, ... (ตรวจ 2 ครั้งในวินาทีเดียวกัน ผลไม่ทับกัน)"""
    out, n = path, 2
    while os.path.exists(out):
        out = f"{path}_{n}"
        n += 1
    return out


def log_info(msg, *args):
    try:
        _logger.info(msg, *args)
    except Exception:
        pass
