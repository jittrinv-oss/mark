"""sharp_final safety: one source of defaults, and engine errors never fall back to the legacy verdict."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import sharp_final as F

SC = F.SC
SHIPPED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sharp_config.json")


class DefaultsTests(unittest.TestCase):
    def test_deleting_config_regenerates_the_shipped_values(self):
        """ลบ sharp_config.json แล้วค่าที่สร้างใหม่ต้องเท่ากับไฟล์ที่ส่งมอบ (ผลตรวจไม่เปลี่ยน)"""
        with open(SHIPPED, encoding="utf-8") as f:
            shipped = json.load(f)
        tmp = tempfile.mkdtemp()
        try:
            with mock.patch.object(SC, "CONFIG_FILE", os.path.join(tmp, "sharp_config.json")):
                regenerated = SC.load_config()
                self.assertTrue(os.path.exists(SC.CONFIG_FILE))
                eff = F._cfg()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        diff = {k: (v, regenerated.get(k)) for k, v in shipped.items()
                if not k.startswith("_") and regenerated.get(k) != v}
        self.assertEqual(diff, {}, "ค่าเริ่มต้นในโค้ด != sharp_config.json ที่ส่งมอบ: (ไฟล์, โค้ด)")
        for k in F.FINAL_DEFAULT:
            self.assertIn(k, eff)

    def test_final_inspect_uses_complete_config(self):
        eff = F._cfg()
        for key in ("skip_date_code", "master_prep_on", "qr_detail_on", "skip_qr", "show_ok_boxes", "final_on"):
            self.assertIn(key, eff)


class ErrorFallbackTests(unittest.TestCase):
    def test_engine_error_is_retake_not_legacy_result(self):
        img = np.full((200, 300, 3), 255, np.uint8)
        legacy = mock.Mock(return_value=dict(verdict="OK"))
        with mock.patch.object(F, "final_inspect", side_effect=RuntimeError("boom")), \
                mock.patch.object(F, "_chain", legacy):
            for cfg in (None, dict(qr_detail_on=False), dict(qr_detail_on=True)):
                with self.subTest(cfg=cfg):
                    r = SC.inspect(img, img, cfg, None, None, True)
                    self.assertEqual(r["verdict"], "RETAKE")
                    self.assertTrue(any("boom" in n for n in r["notes"]))
        legacy.assert_not_called()

    def test_final_off_still_uses_legacy_chain_on_purpose(self):
        img = np.full((200, 300, 3), 255, np.uint8)
        legacy = mock.Mock(return_value=dict(verdict="OK"))
        with mock.patch.object(F, "_chain", legacy):
            r = SC.inspect(img, img, dict(final_on=False), None, None, True)
        self.assertEqual(r["verdict"], "OK")
        legacy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
