"""Regression tests for coloured photo marks. Run from app: python -B -m unittest tests.test_photo_regression"""
import unittest
import cv2
import numpy as np
import sharp_final as F
from tests import fixtures


class PhotoRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = dict(quadrant_check=False, material_check=True, qr_detail_on=False, debug_save=False, skip_date_code=False, skip_qr=False,
                       master_prep_on=False)
        cls.master = np.full((650, 950, 3), (75, 120, 85), np.uint8)
        for i, text in enumerate(("TOYOTA", "AGC AUTOMOTIVE", "E6 43R-002086",
                                  "DOT-207 M173 AS2", "TIS 2602-2556", "TEMPERLITE")):
            cv2.putText(cls.master, text, (100, 100 + i * 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 185, 205), 3, cv2.LINE_AA)

    def inspect(self, test):
        return F.final_inspect(self.master, test, self.cfg)

    def test_saved_bottom_digit_cover_and_normal_photo(self):
        paths = list(fixtures.find("091200_NG"))
        normal_paths = list(fixtures.find("091117_OK"))
        if not paths or not normal_paths:
            self.skipTest("Saved bottom-digit cover pair unavailable")
        def read(folder, name):
            return cv2.imdecode(np.fromfile(str(folder / name), np.uint8), 1)
        master = read(paths[0], "1_master.png")
        for folder, expected in ((normal_paths[0], "OK"), (paths[0], "NG")):
            with self.subTest(folder=folder.name):
                result = F.final_inspect(master, read(folder, "2_test.png"), self.cfg)
                self.assertEqual(result["verdict"], expected, result["notes"])
                bad = [e for e in result["report"]["elements"] if e["status"] in ("MISSING", "PARTIAL")]
                if expected == "NG":
                    self.assertTrue(bad)
                    self.assertTrue(all(900 < e["x"] < 970 and 900 < e["y"] < 955 for e in bad), bad)
                    self.assertTrue(any(e["status"] == "MISSING" for e in bad))
                digits = [e for e in result["report"]["elements"] if 650 < e["x"] < 970 and 850 < e["y"] < 955]
                self.assertGreaterEqual(len(digits), 8)
                self.assertTrue(all(e["status"] == "OK" for e in digits if not (expected == "NG" and e in bad)), digits)

    def test_bottom_digit_erasure_and_covers(self):
        master = self.master.copy()
        cv2.putText(master, "1  2  4  8", (400, 625), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (80, 185, 205), 3, cv2.LINE_AA)
        good = F.final_inspect(master, master.copy(), self.cfg)
        self.assertEqual(good["verdict"], "OK", good["notes"])
        scale = max(master.shape[:2]) / 1400.0
        digits = [e for e in good["report"]["elements"] if e["y"] * scale > 590]
        self.assertEqual(len(digits), 4)
        digit = max(digits, key=lambda e: e["x"])
        x, y = int(digit["x"] * scale) - 5, int(digit["y"] * scale) - 5
        x1 = int((digit["x"] + digit["w"]) * scale) + 5
        y1 = int((digit["y"] + digit["h"]) * scale) + 5
        for colour in ((75, 120, 85), (245, 245, 245), (5, 5, 5)):
            with self.subTest(colour=colour):
                damaged = master.copy()
                damaged[y:y1, x:x1] = colour
                result = F.final_inspect(master, damaged, self.cfg)
                self.assertEqual(result["verdict"], "NG", result["notes"])
                bad = [e for e in result["report"]["elements"] if e["status"] in ("MISSING", "PARTIAL")]
                self.assertTrue(any(abs(e["x"] - digit["x"]) < 5 and abs(e["y"] - digit["y"]) < 5 for e in bad), bad)
                self.assertTrue(all(e["y"] * scale > 590 for e in bad), bad)

    def test_spec_master_qr_does_not_skip_tis_digits(self):
        paths = list(fixtures.find("095721_OK"))
        if not paths:
            self.skipTest("Saved spec Master pair unavailable")
        folder = paths[0]
        report = fixtures.load_report(folder / "report.json")
        def read(path):
            return cv2.imdecode(np.fromfile(str(path), np.uint8), 1)
        master, test = read(report["master_file"]), read(folder / "2_test.png")
        cfg = dict(self.cfg, skip_qr=True)
        result = F.final_inspect(master, test, cfg)
        self.assertEqual(result["verdict"], "OK", result["notes"])
        elements = result["report"]["elements"]
        tis = [e for e in elements if 810 < e["x"] < 1065 and 480 < e["y"] < 530]
        self.assertGreaterEqual(len(tis), 9)
        self.assertTrue(all(e["status"] == "OK" for e in tis), tis)
        qr = [e for e in elements if e["note"].startswith("QR")]
        self.assertTrue(qr)
        self.assertTrue(all(e["y"] >= 530 for e in qr), qr)
        top = [e for e in elements if e["y"] < 190]
        self.assertTrue(all(e["status"] == "OK" for e in top), top)
        digit = min(tis, key=lambda e: abs(e["x"] - 847))
        damaged = result["aligned"].copy()
        x,y,w,h = (digit[k] for k in ("x","y","w","h"))
        colour = np.median(damaged[y+h+4:y+h+12, x:x+w], axis=(0,1))
        damaged[y-3:y+h+3, x-3:x+w+3] = colour
        bad = F.final_inspect(master, damaged, cfg)
        self.assertEqual(bad["verdict"], "NG", bad["notes"])
        defects = [e for e in bad["report"]["elements"] if e["status"] in ("MISSING","PARTIAL")]
        self.assertTrue(any(abs(e["x"]-x)<5 and abs(e["y"]-y)<5 for e in defects), defects)

    def test_saved_small_covers_on_spec_master(self):
        for name in ("101510_OK", "101542_OK"):
            with self.subTest(saved=name):
                paths = list(fixtures.find(name))
                if not paths:
                    self.skipTest("Saved partial-cover sample unavailable")
                folder = paths[0]
                report = fixtures.load_report(folder / "report.json")
                def read(path):
                    return cv2.imdecode(np.fromfile(str(path), np.uint8), 1)
                result = F.final_inspect(read(report["master_file"]), read(folder / "2_test.png"), dict(self.cfg, skip_qr=True))
                self.assertEqual(result["verdict"], "NG", result["notes"])
                bad = [e for e in result["report"]["elements"] if e["status"] in ("PARTIAL", "MISSING")]
                self.assertTrue(any(abs(e["x"]-901)<8 and abs(e["y"]-309)<8 for e in bad), bad)
                if name == "101542_OK":
                    self.assertTrue(any(abs(e["x"]-906)<8 and abs(e["y"]-966)<8 for e in bad), bad)
                self.assertTrue(all((abs(e["x"]-901)<8 and abs(e["y"]-309)<8) or
                                    (abs(e["x"]-906)<8 and abs(e["y"]-966)<8) for e in bad), bad)

    def test_short_internal_stroke_gap(self):
        master = self.master.copy()
        cv2.putText(master, "H", (100, 630), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                    (80, 185, 205), 5, cv2.LINE_AA)
        good = F.final_inspect(master, master.copy(), self.cfg)
        self.assertEqual(good["verdict"], "OK", good["notes"])
        scale = max(master.shape[:2]) / 1400.0
        letter = next(e for e in good["report"]["elements"] if e["y"]*scale > 570 and e["x"]*scale < 160)
        x,y,w,h = [letter[k]*scale for k in ("x","y","w","h")]
        damaged = master.copy()
        damaged[int(y+0.35*h):int(y+0.62*h), int(x+0.70*w):int(x+w+3)] = (75,120,85)
        result = F.final_inspect(master, damaged, self.cfg)
        self.assertEqual(result["verdict"], "NG", result["notes"])
        bad = [e for e in result["report"]["elements"] if e["status"] in ("PARTIAL","MISSING")]
        self.assertTrue(any(abs(e["x"]-letter["x"])<5 and abs(e["y"]-letter["y"])<5 for e in bad), bad)
        self.assertTrue(all(e["y"]*scale > 570 for e in bad), bad)

    def test_spec_photo_under_dark_and_bright_exposure(self):
        paths = list(fixtures.find("095721_OK"))
        if not paths:
            self.skipTest("Saved spec photo unavailable")
        folder = paths[0]
        report = fixtures.load_report(folder / "report.json")
        def read(path):
            return cv2.imdecode(np.fromfile(str(path), np.uint8), 1)
        master, test = read(report["master_file"]), read(folder / "2_test.png")
        for name, gain, offset in (("quarter_light",0.25,0), ("half_light",0.5,0), ("bright",1.0,90)):
            with self.subTest(exposure=name):
                photo = np.clip(test.astype(np.float32)*gain+offset,0,255).astype(np.uint8)
                result = F.final_inspect(master, photo, dict(self.cfg, skip_qr=True))
                self.assertEqual(result["verdict"], "OK", result["notes"])
                self.assertIsNotNone(result["display"])
                self.assertFalse(np.shares_memory(result["display"], result["aligned"]))
                if gain < 1:
                    self.assertTrue(result["report"]["exposure"]["test"]["changed"])
                    self.assertGreater(float(result["display"].mean()),float(result["aligned"].mean())+15)

    def test_partial_covers_survive_exposure_compensation(self):
        paths = list(fixtures.find("101542_OK"))
        if not paths:
            self.skipTest("Saved partial-cover pair unavailable")
        folder=paths[0]
        report=fixtures.load_report(folder/"report.json")
        def read(path):
            return cv2.imdecode(np.fromfile(str(path),np.uint8),1)
        master,test=read(report["master_file"]),read(folder/"2_test.png")
        for gain,offset in ((0.25,0),(1.0,70)):
            with self.subTest(gain=gain,offset=offset):
                photo=np.clip(test.astype(np.float32)*gain+offset,0,255).astype(np.uint8)
                result=F.final_inspect(master,photo,dict(self.cfg,skip_qr=True))
                self.assertEqual(result["verdict"],"NG",result["notes"])
                bad=[e for e in result["report"]["elements"] if e["status"] in ("MISSING","PARTIAL")]
                self.assertTrue(any(abs(e["x"]-901)<8 and abs(e["y"]-309)<8 for e in bad),bad)
                self.assertTrue(any(abs(e["x"]-906)<8 and abs(e["y"]-966)<8 for e in bad),bad)
                self.assertEqual(len(bad),2,bad)

    def test_clipped_frames_require_retake(self):
        for level in (0,255):
            with self.subTest(level=level):
                result=self.inspect(np.full_like(self.master,level))
                self.assertEqual(result["verdict"],"RETAKE")
                self.assertFalse(result["report"]["inspection_valid"])

    def test_toyota_spec_border_is_excluded_but_digits_retained(self):
        paths=list(fixtures.find("105122_NG"))
        if not paths:
            self.skipTest("Toyota drawing-border sample unavailable")
        folder=paths[0];saved=fixtures.load_report(folder/"report.json")
        def read(path):
            return cv2.imdecode(np.fromfile(str(path),np.uint8),1)
        master,test=read(saved["master_file"]),read(folder/"2_test.png")
        result=F.final_inspect(master,test,self.cfg)
        self.assertEqual(result["verdict"],"OK",result["notes"])
        elements=result["report"]["elements"]
        digits=[e for e in elements if 700<e["x"]<1040 and 750<e["y"]<850]
        self.assertEqual(len(digits),8,digits)
        self.assertTrue(all(e["status"]=="OK" for e in digits),digits)
        eights=[e for e in digits if e["x"]>980]
        self.assertEqual(len(eights),2,eights)
        for digit in eights:
            with self.subTest(y=digit["y"]):
                damaged=result["aligned"].copy()
                x,y,w,h=[digit[k] for k in ("x","y","w","h")]
                colour=np.median(damaged[y:y+h,x-12:x-5],axis=(0,1))
                damaged[y-3:y+h+3,x-3:x+w+3]=colour
                bad=F.final_inspect(master,damaged,self.cfg)
                self.assertEqual(bad["verdict"],"NG",bad["notes"])
                defects=[e for e in bad["report"]["elements"] if e["status"] in ("MISSING","PARTIAL")]
                self.assertTrue(any(abs(e["x"]-x)<5 and abs(e["y"]-y)<5 for e in defects),defects)

    def test_confirmed_cover_is_not_hidden_by_nearby_unclear_glyph(self):
        paths=list(fixtures.find("110444_RETAKE"))
        if not paths:
            self.skipTest("Saved cover/inconclusive pair unavailable")
        folder=paths[0];saved=fixtures.load_report(folder/"report.json")
        def read(path):
            return cv2.imdecode(np.fromfile(str(path),np.uint8),1)
        result=F.final_inspect(read(saved["master_file"]),read(folder/"2_test.png"),dict(self.cfg,skip_qr=True))
        self.assertEqual(result["verdict"],"NG",result["notes"])
        self.assertGreater(result["report"]["align_inliers"],100)
        self.assertTrue(result["report"]["retry_required"])
        self.assertFalse(result["report"]["inspection_complete"])
        self.assertEqual(result["report"]["n_required_unclear"],1)
        bad=[e for e in result["report"]["elements"] if e["status"] in ("MISSING","PARTIAL")]
        self.assertTrue(any(abs(e["x"]-877)<8 and abs(e["y"]-851)<8 for e in bad),bad)

    def test_unclear_without_defects_cannot_pass(self):
        from unittest.mock import patch
        original=F._judge
        forced=[False]
        def judge(*args,**kwargs):
            result=original(*args,**kwargs)
            if not forced[0] and result and result["status"] is None and not result.get("unclear"):
                forced[0]=True
                return dict(dx=0,dy=0,status=None,unclear=True,miss=0,why="Injected inconclusive measurement")
            return result
        with patch.object(F,"_judge",side_effect=judge):
            result=self.inspect(self.master.copy())
        self.assertTrue(forced[0])
        self.assertEqual(result["verdict"],"RETAKE")
        self.assertTrue(result["report"]["retry_required"])
        self.assertFalse(result["report"]["inspection_valid"])
        self.assertGreater(result["report"]["align_inliers"],0)
        self.assertTrue(any(e.get("unclear") for e in result["report"]["elements"]))

    def test_coloured_master_keeps_letters(self):
        _, mask = F.master_ink(self.master)
        self.assertGreater(int(mask[60:110, 100:260].sum()), 200)

    def test_identical_photo_passes(self):
        r = self.inspect(self.master.copy())
        self.assertTrue(r["report"]["inspection_valid"])
        self.assertEqual(r["verdict"], "OK")

    def test_rotated_exposure_photo_passes(self):
        matrix = cv2.getRotationMatrix2D((475, 325), 4, 0.92)
        img = cv2.warpAffine(self.master, matrix, (950, 650), borderValue=(75, 120, 85))
        img = cv2.convertScaleAbs(img, alpha=0.90, beta=9)
        r = self.inspect(img)
        self.assertTrue(r["report"]["inspection_valid"])
        self.assertEqual(r["verdict"], "OK")

    def test_mirrored_photo_passes(self):
        r = self.inspect(cv2.flip(self.master, 1))
        self.assertEqual(r["verdict"], "OK", r["notes"])

    def test_white_paper_still_passes(self):
        white = np.full_like(self.master, 255)
        for i, text in enumerate(("TOYOTA", "AGC AUTOMOTIVE", "E6 43R-002086", "TEMPERLITE")):
            cv2.putText(white, text, (100, 100 + i * 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3, cv2.LINE_AA)
        r = F.final_inspect(white, white.copy(), self.cfg)
        self.assertEqual(r["verdict"], "OK", r["notes"])

    def test_erased_word_fails(self):
        img = self.master.copy()
        img[60:115, 90:300] = (75, 120, 85)
        r = self.inspect(img)
        self.assertEqual(r["verdict"], "NG")
        self.assertGreater(r["report"]["n_missing"] + r["report"]["n_partial"], 0)

    def test_blank_requires_retake(self):
        r = self.inspect(np.full_like(self.master, 120))
        self.assertEqual(r["verdict"], "RETAKE")
        self.assertFalse(r["report"]["inspection_valid"])

    def test_empty_master_requires_retake(self):
        r = F.final_inspect(np.full_like(self.master, 255), self.master, self.cfg)
        self.assertEqual(r["verdict"], "RETAKE")

    def test_result_keeps_real_photo_even_with_clean_preview_enabled(self):
        cfg = dict(self.cfg, f_clean_view=True)
        r = F.final_inspect(self.master, self.master.copy(), cfg)
        hsv = cv2.cvtColor(r["aligned"], cv2.COLOR_BGR2HSV)
        self.assertGreater(float(np.median(hsv[:, :, 1])), 40)
        self.assertIsNotNone(r["processed_preview"])
        self.assertEqual(r["verdict"], "OK")

    def test_latest_customer_digits_and_erased_digits(self):
        dirs = list(fixtures.find("154859_NG"))
        if not dirs:
            self.skipTest("Latest saved pair unavailable")
        def read(name):
            return cv2.imdecode(np.fromfile(str(dirs[0] / name), np.uint8), 1)
        m, t = read("1_master.png"), read("2_test.png")
        r = F.final_inspect(m, t, self.cfg)
        self.assertEqual(r["verdict"], "OK", r["notes"])
        self.assertTrue(r["report"]["inspection_valid"])
        digits = [e for e in r["report"]["elements"]
                  if 820 < e["x"] < 990 and 840 < e["y"] < 900]
        self.assertEqual(len(digits), 2)
        for e in digits:
            self.assertEqual(e["status"], "OK", e)
            self.assertLessEqual(abs(e["dy"]), 8)
        damaged = m.copy()
        scale = max(m.shape[:2]) / 1400.0
        for e in digits:
            x, y = int((e["x"] - 4) * scale), int((e["y"] - 4) * scale)
            x1, y1 = int((e["x"] + e["w"] + 4) * scale), int((e["y"] + e["h"] + 4) * scale)
            colour = np.median(m[max(0, y - 14):y - 4, x:x1], axis=(0, 1))
            damaged[y:y1, x:x1] = colour
        bad = F.final_inspect(m, damaged, self.cfg)
        self.assertEqual(bad["verdict"], "NG", bad["notes"])
        self.assertGreater(bad["report"]["n_missing"] + bad["report"]["n_partial"], 0)

    def test_kubota_photo_and_missing_text(self):
        dirs = list(fixtures.find("161035_RETAKE"))
        if not dirs:
            self.skipTest("Kubota saved pair unavailable")
        def read(name):
            return cv2.imdecode(np.fromfile(str(dirs[0] / name), np.uint8), 1)
        m, t = read("1_master.png"), read("2_test.png")
        cleaned, count = F.SC.remove_master_color_frame(m)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(cleaned, m)
        r = F.final_inspect(m, t, self.cfg)
        self.assertEqual(r["verdict"], "OK", r["notes"])
        self.assertGreater(r["report"]["align_inliers"], 100)
        self.assertGreater(r["report"]["n_elements"], 70)
        frame, _ = F.SC._resize_long(m, 1400)
        self.assertIsNotNone(F.photo_mark_region(frame))
        damaged = m.copy()
        damaged[750:820, 1050:1800] = np.median(m[710:735, 1050:1800], axis=(0, 1))
        bad = F.final_inspect(m, damaged, self.cfg)
        self.assertEqual(bad["verdict"], "NG", bad["notes"])

    def test_raw_grayscale_registration_fallback(self):
        H, n, mirrored = F.register(self.master, self.master.copy(), use_gray=True)
        self.assertIsNotNone(H)
        self.assertGreater(n, 30)

    def test_saved_customer_pair(self):
        dirs = list(fixtures.find("153107_NG"))
        if not dirs:
            self.skipTest("Saved customer pair is not available on this machine")
        def read(name):
            return cv2.imdecode(np.fromfile(str(dirs[0] / name), np.uint8), 1)
        m, t = read("1_master.png"), read("2_test.png")
        r = F.final_inspect(m, t, self.cfg)
        self.assertTrue(r["report"]["inspection_valid"], r["notes"])
        self.assertGreater(r["report"]["align_inliers"], 50)
        self.assertGreater(r["report"]["n_elements"], 50)
        self.assertLess(r["report"]["n_elements"], 200)
        damaged = m.copy()
        damaged[300:450, 1050:1740] = np.median(m[250:290, 1100:1700], axis=(0, 1))
        r = F.final_inspect(m, damaged, self.cfg)
        self.assertEqual(r["verdict"], "NG", r["notes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
