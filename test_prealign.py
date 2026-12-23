"""prealign v4: perspective alignment, mirror, channel choice and explicit PDF/camera source."""
import unittest

import cv2
import numpy as np

import prealign as P


def _master():
    m = np.full((520, 900, 3), 255, np.uint8)
    for i, text in enumerate(("TOYOTA", "AGC AUTOMOTIVE", "E6 43R-002086", "DOT-207 M173 AS2", "TEMPERLITE")):
        cv2.putText(m, text, (60, 80 + i * 95), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 3, cv2.LINE_AA)
    return m


def _ink_overlap(master, warped):
    """สัดส่วนหมึก Master ที่ตรงกับหมึกในภาพที่จัดแล้ว (ยอมคลาด 2 px)"""
    mb = cv2.cvtColor(master, cv2.COLOR_BGR2GRAY) < 128
    tb = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) < 128
    tb = cv2.dilate(tb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float((mb & tb).sum()) / max(1, int(mb.sum()))


class PrealignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master = _master()
        h, w = cls.master.shape[:2]
        cls.H_persp = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
            np.float32([[90, 60], [w + 40, 110], [w - 10, h + 60], [130, h + 20]]))

    def _crop(self, r):
        mh, mw = self.master.shape[:2]
        mx, my = int(round(mw * P.MARGIN)), int(round(mh * P.MARGIN))
        return r["test"][my:my + mh, mx:mx + mw]

    def test_identity_aligns(self):
        r = P.prealign(self.master, self.master.copy(), source="camera")
        self.assertTrue(r["ok"], r["problems"])
        self.assertFalse(r["mirrored"])
        self.assertGreater(_ink_overlap(self.master, self._crop(r)), 0.97)

    def test_tilted_camera_perspective_aligns(self):
        h, w = self.master.shape[:2]
        test = cv2.warpPerspective(self.master, self.H_persp, (w + 150, h + 150), borderValue=(255, 255, 255))
        r = P.prealign(self.master, test, source="camera")
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["method"], "homography")
        self.assertGreater(_ink_overlap(self.master, self._crop(r)), 0.95)

    def test_rotation_still_aligns(self):
        h, w = self.master.shape[:2]
        R = cv2.getRotationMatrix2D((w / 2, h / 2), 12, 0.9)
        test = cv2.warpAffine(self.master, R, (w, h), borderValue=(255, 255, 255))
        r = P.prealign(self.master, test, source="camera")
        self.assertTrue(r["ok"], r["problems"])
        self.assertAlmostEqual(abs(r["angle"]), 12, delta=1.5)
        self.assertGreater(_ink_overlap(self.master, self._crop(r)), 0.95)

    def test_mirrored_film_aligns(self):
        r = P.prealign(self.master, cv2.flip(self.master, 1), source="pdf")
        self.assertTrue(r["ok"], r["problems"])
        self.assertTrue(r["mirrored"])
        self.assertGreater(_ink_overlap(self.master, self._crop(r)), 0.97)

    def test_other_model_is_retake(self):
        other = np.full_like(self.master, 255)
        cv2.circle(other, (450, 260), 150, (0, 0, 0), 6)
        r = P.prealign(self.master, other, source="camera")
        self.assertFalse(r["ok"])
        self.assertTrue(r["problems"])

    def test_small_mark_warning_depends_on_source_not_sharpness(self):
        small = cv2.resize(self.master, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
        cam = P.prealign(self.master, small, source="camera")
        pdf = P.prealign(self.master, small, source="pdf")
        self.assertTrue(cam["ok"] and pdf["ok"])
        self.assertTrue(any("เล็กเกินไป" in p for p in cam["problems"]))
        self.assertFalse(any("เล็กเกินไป" in p for p in pdf["problems"]))

    def test_sanity_rejects_degenerate_homography(self):
        flipped = np.array([[-1, 0, 100], [0, 1, 0], [0, 0, 1]], np.float64)   # กลับด้านใน H = ไม่รับ
        self.assertFalse(P._sane_h(flipped, (100, 100), (200, 200)))
        squeezed = cv2.getPerspectiveTransform(np.float32([[0, 0], [100, 0], [100, 100], [0, 100]]),
                                               np.float32([[0, 0], [100, 45], [100, 55], [0, 100]]))
        self.assertFalse(P._sane_h(squeezed, (100, 100), (200, 200)))
        self.assertTrue(P._sane_h(np.eye(3), (100, 100), (200, 200)))


if __name__ == "__main__":
    unittest.main()
