"""QR-specific module, payload and production-photo regression tests."""
import unittest
import cv2
import numpy as np
import qr_inspect as Q
import sharp_final as F
from tests import fixtures


class QRInspection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix=cv2.QRCodeEncoder_create().encode("MARKINSPECT-QR-001")
        cls.master=np.full((600,600,3),255,np.uint8)
        code=cv2.resize(cls.matrix,None,fx=10,fy=10,interpolation=cv2.INTER_NEAREST)
        h,w=code.shape
        cls.master[100:100+h,100:100+w]=cv2.cvtColor(code,cv2.COLOR_GRAY2BGR)
        cls.ref=Q.references(cls.master)[0]

    def test_identical_qr_matches_payload_and_all_modules(self):
        r=Q.inspect(self.ref,self.master.copy())
        self.assertEqual(r["status"],"OK",r)
        self.assertEqual(r["mismatch_modules"],0)
        self.assertTrue(r["readable"])
        self.assertTrue(r["data_match"])

    def test_damage_is_detected_even_when_error_correction_reads_payload(self):
        damaged=self.master.copy()
        # Flip a data module, leaving the fixed finder and timing patterns intact.
        grid=self.ref["grid"];n=grid.shape[0]
        row,col=n//2,n//2
        quad=self.ref["quad"]
        H=cv2.getPerspectiveTransform(np.float32([[0,0],[n,0],[n,n],[0,n]]),quad)
        corners=np.float32([[col+.05,row+.05],[col+.95,row+.05],[col+.95,row+.95],[col+.05,row+.95]])
        polygon=cv2.perspectiveTransform(corners.reshape(-1,1,2),H).astype(np.int32)
        cv2.fillConvexPoly(damaged,polygon.reshape(-1,2),(255,255,255) if grid[row,col] else (0,0,0))
        r=Q.inspect(self.ref,damaged,dict(qr_max_bad_modules=0))
        self.assertIn(r["status"],("PARTIAL","MISSING"),r)
        self.assertGreaterEqual(r["mismatch_modules"],1)
        self.assertTrue(r["readable"])
        self.assertTrue(r["data_match"])

    def test_wrong_payload_is_rejected(self):
        other=cv2.QRCodeEncoder_create().encode("MARKINSPECT-QR-002")
        image=np.full_like(self.master,255)
        code=cv2.resize(other,None,fx=10,fy=10,interpolation=cv2.INTER_NEAREST)
        h,w=code.shape;image[100:100+h,100:100+w]=cv2.cvtColor(code,cv2.COLOR_GRAY2BGR)
        r=Q.inspect(self.ref,image)
        self.assertEqual(r["status"],"MISSING",r)
        self.assertFalse(r["data_match"])

    def test_nearly_flat_qr_requires_retake(self):
        image=np.where(self.master<128,128,130).astype(np.uint8)
        r=Q.inspect(self.ref,image)
        self.assertEqual(r["status"],"SKIP",r)
        self.assertTrue(r["unclear"])

    def test_unverifiable_blank_qr_does_not_pass(self):
        r=Q.inspect(self.ref,np.full_like(self.master,255))
        self.assertEqual(r["status"],"SKIP",r)
        self.assertTrue(r["unclear"])

    def test_inverted_colour_qr_is_supported(self):
        image=np.full_like(self.master,(65,110,75))
        image[self.master[:,:,0]<128]=(80,185,205)
        r=Q.inspect(self.ref,image)
        self.assertEqual(r["status"],"OK",r)
        self.assertEqual(r["mismatch_modules"],0)

    def test_standalone_qr_integrates_with_main_verdict(self):
        cfg=dict(qr_detail_on=True,qr_max_bad_modules=0,master_prep_on=False,skip_date_code=False,debug_save=False)
        r=F.final_inspect(self.master,self.master.copy(),cfg)
        self.assertEqual(r["verdict"],"OK",r["notes"])
        self.assertEqual(r["report"]["qr_results"][0]["mismatch_modules"],0)

    def test_native_qr_is_stable_under_perspective(self):
        source=np.float32([[0,0],[599,0],[599,599],[0,599]])
        target=np.float32([[25,35],[580,20],[590,580],[40,590]])
        transform=cv2.getPerspectiveTransform(source,target)
        photo=cv2.warpPerspective(self.master,transform,(600,600),borderValue=(255,255,255))
        photo=cv2.GaussianBlur(photo,(3,3),0.6)
        r=Q.inspect(self.ref,photo)
        self.assertEqual(r["status"],"OK",r)
        self.assertEqual(r["mismatch_modules"],0)

    def test_saved_clear_qr_has_no_spurious_bad_cells(self):
        for name in ("133226_RETAKE","095721_OK"):
            with self.subTest(saved=name):
                paths=list(fixtures.find(name))
                if not paths:
                    self.skipTest("Native-pixel QR sample unavailable")
                folder=paths[0];saved=fixtures.load_report(folder/"report.json")
                def read(path):
                    return cv2.imdecode(np.fromfile(str(path),np.uint8),1)
                r=F.final_inspect(read(saved["master_file"]),read(folder/"2_test.png"),
                                  dict(F.SC.load_config(),qr_detail_on=True,qr_max_bad_modules=0,debug_save=False))
                self.assertEqual(r["verdict"],"OK",r["notes"])
                q=r["report"]["qr_results"][0]
                self.assertEqual(q["mismatch_modules"],0)
                self.assertTrue(q["data_match"])
                self.assertEqual(q["source_resolution"],[2592,1944])

    def test_coloured_cover_does_not_pass_when_qr_is_good(self):
        # นโยบายหน้างาน (21/12/2026): ไม่ตรวจสติกเกอร์/วัตถุสีปิดตัวอักษร -> sharp_config.json "material_check": false
        # test นี้ตรวจ "ความสามารถเมื่อเปิด material_check" (ให้ยังใช้ได้ถ้าเปิดภายหลัง) จึงเปิดเองเฉพาะใน test
        paths=list(fixtures.find("115012_OK"))
        if not paths:
            self.skipTest("Coloured glyph-cover sample unavailable")
        folder=paths[0];saved=fixtures.load_report(folder/"report.json")
        def read(path):
            return cv2.imdecode(np.fromfile(str(path),np.uint8),1)
        r=F.final_inspect(read(saved["master_file"]),read(folder/"2_test.png"),
                          dict(F.SC.load_config(),qr_detail_on=True,qr_max_bad_modules=0,debug_save=False,
                               material_check=True))
        self.assertEqual(r["verdict"],"NG",r["notes"])
        self.assertEqual(r["report"]["qr_results"][0]["status"],"OK")
        bad=[e for e in r["report"]["elements"] if e["status"] in ("MISSING","PARTIAL")]
        self.assertEqual(len(bad),1,bad)
        self.assertEqual(bad[0]["kind"],"TEXT")
        self.assertLess(abs(bad[0]["x"]-838),8)
        self.assertLess(abs(bad[0]["y"]-287),8)

    def test_result_table_accepts_optional_qr_metrics(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from mark_ui import App
        element=dict(id=1,kind="QR",status="PARTIAL",x=10,y=20,w=100,h=100,note="QR test")
        app=SimpleNamespace(report=dict(elements=[element]),tree=Mock(),filt=Mock())
        app.tree.get_children.return_value=[]
        app.filt.get.return_value="all"
        App.fill_table(app)
        app.tree.insert.assert_called_once()

    def test_measured_grid_decode_resolves_false_retake(self):
        for name in ("141837_RETAKE","141830_RETAKE","141824_RETAKE"):
            with self.subTest(saved=name):
                paths=list(fixtures.find(name))
                if not paths:
                    self.skipTest("Exact-grid decode sample unavailable")
                folder=paths[0];saved=fixtures.load_report(folder/"report.json")
                def read(path):
                    return cv2.imdecode(np.fromfile(str(path),np.uint8),1)
                r=F.final_inspect(read(saved["master_file"]),read(folder/"2_test.png"),
                                  dict(F.SC.load_config(),qr_detail_on=True,qr_max_bad_modules=0,debug_save=False))
                self.assertEqual(r["verdict"],"OK",r["notes"])
                q=r["report"]["qr_results"][0]
                self.assertEqual(q["mismatch_modules"],0)
                self.assertTrue(q["readable"])
                self.assertTrue(q["data_match"])
                self.assertEqual(q["decode_method"],"observed_module_grid")

    def test_saved_obstructed_qr_is_not_ok(self):
        paths=list(fixtures.find("113026_OK"))
        if not paths:
            self.skipTest("Saved obstructed QR unavailable")
        folder=paths[0];saved=fixtures.load_report(folder/"report.json")
        def read(path):
            return cv2.imdecode(np.fromfile(str(path),np.uint8),1)
        cfg=dict(F.SC.load_config(),qr_detail_on=True,qr_max_bad_modules=1,debug_save=False)
        r=F.final_inspect(read(saved["master_file"]),read(folder/"2_test.png"),cfg)
        self.assertEqual(r["verdict"],"NG",r["notes"])
        self.assertEqual(len(r["report"]["qr_results"]),1)
        qr=r["report"]["qr_results"][0]
        self.assertEqual(qr["checked_modules"],841)
        self.assertGreater(qr["mismatch_modules"],10)
        # QR error correction may now recover payload; visible damage must still be NG.
        self.assertTrue(any(e["kind"]=="QR" and e["status"]=="PARTIAL" for e in r["report"]["elements"]))


if __name__=="__main__":
    unittest.main()
