"""Production stroke inspection: no QR or material-based verdicts."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
import numpy as np
import sharp_final as F
from tests import fixtures


class StrokeIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folders=list(fixtures.find("144220_OK"))
        if not folders:
            raise unittest.SkipTest("Saved production photo unavailable")
        folder=folders[0]
        saved=fixtures.load_report(folder/"report.json")
        read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
        cls.master=read(saved["master_file"])
        cls.test=read(folder/"2_test.png")
        cls.cfg=dict(F.SC.load_config(),quadrant_check=False,qr_detail_on=False,skip_qr=True,material_check=False,
                     f_clean_view=True,debug_save=False)
        cls.good=F.final_inspect(cls.master,cls.test,cls.cfg)

    def test_normal_photo_black_white_and_no_qr_inspection(self):
        self.assertEqual(self.good["verdict"],"OK",self.good["notes"])
        self.assertEqual(self.good["report"]["qr_results"],[])
        self.assertFalse(any(e["kind"]=="QR" for e in self.good["report"]["elements"]))
        self.assertTrue(np.array_equal(self.good["display"][:,:,0],self.good["display"][:,:,1]))
        self.assertEqual(set(np.unique(self.good["display"])),{0,255})

    def test_intact_upper_letters_remain_visible_in_binary_display(self):
        display=self.good["display"][:,:,0]
        letters=[e for e in self.good["report"]["elements"] if e["status"]=="OK" and e["y"]<300 and e["area"]>40]
        self.assertGreater(len(letters),10)
        for e in letters:
            x,y,w,h=[e[k] for k in ("x","y","w","h")]
            self.assertGreaterEqual(int((display[y:y+h,x:x+w]==0).sum()),max(5,int(.2*e["area"])),e)

    def test_qr_changes_do_not_affect_glyph_verdict(self):
        import qr_inspect
        # Even a completely removed QR must never enter the detailed inspector.
        photo=self.good["aligned"].copy()
        frame,_=F.SC._resize_long(self.master,1400)
        regions=qr_inspect.references(frame)
        self.assertTrue(regions)
        for ref in regions:
            points=ref["quad"].astype(np.int32)
            x,y=np.floor(ref["quad"].min(axis=0)).astype(int)
            colour=np.median(photo[y-20:y-8,x:x+20],axis=(0,1))
            cv2.fillConvexPoly(photo,points,tuple(float(v) for v in colour))
        with patch.object(qr_inspect,"inspect",side_effect=AssertionError("QR inspection must be disabled")):
            r=F.final_inspect(self.master,photo,self.cfg)
        self.assertEqual(r["verdict"],"OK",r["notes"])
        self.assertEqual(r["report"]["qr_results"],[])

    def test_missing_sni_letters_are_detected_without_material_check(self):
        photo=self.good["aligned"].copy()
        letters=[e for e in self.good["report"]["elements"] if e["x"]<560 and 775<e["y"]<820]
        self.assertGreaterEqual(len(letters),3)
        x=min(e["x"] for e in letters);y=min(e["y"] for e in letters)
        x1=max(e["x"]+e["w"] for e in letters);y1=max(e["y"]+e["h"] for e in letters)
        background=np.median(photo[y:y1,x-20:x-8],axis=(0,1))
        photo[y-3:y1+3,x-3:x1+3]=background
        r=F.final_inspect(self.master,photo,self.cfg)
        self.assertEqual(r["verdict"],"NG",r["notes"])
        bad=[e for e in r["report"]["elements"] if e["status"] in ("MISSING","PARTIAL")]
        self.assertGreaterEqual(sum(e["x"]<560 and 775<e["y"]<820 for e in bad),3,bad)
        self.assertTrue(all("noise" in e["note"] or "stroke" in e["note"].lower() for e in bad),bad)

    def test_flat_ink_patch_is_not_a_complete_letter(self):
        photo=self.good["aligned"].copy()
        letters=[e for e in self.good["report"]["elements"] if e["x"]<560 and 775<e["y"]<820]
        x=min(e["x"] for e in letters);y=min(e["y"] for e in letters)
        x1=max(e["x"]+e["w"] for e in letters);y1=max(e["y"]+e["h"] for e in letters)
        # A uniform field has no stroke edges, regardless of its ink-like colour.
        colour=np.percentile(photo[y:y1,x:x1].reshape(-1,3),80,axis=0)
        photo[y-4:y1+4,x-4:x1+4]=colour
        r=F.final_inspect(self.master,photo,self.cfg)
        self.assertEqual(r["verdict"],"NG",r["notes"])
        self.assertTrue(any(e["status"] in ("MISSING","PARTIAL") and e["x"]<560 and 775<e["y"]<820
                            for e in r["report"]["elements"]))

    def test_partial_stroke_gap_is_detected_without_material_check(self):
        master=np.full((600,800,3),255,np.uint8)
        for y,text in ((100,"AGC AUTOMOTIVE"),(200,"E6 43R-008575"),(300,"TIS 2602-2556")):
            cv2.putText(master,text,(70,y),cv2.FONT_HERSHEY_SIMPLEX,1.3,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(master,"H",(100,500),cv2.FONT_HERSHEY_SIMPLEX,3,(0,0,0),7,cv2.LINE_AA)
        good=F.final_inspect(master,master.copy(),self.cfg)
        self.assertEqual(good["verdict"],"OK",good["notes"])
        scale=max(master.shape[:2])/1400.0
        letter=next(e for e in good["report"]["elements"] if e["y"]*scale>400)
        x,y,w,h=[letter[k]*scale for k in ("x","y","w","h")]
        damaged=master.copy()
        damaged[int(y+.35*h):int(y+.62*h),int(x+.70*w):int(x+w+3)]=255
        r=F.final_inspect(master,damaged,self.cfg)
        self.assertEqual(r["verdict"],"NG",r["notes"])
        self.assertTrue(any(e["status"]=="PARTIAL" and abs(e["x"]-letter["x"])<5 for e in r["report"]["elements"]))

    def test_kubota_dark_and_normal_photos_align_without_false_defects(self):
        for name in ("152955_RETAKE","153100_NG"):
            with self.subTest(sample=name):
                paths=list(fixtures.find(name))
                if not paths:
                    self.skipTest("Kubota contrast sample unavailable")
                folder=paths[0];saved=fixtures.load_report(folder/"report.json")
                read=lambda path:cv2.imdecode(np.fromfile(str(path),np.uint8),1)
                r=F.final_inspect(read(saved["master_file"]),read(folder/"2_test.png"),self.cfg)
                self.assertEqual(r["verdict"],"OK",r["notes"])
                self.assertGreater(r["report"]["align_inliers"],40)
                self.assertEqual(r["report"]["qr_results"],[])
                self.assertEqual(set(np.unique(r["display"])),{0,255})

    def test_missing_kubota_word_still_fails_after_alignment_fix(self):
        paths=list(fixtures.find("153100_NG"))
        if not paths:
            self.skipTest("Kubota sample unavailable")
        folder=paths[0];saved=fixtures.load_report(folder/"report.json")
        read=lambda path:cv2.imdecode(np.fromfile(str(path),np.uint8),1)
        master=read(saved["master_file"])
        good=F.final_inspect(master,read(folder/"2_test.png"),self.cfg)
        self.assertEqual(good["verdict"],"OK",good["notes"])
        letters=[e for e in good["report"]["elements"] if e["status"]=="OK" and e["y"]<360 and e["area"]>100]
        self.assertGreater(len(letters),3)
        x=min(e["x"] for e in letters);y=min(e["y"] for e in letters)
        x1=max(e["x"]+e["w"] for e in letters);y1=max(e["y"]+e["h"] for e in letters)
        damaged=good["aligned"].copy()
        background=np.median(damaged[y:y1,max(0,x-20):x-8],axis=(0,1))
        damaged[y-3:y1+3,x-3:x1+3]=background
        r=F.final_inspect(master,damaged,self.cfg)
        self.assertEqual(r["verdict"],"NG",r["notes"])
        bad=[e for e in r["report"]["elements"] if e["status"] in ("MISSING","PARTIAL") and e["y"]<360]
        self.assertGreaterEqual(len(bad),3,bad)

    def test_loading_new_input_discards_previous_ok(self):
        from mark_ui_sharp import SharpApp
        app=SimpleNamespace(_input_revision=3,_sharp_last={"verdict":"OK"},report={"verdict":"OK"},
                            overlay="old",aligned="old",tree=Mock(),summary=Mock(),_big=Mock(),_show_result_img=Mock())
        app.tree.get_children.return_value=["old"]
        SharpApp._clear_result(app,np.zeros((8,8,3),np.uint8))
        self.assertEqual(app._input_revision,4)
        self.assertIsNone(app.report)
        self.assertIsNone(app._sharp_last)
        self.assertIsNone(app.aligned)
        app.tree.delete.assert_called_once_with("old")

    def test_previous_worker_cannot_replace_new_image_result(self):
        from mark_ui_sharp import SharpApp
        app=SimpleNamespace(_input_revision=4,busy=True,after_idle=Mock(),run_inspect=Mock(),_sharp_done=Mock())
        SharpApp._deliver_sharp_result(app,{"verdict":"OK"},3)
        app._sharp_done.assert_not_called()
        app.after_idle.assert_called_once_with(app.run_inspect)
        self.assertFalse(app.busy)


if __name__=="__main__":
    unittest.main()
