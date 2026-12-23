"""Four-quarter 80% criterion, independent of the legacy whole-glyph rules."""
import unittest
import cv2
import numpy as np
import sharp_final as F
from tests import fixtures

class QuadrantScores(unittest.TestCase):
    def test_exactly_eighty_percent_passes(self):
        master=np.ones((10,10),bool);test=master.copy();test[:1,5:10]=False
        scores=F.quadrant_scores(master,test,(0,0,10,10),.8)
        self.assertEqual(scores[1]["score"],.8)
        self.assertTrue(all(q["passed"] for q in scores))

    def test_overall_ninety_four_percent_still_fails_one_quarter(self):
        master=np.ones((10,10),bool);test=master.copy();test[:1,5:10]=False;test[1,5]=False
        scores=F.quadrant_scores(master,test,(0,0,10,10),.8)
        self.assertAlmostEqual(float(test.mean()),.94)
        self.assertEqual(scores[1]["score"],.76)
        self.assertEqual([q["name"] for q in scores if not q["passed"]],["TR"])
        self.assertEqual(sum(q["weight"] for q in scores),1.)

    def test_blank_quarter_has_no_invented_strokes(self):
        master=np.zeros((11,13),bool);master[5:,6:]=True
        scores=F.quadrant_scores(master,master.copy(),(0,0,13,11),.8)
        self.assertIsNone(scores[0]["score"])
        self.assertTrue(scores[0]["passed"])
        self.assertTrue(all(q["passed"] for q in scores))

    def test_each_of_the_four_quarters_can_fail(self):
        master=np.ones((20,20),bool)
        for index,(ys,xs) in enumerate(((slice(0,10),slice(0,10)),(slice(0,10),slice(10,20)),
                                      (slice(10,20),slice(0,10)),(slice(10,20),slice(10,20)))):
            with self.subTest(index=index):
                test=master.copy();test[ys,xs]=False
                scores=F.quadrant_scores(master,test,(0,0,20,20),.8)
                self.assertFalse(scores[index]["passed"])
                self.assertEqual(sum(not q["passed"] for q in scores),1)

    def test_scores_do_not_change_single_box_rendering(self):
        view=np.full((100,100,3),255,np.uint8)
        element=dict(id=1,kind="TEXT",status="PARTIAL",x=20,y=20,w=40,h=50,dx=0,dy=0)
        before=F.draw(view,[element],True)
        element["quadrants"]=[dict(name=n,score=.75,passed=False) for n in ("TL","TR","BL","BR")]
        self.assertTrue(np.array_equal(before,F.draw(view,[element],True)))

class QuadrantIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=dict(F.SC.load_config(),quadrant_check=True,quadrant_min_score=.8,
                     material_check=False,qr_detail_on=False,skip_qr=True,debug_save=False)
        cls.master=np.full((700,900,3),255,np.uint8)
        for y,text in ((100,"AGC AUTOMOTIVE"),(220,"E6 43R-008575"),(340,"TIS 2602-2556")):
            cv2.putText(cls.master,text,(70,y),cv2.FONT_HERSHEY_SIMPLEX,1.4,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(cls.master,"H",(160,580),cv2.FONT_HERSHEY_SIMPLEX,4,(0,0,0),9,cv2.LINE_AA)
        cls.good=F.final_inspect(cls.master,cls.master.copy(),cls.cfg)

    def test_complete_glyphs_pass(self):
        self.assertEqual(self.good["verdict"],"OK",self.good["notes"])
        measured=[e for e in self.good["report"]["elements"] if e.get("quadrants")]
        self.assertGreater(len(measured),10)
        self.assertTrue(all(len(e["quadrants"])==4 for e in measured))
        self.assertTrue(all(q["passed"] for e in measured for q in e["quadrants"]))

    def test_erasure_in_each_quarter_sets_one_glyph_ng(self):
        scale=max(self.master.shape[:2])/1400.
        letter=next(e for e in self.good["report"]["elements"] if e["y"]*scale>450)
        x,y,w,h=[letter[k]*scale for k in ("x","y","w","h")]
        for index,(left,top) in enumerate(((True,True),(False,True),(True,False),(False,False))):
            with self.subTest(quarter=index):
                damaged=self.master.copy()
                x0=int(x-3 if left else x+w/2-2);x1=int(x+w/2+2 if left else x+w+3)
                y0=int(y-3 if top else y+h/2-2);y1=int(y+h/2+2 if top else y+h+3)
                damaged[y0:y1,x0:x1]=255
                r=F.final_inspect(self.master,damaged,self.cfg)
                self.assertEqual(r["verdict"],"NG",r["notes"])
                found=next(e for e in r["report"]["elements"] if abs(e["x"]-letter["x"])<5 and abs(e["y"]-letter["y"])<5)
                self.assertIn(found["status"],("MISSING","PARTIAL"))
                self.assertFalse(found["quadrants"][index]["passed"],found)
                self.assertLess(found["quadrants"][index]["score"],.8)

    def test_high_whole_score_cannot_hide_one_bad_quarter(self):
        scale=max(self.master.shape[:2])/1400.
        letter=next(e for e in self.good["report"]["elements"] if e["y"]*scale>450)
        x,y,w,h=[letter[k]*scale for k in ("x","y","w","h")]
        damaged=self.master.copy()
        damaged[int(y+.12*h):int(y+.42*h),int(x+.70*w):int(x+w+3)]=255
        r=F.final_inspect(self.master,damaged,self.cfg)
        found=next(e for e in r["report"]["elements"] if abs(e["x"]-letter["x"])<5 and abs(e["y"]-letter["y"])<5)
        self.assertEqual(r["verdict"],"NG",r["notes"])
        scores=found["quadrants"]
        expected=sum(q["expected_pixels"] for q in scores)
        matched=sum(q["matched_pixels"] for q in scores)
        self.assertGreaterEqual(matched/expected,.80,found)
        self.assertFalse(scores[1]["passed"],found)
        self.assertLess(scores[1]["score"],.80)

    def test_real_complete_photo_passes_new_criterion(self):
        paths=list(fixtures.find("144220_OK"))
        if not paths:self.skipTest("Production photo unavailable")
        folder=paths[0];saved=fixtures.load_report(folder/"report.json")
        read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
        r=F.final_inspect(read(saved["master_file"]),read(folder/"2_test.png"),self.cfg)
        self.assertEqual(r["verdict"],"OK",r["notes"])
        self.assertFalse(any(not q["passed"] for e in r["report"]["elements"] for q in e.get("quadrants",[])))

if __name__=="__main__":unittest.main()
