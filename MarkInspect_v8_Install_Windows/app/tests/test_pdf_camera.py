import unittest
import cv2
import numpy as np
import sharp_final as F
from tests import fixtures

class PdfCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        matches=list(fixtures.find('094307_RETAKE'))
        if not matches:raise unittest.SkipTest('740B camera fixture unavailable')
        folder=matches[0]
        read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
        cls.master=read(folder/'1_master.png')
        # Exclude the archival timestamp stamp, which is not part of the PDF.
        cls.master[-35:]=255
        cls.photo=read(folder/'2_test.png')
        cls.cfg=F.SC.load_config()
        cls.good=F.final_inspect(cls.master,cls.photo,cls.cfg)

    def test_black_pdf_ink_is_foreground_not_white_halo(self):
        page=np.full((300,450,3),255,np.uint8)
        cv2.putText(page,'TOYOTA',(25,160),cv2.FONT_HERSHEY_SIMPLEX,2.4,(0,0,0),12)
        ink,mask=F.master_ink(page)
        self.assertGreater(float(ink[(page[:,:,0]<20)].mean()),.7)
        self.assertLess(float(ink[(page[:,:,0]>240)].mean()),.1)

    def test_actual_pdf_master_and_camera_pass(self):
        self.assertEqual(self.good['verdict'],'OK',self.good['notes'])
        self.assertEqual(self.good['report']['n_unclear'],0)

    def damage(self,partial):
        self.assertEqual(self.good['verdict'],'OK')
        e=next(e for e in self.good['report']['elements'] if e['status']=='OK' and e['y']<300 and e['w']>40)
        x,y,w,h=[e[k] for k in ('x','y','w','h')]
        damaged=self.good['aligned'].copy()
        background=np.median(damaged[y:y+h,x-16:x-6],axis=(0,1))
        a,b=(y+int(.4*h),y+int(.65*h)) if partial else (y-3,y+h+3)
        damaged[a:b,x-3:x+w+3]=background
        result=F.final_inspect(self.master,damaged,self.cfg)
        self.assertEqual(result['verdict'],'NG',result['notes'])
        bad=[v for v in result['report']['elements'] if v['status'] in ('PARTIAL','MISSING')]
        self.assertTrue(any(abs(v['x']-x)<10 and abs(v['y']-y)<10 for v in bad),bad)

    def test_erased_letter_is_still_ng(self):self.damage(False)
    def test_partial_stroke_is_still_ng(self):self.damage(True)

if __name__=='__main__':unittest.main()