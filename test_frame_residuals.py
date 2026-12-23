import unittest
import cv2
import numpy as np
import sharp_final as F
from tests import fixtures

class FrameResidualTests(unittest.TestCase):
    def test_requires_border_proximity_thinness_and_faint_ink(self):
        mb=np.zeros((120,160),np.uint8);mi=np.zeros_like(mb,dtype=np.float32)
        border=np.zeros_like(mb);border[10:110,10:13]=1
        mb[:]=border;mi[border>0]=.5
        for x,strength,width in ((14,.6,1),(20,1.,2),(80,.6,1),(110,.6,8)):
            mb[20:90,x:x+width]=1;mi[20:90,x:x+width]=strength
        mi[30:90,125:145]=1.;mb[30:90,125:145]=1
        cleaned=F.residual_frame_mask(mi,mb,border,40)
        self.assertTrue(np.all(cleaned[20:90,14]==1))
        self.assertTrue(np.all(cleaned[20:90,20:22]==0))
        self.assertTrue(np.all(cleaned[20:90,80]==0))
        self.assertTrue(np.all(cleaned[20:90,110:118]==0))
        self.assertFalse(F.residual_frame_mask(mi,mb,np.zeros_like(mb),40).any())

    def test_actual_toyota_slivers_excluded(self):
        matches=list(fixtures.find('103429_NG/report.json'))
        if not matches:self.skipTest('Production fixture unavailable')
        p=matches[0];saved=fixtures.load_report(p)
        read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
        r=F.final_inspect(read(saved['master_file']),read(p.parent/'2_test.png'),F.SC.load_config())
        self.assertEqual(r['verdict'],'OK',r['notes'])
        for e in r['report']['elements']:
            self.assertFalse(e['w']<=2 and e['h']>20 and 360<e['x']<375,e)
        self.assertTrue(any(e['grouped'] for e in r['report']['elements'] if e.get('grouped')))

if __name__=='__main__':unittest.main()
