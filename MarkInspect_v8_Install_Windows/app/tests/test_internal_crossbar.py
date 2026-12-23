import unittest
import cv2,numpy as np
import sharp_final as F
from tests import fixtures

class CrossbarRegression(unittest.TestCase):
    def test_actual_missing_crossbar_fails_despite_all_quarters_passing(self):
        matches=list(fixtures.find('141630_OK/report.json'))
        if not matches:self.skipTest('Production crossbar fixture unavailable')
        p=matches[0];saved=fixtures.load_report(p)
        read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
        r=F.final_inspect(read(saved['master_file']),read(p.parent/'2_test.png'),F.SC.load_config())
        a=next(e for e in r['report']['elements'] if e['id']==5)
        self.assertEqual(r['verdict'],'NG')
        self.assertEqual(a['status'],'PARTIAL')
        self.assertIn('Stroke gap',a['note'])
        self.assertTrue(all(q['passed'] for q in a['quadrants']))

if __name__=='__main__':unittest.main()
