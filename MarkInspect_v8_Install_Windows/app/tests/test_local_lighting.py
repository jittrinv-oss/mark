import unittest
import cv2
import numpy as np
import sharp_final as F
from tests import fixtures

class LocalLightingTests(unittest.TestCase):
    def test_gradient_is_not_sensor_noise(self):
        gradient=np.tile(np.linspace(0,1,120,dtype=np.float32),(100,1))
        self.assertLess(F.background_noise(gradient,np.ones(gradient.shape,bool)),.01)
        rng=np.random.default_rng(5)
        noisy=gradient+rng.normal(0,.08,gradient.shape).astype(np.float32)
        self.assertGreater(F.background_noise(noisy,np.ones(gradient.shape,bool)),.05)

    def test_actual_t_passes_but_three_erased_characters_fail(self):
        matches=list(fixtures.find('095456_NG/report.json'))
        if not matches:self.skipTest('Recorded production fixture unavailable')
        p=matches[0];saved=fixtures.load_report(p)
        read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
        r=F.final_inspect(read(saved['master_file']),read(p.parent/'2_test.png'),F.SC.load_config())
        elements={e['id']:e for e in r['report']['elements']}
        self.assertEqual(elements[1]['status'],'OK')
        self.assertTrue(all(q['passed'] for q in elements[1]['quadrants']))
        for i in (27,38,98):self.assertEqual(elements[i]['status'],'MISSING')
        self.assertEqual(r['verdict'],'NG')

if __name__=='__main__':unittest.main()
