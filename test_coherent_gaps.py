import unittest
import cv2,numpy as np
import sharp_final as F
from tests import fixtures

class CoherentGaps(unittest.TestCase):
    def test_two_aligned_internal_gaps_are_one_break(self):
        own=np.zeros((100,100),bool);own[10:90,10:90]=True
        gaps=np.zeros_like(own);gaps[45:48,25:30]=True;gaps[45:48,65:70]=True
        self.assertIsNotNone(F.coherent_internal_gap(gaps,own,500))
    def test_unrelated_internal_points_do_not_merge(self):
        own=np.zeros((100,100),bool);own[10:90,10:90]=True
        gaps=np.zeros_like(own);gaps[25:28,25:30]=True;gaps[65:68,65:70]=True
        self.assertIsNone(F.coherent_internal_gap(gaps,own,500))
    def test_outer_edge_changes_are_excluded(self):
        own=np.zeros((100,100),bool);own[10:90,10:90]=True
        gaps=np.zeros_like(own);gaps[10:13,25:30]=True;gaps[10:13,65:70]=True
        self.assertIsNone(F.coherent_internal_gap(gaps,own,500))
    def test_actual_pdf_A_and_digit_both_fail(self):
        matches=list(fixtures.find('095702_NG'))
        if not matches:self.skipTest('Production A fixture unavailable')
        f=matches[0];saved=fixtures.load_report(f/'report.json')
        read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
        master=read(f/'1_master.png');master[-40:]=255
        result=F.final_inspect(master,read(saved['test_file']),F.SC.load_config())
        elements={e['id']:e for e in result['report']['elements']}
        self.assertEqual(elements[7]['status'],'PARTIAL')
        self.assertIn('Coherent internal',elements[7]['note'])
        self.assertEqual(elements[28]['status'],'PARTIAL')
        self.assertEqual(result['verdict'],'NG')

if __name__=='__main__':unittest.main()
