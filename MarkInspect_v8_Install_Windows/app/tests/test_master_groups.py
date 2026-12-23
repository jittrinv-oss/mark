import unittest
import numpy as np
import cv2
from master_groups import group_overlapping
import sharp_final as F
from tests import fixtures

class GroupTests(unittest.TestCase):
    def item(self,i,x,y,w,h):
        return dict(id=i,x=x,y=y,w=w,h=h,area=w*h,status='OK',component_seeds=[[x,y]])
    def test_nested_and_transitive_overlap_has_one_owner(self):
        items=[self.item(1,0,0,40,30),self.item(2,10,10,10,30),self.item(3,0,32,40,10)]
        result=group_overlapping(items,20)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['component_ids'],[1,2,3])
        self.assertEqual(len(result[0]['component_seeds']),3)
    def test_nearby_letters_rows_and_touching_boxes_not_merged(self):
        items=[self.item(1,0,0,10,20),self.item(2,10,0,10,20),self.item(3,0,22,10,20)]
        self.assertEqual(len(group_overlapping(items,20)),3)
    def test_same_logic_at_multiple_scales(self):
        for scale in (.5,1,3):
            items=[self.item(1,0,0,40*scale,40*scale),self.item(2,10*scale,10*scale,10*scale,20*scale)]
            self.assertEqual(len(group_overlapping(items,20*scale)),1)
    def test_large_page_frame_does_not_swallow_text(self):
        items=[self.item(1,0,0,400,600),self.item(2,20,20,10,20)]
        self.assertEqual(len(group_overlapping(items,20)),2)
    def test_segment_seeds_are_real_foreground_pixels(self):
        mask=np.zeros((80,100),np.uint8)
        cv2.rectangle(mask,(5,5),(60,60),1,2)
        cv2.rectangle(mask,(20,20),(30,40),1,-1)
        items=F.segment(mask)
        for e in items:
            x,y=e['component_seeds'][0]
            self.assertEqual(mask[y,x],1)
        self.assertEqual(len(group_overlapping(items,20)),1)

    def test_real_group_passes_and_missing_interior_fails(self):
        matches=list(fixtures.find('095456_NG/report.json'))
        if not matches:self.skipTest('Production fixture unavailable')
        p=matches[0];saved=fixtures.load_report(p)
        read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
        master=read(saved['master_file'])
        cfg=F.SC.load_config()
        good=F.final_inspect(master,read(p.parent/'2_test.png'),cfg)
        group=next(e for e in good['report']['elements'] if 23 in e.get('component_ids',[]))
        self.assertEqual(group['status'],'OK',group['note'])
        self.assertGreater(len(group['component_ids']),5)
        self.assertFalse(any(e['id']==23 for e in good['report']['elements']))
        damaged=good['aligned'].copy()
        # Erase a substantial interior stroke region; the enclosing border stays.
        bx,by,bw,bh=group['component_boxes'][5]
        bg=np.median(damaged[by-8:by-3,bx:bx+bw],axis=(0,1))
        damaged[by:by+bh,bx:bx+bw]=bg
        bad=F.final_inspect(master,damaged,cfg)
        target=next(e for e in bad['report']['elements'] if e['id']==group['id'])
        self.assertIn(target['status'],('PARTIAL','MISSING'),target['note'])

if __name__=='__main__':unittest.main()
