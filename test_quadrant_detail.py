import unittest
from types import SimpleNamespace as NS
import numpy as np
from quadrant_detail import image_point, hit_element

class DetailTests(unittest.TestCase):
    def panel(self):
        return NS(_photo=NS(width=lambda:200,height=lambda:100),
                  cv=NS(winfo_width=lambda:300,winfo_height=lambda:300),
                  img=np.zeros((400,800,3),np.uint8))
    def test_scaled_and_letterboxed_coordinates(self):
        self.assertEqual(image_point(self.panel(),150,150),(400,200))
        self.assertIsNone(image_point(self.panel(),20,150))
        self.assertIsNone(image_point(self.panel(),150,250))
    def test_nested_boxes_select_smallest_with_offset(self):
        big=dict(id=1,x=0,y=0,w=100,h=100)
        small=dict(id=2,x=5,y=5,w=10,h=10,dx=20,dy=30)
        self.assertIs(hit_element([big,small],(26,36)),small)
        self.assertIs(hit_element([big,small],(6,6)),big)
        self.assertIsNone(hit_element([big],None))
        self.assertIsNone(hit_element([big],(100,100)))

if __name__=='__main__': unittest.main()
