import unittest
from engine import Node
from bilingual import bilingual_edges,Bridge
def n(i,text,offset):
    return Node(i,text,"sample",offset,offset+len(text),"page")
class BilingualTests(unittest.TestCase):
 def test_alignment(self):
    ns=[n("a","1.不得私自拍摄",0),n("b","2.上交手机",20),n("c","1. Unauthorized photography",40),n("d","2. Hand in phone",80)]
    edges=bilingual_edges(ns)
    self.assertEqual(edges["a"]["c"],"matching_number");self.assertEqual(edges["b"]["d"],"matching_number")
    self.assertNotIn("d",edges["a"])
 def test_missing_translation(self):
    ns=[n("a","1.甲",0),n("b","2.乙",10),n("c","2. B",20)]
    self.assertEqual(bilingual_edges(ns),{"b":{"c":"matching_number"},"c":{"b":"matching_number"}})
 def test_morphology(self):
    ns=[n("a","1.宿舍拍摄",0),n("c","1. Unauthorized photography",40),n("x","dormitory rules",80)]
    b=Bridge(ns);self.assertIn("c",b.rank("photos",["x","c","a"])[:2])
