import unittest
from structural import clause_nodes,overlap,MultiResolution
from engine import Node
class StructuralTests(unittest.TestCase):
    def test_wrap_and_clause_boundary(self):
        raw='## 第 1 页\n\nA 学生须在第一时间\n上交老师。\nB 私自保管不得。\nStudents must comply.\n'
        ns=clause_nodes(raw,'sample');self.assertEqual(len(ns),3)
        self.assertIn('第一时间\n上交',ns[0].text)
        for n in ns:self.assertEqual(n.text,raw[n.start:n.end]);self.assertEqual(n.heading,'第 1 页')
        self.assertFalse(overlap(ns[0],ns[1]))
    def test_cross_coarse_parent(self):
        raw='## 第 1 页\nA 学生不得私自拿取\n快递。\n';ns=clause_nodes(raw,'x');n=ns[0];mid=n.start+8
        coarse=[Node('a',raw[n.start:mid],'x',n.start,mid),Node('b',raw[mid:n.end],'x',mid,n.end)]
        m=MultiResolution(coarse,ns)
        self.assertEqual(m.parents[n.id],['a','b']);self.assertEqual(m.search('快递',k=1),[n.id])
    def test_stable_ids(self):
        raw='## 第 1 页\nA 手机。\n';self.assertEqual(clause_nodes(raw,'x'),clause_nodes(raw,'x'))
if __name__=='__main__':unittest.main()
