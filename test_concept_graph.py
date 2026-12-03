import unittest
from engine import Engine, Node
from concept_graph import ConceptGraph

def node(i,text):
    return Node(i,text,"demo",0,len(text))

class ConceptGraphTest(unittest.TestCase):
    def setUp(self):
        self.base=Engine([node("food","学校规定食物入校需要符合食品要求"),node("device","电子设备不得私自使用"),node("discipline","处分程序及纪律规定"),node("both","电子设备违规视情节给予纪律处分")])
        self.g=ConceptGraph(self.base)
    def test_alias(self):
        self.assertEqual(self.g.search("零食",k=1).selected,["food"])
    def test_traditional(self):
        self.assertIn("device",self.g.search("手提電話",k=1).topics)
        self.assertTrue(self.g.search("手提電話",k=1).selected)
    def test_topic_and_consequence(self):
        r=self.g.search("平板处罚",k=2)
        self.assertIn("both",r.selected)
        self.assertIn("device",r.topics)
    def test_no_fabricated_authority(self):
        r=self.g.search("零食",k=1)
        self.assertEqual(self.base.nodes[r.selected[0]].text,"学校规定食物入校需要符合食品要求")
    def test_empty(self):
        self.assertEqual(self.g.search(" ").selected,[])
    def test_no_hard_exclusion(self):
        r=self.g.search("手机处分")
        self.assertIn("discipline",r.selected)

if __name__=="__main__":unittest.main()
