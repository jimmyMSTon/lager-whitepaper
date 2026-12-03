import unittest
from engine import Node, Edge, Engine, terms, exact_dense

def node(i,t,kind="rule",deps=()):
    return Node(i,t,"synthetic",0,len(t),kind=kind,dependencies=deps)

class EngineTest(unittest.TestCase):
    def test_short_chinese(self):
        e=Engine([node("r1","禁止私藏手机"),node("r2","学生参加体育运动")])
        self.assertEqual(e.search("手机",k=1).selected,["r1"])
        self.assertEqual(terms("手机",2),["2:手机"])
        self.assertEqual(terms("手机",3),[])
    def test_multilevel_closure_and_edge_distinction(self):
        e=Engine([node("r1","手机上交"),node("r2","处置"),node("r3","例外"),node("l1","手机处罚","lemma",("r1","r2")),node("l2","特殊手机处罚","lemma",("l1","r3")),node("c1","案例","case")],[Edge("l2","c1","case_link")])
        self.assertEqual(e.closures["l2"],("r1","r2","r3"))
        self.assertNotIn("c1",e.closures["l2"])
        self.assertIn("c1",e.search("特殊手机处罚").relation_candidates["l2"])
    def test_dag_cycle(self):
        with self.assertRaises(ValueError):
            Engine([node("l1","甲","lemma",("l2",)),node("l2","乙","lemma",("l1",))])
    def test_missing(self):
        e=Engine([node("l1","手机例外","lemma",("missing",))])
        self.assertEqual(e.search("手机",k=1).missing_dependencies["l1"],("missing",))
    def test_case_not_source(self):
        e=Engine([node("c","手机","case"),node("l","手机处罚","lemma",("c",))])
        self.assertEqual(e.closures["l"],())
        self.assertEqual(e.missing["l"],("c",))
    def test_dense_and_reranking(self):
        ns=[node("x","甲"),node("y","乙")]
        e=Engine(ns,dense=exact_dense(ns,[[1.,0.],[0.,1.]],lambda q:[1.,0.]))
        self.assertEqual(e.search("query",k=1).selected,["x"])
        self.assertEqual(e.search("query",k=1,rerank=lambda q,ns:[("x",0.),("y",1.)]).selected,["y"])
    def test_evidence_bundle_and_facets(self):
        e=Engine([node("r1","手机上交"),node("r2","处置"),node("l1","手机处罚","lemma",("r1","r2"))])
        result=e.search("手机处罚",k=1,facets={"行为":["r1"],"后果":["r2"],"例外":["missing"]})
        bundle=e.evidence_bundle(result)
        self.assertEqual(result.selected,["l1"])
        self.assertEqual([n.id for n in bundle["original_sources"]],["r1","r2"])
        self.assertEqual(bundle["covered_facets"],("后果","行为"))
        self.assertEqual(bundle["uncovered_facets"],("例外",))
    def test_empty(self):
        self.assertEqual(Engine([node("r","手机")]).search(" ").selected,[])
    def test_k(self):
        self.assertEqual(Engine([node("r","手机")]).search("手机",k=0).selected,[])

if __name__=="__main__":unittest.main()
