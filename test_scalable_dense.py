import unittest,tempfile
import numpy as np
from engine import Node
from scalable_dense import DenseIndex
from serving_r6 import RetrievalService
from runtime_adapter import SourceDocument

class DenseEquivalence(unittest.TestCase):
    def test_budget_and_ties(self):
        rng=np.random.default_rng(42)
        for n in (0,1,63,64,65,129,1000):
            lengths=rng.integers(1,101,size=n)
            nodes=[Node(str(i),"x"*int(c),"s",None,None) for i,c in enumerate(lengths)]
            x=DenseIndex(nodes,np.ones((n,2)),lambda q:[1,0])
            for scores in (rng.normal(size=n).astype("f"),rng.integers(-3,4,size=n).astype("f"),np.zeros(n,dtype="f")):
                full=sorted(range(n),key=lambda i:(-float(scores[i]),nodes[i].id))
                for b in (None,-1,0,1,50,100,2400,100000):
                    self.assertEqual(x.select(scores,b),x.pack(full,b),(n,b))
    def test_lazy_and_exact_source(self):
        body="A Example one.\n\nB Example two.\n"
        d=SourceDocument("d","s",body,"r",(("c",0,len(body)),))
        with tempfile.TemporaryDirectory() as root:
            s=RetrievalService([d],"m",lambda xs:np.ones((len(xs),2)),lambda q:[1,0],root)
            self.assertNotIn("alignment",s.__dict__)
            r=s.search("example",mode="dense",budget=20)
            self.assertEqual(len(r["evidence"]),1)
            self.assertEqual(r["evidence"][0]["evidence"]["status"],"exact")
            for name in ("base","graph","bridge","alignment"):self.assertNotIn(name,s.__dict__)
            s.search("example",mode="hybrid")
            self.assertNotIn("alignment",s.__dict__)

    def test_single_lazy_construction(self):
        from concurrent.futures import ThreadPoolExecutor
        body="A Example one.\n\nB Example two.\n"
        d=SourceDocument("d","s",body,"r",(("c",0,len(body)),))
        with tempfile.TemporaryDirectory() as root:
            s=RetrievalService([d],"m",lambda xs:np.ones((len(xs),2)),lambda q:[1,0],root)
            with ThreadPoolExecutor(8) as ex:
                values=list(ex.map(lambda _:s.bounded,range(16)))
            self.assertTrue(all(x is values[0] for x in values))
