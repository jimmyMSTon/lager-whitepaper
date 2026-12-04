import importlib.util,unittest
import numpy as np
from engine import Node
from scalable_dense import DenseIndex
from ann_index import ANNIndex,ANNConfig

@unittest.skipUnless(importlib.util.find_spec("faiss"),"optional Faiss not installed")
class ANNTest(unittest.TestCase):
    def test_expansion_and_fallback(self):
        import faiss
        faiss.omp_set_num_threads(1)
        r=np.random.default_rng(42)
        nodes=[Node(str(i),"xx","s",None,None) for i in range(200)]
        d=DenseIndex(nodes,r.normal(size=(200,32)).astype("f"),lambda q:np.ones(32))
        a=ANNIndex(d,ANNConfig(16,80,64,4))
        out,stats=a.search("q",40)
        self.assertEqual(len(out),20)
        self.assertGreater(stats["rounds"],1)
        self.assertEqual(len({i for i,s in out}),20)
        full,stats=a.search("q",None)
        self.assertFalse(stats["approximate"])
        self.assertEqual([i for i,s in full],d.select(d.scores("q"),None))
        full,stats=a.search("q",1000)
        self.assertFalse(stats["approximate"])
        self.assertEqual(len(full),200)
