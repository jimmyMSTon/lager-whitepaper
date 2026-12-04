import unittest
import numpy as np
from engine import Node
from scalable_dense import DenseIndex
from bounded_index import BoundedIndex

class Bounds(unittest.TestCase):
    def test_random_and_ties(self):
        r=np.random.default_rng(31)
        for a in (r.normal(size=(513,16)).astype("f"),np.ones((513,16),dtype="f")):
            nodes=[Node(str(i),"x"*int(r.integers(1,50)),"s",None,None) for i in range(len(a))]
            v=r.normal(size=16).astype("f")
            d=DenseIndex(nodes,a,lambda q:v)
            b=BoundedIndex(d,np.array_split(r.permutation(len(a)),11))
            scores=np.einsum("ij,j->i",d.a,d.vector("q").astype(np.float64),dtype=np.float64,optimize=False)
            for budget in (None,0,1,50,180,2400):
                out,stats=b.search("q",budget)
                self.assertEqual([i for i,s in out],d.select(scores,budget))
                np.testing.assert_allclose([s for i,s in out],[scores[i] for i,s in out],rtol=1e-5,atol=1e-6)
    def test_prune(self):
        a=np.vstack((np.tile([1.,0.],(100,1)),np.tile([-1.,0.],(100,1))))
        nodes=[Node(str(i),"xx","s",None,None) for i in range(200)]
        d=DenseIndex(nodes,a,lambda q:[1.,0.])
        b=BoundedIndex(d,[list(range(100)),list(range(100,200))])
        out,stats=b.search("q",10)
        self.assertEqual([i for i,s in out],d.select(d.scores("q"),10))
        self.assertEqual(stats["vectors_scored"],100)
    def test_partition(self):
        d=DenseIndex([Node("a","x","s",None,None)],[[1.,0.]],lambda q:[1.,0.])
        with self.assertRaises(ValueError):BoundedIndex(d,[[0],[0]])

    def test_semantic_partition(self):
        from bounded_index import semantic_partitions
        r=np.random.default_rng(91)
        a=r.normal(size=(1000,32)).astype("f")
        nodes=[Node(str(i),"x"*int(r.integers(1,15)),"s",None,None) for i in range(len(a))]
        d=DenseIndex(nodes,a,lambda q:r.normal(size=32).astype("f"))
        b=BoundedIndex(d,semantic_partitions(d,37))
        for _ in range(10):
            v=d.vector("q")
            scores=np.einsum("ij,j->i",d.a,v.astype(np.float64),dtype=np.float64,optimize=False)
            got,stats=b.select_vector(v,100)
            self.assertEqual([i for i,s in got],d.select(scores,100))
