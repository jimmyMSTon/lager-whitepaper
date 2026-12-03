import tempfile,unittest
from pathlib import Path
import numpy as np
from index_snapshot import write_snapshot,load_snapshot
from runtime_adapter import SourceDocument,TurnRetrieval
from serving_r6 import RetrievalService
def doc(revision="r",body="## 第 1 页\nA 手机须上交。\nB 不得迟到。\n"):
    return SourceDocument("D","doc",body,revision,(("c",0,len(body)),))
def encode(texts):return np.array([[1.,0.] if "手机" in t else [0.,1.] for t in texts],dtype=np.float32)
class SnapshotTest(unittest.TestCase):
    def test_reuse_and_version(self):
        with tempfile.TemporaryDirectory() as d:
            p=write_snapshot(d,[doc()],"model-test",encode)
            q=write_snapshot(d,[doc()],"model-test",lambda _:self.fail("unexpected reencode"))
            self.assertEqual(p,q);self.assertEqual(len(load_snapshot(p,[doc()],"model-test")[0]),2)
            with self.assertRaises(ValueError):load_snapshot(p,[doc("r2")],"model-test")
            with self.assertRaises(ValueError):load_snapshot(p,[doc()],"model-other")
            with self.assertRaises(ValueError):load_snapshot(p,[doc(body="different")],"model-test")
    def test_invalid_vectors(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):write_snapshot(d,[doc()],"model-test",lambda _:np.zeros((1,2)))
class ServingTest(unittest.IsolatedAsyncioTestCase):
    async def test_turn(self):
        with tempfile.TemporaryDirectory() as d:
            s=RetrievalService([doc()],"model-test",encode,lambda q:[1.,0.],d)
            t=TurnRetrieval()
            a=await s.search_turn(t,"手机");b=await s.search_turn(t,"手机")
            self.assertEqual(a,b);self.assertEqual(t.events[-1]["reuse"],"cached")
            self.assertEqual(a["evidence"][0]["evidence"]["status"],"exact")
            self.assertIn("手机",a["evidence"][0]["evidence"]["quote"])
