import asyncio, unittest
from engine import Node
from runtime_adapter import SourceDocument,evidence_anchor,TurnRetrieval
class TestAnchor(unittest.TestCase):
 def test_cross_chunk(self):
  doc=SourceDocument("D","path","手机须上交","r",(("c1",0,2),("c2",2,5)))
  n=Node("new","手机须上交","path",0,5)
  a=evidence_anchor(n,doc)
  self.assertEqual(a["status"],"exact");self.assertEqual(a["chunk_ids"],["c1","c2"])
 def test_wrong_body(self):
  doc=SourceDocument("D","path","手机须上交","r",())
  self.assertEqual(evidence_anchor(Node("n","不必上交","path",0,4),doc)["status"],"source_mismatch")
 def test_partial(self):
  doc=SourceDocument("D","path","手机须上交","r",(("c1",0,2),))
  self.assertEqual(evidence_anchor(Node("n","手机须上交","path",0,5),doc)["uncovered_spans"],[(2,5)])
class TestReuse(unittest.IsolatedAsyncioTestCase):
 async def test_reuse(self):
  c=TurnRetrieval();calls=[]
  async def work():
   calls.append(1);await asyncio.sleep(.001);return "ok"
  self.assertEqual(await asyncio.gather(*[c.search("手机","r","o",work) for _ in range(3)]),["ok"]*3)
  self.assertEqual(await c.search("手机","r","o",work),"ok");self.assertEqual(len(calls),1)
  await c.search("手机","r2","o",work);await c.search("手机","r2","different",work)
  self.assertEqual(len(calls),3)
 async def test_failure(self):
  c=TurnRetrieval();calls=[]
  async def work():
   calls.append(1);raise ValueError("example")
  for _ in range(2):
   with self.assertRaises(ValueError):await c.search("q","r","o",work)
  self.assertEqual(len(calls),2)

class TestIndexedAnchors(unittest.TestCase):
 def test_random_intersections(self):
  import random
  r=random.Random(11);body="x"*1000
  chunks=tuple((str(i),x:=r.randrange(1000),min(1000,x+r.randrange(1,200))) for i in range(500))
  doc=SourceDocument("D","s",body,"r",chunks)
  for _ in range(200):
   a=r.randrange(999);b=r.randrange(a+1,1001)
   expected=[i for x,y,i in sorted((max(a,x),min(b,y),i) for i,x,y in chunks if max(a,x)<min(b,y))]
   self.assertEqual(evidence_anchor(Node("n",body[a:b],"s",a,b),doc)["chunk_ids"],expected)
