import unittest,random
import numpy as np
from unified import UnifiedIndex,Weights,compact
from lager_r11 import R11Index,prefix,Quantized,Spatial,LIB
class R11Tests(unittest.TestCase):
 def test_prefix(self):
  rng=np.random.default_rng(13)
  for n in (1,64,65,1000,10000):
   for s in (rng.normal(size=n),rng.integers(0,5,n).astype(float),np.zeros(n)):
    tie=rng.permutation(n).astype(np.int64)
    for k in (1,10,64,n):
     self.assertTrue(np.array_equal(prefix(s,tie,k),np.lexsort((tie,-s))[:k]))
 def test_bound(self):
  r=np.random.default_rng(11);a=r.normal(size=(1234,384)).astype(np.float32)
  a/=np.linalg.norm(a,axis=1,keepdims=True);q=r.normal(size=384).astype(np.float32);q/=np.linalg.norm(q)
  x=Quantized(a);self.assertTrue(np.all(x.bounds(q,1)>=np.maximum(a@q,0)))
  t=Spatial(a,64)
  for j in range(len(t.children)):
   self.assertGreaterEqual(t.bound(j,q.astype(float),float(np.linalg.norm(q.astype(float))),1,{}),float(np.maximum(a[t.group(j)]@q,0).max()))
 def test_exact_reference(self):
  rng=np.random.default_rng(34);r=random.Random(54)
  for n in (1,65,127,513):
   rs=[{'id':f'{i:04d}','type':'lemma' if i>2 and i%3==0 else 'rule','statement':' '.join(r.choices(['alpha','beta','gamma','delta','omega'],k=r.randrange(1,10))),'dependencies':r.sample([f'{j:04d}' for j in range(i)],2) if i>2 and i%3==0 else []} for i in range(n)]
   for a in (rng.normal(size=(n,12)).astype(np.float32),np.ones((n,12),dtype=np.float32)):
    for w in (Weights(1,.2,.4,.3),Weights(0,1,1,1),Weights(1,0,0,0)):
     q=rng.normal(size=12).astype(np.float32)
     ref=UnifiedIndex(rs,w,vectors=a,encode_query=lambda _:q)
     x=R11Index(rs,w,vectors=a,encode_query=lambda _:q,leaf_size=32)
     for b in (2,500,2000,None):
      opts=dict(budget=b,facets={'a':['0000'],'b':[f'{n-1:04d}']})
      o=ref.search('alpha gamma',**opts);z=x.search('alpha gamma',**opts)
      for key in ('selected','evidence','evidence_chars','missing_dependencies','covered_facets','uncovered_facets'):self.assertEqual(o[key],z[key],(n,b,w,key,z['stats']))
 def test_progressive_clusters(self):
  rng=np.random.default_rng(42);d=48;n=16000
  a=rng.normal(size=(n,d)).astype(np.float32);a/=np.linalg.norm(a,axis=1,keepdims=True)
  q=rng.normal(size=d).astype(np.float32);q/=np.linalg.norm(q)
  a[:12]=q+rng.normal(scale=.025,size=(12,d)).astype(np.float32)
  a[:12]/=np.linalg.norm(a[:12],axis=1,keepdims=True)
  rs=[{'id':f'r{i:06d}','type':'fact','statement':'rare alpha '+('x'*80) if i<12 else 'ordinary '+('x'*80)} for i in range(n)]
  x=R11Index(rs,Weights(1,.4,0,0),vectors=a,encode_query=lambda _:q,leaf_size=128)
  ref=UnifiedIndex(rs,Weights(1,.4,0,0),vectors=a,encode_query=lambda _:q).search('rare alpha',budget=1200);z=x.search('rare alpha',budget=1200)
  self.assertEqual(ref['selected'],z['selected']);self.assertEqual(ref['evidence'],z['evidence'])
if __name__=='__main__':unittest.main()

class ServiceTests(unittest.TestCase):
 def test_context_and_update(self):
  from r11_service import R11Service
  rs=[{'id':'r','type':'rule','statement':'borrow item'},{'id':'f','type':'fact','statement':'close at six'},{'id':'l','type':'lemma','statement':'borrow deadline','dependencies':['r','f'],'related_rules':['r']}]
  s=R11Service(rs,Weights(0,1,0,0))
  ref=s.search('deadline');self.assertEqual({r['id'] for r in ref['evidence']},{'r','f','l'})
  d=s.expand('deadline',known_evidence=['r','f'],snapshot=s.version)
  self.assertEqual({r['id'] for r in d['evidence']},{'l'});self.assertTrue(d['context_reused'])
  old=s.version;s.update(upserts=[{'id':'f','type':'fact','statement':'close at seven'}])
  self.assertNotEqual(old,s.version);self.assertFalse(s.expand('deadline',known_evidence=['r','f'],snapshot=old)['context_reused'])
  self.assertEqual(len(s.resolve(['l'])['evidence']),3)
  m=s.search_multi(['deadline','deadline']);self.assertEqual(len(m['evidence']),3);self.assertEqual(len(m['queries']),2)
  self.assertEqual(len(s.tools()),6)
 def test_persistent_embedding_and_mmap(self):
  import tempfile
  from r11_service import R11Service
  with tempfile.TemporaryDirectory() as d:
   from pathlib import Path
   seen=[]
   def enc(xs):
    seen.extend(xs);return [[1,0] if 'alpha' in x else [0,1] for x in xs]
   rs=[{'id':'a','type':'fact','statement':'alpha'},{'id':'b','type':'fact','statement':'beta'}]
   opts=dict(model_identity='test',encode=enc,encode_query=lambda q:[1,0],cache=Path(d)/'e',storage=Path(d)/'v')
   a=R11Service(rs,Weights(1,1,0,0),**opts)
   old=a.search('alpha',budget=500);self.assertIsInstance(a.snapshot.index.vectors,np.memmap)
   b=R11Service(rs,Weights(1,1,0,0),**opts)
   self.assertEqual(old['evidence'],b.search('alpha',budget=500)['evidence']);self.assertEqual(len(seen),2)
   b.update(upserts=[{'id':'a','type':'fact','statement':'alpha updated'}]);self.assertEqual(len(seen),3)
   b.update(deletes=['b']);self.assertEqual(len(seen),3)

class TopKTests(unittest.TestCase):
 def test_order_and_ties(self):
  r=np.random.default_rng(24)
  for d in (12,384):
   a=r.normal(size=(1000,d)).astype(np.float32);a/=np.linalg.norm(a,axis=1,keepdims=True);q=a[0].copy()
   for tied in (False,True):
    if tied:a[:64]=q
    x=Quantized(a);tie=r.permutation(len(a)).astype(np.int64)
    for k in (1,20,1000):
     ids,stats=x.topk(a,q,k,tie,strategy="interval")
     self.assertTrue(np.array_equal(ids,prefix((a@q).astype(float),tie,k)),(d,tied,k))
 def test_payload(self):
  from lager_r11 import PayloadView
  r={'id':'r','type':'passage','statement':'alpha','source_references':[{'quote':'alpha','start':0,'end':5}]}
  x=R11Index([r],Weights(0,1,0,0),view='concise');old=UnifiedIndex([r],Weights(0,1,0,0),view='concise')
  self.assertEqual(list(x.payload),old.payload);self.assertEqual(x.search('alpha')['evidence'],old.search('alpha')['evidence'])
