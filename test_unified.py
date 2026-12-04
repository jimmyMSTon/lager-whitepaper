import unittest,random
import numpy as np
from unified import UnifiedIndex,Weights,compact

class TestUnified(unittest.TestCase):
 def test_closure_and_budget(self):
  rs=[{'id':'r','type':'rule','statement':'equipment return','conditions':['authorized'],'exceptions':['emergency'],'source_references':[{'document':'fictional','original_text':'return equipment'}]}, {'id':'l','type':'lemma','statement':'equipment return deadline','dependencies':['r'],'full_formalization':{'scope':'core only'}},{'id':'c','type':'case','statement':'equipment case','dependencies':['r'],'related_rules':['r']}]
  x=UnifiedIndex(rs,Weights(0,1,1,1));r=x.search('deadline',facets={'rule':['l']});self.assertEqual(set(r['selected']),{'l'});self.assertEqual({e['id'] for e in r['evidence']},{'r','l'});self.assertEqual(r['evidence_chars'],len(compact(r['evidence'])));self.assertEqual(x.search('deadline',budget=r['evidence_chars']-1)['evidence'],[]);self.assertEqual(x.closure(2)[0],{2})
 def test_missing_and_cycle(self):
  rs=[{'id':'l','type':'lemma','statement':'foo','dependencies':['unknown','c']},{'id':'c','type':'case','statement':'other'}];x=UnifiedIndex(rs,Weights(0,1,1,1));self.assertEqual(x.search('foo')['missing_dependencies'],{'l':['c','unknown']});rs[0]['dependencies']=['l'];self.assertRaises(ValueError,UnifiedIndex,rs,Weights(0,1,1,1))
 def test_reference(self):
  r=random.Random(9);g=np.random.default_rng(12)
  for n in (1,63,65,129,350):
   rs=[]
   for i in range(n):
    rs.append({'id':str(i),'type':'lemma' if i>2 and i%3==0 else 'rule','statement':' '.join(r.choices(['alpha','beta','gamma','delta','omega'],k=r.randrange(1,10))), 'dependencies':r.sample([str(j) for j in range(i)],min(i,2)) if i>2 and i%3==0 else []})
   for v in (g.normal(size=(n,12)),np.ones((n,12))):
    x=UnifiedIndex(rs,Weights(1,1,.4,.3),vectors=v,encode_query=lambda q:np.ones(12))
    for b in (2,200,500,1600,6000,None):
     opts={'budget':b,'facets':{'a':['0'],'b':[str(n-1)]}}
     a=x.search('alpha gamma',**opts);c=x.search('alpha gamma',**opts,reference=True)
     self.assertEqual(a['selected'],c['selected'],(n,b));self.assertEqual(a['evidence'],c['evidence']);self.assertEqual(a['missing_dependencies'],c['missing_dependencies'])
     if b is not None:self.assertLessEqual(a['evidence_chars'],b)
if __name__=='__main__':unittest.main()

class TestService(unittest.TestCase):
 def test_persist(self):
  import tempfile
  from unified_service import KnowledgeService
  rs=[{'id':'r','type':'rule','statement':'alpha'}]
  with tempfile.TemporaryDirectory() as d:
   a=KnowledgeService(rs,Weights(1,1,0,0),model_identity='synthetic',encode=lambda xs:[[1.,0.]],encode_query=lambda q:[1.,0.],cache=d)
   b=KnowledgeService(rs,Weights(1,1,0,0),model_identity='synthetic',encode=lambda _:self.fail('reencoded'),encode_query=lambda q:[1.,0.],cache=d)
   self.assertEqual(a.search('alpha'),b.search('alpha'));self.assertEqual(b.get_record('r'),rs[0])

class TestConcise(unittest.TestCase):
 def test_reference_dedup(self):
  from unified_service import KnowledgeService
  ref={'document':'fictional','page':1,'original_text':'alpha'}
  rs=[{'id':'r','type':'rule','statement':'alpha','source_references':[ref]}, {'id':'l','type':'lemma','statement':'alpha beta','dependencies':['r'],'source_references':[ref]}]
  s=KnowledgeService(rs,Weights(0,1,0,0),view='concise');out=s.search('beta')
  byid={x['id']:x for x in out['evidence']};self.assertEqual(byid['l']['source_references'],[]);self.assertEqual(byid['l']['source_reference_links'],[{'source_record':'r','reference_index':0,'original_index':0}]);self.assertEqual(s.get_record('l')['source_references'],[ref]);self.assertEqual(byid['r']['source_references'],[ref])


class TestLocal(unittest.TestCase):
 def test_sparse_local_matches_reference(self):
  rs=[{'id':str(i),'type':'fact','statement':'generic archive entry'} for i in range(5000)]
  rs.extend([{'id':'r1','type':'rule','statement':'zephyr equipment'},{'id':'r2','type':'rule','statement':'zephyr calibration'},{'id':'l','type':'lemma','statement':'combined evidence','dependencies':['r1','r2']},{'id':'l2','type':'lemma','statement':'higher evidence','dependencies':['l']}])
  for w in (Weights(0,1,0,0),Weights(0,1,.5,.2),Weights(0,0,1,1)):
   x=UnifiedIndex(rs,w)
   for b in (200,1000,None):
    opts={'budget':b,'facets':{'a':['r2']}}
    a=x.search('zephyr',**opts);c=x.search('zephyr',**opts,reference=True)
    self.assertTrue(a['stats']['query_local']);self.assertEqual(a['selected'],c['selected']);self.assertEqual(a['evidence'],c['evidence'])
 def test_passage_quote_link(self):
  r={'id':'r','type':'passage','statement':'alpha','source_references':[{'quote':'alpha','start':0,'end':5}]}
  x=UnifiedIndex([r],Weights(0,1,0,0),view='concise');ref=x.search('alpha')['evidence'][0]['source_references'][0]
  self.assertEqual(ref,{'quote_from':'statement','start':0,'end':5})
