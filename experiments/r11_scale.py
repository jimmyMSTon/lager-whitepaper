"""Compare identical R10/R11 objectives, not full-sort-only or ANN top-k latency."""
import sys,time,statistics,json,gc
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unified import UnifiedIndex,Weights
from lager_r11 import R11Index,LIB
def records(n):
 r=[{'id':f'r{i:08d}','type':'rule','statement':'zephyr calibration equipment procedure','conditions':['authorized'],'source_references':[{'document':'fictional','page':i+1,'original_text':'equipment procedure'}]} for i in range(16)]
 r.extend({'id':f'l{i:08d}','type':'lemma','statement':'zephyr calibration equipment requirements','dependencies':[f'r{i:08d}',f'r{i+8:08d}']} for i in range(8))
 r.extend({'id':f'f{i:08d}','type':'fact','statement':'general catalog archive record'} for i in range(n-24))
 return r
def eq(a,b):
 for k in ('selected','evidence','evidence_chars','missing_dependencies','covered_facets','uncovered_facets'):assert a[k]==b[k],(k,a['selected'],b['selected'],b['stats'])
def bench(x,p,mode,q,opts,reps=7):
 eq(x.search(q,**opts),p.search(q,**opts));old=[];new=[]
 for j in range(reps):
  for obj,ls in ((x,old),(p,new)) if j%2==0 else ((p,new),(x,old)):
   t=time.perf_counter();z=obj.search(q,**opts);ls.append((time.perf_counter()-t)*1000)
   if obj is x:o=z
   else:r=z
  eq(o,r)
 return dict(n=x.n,mode=mode,r10_ms=statistics.median(old),r11_ms=statistics.median(new),r10_p95_ms=float(np.percentile(old,95)),r11_p95_ms=float(np.percentile(new,95)),identical=True,evidence=len(r['evidence']),stats=r['stats'])
def main():
 rng=np.random.default_rng(20261204);rows=[]
 for n in (10000,100000,1000000):
  rs=records(n);x=UnifiedIndex(rs,Weights(0,1,0,0),view='concise');del rs
  a=rng.standard_normal((n,384),dtype=np.float32)
  for j in range(0,n,25000):
   z=a[j:j+25000];z/=np.linalg.norm(z,axis=1,keepdims=True)
  q=rng.standard_normal(384,dtype=np.float32);q/=np.linalg.norm(q)
  a[:24]=q+.035*rng.standard_normal((24,384),dtype=np.float32);a[:24]/=np.linalg.norm(a[:24],axis=1,keepdims=True)
  p=R11Index.__new__(R11Index);p.__dict__.update(x.__dict__)
  x.vectors=p.vectors=a;x.encode_query=p.encode_query=lambda _:q
  t=time.perf_counter();p.prepare();build=time.perf_counter()-t
  print('build',n,build,flush=True)
  for mode,w,query in [('local',Weights(0,1,0,0),'zephyr calibration'),('broad',Weights(0,1,0,0),'catalog'),('mixed',Weights(1,.15,0,0),'zephyr calibration'),('joint',Weights(1,.15,.3,.2),'zephyr calibration')]:
   x.weights=p.weights=w
   row=bench(x,p,mode,query,dict(budget=4096,facets={'equipment':['l00000000']} if mode=='joint' else {}))
   row.update(additional_index_bytes=(p.quant.nbytes if p.quant is not None else 0)+(p.spatial.nbytes if p.spatial is not None else 0)+p.csr_off.nbytes+p.csr_edges.nbytes,index_build_s=build)
   print(json.dumps(row),flush=True);rows.append(row)
  if n==1000000:
   a[:24]=q;p.prepare();x.weights=p.weights=Weights(1,.15,0,0)
   row=bench(x,p,'identical_tie','zephyr calibration',dict(budget=4096),5)
   print(json.dumps(row),flush=True);rows.append(row)
  del p,x,a;gc.collect()
 Path(__file__).with_name('r11_scale_results.json').write_text(json.dumps({'note':'Synthetic R10/R11 full evidence comparison; 384-d, common 4096-character evidence budget, no encoder/network/generation; seven alternating runs, five for tie; R10 and R11 share immutable base data. Extra array sizes exclude Python object overhead.','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
