"""Structured synthetic geometry; identical full evidence objective."""
import sys,time,statistics,json,gc
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unified import UnifiedIndex,Weights
from lager_r11 import R11Index
from r11_scale import records,bench
def main():
 rng=np.random.default_rng(20261205);rows=[]
 for n in (100000,1000000):
  d=384
  q=rng.normal(size=d).astype(np.float32);q/=np.linalg.norm(q)
  centers=rng.normal(size=(128,d)).astype(np.float32);centers/=np.linalg.norm(centers,axis=1,keepdims=True)
  a=np.empty((n,d),dtype=np.float32)
  for j in range(0,n,25000):
   size=min(25000,n-j);z=centers[rng.integers(0,len(centers),size)]+.012*rng.normal(size=(size,d)).astype(np.float32)
   a[j:j+size]=z/np.linalg.norm(z,axis=1,keepdims=True)
  # Distinct seed scores, with lexical hits and vector affinity. All other
  # records have unrelated cluster centers. This is a favorable, explicit fixture.
  for i,t in enumerate(np.linspace(.995,.88,24)):
   z=rng.normal(size=d).astype(np.float32);z-=q*float(z@q);z/=np.linalg.norm(z)
   a[i]=t*q+np.sqrt(1-t*t)*z
  w=Weights(1,.0001,0,0);rs=records(n);x=UnifiedIndex(rs,w,view='concise');del rs
  x.vectors=a;x.encode_query=lambda _:q
  y=R11Index.__new__(R11Index);y.__dict__.update(x.__dict__);t=time.perf_counter();y.prepare();build=time.perf_counter()-t
  row=bench(x,y,'clustered_mixed','zephyr calibration',dict(budget=4096));row['build_s']=build
  print(json.dumps(row),flush=True);rows.append(row);del y,x,a;gc.collect()
 Path(__file__).with_name('r11_geometry_results.json').write_text(json.dumps({'note':'Favorable synthetic clustered vectors, 24 distinct aligned lexical seed records; same result check; not arbitrary data distribution or real semantic retrieval.','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
