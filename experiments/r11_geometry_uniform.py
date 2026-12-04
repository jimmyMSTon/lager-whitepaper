"""Favorable uniform-cost synthetic evidence fixture for the spatial certificate."""
import sys,time,json,gc
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unified import UnifiedIndex,Weights,compact
from lager_r11 import R11Index
from r11_scale import bench
def main():
 r=np.random.default_rng(97);rows=[]
 for n in (100000,1000000):
  d=384;q=r.normal(size=d).astype(np.float32);q/=np.linalg.norm(q)
  centers=r.normal(size=(128,d)).astype(np.float32);centers/=np.linalg.norm(centers,axis=1,keepdims=True)
  a=np.empty((n,d),dtype=np.float32)
  for i in range(0,n,25000):
   k=min(25000,n-i);z=centers[r.integers(0,128,k)]+.008*r.normal(size=(k,d)).astype(np.float32);a[i:i+k]=z/np.linalg.norm(z,axis=1,keepdims=True)
  for i,t in enumerate(np.linspace(.995,.88,24)):
   z=r.normal(size=d).astype(np.float32);z-=q*float(z@q);z/=np.linalg.norm(z);a[i]=t*q+np.sqrt(1-t*t)*z
  rs=[{'id':f'f{i:08d}','type':'fact','statement':'zephyr equipment' if i<24 else 'normal equipment'} for i in range(n)]
  x=UnifiedIndex(rs,Weights(1,.0001,0,0));del rs
  x.vectors=a;x.encode_query=lambda _:q
  y=R11Index.__new__(R11Index);y.__dict__.update(x.__dict__);y.prepare()
  budget=1+20*int(x.cost[0]);assert np.all(x.cost==x.cost[0])
  row=bench(x,y,'uniform_clustered','zephyr',dict(budget=budget));row['budget']=budget
  print(json.dumps(row),flush=True);rows.append(row)
  del y,x,a;gc.collect()
 Path(__file__).with_name('r11_geometry_uniform_results.json').write_text(json.dumps({'note':'Explicit favorable synthetic 128-cluster geometry and 24 distinct lexical seed nodes, uniform serialized evidence cost; budget chosen for 20 equal-cost records. Not a general complexity or production result.','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
