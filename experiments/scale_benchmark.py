"""Synthetic scalability diagnostics. No private corpus, no query encoder.
Run on a single BLAS thread for repeatability. Budget is experimental only.
"""
import sys,json,time,statistics,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scalable_dense import DenseIndex
from bounded_index import BoundedIndex

def timed(fn,reps=7):
    y=fn();times=[]
    for _ in range(reps):
        t=time.perf_counter();y=fn();times.append((time.perf_counter()-t)*1000)
    return y,statistics.median(times)
r=np.random.default_rng(42);d=384;budget=2400
rows=[]
for n in (10000,100000,1000000):
    a=r.standard_normal((n,d),dtype=np.float32)
    v=r.standard_normal(d,dtype=np.float32)
    nodes=[SimpleNamespace(id=str(i),text="x"*120) for i in range(n)]
    t=time.perf_counter();idx=DenseIndex(nodes,a,lambda q:v);build=(time.perf_counter()-t)*1000
    del a,nodes
    def old():
        s=idx.scores("q")
        order=sorted(range(n),key=lambda i:(-float(s[i]),idx.ids[i]))
        return idx.pack(order,budget)
    def new():return idx.select(idx.scores("q"),budget)
    x,t0=timed(old,3);y,t1=timed(new)
    assert x==y
    row={"n":n,"distribution":"isotropic","old_ms":t0,"adaptive_ms":t1,"identical":x==y,"build_ms":build,"matrix_bytes":idx.a.nbytes}
    print(row,flush=True);rows.append(row)
    del idx;gc.collect()
# Construct well-separated semantic neighborhoods; this is intentionally favorable,
# and is NOT evidence that arbitrary text embeddings have this geometry.
for n in (100000,1000000):
    groups=np.array_split(np.arange(n),200)
    centers=r.standard_normal((len(groups),d),dtype=np.float32)
    centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    a=np.empty((n,d),dtype=np.float32)
    for j,g in enumerate(groups):
        a[g]=centers[j]+.005*r.standard_normal((len(g),d),dtype=np.float32)
    v=centers[0]
    nodes=[SimpleNamespace(id=str(i),text="x"*120) for i in range(n)]
    idx=DenseIndex(nodes,a,lambda q:v);del a,nodes
    t=time.perf_counter();b=BoundedIndex(idx,groups);build=(time.perf_counter()-t)*1000
    q=idx.vector("q").astype(np.float64)
    def reference():
        s=np.einsum("ij,j->i",idx.a,q,dtype=np.float64,optimize=False)
        return idx.select(s,budget)
    x,t0=timed(reference,3);(y,stats),t1=timed(lambda:b.search("q",budget))
    assert x==[i for i,_ in y]
    row={"n":n,"distribution":"well_separated_synthetic_clusters","exact_reference_ms":t0,"bounded_ms":t1,"identical":True,"bound_build_ms":build,**stats}
    print(row,flush=True);rows.append(row)
    del idx,b;gc.collect()
Path(__file__).with_name("scale_benchmark_results.json").write_text(json.dumps({"dimensions":d,"budget_chars":budget,"note":"Synthetic vectors; no encoder, citation assembly, network or generation. Results hardware-specific. Bound test deliberately favorable.","rows":rows},indent=2)+"\n")
