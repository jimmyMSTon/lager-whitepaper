"""Public synthetic HNSW comparison. Experimental parameters, not runtime defaults."""
import sys,json,time,statistics
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np,faiss
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scalable_dense import DenseIndex
from ann_index import ANNIndex,ANNConfig
r=np.random.default_rng(2026);N=100000;D=384
# Isotropic vectors are difficult for ANN; measure recall rather than assuming it.
a=r.standard_normal((N,D),dtype=np.float32);queries=r.standard_normal((32,D),dtype=np.float32)
nodes=[SimpleNamespace(id=str(i),text="x"*120) for i in range(N)]
d=DenseIndex(nodes,a,lambda q:queries[int(q)]);del a,nodes
faiss.omp_set_num_threads(4)
t=time.perf_counter();idx=ANNIndex(d,ANNConfig(32,100,128,64));build=time.perf_counter()-t
exact_times=[];refs=[]
for j in range(len(queries)):
    q=str(j)
    t=time.perf_counter();ref=d.select(d.scores(q),2400);exact_times.append((time.perf_counter()-t)*1000)
    refs.append(set(ref))
rows=[]
for effort in (128,512,2048,8192):
    idx.config=replace(idx.config,query_effort=effort)
    ann_times=[];rec=[];hits=[];c=[]
    for j,ref in enumerate(refs):
        t=time.perf_counter();out,stats=idx.search(str(j),2400);ann_times.append((time.perf_counter()-t)*1000)
        got={i for i,s in out};rec.append(len(got.intersection(ref))/len(ref));hits.append(got==ref);c.append(stats["candidate_count"])
    row={"config":vars(idx.config),"ann_p50_ms":statistics.median(ann_times),"nearest_neighbor_recall":statistics.mean(rec),"all_neighbors_recovered":statistics.mean(hits),"median_candidates":statistics.median(c)}
    print(json.dumps(row),flush=True);rows.append(row)
result={"N":N,"d":D,"queries":len(queries),"distribution":"isotropic synthetic random vectors","build_seconds":build,"exact_p50_ms":statistics.median(exact_times),"rows":rows,"note":"Vector nearest-neighbor recall, not semantic evidence recall. No encoder or serving overhead."}
print(json.dumps(result),flush=True)
Path(__file__).with_name("ann_benchmark_results.json").write_text(json.dumps(result,indent=2)+"\n")
