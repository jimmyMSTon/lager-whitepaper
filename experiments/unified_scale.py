"""Synthetic typed-record scale test. Query, sizes and budgets are experimental only.
Run: OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/unified_scale.py
"""
import sys,time,statistics,json,gc
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unified import UnifiedIndex,Weights,compact

def timed(fn,reps=7):
    y=fn();t=[]
    for _ in range(reps):
        a=time.perf_counter();y=fn();t.append((time.perf_counter()-a)*1000)
    return y,statistics.median(t)

def records(n):
    r=[{'id':f'r{i:08d}','type':'rule','statement':'zephyr calibration equipment procedure','conditions':['authorized'], 'source_references':[{'document':'fictional','page':i+1,'original_text':'equipment procedure'}]} for i in range(16)]
    r.extend({'id':f'l{i:08d}','type':'lemma','statement':'zephyr calibration equipment requirements','dependencies':[f'r{i:08d}',f'r{i+8:08d}']} for i in range(8))
    r.extend({'id':f'f{i:08d}','type':'fact','statement':'general catalog archive record'} for i in range(n-24))
    return r

def full_sort_reference(x,q,budget):
    # Same relevance-only objective, same closure costs, full-array ranking.
    score,idf,active,upper=x._full_bounds(q,{})
    order=active[np.lexsort((x.tie[active],-score[active]))]
    used=set();selected=[];cost=1
    for i in order:
        if budget-cost<x.min_cost:break
        if i in used:continue
        cl,missing=x.closure(int(i));delta=sum(int(x.cost[j]) for j in cl-used)
        if cost+delta<=budget:used.update(cl);cost+=delta;selected.append(x.ids[i])
    return selected

r=np.random.default_rng(20261204);rows=[]
for n in (10000,100000,1000000):
    t=time.perf_counter();rs=records(n)
    x=UnifiedIndex(rs,Weights(0,1,0,0),view='concise');build=time.perf_counter()-t
    del rs
    q='zephyr calibration';budget=4096
    o,local=timed(lambda:x.search(q,budget=budget))
    ref,old=timed(lambda:full_sort_reference(x,q,budget))
    assert ref==o['selected'];assert o['stats']['query_local']
    assert all(set(e.get('dependencies',[]))<={a['id'] for a in o['evidence']} for e in o['evidence'])
    broad,bt=timed(lambda:x.search('catalog',budget=budget),3)
    assert broad['selected']==full_sort_reference(x,'catalog',budget)
    row={'n':n,'build_seconds':build,'selective_ms':local,'full_array_selective_ms':old,'selective_eligible':o['stats']['eligible'],'selective_evaluated':o['stats']['evaluated'],'selected':len(o['selected']),'evidence_records':len(o['evidence']),'evidence_chars':o['evidence_chars'],'broad_ms':bt,'broad_eligible':broad['stats']['eligible'],'broad_query_local':broad['stats']['query_local'],'identical_to_full_sort':True}
    # Actual mixed dense+lexical+typed-closure retrieval on the same records.
    # Vectors are artificial, with the target 24 records deliberately aligned.
    a=r.standard_normal((n,384),dtype=np.float32)
    for start in range(0,n,50000):
        z=a[start:start+50000];z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    v=r.standard_normal(384,dtype=np.float32);v/=np.linalg.norm(v)
    a[:24]=v
    x.vectors=a;x.encode_query=lambda q:v;x.weights=Weights(1,.15,0,0)
    o,dt=timed(lambda:x.search(q,budget=budget),5)
    ref,dr=timed(lambda:full_sort_reference(x,q,budget),3)
    assert ref==o['selected']
    row.update(dense_mixed_ms=dt,dense_full_sort_ms=dr,dense_evaluated=o['stats']['evaluated'],dense_evidence_records=len(o['evidence']),dense_identical=True)
    print(json.dumps(row),flush=True);rows.append(row)
    del x,a;gc.collect()
Path(__file__).with_name('unified_scale_results.json').write_text(json.dumps({'note':'Synthetic typed records, fixed 24 selective matches and broad catalog query. Budget 4096 serialized evidence characters; artificial normalized 384-d vectors, excludes model inference. Exact same relevance and closure feasibility for both paths. Not semantic accuracy or production latency.','rows':rows},indent=2)+'\n')
