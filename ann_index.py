"""Explicit optional ANN mode: HNSW candidate discovery + budget-adaptive exact reranking.

Faiss is an optional dependency. No ANN parameters are product defaults.
Approximate candidate discovery cannot certify global evidence completeness.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ANNConfig:
    neighbors:int
    construction_effort:int
    query_effort:int
    initial_candidates:int

class ANNIndex:
    def __init__(self,dense,config):
        import faiss
        if min(config.neighbors,config.construction_effort,config.query_effort,config.initial_candidates)<=0:
            raise ValueError("ANN experiment parameters must be positive")
        self.faiss=faiss;self.dense=dense;self.config=config
        self.index=faiss.IndexHNSWFlat(dense.a.shape[1],config.neighbors,faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction=config.construction_effort
        self.index.add(np.ascontiguousarray(dense.a))
    def search(self,q,budget):
        d=self.dense;n=len(d.ids)
        if not n:return [],{"approximate":True,"candidate_count":0,"total_vectors":0}
        v=d.vector(q)
        if budget is None:
            # No requested output budget: return the original exact full ordering.
            s=d.a@v
            return [(i,float(s[i])) for i in d.select(s,None)],{"approximate":False,"candidate_count":n,"total_vectors":n}
        if budget<d.min_length:return [],{"approximate":False,"candidate_count":0,"total_vectors":n}
        count=min(n,self.config.initial_candidates);seen=set();rounds=0
        while True:
            if count==n:
                # Exact fallback when the search needs the whole corpus.
                s=d.a@v
                return [(i,float(s[i])) for i in d.select(s,budget)],{"approximate":False,"candidate_count":n,"total_vectors":n,"rounds":rounds}
            params=self.faiss.SearchParametersHNSW()
            params.efSearch=max(self.config.query_effort,count)
            _,ids=self.index.search(np.ascontiguousarray(v.reshape(1,-1)),count,params=params)
            seen.update(int(i) for i in ids[0] if i>=0)
            g=np.array(sorted(seen),dtype=np.int64)
            s=d.a[g]@v
            order=g[np.lexsort((d.tie[g],-s))]
            chosen=d.pack(order,budget);used=sum(int(d.lengths[i]) for i in chosen)
            rounds+=1
            if budget-used<d.min_length:
                score=dict(zip(g,map(float,s)))
                return [(i,score[i]) for i in chosen],{"approximate":True,"candidate_count":len(g),"total_vectors":n,"rounds":rounds}
            count=min(n,2*count)
