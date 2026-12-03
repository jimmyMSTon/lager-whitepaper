"""Experimental in-process serving adapter, not upstream production integration.
Caller supplies output budget or None. No relevance threshold or tool-call cap.
"""
import asyncio,time
from engine import Engine, exact_dense
from concept_graph import ConceptGraph
from bilingual import Bridge
from alignment_r6 import Alignment
from runtime_adapter import TurnRetrieval,evidence_anchor
from index_snapshot import write_snapshot,load_snapshot,index_key
class RetrievalService:
    def __init__(self,documents,model_identity,encode,encode_query,root):
        self.documents=list(documents);self.lookup={d.path:d for d in self.documents}
        if len(self.lookup)!=len(self.documents):raise ValueError("duplicate document paths")
        self.version=index_key(self.documents,model_identity)
        self.path=write_snapshot(root,self.documents,model_identity,encode)
        self.nodes,v=load_snapshot(self.path,self.documents,model_identity)
        self.base=Engine(self.nodes,dense=exact_dense(self.nodes,v,encode_query))
        self.graph=ConceptGraph(self.base);self.bridge=Bridge(self.nodes);self.alignment=Alignment(self.nodes,v)
    def search(self,q,*,budget=None,mode="hybrid"):
        t=time.perf_counter()
        if not q.strip():return {"version":self.version,"query":q,"evidence":[],"chars":0,"retrieval_ms":0.,"score_note":"no query"}
        if mode in ("dense","aligned_dense"):
            scores=dict(self.base.dense(q));rank=sorted(scores,key=lambda i:(-scores[i],i))
            if mode=="aligned_dense":rank=self.alignment.bridge(rank)
        elif mode in ("hybrid","morph"):
            r=self.graph.search(q,k=None,coverage_weight=0);scores=r.scores;rank=r.selected
            if mode=="morph":rank=self.bridge.rank(q,rank)
        else:raise ValueError("unknown experimental mode")
        result=[];used=0
        for i in rank:
            n=self.base.nodes[i]
            if budget is not None and used+len(n.text)>budget:continue
            result.append({"evidence":evidence_anchor(n,self.lookup[n.source]),"node_id":i,"kind":n.kind,"retrieval_score":scores.get(i)})
            used+=len(n.text)
        return {"version":self.version,"query":q,"evidence":result,"chars":used,"retrieval_ms":(time.perf_counter()-t)*1000,
                "score_note":"ranking signal, not calibrated confidence"}
    async def search_turn(self,turn:TurnRetrieval,q,*,budget=None,mode="hybrid"):
        return await turn.search(q,self.version,("budget",budget,"mode",mode),lambda:asyncio.to_thread(self.search,q,budget=budget,mode=mode))
