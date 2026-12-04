"""Experimental in-process serving adapter, not upstream production integration.
Caller supplies output budget or None. No relevance threshold or tool-call cap.
"""
import asyncio,time
from threading import RLock
from scalable_dense import DenseIndex
from bounded_index import BoundedIndex, source_partitions, semantic_partitions
from ann_index import ANNIndex
from engine import Engine
from concept_graph import ConceptGraph
from bilingual import Bridge
from alignment_r6 import Alignment
from runtime_adapter import TurnRetrieval,evidence_anchor
from index_snapshot import write_snapshot,load_snapshot,index_key
class RetrievalService:
    def __init__(self,documents,model_identity,encode,encode_query,root,*,semantic_leaf_size=None,ann_config=None):
        self.documents=list(documents);self.lookup={d.path:d for d in self.documents}
        if len(self.lookup)!=len(self.documents):raise ValueError("duplicate document paths")
        self.version=index_key(self.documents,model_identity)
        self.path=write_snapshot(root,self.documents,model_identity,encode)
        self.nodes,v=load_snapshot(self.path,self.documents,model_identity)
        self._model_identity=model_identity
        self.semantic_leaf_size=semantic_leaf_size
        self.ann_config=ann_config
        self.dense_index=DenseIndex(self.nodes,v,encode_query)
        self._index_lock=RLock()
    def _lazy(self,name,build):
        if name in self.__dict__:return self.__dict__[name]
        with self._index_lock:
            if name not in self.__dict__:self.__dict__[name]=build()
            return self.__dict__[name]
    @property
    def base(self):
        return self._lazy("base",lambda:Engine(self.nodes,dense=self.dense_index))
    @property
    def graph(self):
        return self._lazy("graph",lambda:ConceptGraph(self.base))
    @property
    def bridge(self):
        return self._lazy("bridge",lambda:Bridge(self.nodes))
    @property
    def alignment(self):
        def build():
            _,vectors=load_snapshot(self.path,self.documents,self._model_identity)
            return Alignment(self.nodes,vectors)
        return self._lazy("alignment",build)
    @property
    def bounded(self):
        def build():
            groups=source_partitions(self.nodes) if self.semantic_leaf_size is None else semantic_partitions(self.dense_index,self.semantic_leaf_size)
            return BoundedIndex(self.dense_index,groups)
        return self._lazy("bounded",build)
    @property
    def ann(self):
        if self.ann_config is None:raise ValueError("ANN mode requires explicit ANNConfig")
        return self._lazy("ann",lambda:ANNIndex(self.dense_index,self.ann_config))
    def _dense_evidence(self,q,budget):
        scores=self.dense_index.scores(q)
        return [(self.nodes[i],float(scores[i])) for i in self.dense_index.select(scores,budget)]
    def search(self,q,*,budget=None,mode="hybrid"):
        t=time.perf_counter()
        if not q.strip():return {"version":self.version,"query":q,"evidence":[],"chars":0,"retrieval_ms":0.,"score_note":"no query"}
        stats=None
        if mode=="dense":
            candidates=self._dense_evidence(q,budget)
        elif mode=="ann_dense":
            selected,stats=self.ann.search(q,budget)
            candidates=[(self.nodes[i],score) for i,score in selected]
        elif mode=="bounded_dense":
            selected,stats=self.bounded.search(q,budget)
            candidates=[(self.nodes[i],score) for i,score in selected]
        elif mode=="aligned_dense":
            scores=dict(self.base.dense(q));rank=sorted(scores,key=lambda i:(-scores[i],i))
            rank=self.alignment.bridge(rank)
        elif mode in ("hybrid","morph"):
            r=self.graph.search(q,k=None,coverage_weight=0);scores=r.scores;rank=r.selected
            if mode=="morph":rank=self.bridge.rank(q,rank)
        else:raise ValueError("unknown experimental mode")
        if mode not in ("dense","bounded_dense","ann_dense"):candidates=((self.base.nodes[i],scores.get(i)) for i in rank)
        result=[];used=0
        for n,score in candidates:
            i=n.id
            if budget is not None and used+len(n.text)>budget:continue
            result.append({"evidence":evidence_anchor(n,self.lookup[n.source]),"node_id":i,"kind":n.kind,"retrieval_score":score})
            used+=len(n.text)
        return {"version":self.version,"query":q,"evidence":result,"chars":used,"retrieval_ms":(time.perf_counter()-t)*1000,
                "score_note":"ranking signal, not calibrated confidence", **({"search_stats":stats} if stats is not None else {})}
    async def search_turn(self,turn:TurnRetrieval,q,*,budget=None,mode="hybrid"):
        return await turn.search(q,self.version,("budget",budget,"mode",mode,"leaf",self.semantic_leaf_size if mode=="bounded_dense" else None,"ann",self.ann_config if mode=="ann_dense" else None),lambda:asyncio.to_thread(self.search,q,budget=budget,mode=mode))
