"""Experimental retrieval kernel; not wired to production. Python stdlib only.
All ranking parameters are experimental choices, not product rules.
"""
from dataclasses import dataclass, field
from collections import Counter, defaultdict
import math, re, unicodedata
from typing import Iterable, Mapping, Callable

def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()

def terms(text, n=2):
    text=normalize(text)
    out=[]
    for run in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+",text):
        if run.isascii():
            out.append("w:"+run)
        else:
            out.extend(f"{n}:"+run[i:i+n] for i in range(len(run)-n+1))
            if len(run)==1: out.append("c:"+run)
    return out

@dataclass(frozen=True)
class Node:
    id: str
    text: str
    source: str
    start: int | None
    end: int | None
    heading: str=""
    kind: str="rule"
    dependencies: tuple[str,...]=()
    aliases: tuple[str,...]=()
    metadata: Mapping=field(default_factory=dict,compare=False)

@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kind: str  # relation != entailment

@dataclass
class Result:
    ranked: list[tuple[str,float]]
    selected: list[str]
    sources: dict[str,tuple[str,...]]
    channels: dict[str,list[tuple[str,float]]]
    relation_candidates: dict[str,list[str]]
    missing_dependencies: dict[str,tuple[str,...]]=field(default_factory=dict)
    covered_facets: tuple[str,...]=()
    uncovered_facets: tuple[str,...]=()

class Sparse:
    def __init__(self,nodes,n):
        self.post=defaultdict(dict); self.length={}
        for d in nodes:
            tf=Counter(terms(d.text,n))
            tf.update(terms(d.heading+" "+" ".join(d.aliases),n))
            self.length[d.id]=sum(tf.values())
            for t,f in tf.items(): self.post[t][d.id]=f
        self.avg=sum(self.length.values())/max(1,len(self.length)) or 1.
        self.N=len(self.length)
    def search(self,q,n):
        scores=defaultdict(float)
        for t in set(terms(q,n)):
            p=self.post.get(t,{})
            if not p: continue
            idf=math.log(1+(self.N-len(p)+.5)/(len(p)+.5))
            for i,f in p.items():
                scores[i]+=idf*2.2*f/(f+1.2*(.25+.75*self.length[i]/self.avg))
        return sorted(scores.items(), key=lambda x:(-x[1],x[0]))

class Engine:
    def __init__(self,nodes:Iterable[Node],edges:Iterable[Edge]=(),dense=None):
        records=list(nodes); self.nodes={d.id:d for d in records}
        if len(records)!=len(self.nodes): raise ValueError("duplicate node IDs")
        self.sparse={n:Sparse(records,n) for n in (2,3)}
        self.features={d.id: frozenset(terms(d.text+' '+d.heading+' '+' '.join(d.aliases),2)+terms(d.text+' '+d.heading+' '+' '.join(d.aliases),3)) for d in records}
        self.dense=dense  # optional callable query -> [(node_id,score)], e.g. exact matrix
        self.edges=defaultdict(list)
        for edge in edges:
            if edge.src not in self.nodes or edge.dst not in self.nodes: raise ValueError("unknown relation endpoint")
            self.edges[edge.src].append(edge)
        self.closures={}; self.missing={}
        for i in self.nodes: self._closure(i, set())

    def _closure(self,i,active):
        if i in self.closures: return self.closures[i],self.missing[i]
        if i in active: raise ValueError("logical dependency cycle: "+i)
        active.add(i); d=self.nodes[i]; sources=set(); missing=set()
        if d.kind=="rule": sources.add(i)
        if d.kind=="lemma" and not d.dependencies: missing.add(i)
        for j in d.dependencies:
            if j not in self.nodes: missing.add(j); continue
            if self.nodes[j].kind not in ("rule","lemma"): missing.add(j); continue
            s,m=self._closure(j,active); sources.update(s);missing.update(m)
        active.remove(i)
        self.closures[i]=tuple(sorted(sources)); self.missing[i]=tuple(sorted(missing))
        return self.closures[i],self.missing[i]

    def search(self,q,*,k=None,rrf_k=60.,coverage_weight=.5,relation_weight=.35,rerank=None,facets=None):
        # k is caller-supplied experimental selection size, None returns all.
        # Optional facets: mapping query aspect -> iterable of supporting node IDs.
        # Facet labels are retrieval hints, not assertions that an answer is proven.
        facets={name:set(ids) for name,ids in (facets or {}).items()}
        if k is not None and k<0: raise ValueError("negative requested result count")
        if rrf_k<0: raise ValueError("negative RRF constant")
        if not q.strip(): return Result([],[],{}, {}, {}, uncovered_facets=tuple(sorted(facets)))
        channels={f"bm25_{n}":idx.search(q,n) for n,idx in self.sparse.items()}
        if self.dense is not None:
            channels["dense"]=sorted(((i,float(s)) for i,s in self.dense(q) if i in self.nodes and math.isfinite(float(s))),key=lambda x:(-x[1],x[0]))
        score=defaultdict(float)
        for hits in channels.values():
            for rank,(i,_) in enumerate(hits,1): score[i]+=1/(rrf_k+rank)
        # One-hop typed edges propose supplementary evidence, not truth or entailment.
        direct=dict(score); relations=defaultdict(list)
        for i,s in direct.items():
            for e in self.edges.get(i,()):
                relations[i].append(e.dst)
                score[e.dst]=max(score[e.dst],relation_weight*s)
        if rerank is not None and score:
            # A supplied reranker replaces the relevance component; score calibration belongs to the adapter.
            rescored=rerank(q,[self.nodes[i] for i in score])
            for i,s in rescored:
                if i in score and math.isfinite(float(s)): score[i]=float(s)
        ranked=sorted(score.items(),key=lambda x:(-x[1],x[0]))
        # Greedy marginal coverage of query features + distinct original source IDs.
        # The coverage part is monotone submodular for nonnegative feature weights;
        # this implementation is a heuristic for ranking, not a proof of correctness.
        if coverage_weight==0 and not facets:
            selected=[i for i,_ in ranked][:k]
            return Result(ranked,selected,{i:self.closures[i] for i in selected},channels,dict(relations),{i:self.missing[i] for i in selected if self.missing[i]})
        qterms=set(terms(q,2)+terms(q,3)); feature_weights={}
        for t in qterms:
            n=3 if t.startswith("3:") else 2
            df=len(self.sparse[n].post.get(t,{}))
            feature_weights[t]=math.log(1+(len(self.nodes)-df+.5)/(df+.5))
        denom=sum(feature_weights.values()) or 1.
        covered=set(); used_sources=set(); selected=[]; remaining=dict(ranked); covered_facets=set()
        maxscore=max((abs(v) for v in score.values()),default=1) or 1
        features={i:qterms.intersection(self.features[i]) for i in remaining}
        aspect_hits={i:{f for f,ids in facets.items() if ids.intersection({i,*self.closures[i]})} for i in remaining}
        while remaining and (k is None or len(selected)<k):
            def gain(i):
                lexical=sum(feature_weights[t] for t in features[i]-covered)/denom
                # source novelty discourages restatement of the same evidence
                sources=set(self.closures[i]); novelty=len(sources-used_sources)/max(1,len(sources))
                aspect_gain=len(aspect_hits[i]-covered_facets)/max(1,len(facets))
                return remaining[i]/maxscore+coverage_weight*(lexical+.15*novelty+aspect_gain)
            i=min(remaining,key=lambda i:(-gain(i),i))
            selected.append(i);covered.update(features[i]);used_sources.update(self.closures[i]);covered_facets.update(aspect_hits[i]);del remaining[i]
        return Result(ranked,selected,{i:self.closures[i] for i in selected},channels,dict(relations),{i:self.missing[i] for i in selected if self.missing[i]},tuple(sorted(covered_facets)),tuple(sorted(set(facets)-covered_facets)))

    def evidence_bundle(self,result):
        """Resolve retrieved nodes and complete original-rule dependencies separately.
        No relation or rank is treated as proof; callers must preserve conditions.
        """
        source_ids=sorted({s for ids in result.sources.values() for s in ids})
        return {
            'selected':[self.nodes[i] for i in result.selected],
            'original_sources':[self.nodes[i] for i in source_ids],
            'missing_dependencies':result.missing_dependencies,
            'covered_facets':result.covered_facets,
            'uncovered_facets':result.uncovered_facets,
        }

def exact_dense(nodes, vectors, encode_query):
    """Optional NumPy exact cosine adapter. Precompute normalization once."""
    import numpy as np
    ids=[n.id for n in nodes]; a=np.asarray(vectors,dtype=np.float32)
    if a.ndim!=2 or a.shape[0]!=len(ids): raise ValueError("vector shape mismatch")
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    def query(q):
        v=np.asarray(encode_query(q),dtype=np.float32)
        if v.shape!=(a.shape[1],): raise ValueError("query shape mismatch")
        s=a@(v/max(float(np.linalg.norm(v)),1e-12))
        return list(zip(ids,map(float,s)))
    return query
