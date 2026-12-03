"""Experimental joint ranking: relevance, query-facet coverage, and redundancy.
No hard relevance threshold; no runtime policy. Candidate counts and budget are
caller-specified for experiments. Expose raw signal strengths rather than
conflating rank with proof or answerability."""
import math
import numpy as np
from engine import terms
from concept_graph import norm,TOPICS,ROLES,match_strength

def unit(a):
    a=np.asarray(a,dtype=np.float32)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

class JointEvidence:
    def __init__(self,nodes,vectors,graph):
        self.nodes={n.id:n for n in nodes}; self.ids=list(self.nodes); self.pos={i:j for j,i in enumerate(self.ids)}
        self.a=unit(vectors); self.graph=graph
    def rank(self,q,prior,*,cross=None,pool=None,semantic_weight=.12,coverage_weight=.3,redundancy_weight=.15,budget=None):
        # All candidate selection is explicitly supplied by the caller.
        ids=list(dict.fromkeys(prior)); ids=ids if pool is None else ids[:pool]
        if not ids:return []
        # Rank fusion with cross encoder rather than arbitrary logit arithmetic.
        relevance={i:1/(1+j/20) for j,i in enumerate(ids)}
        if cross is not None:
            order=sorted((i for i in ids if i in cross),key=lambda i:(-cross[i],i))
            for j,i in enumerate(order): relevance[i]=.45*relevance[i]+.55/(1+j/20)
        text=norm(q); qt={c:match_strength(text,v[0]) for c,v in TOPICS.items()};qr={c:match_strength(text,v[0]) for c,v in ROLES.items()}
        qt={c:v for c,v in qt.items() if v};qr={c:v for c,v in qr.items() if v}
        features=set(terms(text,2)+terms(text,3))
        covered=set();topics=set();roles=set();selected=[];used=0;rest=set(ids)
        near=np.zeros(len(self.ids),dtype=np.float32)
        while rest:
            def utility(i):
                x=self.nodes[i]; idx=self.pos[i]
                f=features.intersection(self.graph.base.features[i])
                ct={c for c in qt if self.graph.doc_topics[i][c]>0}
                cr={c for c in qr if self.graph.doc_roles[i][c]>0}
                new=len(f-covered)/max(1,len(features))
                newt=len(ct-topics)/max(1,len(qt))
                newr=len(cr-roles)/max(1,len(qr))*(len(ct)/max(1,len(qt)) if qt else 1)
                return relevance[i]+coverage_weight*(new+newt+newr)-redundancy_weight*max(0,float(near[idx]))
            i=min(rest,key=lambda i:(-utility(i),i));rest.remove(i);n=self.nodes[i]
            if budget is not None and used+len(n.text)>budget:continue
            selected.append(i);used+=len(n.text)
            covered.update(features.intersection(self.graph.base.features[i]))
            ct={c for c in qt if self.graph.doc_topics[i][c]>0};topics.update(ct)
            if ct or not qt:roles.update(c for c in qr if self.graph.doc_roles[i][c]>0)
            near=np.maximum(near,self.a@self.a[self.pos[i]])
        return selected
