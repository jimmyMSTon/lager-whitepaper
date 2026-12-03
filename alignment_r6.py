"""Cross-language candidate links. Similarity is not translation equivalence."""
import math
import numpy as np
from structural import language
from bilingual import marker
from engine import normalize

def unit(x):
    x=np.asarray(x,dtype=np.float32)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

class Alignment:
    def __init__(self,nodes,vectors,*,position_weight=.12,marker_weight=.08):
        self.nodes={n.id:n for n in nodes}
        self.zh=[n for n in nodes if language(n.text)=="zh"]
        self.en=[n for n in nodes if language(n.text)=="en"]
        self.zpos={n.id:i for i,n in enumerate(self.zh)}
        self.epos={n.id:i for i,n in enumerate(self.en)}
        idx={n.id:i for i,n in enumerate(nodes)}; a=unit(vectors)
        self.cos=a[[idx[n.id] for n in self.en]]@a[[idx[n.id] for n in self.zh]].T
        self.score=self.cos.copy()
        # A soft structural prior across page boundaries, never a hard cutoff.
        for i,e in enumerate(self.en):
            for j,z in enumerate(self.zh):
                if e.source!=z.source:continue
                dist=abs((e.start+e.end-z.start-z.end)/2)
                self.score[i,j]+=position_weight*math.exp(-dist/2500)
                me,mz=marker(e),marker(z)
                if me[0]=="number" and me==mz:self.score[i,j]+=marker_weight*math.exp(-dist/5000)
        self.eranks=np.argsort(np.argsort(-self.score,axis=0,kind="stable"),axis=0,kind="stable")
        self.zranks=np.argsort(np.argsort(-self.score,axis=1,kind="stable"),axis=1,kind="stable")
        self.transfer=np.maximum(self.cos,0)/(1+self.zranks)/np.sqrt(1+self.eranks)
    def candidates(self,en_id):
        if en_id not in self.epos:return []
        i=self.epos[en_id]
        return [(self.zh[j].id,float(self.score[i,j]),float(self.cos[i,j])) for j in np.argsort(-self.score[i],kind="stable")]
    def bridge(self,prior,*,weight=.8):
        # Reciprocal candidate ranks and direct query relevance; no gold labels.
        rank={i:1/(1+j/30) for j,i in enumerate(prior)}
        base=dict(rank);extra={}
        if not len(self.zh) or not len(self.en):return list(prior)
        seed=np.asarray([base.get(n.id,0) for n in self.en],dtype=np.float32)
        strengths=np.max(seed[:,None]*self.transfer,axis=0)
        extra={n.id:float(strengths[j]) for j,n in enumerate(self.zh)}
        for z,v in extra.items():rank[z]=rank.get(z,0)+weight*v
        return sorted(rank,key=lambda i:(-rank[i],i))
