"""Exact, budget-aware dense retrieval. No implicit candidate-count limit."""
import numpy as np

class DenseIndex:
    def __init__(self,nodes,vectors,encode_query):
        self.ids=[n.id for n in nodes]
        self.lengths=np.asarray([len(n.text) for n in nodes],dtype=np.int64)
        a=np.asarray(vectors,dtype=np.float32)
        if a.ndim!=2 or len(a)!=len(nodes):raise ValueError("vector shape mismatch")
        self.a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
        self.encode_query=encode_query
        self.tie=np.empty(len(nodes),dtype=np.int64)
        self.tie[np.argsort(self.ids,kind="stable")]=np.arange(len(nodes))
        self.min_length=int(self.lengths.min()) if len(nodes) else 0
    def vector(self,q):
        v=np.asarray(self.encode_query(q),dtype=np.float32)
        if v.shape!=(self.a.shape[1],):raise ValueError("query shape mismatch")
        return v/max(float(np.linalg.norm(v)),1e-12)
    def scores(self,q):
        return self.a@self.vector(q)
    def prefix(self,s,k):
        """Exact prefix, including deterministic ID tie breaks at the boundary."""
        n=len(s)
        if k<=0:return np.empty(0,dtype=np.int64)
        if k>=n:idx=np.arange(n)
        else:
            p=np.argpartition(-s,k-1)[:k]
            boundary=s[p].min()
            high=np.flatnonzero(s>boundary)
            tied=np.flatnonzero(s==boundary)
            need=k-len(high)
            if need<len(tied):
                tied=tied[np.argpartition(self.tie[tied],need-1)[:need]] if need else tied[:0]
            idx=np.concatenate((high,tied))
        return idx[np.lexsort((self.tie[idx],-s[idx]))]
    def select(self,s,budget=None):
        """Equivalent to old score-sorted greedy packing, without sorting unseen tails.
        Prefix size is an internal work batch, not a result cap.
        """
        n=len(s)
        if not n:return []
        if not np.isfinite(s).all():
            # Preserve original Python ordering semantics on nonfinite inputs.
            order=sorted(range(n),key=lambda i:(-float(s[i]),self.ids[i]))
            return self.pack(order,budget)
        if budget is None:return self.prefix(s,n).tolist()
        if budget<self.min_length:return []
        k=min(n,64);done=0;used=0;out=[]
        while True:
            for i in self.prefix(s,k)[done:]:
                cost=int(self.lengths[i])
                if used+cost<=budget:
                    out.append(int(i));used+=cost
                    if budget-used<self.min_length:return out
            if k==n:return out
            done=k;k=min(n,2*k)
    def pack(self,order,budget):
        used=0;out=[]
        for i in order:
            cost=int(self.lengths[i])
            if budget is None or used+cost<=budget:
                out.append(int(i));used+=cost
        return out
    def __call__(self,q):
        return list(zip(self.ids,map(float,self.scores(q))))
