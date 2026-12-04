"""Optional exact branch-and-bound evidence search over caller-provided partitions.

No fixed candidate cap. Bounds are for cosine scores of normalized float32
vectors, not semantic correctness. Weak bounds may require scanning every block.
Partitioning is independent of query and does not discard any vector.
"""
import heapq, math
import numpy as np

class BoundedIndex:
    def __init__(self,dense,groups):
        self.dense=dense
        self.groups=[np.asarray(g,dtype=np.int64) for g in groups if len(g)]
        n=len(dense.ids)
        flat=np.concatenate(self.groups) if self.groups else np.empty(0,dtype=np.int64)
        if len(flat)!=n or not np.array_equal(np.sort(flat),np.arange(n)):
            raise ValueError("partition must contain each vector exactly once")
        self.centers=[];self.radii=[];self.min_cost=[]
        # Float64 computation, conservative rounding allowance for float32 dot.
        self.d=dense.a.shape[1]
        for g in self.groups:
            x=dense.a[g].astype(np.float64)
            c=x.mean(axis=0)
            r=np.linalg.norm(x-c,axis=1).max()
            self.centers.append(c);self.radii.append(r)
            self.min_cost.append(int(dense.lengths[g].min()))
        self.centers=np.asarray(self.centers,dtype=np.float64).reshape(-1,self.d)
        self.radii=np.asarray(self.radii,dtype=np.float64)
    def select_vector(self,v,budget=None):
        # Use a consistent float64 row reduction, independent of block size.
        v=np.asarray(v,dtype=np.float32)
        if v.shape!=(self.d,):raise ValueError("query shape mismatch")
        if not np.isfinite(v).all():raise ValueError("nonfinite query")
        q=v.astype(np.float64);norm=np.linalg.norm(q)
        # Conservative forward-error margin for ordinary float32 accumulation.
        # Not a machine-checked IEEE-754 proof; no pruning if bound is nonfinite.
        eps=np.finfo(np.float32).eps
        gamma=(self.d+4)*eps
        margin=(gamma/(1-gamma))*norm*(1+1e-5)+1e-12 if gamma<1 else math.inf
        ub=self.centers@q+self.radii*norm+margin
        pending=[(-float(u),j) for j,u in enumerate(ub) if budget is None or self.min_cost[j]<=budget]
        heapq.heapify(pending)
        # Each block sorted locally; heap merges only its next feasible item.
        ready=[];lists={};out=[];used=0;visited=0;blocks=0
        def push(j,p):
            ids,scores=lists[j]
            while p<len(ids):
                i=int(ids[p])
                if budget is None or used+int(self.dense.lengths[i])<=budget:
                    heapq.heappush(ready,(-float(scores[p]),int(self.dense.tie[i]),j,p,i))
                    return
                p+=1
        while pending or ready:
            if budget is not None and budget-used<self.dense.min_length:break
            # Drop infeasible leaders (remaining budget only decreases).
            while ready and budget is not None and used+int(self.dense.lengths[ready[0][4]])>budget:
                _,_,j,p,_=heapq.heappop(ready);push(j,p+1)
            while pending and budget is not None and self.min_cost[pending[0][1]]>budget-used:
                heapq.heappop(pending)
            if pending and (not ready or pending[0][0]<=ready[0][0]):
                _,j=heapq.heappop(pending);g=self.groups[j]
                if budget is not None:g=g[self.dense.lengths[g]<=budget-used]
                if not len(g):continue
                s=np.einsum("ij,j->i",self.dense.a[g],q,dtype=np.float64,optimize=False);visited+=len(g);blocks+=1
                order=np.lexsort((self.dense.tie[g],-s))
                lists[j]=(g[order],s[order]);push(j,0)
            elif ready:
                neg,_,j,p,i=heapq.heappop(ready);out.append((i,-neg));used+=int(self.dense.lengths[i]);push(j,p+1)
            else:break
        return out,{"vectors_scored":visited,"blocks_scored":blocks,"total_vectors":len(self.dense.ids),"total_blocks":len(self.groups)}
    def search(self,q,budget=None):
        return self.select_vector(self.dense.vector(q),budget)

def source_partitions(nodes):
    """Group by existing source identity; no arbitrary restriction on coverage."""
    groups={}
    for i,n in enumerate(nodes):groups.setdefault(n.source,[]).append(i)
    return list(groups.values())

def semantic_partitions(dense,leaf_size):
    """Optional balanced geometric partitions, with caller-selected leaf size.

    Choose a direction from two far points around each subset mean and split
    at its median. This is a geometry heuristic; the search bounds, not the
    partition quality, establish correctness in exact arithmetic.
    """
    if leaf_size<=0:raise ValueError("leaf_size must be positive")
    a=dense.a;out=[];stack=[np.arange(len(a),dtype=np.int64)]
    while stack:
        g=stack.pop()
        if len(g)<=leaf_size:
            if len(g):out.append(g)
            continue
        x=a[g]
        c=x.mean(axis=0)
        p=x[np.argmax(np.einsum("ij,ij->i",x-c,x-c))]
        diff=x-p
        t=x[np.argmax(np.einsum("ij,ij->i",diff,diff))]
        axis=t-p
        proj=x@axis
        m=len(g)//2
        order=np.argpartition(proj,m)
        stack.extend((g[order[:m]],g[order[m:]]))
    return out
