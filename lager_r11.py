"""R11 progressive typed evidence engine; R10 remains the exact reference.
Index parameters control computation/layout, never result cardinality.
"""
import ctypes as ct
import math,heapq,platform,hashlib,json,os,tempfile,shutil,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from unified import UnifiedIndex,Weights,tokens,compact
P=ct.c_void_p;Z=ct.c_size_t;D=ct.c_double
def ptr(a):return a.ctypes.data if a is not None else None
def _library():
 p=Path(__file__).parent/'native'/('libr11.dylib' if platform.system()=='Darwin' else 'libr11.so')
 if not p.exists():return None
 lib=ct.CDLL(str(p))
 lib.prefix.argtypes=[P,P,Z,Z,P];lib.prefix.restype=None
 lib.postings.argtypes=[P,P,P,Z,D,P,P];lib.postings.restype=None
 lib.upper8.argtypes=[P]*6+[Z,Z]+[D]*5+[P];lib.upper8.restype=None
 lib.closure.argtypes=[P,P,ct.c_int64,P,ct.c_uint32,P];lib.closure.restype=Z
 lib.filter8.argtypes=[P]*5+[Z,Z]+[D]*4+[Z,P,P];lib.filter8.restype=Z
 return lib
LIB=_library()
def prefix(s,tie,k):
 k=min(k,len(s))
 if k<=0:return np.empty(0,dtype=np.int64)
 if LIB is None or k==len(s):
  if k==len(s):return np.lexsort((tie,-s))
  p=np.argpartition(-s,k-1)[:k];b=s[p].min();hi=np.flatnonzero(s>b);ti=np.flatnonzero(s==b);need=k-len(hi)
  if need<len(ti):ti=ti[np.argpartition(tie[ti],need-1)[:need]] if need else ti[:0]
  g=np.concatenate((hi,ti));return g[np.lexsort((tie[g],-s[g]))]
 out=np.empty(k,dtype=np.int64);LIB.prefix(ptr(s),ptr(tie),len(s),k,ptr(out));return out
def quantize(a):
 z=np.asarray(a,dtype=np.float64)
 scale=(np.maximum(np.max(np.abs(z),axis=1),1e-30)/127).astype(np.float32)
 c=np.ascontiguousarray(np.clip(np.rint(z/scale[:,None]),-127,127).astype(np.int8))
 y=c.astype(np.float64)*scale[:,None]
 res=np.nextafter(np.linalg.norm(z-y,axis=1).astype(np.float32),np.float32(np.inf))
 yn=np.nextafter(np.linalg.norm(y,axis=1).astype(np.float32),np.float32(np.inf))
 return c,scale,res,yn
class Quantized:
 def __init__(self,a):
  n,d=a.shape
  if d*127*127>2**31-1:raise ValueError('integer accumulator overflow')
  self.c=np.empty((n,d),dtype=np.int8);self.s=np.empty(n,dtype=np.float32);self.r=np.empty(n,dtype=np.float32);self.y=np.empty(n,dtype=np.float32)
  for i in range(0,n,4096):
   z=a[i:i+4096];self.c[i:i+len(z)],self.s[i:i+len(z)],self.r[i:i+len(z)],self.y[i:i+len(z)]=quantize(z)
 @property
 def nbytes(self):return sum(a.nbytes for a in (self.c,self.s,self.r,self.y))
 def bounds(self,q,weight,ids=None):
  qc,qs,qr,qn=quantize(q[None,:]);n=len(self.c) if ids is None else len(ids);d=self.c.shape[1]
  norm=float(np.linalg.norm(q.astype(np.float64)))
  # Conservative guard for ordinary finite float32 BLAS, not a machine-verified certificate.
  guard=4*(d+4)*np.finfo(np.float32).eps*max(1.,norm)
  out=np.empty(n,dtype=np.float64)
  if LIB is not None:
   LIB.upper8(ptr(self.c),ptr(qc),ptr(self.s),ptr(self.r),ptr(self.y),ptr(ids),n,d,float(qs[0]),norm,float(qr[0]),guard,float(weight),ptr(out))
  else:
   for j in range(0,n,25000):
    g=slice(j,min(j+25000,n)) if ids is None else ids[j:j+25000]
    val=self.c[g].astype(np.int32)@qc[0].astype(np.int32)
    out[j:j+len(val)]=weight*np.maximum(0,val*self.s[g].astype(np.float64)*float(qs[0])+self.r[g].astype(np.float64)*norm+self.y[g].astype(np.float64)*float(qr[0])+guard)
  return out
 def topk(self,a,q,k,tie=None,*,strategy="adaptive"):
  """Explicit top-k component. Refine interval competitors, preserve raw IP."""
  n,d=a.shape;k=min(max(0,int(k)),n)
  tie=np.arange(n,dtype=np.int64) if tie is None else tie
  if not k:return np.empty(0,dtype=np.int64),{'refined':0,'fallback':False}
  def exact():return prefix((a@q).astype(np.float64),tie,k),{'refined':n,'fallback':True}
  if strategy not in ('adaptive','interval','flat'):raise ValueError('unknown top-k execution strategy')
  # Work estimate only: both routes return the same requested k. For a small
  # matrix, avoid packing the query, allocating interval buffers and refining.
  if LIB is None or k==n or strategy=='flat' or (strategy=='adaptive' and n<32*d):return exact()
  qc,qs,qr,qn=quantize(q[None,:]);norm=float(np.linalg.norm(q.astype(np.float64)));guard=float(4*(d+4)*np.finfo(np.float32).eps*max(1.,norm))
  ids=np.empty(n,dtype=np.int64);highs=np.empty(n,dtype=np.float64)
  m=LIB.filter8(ptr(self.c),ptr(qc),ptr(self.s),ptr(self.r),ptr(self.y),n,d,float(qs[0]),norm,float(qr[0]),guard,k,ptr(ids),ptr(highs))
  if m>n or m<k:return exact()
  g=ids[:m];scores=(a[g]@q).astype(np.float64);ix=prefix(scores,tie[g],min(k+1,m))
  if len(ix)>1 and np.min(-np.diff(scores[ix]))<=2*guard:return exact()
  return g[ix[:k]].copy(),{'refined':int(m),'fallback':False}
class PayloadView:
 """Share key layouts and preserve the exact original projected values."""
 def __init__(self,records,payload):
  self.keys=[];self.values=[];pool={}
  for p in payload:
   keys=tuple(p);self.keys.append(pool.setdefault(keys,keys));self.values.append(p if p.get("source_references") or p.get("dependencies") or p.get("full_formalization") else tuple(p[k] for k in keys))
 def __len__(self):return len(self.keys)
 def __getitem__(self,i):
  if isinstance(i,slice):return [self[j] for j in range(*i.indices(len(self)))]
  v=self.values[i];return v if isinstance(v,dict) else dict(zip(self.keys[i],v))
 def __iter__(self):
  for i in range(len(self)):yield self[i]
class Spatial:
 """Binary tree over adaptive projection partitions; all records remain represented."""
 def __init__(self,a,leaf_size):
  if leaf_size<1:raise ValueError('leaf_size must be positive')
  n,d=a.shape;self.n=n;self.d=d;self.leaf_size=leaf_size
  if not n:
   self.order=np.empty(0,dtype=np.int64);self.root=-1;self.centers=np.empty((0,d));self.radii=np.empty(0);self.center_norm=np.empty(0);self.cap_min=np.empty(0);self.maxnorm=np.empty(0);self.children=[];self.ranges=[];self.parent=[];self.leaf=np.empty(0,dtype=np.int64);return
  # Project once, then recursively split along the highest-variance projected
  # coordinate. Every original row belongs to exactly one leaf.
  rng=np.random.default_rng(132)
  directions=rng.standard_normal((d,min(16,d)),dtype=np.float32)
  directions/=np.linalg.norm(directions,axis=0,keepdims=True)
  projections=np.empty((n,directions.shape[1]),dtype=np.float32)
  for i in range(0,n,4096):
   z=a[i:i+4096]@directions;projections[i:i+len(z)]=z
  self.order=np.arange(n,dtype=np.int64)
  self.centers=[];self.radii=[];self.center_norm=[];self.cap_min=[];self.maxnorm=[];self.children=[];self.ranges=[];self.parent=[];self.leaf=np.empty(n,dtype=np.int64)
  def add(lo,hi):
   i=len(self.children);self.children.append(None);self.ranges.append((lo,hi));self.parent.append(-1);self.centers.append(None);self.radii.append(0.);self.center_norm.append(0.);self.cap_min.append(-1.);self.maxnorm.append(0.)
   if hi-lo<=leaf_size:
    ids=self.order[lo:hi];x=a[ids].astype(np.float64);c=x.mean(axis=0);r=float(np.linalg.norm(x-c,axis=1).max())
    self.centers[i]=c;self.radii[i]=r+1e-12;self.leaf[ids]=i
    cn=float(np.linalg.norm(c));xn=np.linalg.norm(x,axis=1);nz=xn>0
    self.center_norm[i]=cn;self.maxnorm[i]=float(xn.max())+1e-12
    if cn>0 and np.any(nz):self.cap_min[i]=max(-1.,min(1.,float(np.min((x[nz]@c)/(xn[nz]*cn)))-1e-12))
   else:
    mid=(lo+hi)//2;g=self.order[lo:hi];z=projections[g]
    axis=int(np.argmax(z.var(axis=0)));perm=np.argpartition(z[:,axis],mid-lo)
    self.order[lo:hi]=g[perm];del z,perm
    l=add(lo,mid);r=add(mid,hi);self.children[i]=(l,r);self.parent[l]=self.parent[r]=i
    c=(self.centers[l]*(mid-lo)+self.centers[r]*(hi-mid))/(hi-lo)
    self.centers[i]=c;self.radii[i]=max(np.linalg.norm(self.centers[j]-c)+self.radii[j] for j in (l,r))+1e-12
    cn=float(np.linalg.norm(c));self.center_norm[i]=cn;self.maxnorm[i]=max(self.maxnorm[j] for j in (l,r))
    if cn>0:
     bounds=[]
     for j in (l,r):
      if self.center_norm[j]<=0:bounds.append(-1.);continue
      t=float(np.clip((c@self.centers[j])/(cn*self.center_norm[j]),-1,1));cap_j=self.cap_min[j]
      bounds.append(-1. if -t>=cap_j else t*cap_j-math.sqrt(max(0.,(1-t*t)*(1-cap_j*cap_j))))
     self.cap_min[i]=max(-1.,min(bounds)-1e-12)
   return i
  self.root=add(0,n);self.centers=np.asarray(self.centers,dtype=np.float64);self.radii=np.asarray(self.radii,dtype=np.float64);self.center_norm=np.asarray(self.center_norm,dtype=np.float64);self.cap_min=np.asarray(self.cap_min,dtype=np.float64);self.maxnorm=np.asarray(self.maxnorm,dtype=np.float64)
 @property
 def nbytes(self):return sum(a.nbytes for a in (self.order,self.leaf,self.centers,self.radii,self.center_norm,self.cap_min,self.maxnorm))
 def group(self,i):
  a,b=self.ranges[i];return self.order[a:b]
 def aux_max(self,aux):
  m={}
  for v,s in aux.items():
   i=int(self.leaf[v])
   while i>=0 and s>m.get(i,0.):
    m[i]=s;i=self.parent[i]
  return m
 def bound(self,i,q,norm,w,aux):
  # Cauchy-Schwarz; valid for arbitrary row norms and zero vectors.
  guard=4*(self.d+4)*np.finfo(np.float32).eps*max(1.,norm)
  return float(self.bounds(np.array([i],dtype=np.int64),q,norm,w,aux)[0])
 def bounds(self,ids,q,norm,w,aux):
  # Intersect Euclidean ball, norm and directional spherical-cap bounds.
  dot=self.centers[ids]@q;cn=self.center_norm[ids];a=self.cap_min[ids]
  t=np.clip(dot/np.maximum(cn*norm,1e-300),-1.,1.)
  cap=np.where((t>=a)|(cn<=0),1.,t*a+np.sqrt(np.maximum(0.,(1-t*t)*(1-a*a))))
  geom=np.minimum(dot+self.radii[ids]*norm,self.maxnorm[ids]*norm*np.maximum(0.,cap))
  guard=4*(self.d+4)*np.finfo(np.float32).eps*max(1.,norm)
  return w*np.maximum(0.,geom+guard)+np.asarray([aux.get(int(i),0.) for i in ids])
class R11Index(UnifiedIndex):
 _compact_build=True
 def __init__(self,*args,leaf_size=512,storage=None,**kw):
  super().__init__(*args,**kw);self.prepare(leaf_size,storage=storage)
 def prepare(self,leaf_size=512,storage=None):
  # Intern identical features and their token strings. The original payload
  # field selection and cost remain unchanged; source text is not duplicated.
  if not isinstance(self.payload,PayloadView):
   if not getattr(self,'_features_compact',False):
    pool={};self.features=[pool.setdefault(g,g) for g in (frozenset(sys.intern(t) for t in f) for f in self.features)]
   self.payload=PayloadView(self.records,self.payload)
  self.quant=None;self.spatial=None;self.leaf_size=leaf_size
  if self.vectors is not None and self.n and (storage is not None or self.n>=32*self.vectors.shape[1]):
   if storage is None:
    self.spatial=Spatial(self.vectors,leaf_size);self.quant=Quantized(self.vectors)
   else:self._persistent(Path(storage),leaf_size)
  self.csr_off=np.zeros(self.n+1,dtype=np.int64)
  self.csr_off[1:]=np.cumsum([len(x) for x in self.dep],dtype=np.int64)
  self.csr_edges=np.fromiter((j for x in self.dep for j in x),dtype=np.int64,count=int(self.csr_off[-1]))
  return self
 def _persistent(self,storage,leaf_size):
  # Content-addressed, immutable local memory-mapped vector snapshot.
  # Integrity verification reads the stored arrays; not a zero-cost warm start.
  storage.mkdir(parents=True,exist_ok=True)
  key=hashlib.sha256((str(self.vectors.shape)+str(leaf_size)+'r11-index-3').encode())
  key.update(memoryview(np.ascontiguousarray(self.vectors)).cast('B'));key=key.hexdigest()
  dest=storage/key
  names=('vectors','c','s','r','y','order','leaf','centers','radii','center_norm','cap_min','maxnorm')
  def digest(path):
   with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
  if not dest.exists():
   tree=Spatial(self.vectors,leaf_size);quant=Quantized(self.vectors)
   tmp=Path(tempfile.mkdtemp(prefix='.building-',dir=storage))
   try:
    for name,a in zip(names,(self.vectors,quant.c,quant.s,quant.r,quant.y,tree.order,tree.leaf,tree.centers,tree.radii,tree.center_norm,tree.cap_min,tree.maxnorm)):
     np.save(tmp/(name+'.npy'),a,allow_pickle=False)
    meta={'key':key,'n':tree.n,'d':tree.d,'root':tree.root,'leaf_size':leaf_size,'children':tree.children,'ranges':tree.ranges,'parent':tree.parent,'files':{name:digest(tmp/(name+'.npy')) for name in names}}
    (tmp/'manifest.json').write_text(json.dumps(meta))
    try:os.rename(tmp,dest)
    except OSError:
     if not dest.exists():raise
   finally:shutil.rmtree(tmp,ignore_errors=True)
  meta=json.loads((dest/'manifest.json').read_text())
  if meta['key']!=key or any(digest(dest/(name+'.npy'))!=meta['files'][name] for name in names):raise ValueError('persistent index integrity mismatch')
  arrays={name:np.load(dest/(name+'.npy'),allow_pickle=False,mmap_mode='r') for name in names}
  self.vectors=arrays['vectors'];self.quant=Quantized.__new__(Quantized)
  for name in ('c','s','r','y'):setattr(self.quant,name,arrays[name])
  self.spatial=Spatial.__new__(Spatial)
  for name in ('n','d','root','leaf_size','children','ranges','parent'):setattr(self.spatial,name,meta[name])
  for name in ('order','leaf','centers','radii','center_norm','cap_min','maxnorm'):setattr(self.spatial,name,arrays[name])
  self.storage_path=dest
 def vector(self,q):
  v=np.array(self.encode_query(q),dtype=np.float32,copy=True)
  if v.shape!=(self.vectors.shape[1],) or not np.isfinite(v).all():raise ValueError('invalid vector')
  v/=max(float(np.linalg.norm(v)),1e-12);return v
 def sparse_dense(self,q,fsets):
  # Same R10 term scoring with native posting accumulation when available.
  s=np.zeros(self.n,dtype=np.float64);mass=np.zeros(self.n,dtype=np.float64);idf={}
  for t in sorted(set(tokens(q))) if self.weights.lexical or self.weights.coverage else ():
   if t not in self.post:continue
   i,f=self.post[t];w=math.log1p((self.n-len(i)+.5)/(len(i)+.5));idf[t]=w
   if LIB is not None:LIB.postings(ptr(i),ptr(f),ptr(self.norm),len(i),w,ptr(s),ptr(mass))
   else:s[i]+=w*2.2*f/(f+self.norm[i]);mass[i]+=w
  if self.n and s.max()>0:s/=s.max()
  s*=self.weights.lexical
  den=sum(idf.values()) or 1.
  if not (self.weights.coverage or self.weights.facets):return s,idf,np.zeros(self.n,dtype=np.float64)
  fm=np.zeros(self.n,dtype=np.float64)
  for z in fsets.values():
   if z:fm[list(z)]+=1
  if self.weights.coverage or self.weights.facets:
   for i in self.parents:
    if self.weights.coverage:mass[i]=min(den,mass[i]+sum(mass[j] for j in self.dep[i]))
    if self.weights.facets:fm[i]=min(len(fsets),fm[i]+sum(fm[j] for j in self.dep[i]))
  extra=self.weights.coverage*np.minimum(mass/den,1)+self.weights.facets*np.minimum(fm/max(1,len(fsets)),1)
  return s,idf,extra
 def _select(self,q,budget,fsets,ids,scores,upper,idf,*,uncertainty=0.,known=()):
  # Upper is a static valid bound, not a score; lazily update covered features.
  tie=self.tie if ids is None else self.tie[ids]
  size=len(upper);used=set(known);initial_used=set(used);covered=set().union(*(self.features[i]&idf.keys() for i in used));covered_facets={f for f,v in fsets.items() if v&used};roots=[];missing={};cost=1;epoch=0;evaluated=0;cache={};heap=[];done=0;k=0;order=np.empty(0,dtype=np.int64);mingain=math.inf;ambiguous=False;cursor=0;exhausted=False;seen_positions=set()
  den=sum(idf.values()) or 1.
  if LIB is not None and len(self.csr_edges):
   stamps=np.zeros(self.n,dtype=np.uint32);buf=np.empty(self.n,dtype=np.int64);stamp=0
  else:stamps=buf=None;stamp=0
  def evaluate(j):
   nonlocal evaluated,stamp
   i=int(j if ids is None else ids[j]);evaluated+=1
   if i in used or (budget is not None and cost+int(self.cost[i])>budget):return None
   if j not in cache:
    if stamps is not None:
     stamp+=1
     if stamp>=2**32:stamps.fill(0);stamp=1
     m=LIB.closure(ptr(self.csr_off),ptr(self.csr_edges),i,ptr(stamps),stamp,ptr(buf));cl=set(map(int,buf[:m]));mis=set().union(*(self.missing[x] for x in cl))
    else:cl,mis=self.closure(i)
    ft=set().union(*(self.features[x]&idf.keys() for x in cl));fs={f for f,v in fsets.items() if v&cl};cache[j]=(cl,mis,ft,fs)
   cl,mis,ft,fs=cache[j];delta=sum(int(self.cost[x]) for x in cl-used)
   if budget is not None and cost+delta>budget:return None
   gain=float(scores[j])+self.weights.coverage*sum(idf[t] for t in sorted(ft-covered))/den+self.weights.facets*len(fs-covered_facets)/max(1,len(fsets))
   return gain,delta
  while (budget is None or budget-cost>=self.min_cost) and len(roots)<size:
   if cursor==len(order) and not exhausted:
    if not k:
     k=min(size,64);order=prefix(upper,tie,k);exhausted=k==size
    else:
     # Static root cost is a lower bound on the new closure cost.
     # Rebuild only the unseen, still-feasible prefix; no fixed candidate cap.
     if budget is None:eligible=np.arange(size,dtype=np.int64)
     else:
      rootcost=self.cost if ids is None else self.cost[ids]
      eligible=np.flatnonzero(rootcost<=budget-cost)
     if seen_positions and len(eligible):
      seen=np.fromiter(seen_positions,dtype=np.int64,count=len(seen_positions))
      eligible=np.setdiff1d(eligible,seen,assume_unique=True)
     k=min(len(eligible),max(64,2*k))
     order=eligible[prefix(upper[eligible],tie[eligible],k)] if k else np.empty(0,dtype=np.int64)
     exhausted=k==len(eligible)
    cursor=0
   unseen=(-float(upper[order[cursor]]),int(tie[order[cursor]])) if cursor<len(order) else (math.inf,math.inf)
   if heap and (heap[0][:2]<unseen or (exhausted and cursor==len(order))):
    neg,_,j,old_epoch=heapq.heappop(heap)
    if old_epoch!=epoch:
     v=evaluate(j)
     if v is not None:heapq.heappush(heap,(-v[0],int(tie[j]),j,epoch))
     continue
    # For approximate subset BLAS, flag actual potentially competing ranks.
    # Static unexpanded upper already includes a floating-point allowance.
    competitor=max(-heap[0][0]+uncertainty if heap else -math.inf,-unseen[0])
    if uncertainty and -neg-uncertainty<=competitor:ambiguous=True
    i=int(j if ids is None else ids[j]);cl,mis,ft,fs=cache[j]
    cost+=sum(int(self.cost[x]) for x in cl-used);used.update(cl);covered.update(ft);covered_facets.update(fs);roots.append(i)
    if mis:missing[self.ids[i]]=sorted(mis)
    mingain=min(mingain,-neg);epoch+=1
   elif cursor<len(order):
    j=int(order[cursor]);cursor+=1;done+=1;seen_positions.add(j);v=evaluate(j)
    if v is not None:heapq.heappush(heap,(-v[0],int(tie[j]),j,epoch))
   elif heap:continue
   else:break
  ev=[self.payload[i] for i in sorted(used-initial_used,key=lambda j:self.tie[j])]
  chars=len(compact(ev));assert chars==cost if ev else chars==2
  result={'selected':[self.ids[i] for i in roots],'evidence':ev,'missing_dependencies':missing,'evidence_chars':chars,'covered_facets':sorted(covered_facets),'uncovered_facets':sorted(set(fsets)-covered_facets),'stats':{'evaluated':evaluated,'total':self.n,'eligible':size,'prefix':done,'query_local':ids is not None}}
  return result,mingain,ambiguous,(budget is not None and budget-cost<self.min_cost)
 def _exact(self,q,v,budget,fsets,sparse=None,reason='exact'):
  if sparse is not None:
   base,idf,aux=sparse
   # Reuse query-local scores and bounds. Match the R10 dense multiplication
   # dtype and the addition order; avoid all extra corpus-length mass arrays.
   ds=self.weights.dense*np.maximum(0,self.vectors@v)
   s=ds.astype(np.float64)
   for i,z in base.items():s[i]+=z
   if self.weights.coverage or self.weights.facets:
    upper=ds.astype(np.float64)
    for i,z in aux.items():upper[i]+=z
    upper=np.maximum(upper,s)
   else:upper=s
  else:
   s,idf,extra=self.sparse_dense(q,fsets)
   s=s+self.weights.dense*np.maximum(0,self.vectors@v)
   upper=s+extra if self.weights.coverage or self.weights.facets else s
   if self.weights.coverage or self.weights.facets:
    upper=np.nextafter(upper,np.inf);upper+=np.finfo(np.float64).eps*(self.n+len(idf)+len(fsets)+8)*(1+np.abs(upper))
  result,_,_,_=self._select(q,budget,fsets,None,s,upper,idf)
  result['stats'].update(path='native_exact',reason=reason,vectors_scored=self.n,compressed_scanned=0,blocks_visited=0)
  return result
 def _full_bounds(self,q,fsets):
  if self.vectors is not None and self.weights.dense:return super()._full_bounds(q,fsets)
  s,idf,extra=self.sparse_dense(q,fsets)
  ids=np.flatnonzero((s>0)|(extra>0))
  if fsets:ids=np.union1d(ids,np.array(sorted(set().union(*fsets.values())),dtype=np.int64))
  upper=s+extra if self.weights.coverage or self.weights.facets else s
  if self.weights.coverage or self.weights.facets:
   upper=np.nextafter(upper,np.inf);upper+=np.finfo(np.float64).eps*(self.n+len(idf)+len(fsets)+8)*(1+np.abs(upper))
  return s,idf,ids,upper
 def _select_full_hook(self,q,budget,fsets,scores,idf,ids,upper):
  # Uniform-cost, dependency-free, relevance-only selection is a single
  # exact prefix. Its size is derived from the caller's budget and costs,
  # not a configured result limit.
  if len(ids) and not (self.weights.coverage or self.weights.facets or fsets):
   costs=self.cost[ids];c=int(costs.min())
   parents=np.asarray(self.parents,dtype=np.int64)
   where=np.searchsorted(ids,parents);ok=where<len(ids)
   has_dep=bool(np.any(ids[where[ok]]==parents[ok])) if np.any(ok) else False
   if not has_dep and int(costs.max())==c:
    k=len(ids) if budget is None else min(len(ids),max(0,(budget-1)//c))
    g=ids[prefix(scores[ids],self.tie[ids],k)] if k else np.empty(0,dtype=np.int64)
    ev=[self.payload[int(i)] for i in g[np.argsort(self.tie[g],kind='stable')]]
    result={'selected':[self.ids[int(i)] for i in g],'evidence':ev,'missing_dependencies':{self.ids[int(i)]:sorted(set(self.missing[int(i)])) for i in g if self.missing[int(i)]},'evidence_chars':len(compact(ev)),'covered_facets':[],'uncovered_facets':[],'stats':{'evaluated':k,'total':self.n,'eligible':len(ids),'prefix':k,'query_local':False,'path':'native_uniform'}}
    return result
  result,*_=self._select(q,budget,fsets,ids,scores[ids],upper[ids],idf)
  result['stats'].update(path='native_sparse',query_local=False)
  return result
 def search(self,q,*,budget=None,facets=None,reference=False):
  if reference or self.vectors is None or not self.weights.dense or not self.n or not str(q).strip():
   return super().search(q,budget=budget,facets=facets,reference=reference)
  if budget is not None and budget<2:raise ValueError('JSON list needs two characters')
  fsets={name:{self.pos[x] for x in z if x in self.pos} for name,z in (facets or {}).items()}
  p=sum(len(self.post[t][0]) for t in set(tokens(q)) if t in self.post)
  v=self.vector(q)
  # For broad postings or unrestricted output, native exact path avoids speculative
  # overhead. Workload comparison, not a recall restriction.
  p=sum(len(self.post[t][0]) for t in set(tokens(q)) if t in self.post)
  if budget is None or p*math.log2(max(2,p))>=self.n+len(self.parents) or self.spatial is None:
   return self._exact(q,v,budget,fsets,reason='workload')
  base,idf,local_ids,aux=self._local_bounds(q,fsets)
  # For dense-only weighting _local_bounds includes no lexical terms unless coverage;
  # restore R10 IDF convention for the returned selector.
  if not (self.weights.lexical or self.weights.coverage):idf={}
  aux={int(i):float(x) for i,x in aux.items()}
  err=float(4*(self.vectors.shape[1]+4)*np.finfo(np.float32).eps*max(1.,self.weights.dense))
  norm=float(np.linalg.norm(v.astype(np.float64)));qd=v.astype(np.float64);tree=self.spatial;bm=tree.aux_max(aux)
  def subset(g):
   g=np.asarray(sorted(g),dtype=np.int64)
   ds=self.weights.dense*np.maximum(0,self.vectors[g]@v)
   scores=np.asarray([base.get(int(i),0.) for i in g])+ds
   upper=np.asarray([aux.get(int(i),0.) for i in g])+ds+err
   return self._select(q,budget,fsets,g,scores,upper,idf,uncertainty=err)
  # Seed with actual lexical/coverage candidates. No fixed limit: if seed does not
  # fill the caller's budget, expand the strongest geometric leaf.
  seed=set(map(int,local_ids))
  # Avoid quadratic duplicate array setup on many seeds by choosing the exact path.
  local=(base,idf,aux)
  if 2*len(seed)*self.vectors.shape[1]>self.n:return self._exact(q,v,budget,fsets,local,reason='large_seed')
  blocks=0
  if not seed:
   # Navigation only proposes a seed; every omitted region must still pass
   # the complete bound certificate. No ANN result is accepted unverified.
   if tree.leaf_size*self.vectors.shape[1]>self.n:
    return self._exact(q,v,budget,fsets,local,reason='navigation_workload')
   i=tree.root
   while tree.children[i] is not None:
    blocks+=1;l,r=tree.children[i];i=max((l,r),key=lambda j:float(tree.centers[j]@qd))
   blocks+=1;seed.update(map(int,tree.group(i)))
  if not seed:return self._exact(q,v,budget,fsets,reason='empty_seed')
  proposal,gain,amb,saturated=subset(seed)
  if amb or not saturated:
   return self._exact(q,v,budget,fsets,local,reason='seed_tie' if amb else 'seed_budget')
  threshold=gain-err
  # Tree certificate: prune a region only if all its candidates have an upper
  # bound below the minimum selected gain. Otherwise expand. Use bulk native
  # quant scan when the region remains large; exact selection if weak bounds.
  todo=[tree.root];potential=set(seed);leaves=[];pruned=0;possible_count=0;spatial_outside=-math.inf
  while todo:
   g=np.array(todo,dtype=np.int64);blocks+=len(g)
   ub=tree.bounds(g,qd,norm,self.weights.dense,bm)
   todo=[]
   for i,u in zip(g,ub):
    i=int(i)
    if u<threshold:
     lo,hi=tree.ranges[i];pruned+=hi-lo;spatial_outside=max(spatial_outside,float(u));continue
    ch=tree.children[i]
    if ch is None:leaves.append(i);lo,hi=tree.ranges[i];possible_count+=hi-lo
    else:todo.extend(ch)
  if possible_count==self.n:
   upper=self.quant.bounds(v,self.weights.dense)
   for i,s in aux.items():upper[i]+=s
   keep=np.flatnonzero(upper>=threshold);potential.update(map(int,keep));outside=float(upper[upper<threshold].max(initial=-math.inf));scanned=self.n
  else:
   g=np.sort(np.concatenate([tree.group(i) for i in leaves])) if leaves else np.empty(0,dtype=np.int64)
   scanned=len(g);outside=-math.inf
   if scanned:
    u=self.quant.bounds(v,self.weights.dense,g)
    if aux:
     ai=np.asarray(list(aux),dtype=np.int64);av=np.asarray(list(aux.values()),dtype=np.float64)
     where=np.searchsorted(g,ai);ok=where<len(g);ok[ok]&=g[where[ok]]==ai[ok]
     u[where[ok]]+=av[ok]
    keep=u>=threshold;potential.update(map(int,g[keep]));outside=float(u[~keep].max(initial=-math.inf))
  # Use the actual maximum skipped block bound and a strict final certificate.
  if pruned:outside=max(outside,spatial_outside)
  if len(potential)*self.vectors.shape[1]>self.n:
   return self._exact(q,v,budget,fsets,local,reason='weak_bounds')
  result,finalgain,amb,saturated=subset(potential)
  if amb or not saturated or finalgain-err<=outside:
   return self._exact(q,v,budget,fsets,local,reason='final_uncertainty')
  result['stats'].update(path='progressive',vectors_scored=len(seed)+len(potential),compressed_scanned=scanned,blocks_visited=blocks,spatial_pruned=pruned,reference_margin=err)
  return result

 def expand(self,q,known_ids,*,budget=None,facets=None):
  """Optional incremental evidence selection. Known records are already in context;
  charge only newly returned records and exclude known roots.
  This is a different caller-requested objective from ordinary search.
  """
  if budget is not None and budget<2:raise ValueError('JSON list needs two characters')
  known={self.pos[i] for i in known_ids if i in self.pos}
  fsets={name:{self.pos[i] for i in v if i in self.pos} for name,v in (facets or {}).items()}
  if not str(q).strip():return self.search(q,budget=budget,facets=facets)
  if self.vectors is None or not self.weights.dense:
   p=sum(len(self.post[t][0]) for t in set(tokens(q)) if t in self.post)
   if p*math.log2(max(2,p))<self.n+len(self.parents):
    score,idf,ids,upper=self._local_bounds(q,fsets)
    r,*_=self._select(q,budget,fsets,ids,np.asarray([score.get(int(i),0.) for i in ids]),np.asarray([upper[int(i)] for i in ids]),idf,known=known)
    return r
  score,idf,ids,upper=super()._full_bounds(q,fsets)
  r,*_=self._select(q,budget,fsets,ids,score[ids],upper[ids],idf,known=known)
  return r
