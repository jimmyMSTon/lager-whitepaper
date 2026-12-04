"""Unified typed evidence index. No network, implicit count limit or proof claims.
The caller chooses weights and optional evidence JSON character budget.
"""
import json, math, re, unicodedata, heapq, hashlib, sys
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np

def tokens(s):
    s=unicodedata.normalize('NFKC',str(s)).casefold()
    out=[]
    for w in re.findall(r'[\u3400-\u9fff]+|[^\W_]+',s):
        if re.fullmatch(r'[\u3400-\u9fff]+',w):
            out.extend(w[i:i+n] for n in (2,3) for i in range(len(w)-n+1))
            if len(w)==1:out.append(w)
        else:out.append(w)
    return out

def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True)

def text(x):
    if isinstance(x,str):return x
    if isinstance(x,list):return ' '.join(text(i) for i in x)
    return '' if x is None else str(x)

@dataclass(frozen=True)
class Weights:
    dense:float
    lexical:float
    coverage:float
    facets:float
    def __post_init__(self):
        if any(not math.isfinite(x) or x<0 for x in vars(self).values()):raise ValueError('weights must be finite and nonnegative')

class UnifiedIndex:
    def __init__(self,records,weights,*,vectors=None,encode_query=None,view="detailed"):
        if view not in ("detailed","concise"):raise ValueError("unknown evidence view")
        self.records=list(records);self.weights=weights;self.encode_query=encode_query
        self.ids=[r['id'] for r in self.records];self.pos={v:i for i,v in enumerate(self.ids)}
        if len(self.ids)!=len(self.pos):raise ValueError('duplicate record ID')
        self.n=len(self.ids);self.tie=np.empty(self.n,dtype=np.int64)
        self.tie[np.argsort(self.ids,kind='stable')]=np.arange(self.n)
        self._features_compact=bool(getattr(self,'_compact_build',False))
        pool={} if self._features_compact else None
        self.payload=[];self.post=defaultdict(lambda:(array('q'),array('d'))) if self._features_compact else defaultdict(list);self.features=[];length=[]
        fields=('title','statement','original_text','text','section','conditions','exceptions','scope','applicable_scope','dependency_conditions','keywords','semantic_aliases','related_questions','facts','expected_reasoning','outcome','unresolved')
        output=('id','type','kind','title','statement','original_text','text','conditions','exceptions','scope','applicable_scope','dependency_conditions','dependencies','source_rule_ids','source_rules','related_rules','related_lemmas','source_references','source_review','source_role','relation_type','case_scope','is_real','facts','expected_reasoning','outcome','unresolved','notes','full_formalization','formal_verification','derivation','review_status','audit_verdict','document','section','page','revision','start','end')
        self.dep=[];self.missing=[]
        for i,r in enumerate(self.records):
            p={k:r[k] for k in output if k in r};self.payload.append(p)
            ts=Counter(tokens(' '.join(text(r.get(k)) for k in fields)))
            if self._features_compact:
                fs=frozenset(sys.intern(t) for t in ts);self.features.append(pool.setdefault(fs,fs))
                for t,f in ts.items():
                    ii,ff=self.post[t];ii.append(i);ff.append(f)
            else:
                self.features.append(frozenset(ts))
                for t,f in ts.items():self.post[t].append((i,f))
            length.append(sum(ts.values()))
            # Only declared lemma edges are logical dependencies; contextual links are not.
            ds=r.get('dependencies',[]) if r.get('type')=='lemma' else []
            good=[];missing=[]
            for x in ds:
                j=self.pos.get(x)
                if j is None or self.records[j].get('type') not in ('rule','lemma','fact'):missing.append(x)
                else:good.append(j)
            self.dep.append(tuple(good));self.missing.append(tuple(missing))
        if self._features_compact:
            self.post={t:(np.frombuffer(i,dtype=np.int64),np.frombuffer(f,dtype=np.float64)) for t,(i,f) in self.post.items()}
        else:self.post={t:(np.array([i for i,f in p],dtype=np.int64),np.array([f for i,f in p],dtype=np.float64)) for t,p in self.post.items()}
        self.length=np.asarray(length,dtype=np.float64);self.avg=float(self.length.mean()) if self.n else 1.;self.avg=self.avg or 1.
        self.norm=1.2*(.25+.75*self.length/self.avg)
        self.vectors=None
        if vectors is not None:
            a=np.asarray(vectors,dtype=np.float32)
            if a.ndim!=2 or len(a)!=self.n or not np.isfinite(a).all() or encode_query is None:raise ValueError('invalid vectors/encoder')
            self.vectors=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
        # Kahn-style iterative DFS: validate cycles and compute only queried closures.
        state=np.zeros(self.n,dtype=np.uint8);self.topo=[]
        for root in range(self.n):
            if state[root]:continue
            stack=[(root,False)]
            while stack:
                i,exit=stack.pop()
                if exit:state[i]=2;self.topo.append(i);continue
                if state[i]==2:continue
                if state[i]==1:raise ValueError('logical dependency cycle')
                state[i]=1;stack.append((i,True))
                stack.extend((j,False) for j in self.dep[i])
        self.parents=[i for i in self.topo if self.dep[i]]
        self.dependents=defaultdict(list)
        for i in self.parents:
            for j in self.dep[i]:self.dependents[j].append(i)
        self.topo_pos={i:k for k,i in enumerate(self.parents)}
        if view=="concise":
            for i,r in enumerate(self.records):
                p=self.payload[i]
                # The entire original record remains available through get_record.
                # Only proof metadata is summarized; it is not a new proof receipt.
                c=r.get('full_formalization')
                if c:
                    p['full_formalization']={k:c[k] for k in ('status','definition','file','source_sha256','proofs','scope','prose_equivalence_verified','record_content_sha256') if k in c}
                    p['full_formalization']['binding_matches']=hashlib.sha256(compact({k:v for k,v in r.items() if k!='full_formalization'}).encode()).hexdigest()==c.get('record_content_sha256')
                if r.get('type')=='passage' and r.get('source_references'):
                    refs=[]
                    for ref in r['source_references']:
                        if ref.get('quote')==r.get('statement'):
                            ref={k:v for k,v in ref.items() if k!='quote'};ref['quote_from']='statement'
                        refs.append(ref)
                    p['source_references']=refs
                # Remove only identical references already supplied by a declared dependency.
                if r.get('type')=='lemma' and r.get('source_references'):
                    cl,_=self.closure(i);matches={}
                    for j in sorted((j for j in cl-{i} if self.records[j].get("type") in ("rule","fact")),key=lambda j:self.tie[j]):
                        for k,ref in enumerate(self.records[j].get('source_references',[])):
                            matches.setdefault(compact(ref),(self.ids[j],k))
                    refs=[];links=[]
                    for k,ref in enumerate(r['source_references']):
                        m=matches.get(compact(ref))
                        if m is None:refs.append(ref)
                        else:links.append({'source_record':m[0],'reference_index':m[1],'original_index':k})
                    if links:p['source_references']=refs;p['source_reference_links']=links
        self.cost=np.array([len(compact(p))+1 for p in self.payload],dtype=np.int64)
        self.min_cost=int(self.cost.min()) if self.n else 0
    def closure(self,i):
        seen=set();stack=[i];missing=set()
        while stack:
            j=stack.pop()
            if j in seen:continue
            seen.add(j);missing.update(self.missing[j]);stack.extend(self.dep[j])
        return seen,missing
    def score(self,q):
        qt=set(tokens(q));s=np.zeros(self.n,dtype=np.float64);mass=np.zeros(self.n,dtype=np.float64);idf={}
        for t in sorted(qt) if self.weights.lexical or self.weights.coverage else ():
            if t not in self.post:continue
            i,f=self.post[t];w=math.log1p((self.n-len(i)+.5)/(len(i)+.5));idf[t]=w
            s[i]+=w*2.2*f/(f+self.norm[i]);mass[i]+=w
        if self.n and s.max()>0:s/=s.max()
        s*=self.weights.lexical
        if self.vectors is not None and self.weights.dense:
            v=np.array(self.encode_query(q),dtype=np.float32,copy=True)
            if v.shape!=(self.vectors.shape[1],) or not np.isfinite(v).all():raise ValueError('invalid query vector')
            v/=max(float(np.linalg.norm(v)),1e-12);s+=self.weights.dense*np.maximum(0,self.vectors@v)
        return s,idf,mass
    def _local_bounds(self,q,fsets):
        # Query-local lexical posting union and reverse dependency propagation.
        # No corpus-length score array and no scan of unrelated DAG nodes.
        idf={};parts=[];values=[];weights=[]
        for t in sorted(set(tokens(q))):
            if t not in self.post:continue
            i,f=self.post[t];w=math.log1p((self.n-len(i)+.5)/(len(i)+.5));idf[t]=w
            parts.append(i);values.append(w*2.2*f/(f+self.norm[i]));weights.append(np.full(len(i),w))
        score=defaultdict(float);mass=defaultdict(float);fm=defaultdict(float)
        if parts:
            ids,inv=np.unique(np.concatenate(parts),return_inverse=True)
            a=np.bincount(inv,weights=np.concatenate(values));m=np.bincount(inv,weights=np.concatenate(weights))
            if a.max()>0:a/=a.max()
            score.update(zip(map(int,ids),map(float,a*self.weights.lexical)))
            mass.update(zip(map(int,ids),map(float,m)))
        den=sum(idf.values()) or 1.
        for v in fsets.values():
            for i in v:fm[i]+=1.
        explicit=set(fm);touched=set();stack=list((set(mass) if self.weights.coverage else set())|(set(fm) if self.weights.facets else set()))
        while stack:
            j=stack.pop()
            for i in self.dependents.get(j,()):
                if i not in touched:touched.add(i);stack.append(i)
        for i in sorted(touched,key=self.topo_pos.__getitem__):
            mass[i]=min(den,mass.get(i,0.)+sum(mass.get(j,0.) for j in self.dep[i]))
            fm[i]=min(len(fsets),fm.get(i,0.)+sum(fm.get(j,0.) for j in self.dep[i]))
        active=np.asarray(sorted({i for i,v in score.items() if v>0}|({i for i,v in mass.items() if v>0} if self.weights.coverage else set())|({i for i,v in fm.items() if v>0} if self.weights.facets else set())|explicit),dtype=np.int64)
        a=np.asarray([score.get(int(i),0.) for i in active])
        if self.weights.coverage or self.weights.facets:
            m=np.asarray([mass.get(int(i),0.) for i in active]);f=np.asarray([fm.get(int(i),0.) for i in active])
            a=np.nextafter(a+self.weights.coverage*np.minimum(m/den,1)+self.weights.facets*np.minimum(f/max(1,len(fsets)),1),np.inf)
            a+=np.finfo(np.float64).eps*(self.n+len(idf)+len(fsets)+8)*(1+np.abs(a))
        upper=dict(zip(map(int,active),map(float,a)))
        return score,idf,active,upper
    def _full_bounds(self,q,fsets):
        score,idf,mass=self.score(q);den=sum(idf.values()) or 1.
        facet_mass=np.zeros(self.n,dtype=np.float64)
        for v in fsets.values():
            if v:facet_mass[list(v)]+=1
        if self.weights.coverage or self.weights.facets:
            for i in self.parents:
                if self.weights.coverage:mass[i]=min(den,mass[i]+sum(mass[j] for j in self.dep[i]))
                if self.weights.facets:facet_mass[i]=min(len(fsets),facet_mass[i]+sum(facet_mass[j] for j in self.dep[i]))
            upper=np.nextafter(score+self.weights.coverage*np.minimum(mass/den,1)+self.weights.facets*np.minimum(facet_mass/max(1,len(fsets)),1),np.inf)
            upper+=np.finfo(np.float64).eps*(self.n+len(idf)+len(fsets)+8)*(1+np.abs(upper))
        else:upper=score
        active=np.flatnonzero((score>0)|((mass>0)&(self.weights.coverage>0))|((facet_mass>0)&(self.weights.facets>0))) if self.vectors is None or not self.weights.dense else np.arange(self.n)
        if fsets:active=np.union1d(active,np.array(sorted(set().union(*fsets.values())),dtype=np.int64))
        return score,idf,active,upper
    def search(self,q,*,budget=None,facets=None,reference=False):
        if budget is not None and budget<2:raise ValueError('JSON list needs two characters')
        if not str(q).strip():return {'selected':[],'evidence':[],'missing_dependencies':{},'evidence_chars':2,'stats':{'evaluated':0,'total':self.n}}
        facets=facets or {};fsets={name:{self.pos[x] for x in ids if x in self.pos} for name,ids in facets.items()}
        # Workload comparison, not a retrieval threshold: both algorithms are exact
        # for the same objective. Sparse union sorts P posting occurrences;
        # array accumulation scans N. Compare the asymptotic operation proxies.
        p=sum(len(self.post[t][0]) for t in set(tokens(q)) if t in self.post)
        local=(self.vectors is None or not self.weights.dense) and not reference and p*math.log2(max(2,p))<self.n+len(self.parents)
        score,idf,active,upper=self._local_bounds(q,fsets) if local else self._full_bounds(q,fsets)
        # Optional subclass executor. R10 itself retains its original algorithm.
        if not local and not reference and hasattr(self,'_select_full_hook'):
            return self._select_full_hook(q,budget,fsets,score,idf,active,upper)
        den=sum(idf.values()) or 1.
        vals=np.asarray([upper[int(i)] for i in active],dtype=np.float64) if local else upper[active]
        pending=set(map(int,active)) if reference else None
        used=set();covered=set();covered_facets=set();roots=[];missing={};cost=1;epoch=0;evaluated=0;cache={};heap=[];done=0;k=0;prefix=np.empty(0,dtype=np.int64)
        def expand():
            nonlocal k,prefix,done
            n=len(active);k=min(n,max(64,2*k))
            if k==n:g=np.arange(n)
            else:
                p=np.argpartition(-vals,k-1)[:k];b=vals[p].min();hi=np.flatnonzero(vals>b);ti=np.flatnonzero(vals==b);need=k-len(hi)
                if need<len(ti):ti=ti[np.argpartition(self.tie[active[ti]],need-1)[:need]] if need else ti[:0]
                g=np.concatenate((hi,ti))
            prefix=active[g[np.lexsort((self.tie[active[g]],-vals[g]))]]
        def evaluate(i):
            nonlocal evaluated
            evaluated+=1
            if i in used:return None
            if i not in cache:
                cl,mis=self.closure(i);ft=set().union(*(self.features[j]&idf.keys() for j in cl));fs={f for f,v in fsets.items() if v&cl}
                cache[i]=(cl,mis,ft,fs)
            cl,mis,ft,fs=cache[i];new=cl-used;delta=sum(int(self.cost[j]) for j in new)
            if budget is not None and cost+delta>budget:return None
            gain=float(score[i])+self.weights.coverage*sum(idf[t] for t in sorted(ft-covered))/den+self.weights.facets*len(fs-covered_facets)/max(1,len(fsets))
            return gain,delta
        def choose(i):
            nonlocal cost,epoch
            cl,mis,ft,fs=cache[i];cost+=sum(int(self.cost[j]) for j in cl-used);used.update(cl);covered.update(ft);covered_facets.update(fs);roots.append(i)
            if mis:missing[self.ids[i]]=sorted(mis)
            epoch+=1
        while (budget is None or budget-cost>=self.min_cost) and (len(roots)<len(active)):
            if reference:
                best=None
                for i in sorted(pending):
                    v=evaluate(i)
                    if v is not None:
                        key=(-v[0],int(self.tie[i]),i)
                        if best is None or key<best:best=key
                if best is None:break
                i=best[2];pending.remove(i);choose(i);continue
            # Merge unseen upper-bound stream and lazy marginal-gain heap.
            # Stale marginal gain is a valid bound (coverage only decreases).
            if done==k and k<len(active):expand()
            unseen=(-float(upper[prefix[done]]),int(self.tie[prefix[done]])) if done<k else (math.inf,math.inf)
            if heap and heap[0][:2]<unseen:
                neg,tie,i,old_epoch=heapq.heappop(heap)
                if old_epoch==epoch:
                    choose(i);continue
                v=evaluate(i)
                if v is not None:heapq.heappush(heap,(-v[0],tie,i,epoch))
            elif done<k:
                i=int(prefix[done]);done+=1;v=evaluate(i)
                if v is not None:heapq.heappush(heap,(-v[0],int(self.tie[i]),i,epoch))
            elif heap:
                neg,tie,i,old_epoch=heapq.heappop(heap)
                if old_epoch==epoch:choose(i)
                else:
                    v=evaluate(i)
                    if v is not None:heapq.heappush(heap,(-v[0],tie,i,epoch))
            else:break
        ev=[self.payload[i] for i in sorted(used,key=lambda j:self.tie[j])];chars=len(compact(ev))
        assert chars==cost if ev else chars==2
        return {'selected':[self.ids[i] for i in roots],'evidence':ev,'missing_dependencies':missing,'evidence_chars':chars,'covered_facets':sorted(covered_facets),'uncovered_facets':sorted(set(fsets)-covered_facets),'stats':{'evaluated':evaluated,'total':self.n,'eligible':len(active),'prefix':done,'query_local':local}}
