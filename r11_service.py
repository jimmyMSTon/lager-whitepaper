"""Model-independent LLM-facing R11 service, local JSONL or explicit HTTP.
No extra model calls, implicit candidate cap or required agent loop.
"""
import argparse,copy,hashlib,json,sqlite3,threading,sys
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from unified import Weights,compact
from unified_service import load_records,source_records,embedding_text
from lager_r11 import R11Index

@dataclass(frozen=True)
class Snapshot:
 version:str
 records:dict
 index:R11Index

class R11Service:
 def __init__(self,records,weights,*,documents=(),model_identity=None,encode=None,encode_query=None,cache=None,storage=None,view='detailed',leaf_size=512,token_counter=None):
  self.weights=weights;self.model_identity=model_identity;self.encode=encode;self.encode_query=encode_query;self.view=view;self.leaf_size=leaf_size;self.storage=storage;self.token_counter=token_counter
  if encode is not None and (not model_identity or encode_query is None):raise ValueError('model identity and query encoder required')
  self._lock=threading.RLock();self._update_lock=threading.Lock();self._encoder_lock=threading.RLock()
  self._cache=None
  if cache is not None and encode is not None:
   cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
   self._cache=sqlite3.connect(cache/'r11_embeddings.sqlite3',check_same_thread=False)
   self._cache.execute('CREATE TABLE IF NOT EXISTS embedding (k TEXT PRIMARY KEY, dim INTEGER NOT NULL, data BLOB NOT NULL, sha TEXT NOT NULL)')
   self._cache.commit()
  self._memory_embeddings={}
  rs=list(records)+source_records(documents) if documents else list(records)
  self._snapshot=self._make(rs)
 @property
 def snapshot(self):
  with self._lock:return self._snapshot
 @property
 def version(self):return self.snapshot.version
 def _query(self,q):
  with self._encoder_lock:return self.encode_query(q)
 def _embeddings(self,rs):
  if self.encode is None:return None
  texts=[embedding_text(r) for r in rs]
  keys=[hashlib.sha256(compact([self.model_identity,'r11-embedding-1',t]).encode()).hexdigest() for t in texts]
  values={};missing={}
  with self._encoder_lock:
   for k,t in zip(keys,texts):
    if k in values:continue
    if k in self._memory_embeddings:values[k]=self._memory_embeddings[k];continue
    row=self._cache.execute('SELECT dim,data,sha FROM embedding WHERE k=?',(k,)).fetchone() if self._cache is not None else None
    if row:
     d,data,sha=row
     if hashlib.sha256(data).hexdigest()!=sha or len(data)!=4*d:raise ValueError('embedding cache integrity mismatch')
     values[k]=np.frombuffer(data,dtype='<f4').copy()
    else:missing[k]=t
   if missing:
    out=np.asarray(self.encode(list(missing.values())),dtype=np.float32)
    if out.ndim!=2 or len(out)!=len(missing) or not np.isfinite(out).all():raise ValueError('invalid encoder output')
    for k,v in zip(missing,out):
     v=np.ascontiguousarray(v,dtype='<f4');values[k]=v
     if self._cache is not None:
      data=v.tobytes();self._cache.execute('INSERT OR REPLACE INTO embedding VALUES (?,?,?,?)',(k,len(v),data,hashlib.sha256(data).hexdigest()))
    if self._cache is not None:self._cache.commit()
   if self._cache is None:self._memory_embeddings=values
  if not keys:
   # No records to embed; ordinary empty index suffices.
   return None
  return np.stack([values[k] for k in keys])
 def _make(self,records):
  rs=copy.deepcopy(list(records))
  version=hashlib.sha256(compact({'records':rs,'model':self.model_identity,'format':'r11'}).encode()).hexdigest()
  vec=self._embeddings(rs)
  index=R11Index(rs,self.weights,vectors=vec,encode_query=self._query if vec is not None else None,view=self.view,leaf_size=self.leaf_size,storage=self.storage)
  return Snapshot(version,{r['id']:r for r in rs},index)
 def update(self,*,upserts=(),deletes=()):
  """Atomic snapshot replacement. Embeddings of unchanged text are reused.
  Structural posting/tree indexes are rebuilt; no claim of fully dynamic indexing."""
  with self._update_lock:
   old=self.snapshot;rs=dict(old.records)
   for i in deletes:rs.pop(i,None)
   for r in upserts:rs[r['id']]=r
   new=self._make(rs.values())
   with self._lock:self._snapshot=new
   return {'snapshot':new.version,'previous_snapshot':old.version,'records':len(new.records)}
 def _wrap(self,s,out,**extra):
  result={'snapshot':s.version,**copy.deepcopy(out),**extra}
  if self.token_counter is not None:result['evidence_tokens']=int(self.token_counter(compact(result['evidence'])))
  return result
 def search(self,query,*,budget=None,facets=None):
  s=self.snapshot;return self._wrap(s,s.index.search(query,budget=budget,facets=facets))
 def expand(self,query,*,known_evidence=(),snapshot=None,budget=None,facets=None):
  s=self.snapshot
  # Only suppress explicitly-known records in the same immutable content snapshot.
  # A stale/absent context does not block retrieval; return the complete evidence.
  if snapshot!=s.version:
   return self._wrap(s,s.index.search(query,budget=budget,facets=facets),context_reused=False)
  known=[i for i in dict.fromkeys(known_evidence) if i in s.records]
  return self._wrap(s,s.index.expand(query,known,budget=budget,facets=facets),context_reused=True,known_evidence=known)
 def search_multi(self,queries,*,budget=None,facets=None):
  """Independent query semantics, deduplicated shared evidence envelope.
  budget is per query; the combined envelope is not a global budget."""
  s=self.snapshot;memo={};evidence={};results=[]
  for q in queries:
   if q not in memo:memo[q]=s.index.search(q,budget=budget,facets=facets)
   out=memo[q]
   for r in out['evidence']:evidence[r['id']]=r
   results.append({'query':q,**{k:v for k,v in out.items() if k!='evidence'},'evidence_ids':[r['id'] for r in out['evidence']]})
  return self._wrap(s,{'queries':results,'evidence':list(evidence.values()),'evidence_chars':len(compact(list(evidence.values())))})
 def get_record(self,id):
  s=self.snapshot;return {'snapshot':s.version,'record':copy.deepcopy(s.records.get(id))}
 def get_source(self,id):
  s=self.snapshot;r=s.records.get(id)
  if r is None:return {'snapshot':s.version,'id':id,'record_found':False,'source_references':[]}
  return {'snapshot':s.version,'id':id,'record_found':True,'source_references':copy.deepcopy(r.get('source_references',[])),'source_fields':{k:copy.deepcopy(r[k]) for k in ('original_text','document','page','section','start','end','revision') if k in r}}
 def resolve(self,ids,*,include_related=False):
  s=self.snapshot;used=set();unresolved={};missing=[]
  for id in ids:
   if id not in s.index.pos:missing.append(id);continue
   cl,mis=s.index.closure(s.index.pos[id]);used.update(cl)
   if mis:unresolved[id]=sorted(mis)
  related=set()
  if include_related:
   for i in used:
    r=s.index.records[i]
    for key in ('source_rules','source_rule_ids','related_rules','related_lemmas'):
     related.update(v for v in r.get(key,[]) if isinstance(v,str) and v in s.records)
  ev=[s.index.payload[i] for i in sorted(used,key=lambda j:s.index.tie[j])]
  return self._wrap(s,{'selected':list(ids),'evidence':ev,'evidence_chars':len(compact(ev)),'missing_dependencies':unresolved,'unknown_ids':missing,'related_records':[s.records[id] for id in sorted(related) if s.index.pos[id] not in used]})
 def dispatch(self,request):
  op=request.get('op','search')
  if op=='record':op='get_record'
  methods={'search':self.search,'expand':self.expand,'search_multi':self.search_multi,'get_record':self.get_record,'get_source':self.get_source,'resolve':self.resolve}
  if op not in methods:raise ValueError('unknown read operation')
  args={k:v for k,v in request.items() if k!='op'}
  return methods[op](**args)
 def tools(self):
  # OpenAI-style function schemas; no provider API dependency.
  string={'type':'string'};ids={'type':'array','items':string};budget={'type':'integer'};facets={'type':'object','additionalProperties':ids}
  spec=[('search','Retrieve grounded evidence with declared dependency closure',{'query':string,'budget':budget,'facets':facets},['query']),('expand','Retrieve additional evidence; specify known IDs and their snapshot',{'query':string,'known_evidence':ids,'snapshot':string,'budget':budget,'facets':facets},['query']),('search_multi','Retrieve multiple questions with independent results and shared evidence',{'queries':ids,'budget':budget,'facets':facets},['queries']),('resolve','Resolve exact IDs and declared dependencies',{'ids':ids,'include_related':{'type':'boolean'}},['ids']),('get_record','Read an unabridged knowledge record',{'id':string},['id']),('get_source','Read stored original-source references',{'id':string},['id'])]
  return [{'type':'function','function':{'name':n,'description':d,'parameters':{'type':'object','properties':p,'required':r,'additionalProperties':False}}} for n,d,p,r in spec]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('corpus');p.add_argument('--weights',required=True,nargs=4,type=float);p.add_argument('--view',choices=('detailed','concise'),default='detailed');p.add_argument('--model');p.add_argument('--model-cache');p.add_argument('--cache');p.add_argument('--storage');p.add_argument('--query');p.add_argument('--budget',type=int);p.add_argument('--http-port',type=int);args=p.parse_args()
 opts={}
 if args.model:
  from fastembed import TextEmbedding
  import importlib.metadata
  model=TextEmbedding(args.model,cache_dir=args.model_cache)
  opts={'model_identity':args.model+'|fastembed='+importlib.metadata.version('fastembed'),'encode':lambda xs:list(model.passage_embed(xs)),'encode_query':lambda q:next(model.query_embed(q))}
 elif args.weights[0]:p.error('nonzero dense weight requires a model')
 s=R11Service(load_records(args.corpus),Weights(*args.weights),cache=args.cache,storage=args.storage,view=args.view,**opts)
 if args.query is not None:print(compact(s.search(args.query,budget=args.budget)));return
 if args.http_port is not None:
  from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
  class Handler(BaseHTTPRequestHandler):
   def do_GET(self):
    if self.path!='/tools':self.send_error(404);return
    self.respond(200,s.tools())
   def respond(self,code,data):
    body=compact(data).encode();self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
   def do_POST(self):
    if self.path!='/query':self.send_error(404);return
    try:self.respond(200,s.dispatch(json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
    except (ValueError,KeyError,TypeError) as e:self.respond(400,{'error':str(e)})
  ThreadingHTTPServer(('127.0.0.1',args.http_port),Handler).serve_forever();return
 for line in sys.stdin:
  try:
   x=json.loads(line)
   if x.get('op','search') in ('search','expand','search_multi') and 'budget' not in x and args.budget is not None:x['budget']=args.budget
   print(compact(s.dispatch(x)),flush=True)
  except (ValueError,KeyError,TypeError) as e:print(compact({'error':str(e)}),flush=True)
if __name__=='__main__':main()
