"""Public BEIR SciFact test split, equal char budget for evidence methods.
Separate top-20 vector-component comparison. No corpus distributed."""
import argparse,hashlib,json,sys,time,statistics,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unified import UnifiedIndex,Weights,compact
from unified_service import embedding_text
from lager_r11 import R11Index,Quantized,prefix
from scalable_dense import DenseIndex
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('--model-cache',required=True);p.add_argument('--vector-cache',required=True);args=p.parse_args()
 path=Path(args.dataset)
 from fastembed import TextEmbedding
 import faiss
 faiss.omp_set_num_threads(1)
 model=TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',cache_dir=args.model_cache,threads=4)
 rs=[{'id':str(r['_id']),'type':'passage','title':r['title'],'statement':r['text']} for r in map(json.loads,(path/'corpus.jsonl').read_text().splitlines())]
 queries={str(r['_id']):r['text'] for r in map(json.loads,(path/'queries.jsonl').read_text().splitlines())}
 qrels={}
 for line in (path/'qrels/test.tsv').read_text().splitlines()[1:]:
  q,d,v=line.split('\t')
  if int(v)>0:qrels.setdefault(q,set()).add(d)
 qs=list(qrels)
 cache=Path(args.vector_cache);cache.parent.mkdir(parents=True,exist_ok=True)
 texts=[embedding_text(r) for r in rs]
 key=hashlib.sha256(compact([texts,[(q,queries[q]) for q in qs],'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2']).encode()).hexdigest()
 if cache.exists():
  with np.load(cache,allow_pickle=False) as z:
   assert str(z['key'])==key;a=z['a'];qv=z['q']
 else:
  t=time.perf_counter();a=np.asarray(list(model.passage_embed(texts,batch_size=64)),dtype=np.float32)
  qv=np.asarray(list(model.query_embed([queries[q] for q in qs])),dtype=np.float32)
  np.savez(cache,key=np.array(key),a=a,q=qv);print('encoded',len(rs),len(qs),time.perf_counter()-t,flush=True)
 qmap={queries[q]:v for q,v in zip(qs,qv)}
 x=UnifiedIndex(rs,Weights(1,.15,0,0),vectors=a,encode_query=lambda q:qmap[q],view='concise')
 y=R11Index.__new__(R11Index);y.__dict__.update(x.__dict__);y.prepare()
 modes=[('BM25/R10',x,Weights(0,1,0,0)),('BM25/R11',y,Weights(0,1,0,0)),('Dense/R10',x,Weights(1,0,0,0)),('Dense/R11',y,Weights(1,0,0,0)),('Hybrid/R10',x,Weights(1,.15,0,0)),('Hybrid/R11',y,Weights(1,.15,0,0))]
 rows=[];by={}
 for mode,obj,w in modes:
  obj.weights=w;tm=[];rec=[];ndcg=[];hit=[];chosen={};paths={};scored=[];chars=[]
  # Encoder time excluded; actual evidence assembly included.
  obj.search(queries[qs[0]],budget=8000)
  for id in qs:
   t=time.perf_counter();z=obj.search(queries[id],budget=8000);tm.append((time.perf_counter()-t)*1000)
   ids=z['selected'];chosen[id]=ids;gold=qrels[id]
   rec.append(len(set(ids)&gold)/len(gold));hit.append(gold<=set(ids))
   dcg=sum(1/math.log2(i+2) for i,v in enumerate(ids[:10]) if v in gold);ideal=sum(1/math.log2(i+2) for i in range(min(10,len(gold))))
   ndcg.append(dcg/ideal);paths[z['stats'].get('path','r10')]=paths.get(z['stats'].get('path','r10'),0)+1
   chars.append(z['evidence_chars']);scored.append(z['stats'].get('vectors_scored',0 if not w.dense else len(rs)))
  method=mode.split('/')[0]
  if mode.endswith('R10'):by[method]=chosen
  else:assert chosen==by[method],(mode,[(k,chosen[k],by[method][k]) for k in qs if chosen[k]!=by[method][k]][:1])
  row={'mode':mode,'queries':len(qs),'budget':8000,'recall':statistics.mean(rec),'hit_all':statistics.mean(hit),'budgeted_ndcg10':statistics.mean(ndcg),'p50_ms':statistics.median(tm),'p95_ms':float(np.percentile(tm,95)),'mean_evidence_chars':statistics.mean(chars),'mean_vectors_scored':statistics.mean(scored),'paths':paths}
  print(json.dumps(row),flush=True);rows.append(row)
 # Standard top-20 task on identical normalized real embeddings; no evidence payload.
 a=x.vectors;d=a.shape[1];k=20
 flat=faiss.IndexFlatIP(d);flat.add(a)
 h=faiss.IndexHNSWFlat(d,32,faiss.METRIC_INNER_PRODUCT);h.hnsw.efConstruction=100;h.add(a)
 quant=y.quant if y.quant is not None else Quantized(a);tie=np.arange(len(a),dtype=np.int64)
 qvs=qv/np.maximum(np.linalg.norm(qv,axis=1,keepdims=True),1e-12)
 ref= DenseIndex.__new__(DenseIndex);ref.tie=tie
 truth=[ref.prefix(a@q,k) for q in qvs]
 vecrows=[]
 def run(name,fn):
  fn(qvs[0]);tm=[];rec=[]
  for q,tgt in zip(qvs,truth):
   t=time.perf_counter();z=fn(q);tm.append((time.perf_counter()-t)*1000);rec.append(len(set(z)&set(tgt))/k)
  row={'method':name,'p50_ms':statistics.median(tm),'p95_ms':float(np.percentile(tm,95)),'nearest_neighbor_recall20':statistics.mean(rec),'queries':len(qs)}
  print(json.dumps(row),flush=True);vecrows.append(row)
 run('R10 exact score and prefix',lambda q:ref.prefix(a@q,k))
 run('R11 adaptive top-k',lambda q:quant.topk(a,q,k,tie)[0])
 run('R11 forced interval top-k',lambda q:quant.topk(a,q,k,tie,strategy='interval')[0])
 run('Faiss FlatIP',lambda q:flat.search(q[None,:],k)[1][0])
 for ef in (32,128,512):
  h.hnsw.efSearch=ef;run('Faiss HNSW ef='+str(ef),lambda q:h.search(q[None,:],k)[1][0])
 Path(__file__).with_name('r11_scifact_results.json').write_text(json.dumps({'dataset':'BEIR SciFact official test','records':len(rs),'queries':len(qs),'model':'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2','note':'Identical 8000-character serialized evidence budget; budgeted nDCG10 is not standard unrestricted BEIR leaderboard nDCG@10. Encoder excluded. Top-20 is separate component experiment. Sequential timed queries.','evidence_rows':rows,'vector_rows':vecrows},indent=2)+'\n')
if __name__=='__main__':main()
