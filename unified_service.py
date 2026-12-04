"""Runnable local unified evidence service. Corpus data stays local.
API clients explicitly choose scoring weights and optional output budget.
"""
import argparse,hashlib,json,os,tempfile,zipfile
from pathlib import Path
import numpy as np
from unified import UnifiedIndex,Weights,compact,text

def load_records(path):
    p=Path(path)
    def parse(s):return [json.loads(l) for l in s.splitlines() if l.strip()]
    if p.is_dir():return [r for f in sorted(p.glob('*.jsonl')) for r in parse(f.read_text())]
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:
            return [r for n in sorted(z.namelist()) if n.endswith('.jsonl') for r in parse(z.read(n).decode('utf-8'))]
    return parse(p.read_text())

def digest(b):return hashlib.sha256(b).hexdigest()
def source_records(documents):
    from structural import clause_nodes
    from runtime_adapter import evidence_anchor
    return [{'id':n.id,'type':'passage','title':n.heading,'statement':n.text,'source_references':[evidence_anchor(n,d)]} for d in documents for n in clause_nodes(d.body,d.path)]
def embedding_text(r):
    return '\n'.join(text(r.get(k)) for k in ('title','statement','original_text','text','section','conditions','exceptions','keywords','semantic_aliases','related_questions'))
class KnowledgeService:
    def __init__(self,records,weights,*,documents=(),model_identity=None,encode=None,encode_query=None,cache=None,view="detailed"):
        rs=list(records)+source_records(documents) if documents else list(records)
        self.version=digest(compact({'records':rs,'model':model_identity,'embedding_format':'unified-v1'}).encode())
        self.records={r['id']:r for r in rs}
        v=None
        if encode is not None:
            if not model_identity or encode_query is None:raise ValueError('model identity and query encoder required')
            p=Path(cache)/f'{self.version}.npz' if cache is not None else None
            if p is not None and p.exists():
                with np.load(p,allow_pickle=False) as z:
                    v=z['vectors'];meta=json.loads(str(z['meta']))
                if meta!={'version':self.version,'sha256':digest(v.tobytes())}:raise ValueError('index mismatch or corruption')
            else:
                v=np.asarray(encode([embedding_text(r) for r in rs]),dtype=np.float32)
                if v.ndim!=2 or len(v)!=len(rs) or not np.isfinite(v).all():raise ValueError('invalid vectors')
                if p is not None:
                    p.parent.mkdir(parents=True,exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=p.parent,suffix='.npz',delete=False) as f:tmp=Path(f.name)
                    try:
                        np.savez(tmp,vectors=v,meta=np.array(compact({'version':self.version,'sha256':digest(v.tobytes())})));os.replace(tmp,p)
                    finally:tmp.unlink(missing_ok=True)
        self.index=UnifiedIndex(rs,weights,vectors=v,encode_query=encode_query,view=view)
    def get_record(self,id):return self.records[id]
    def search(self,q,**opts):return {'version':self.version,**self.index.search(q,**opts)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus');p.add_argument('--weights',required=True,nargs=4,type=float,metavar=('DENSE','LEXICAL','COVERAGE','FACETS'));p.add_argument('--budget',type=int);p.add_argument('--view',choices=('detailed','concise'),default='detailed');p.add_argument('--model');p.add_argument('--cache');p.add_argument('--model-cache');p.add_argument('--query');args=p.parse_args()
    opts={}
    if args.model:
        from fastembed import TextEmbedding
        import importlib.metadata
        m=TextEmbedding(args.model,cache_dir=args.model_cache)
        opts=dict(model_identity=args.model+'|fastembed='+importlib.metadata.version('fastembed'),encode=lambda xs:list(m.passage_embed(xs)),encode_query=lambda q:next(m.query_embed(q)),cache=args.cache)
    elif args.weights[0]:p.error('nonzero dense weight requires a model')
    s=KnowledgeService(load_records(args.corpus),Weights(*args.weights),view=args.view,**opts)
    if args.query is not None:print(compact(s.search(args.query,budget=args.budget)))
    else:
        # Persistent stdin JSONL service: one request/response per line, no socket.
        import sys
        for line in sys.stdin:
            try:
                x=json.loads(line)
                out=s.get_record(x['id']) if x.get('op')=='record' else s.search(x['query'],budget=x.get('budget',args.budget),facets=x.get('facets'))
                print(compact(out),flush=True)
            except (ValueError,KeyError,TypeError) as e:print(compact({'error':str(e)}),flush=True)
if __name__=='__main__':main()
