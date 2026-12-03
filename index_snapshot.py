"""Versioned offline index artifacts for the research engine.
No production schema changes. No user query persistence or cross-user cache.
"""
import hashlib,json,os,tempfile
from pathlib import Path
from dataclasses import asdict
import numpy as np
from engine import Node
from structural import clause_nodes

def stable_json(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def digest(b):return hashlib.sha256(b).hexdigest()
def manifest(documents,model_identity):
    return {"format":"lager-snapshot-v1","model":model_identity,
            "documents":[{"id":d.document_id,"path":d.path,"revision":d.revision,"digest":d.digest,
                          "chunks":d.chunks} for d in documents]}
def index_key(documents,model_identity):
    return digest(stable_json(manifest(documents,model_identity)).encode())

def write_snapshot(root,documents,model_identity,encode):
    """Write one atomically published artifact (npz; no pickle)."""
    docs=list(documents); meta=manifest(docs,model_identity)
    key=index_key(docs,model_identity);root=Path(root);root.mkdir(parents=True,exist_ok=True)
    path=root/(key+".npz")
    if path.exists():return path
    nodes=[n for d in docs for n in clause_nodes(d.body,d.path)]
    texts=[n.heading+"\n"+n.text for n in nodes]
    vectors=np.asarray(encode(texts),dtype=np.float32)
    if vectors.ndim!=2 or vectors.shape[0]!=len(nodes) or not np.isfinite(vectors).all():
        raise ValueError("invalid encoder result")
    payload=stable_json({"manifest":meta,"nodes":[asdict(n) for n in nodes],"vector_digest":digest(vectors.tobytes())})
    with tempfile.NamedTemporaryFile(dir=root,suffix=".npz",delete=False) as f:
        tmp=Path(f.name)
    try:
        np.savez(tmp,metadata=np.array(payload),vectors=vectors)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
def load_snapshot(path,documents,model_identity):
    docs=list(documents)
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f["metadata"]));v=f["vectors"]
    if stable_json(meta["manifest"])!=stable_json(manifest(docs,model_identity)):
        raise ValueError("snapshot source/model mismatch")
    if digest(v.tobytes())!=meta["vector_digest"]:raise ValueError("snapshot vector corruption")
    nodes=[Node(**{**n,"dependencies":tuple(n["dependencies"]),"aliases":tuple(n["aliases"])}) for n in meta["nodes"]]
    expected=[n for d in docs for n in clause_nodes(d.body,d.path)]
    if nodes!=expected or v.ndim!=2 or v.shape[0]!=len(nodes) or not np.isfinite(v).all():
        raise ValueError("snapshot nodes or vectors inconsistent")
    return nodes,v
