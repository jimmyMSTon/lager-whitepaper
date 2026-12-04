"""Experimental request-scoped reuse and citation adapter.
No change to host application's runtime, authorization, existing tools or product rules."""
from dataclasses import dataclass
from collections.abc import Awaitable,Callable
import asyncio, hashlib
from functools import cached_property
from bisect import bisect_left, bisect_right
from time import perf_counter

@dataclass(frozen=True)
class SourceDocument:
    document_id:str
    path:str
    body:str
    revision:str
    chunks:tuple # (database chunk ID, start, end) in DocumentDetail.body coordinates
    @cached_property
    def digest(self):
        return hashlib.sha256(self.body.encode()).hexdigest()

    @cached_property
    def chunk_index(self):
        chunks=tuple(sorted((x,y,i) for i,x,y in self.chunks if x<y))
        starts=tuple(x for x,y,i in chunks)
        high=[];end=None
        for x,y,i in chunks:
            end=y if end is None else max(end,y);high.append(end)
        return chunks,starts,tuple(high)

def evidence_anchor(node,doc):
    """Never fabricate a DB chunk ID for an experimental retrieval node.
    Return actual intersecting chunk IDs and exact source offsets, or explicit mismatch.
    Source must be the same cleaned body used by the official citation renderer.
    """
    a,b=node.start,node.end
    if node.source!=doc.path or a is None or b is None or not 0<=a<b<=len(doc.body) or doc.body[a:b]!=node.text:
        return {"document_id":doc.document_id,"node_id":node.id,"status":"source_mismatch"}
    chunks,starts,high=doc.chunk_index
    stop=bisect_left(starts,b)
    begin=bisect_right(high,a,0,stop)
    hits=sorted((max(a,x),min(b,y),i) for x,y,i in chunks[begin:stop] if max(a,x)<min(b,y))
    cursor=a;missing=[]
    for x,y,i in hits:
        if x>cursor and doc.body[cursor:x].strip():missing.append((cursor,x))
        cursor=max(cursor,y)
    if cursor<b and doc.body[cursor:b].strip():missing.append((cursor,b))
    return {"node_id":node.id,"document_id":doc.document_id,"revision":doc.revision,"body_digest":doc.digest,
        "start":a,"end":b,"quote":doc.body[a:b],"chunk_ids":[i for x,y,i in hits],
        "uncovered_spans":missing,"status":"partial_chunk_coverage" if missing else "exact"}

class TurnRetrieval:
    """One instance per request/turn; exact query reuse only.
    All callers supply the version and option fingerprint. No cross-user cache.
    Failed calls are not cached; concurrent identical requests share a task.
    No tool-call count, query length, time limit or confidence policy is imposed.
    """
    def __init__(self):
        self.results={};self.inflight={};self.events=[]
    async def search(self,query,revision,options_key,fn:Callable[[],Awaitable]):
        key=(revision,options_key,query)
        t=perf_counter()
        if key in self.results:
            self.events.append({"stage":"retrieval","reuse":"cached","ms":(perf_counter()-t)*1000})
            return self.results[key]
        reused=key in self.inflight
        if not reused:
            async def run():
                try:
                    result=await fn()
                    self.results[key]=result
                    return result
                finally:self.inflight.pop(key,None)
            self.inflight[key]=asyncio.create_task(run())
        try:return await asyncio.shield(self.inflight[key])
        finally:self.events.append({"stage":"retrieval","reuse":"inflight" if reused else "fresh","ms":(perf_counter()-t)*1000})
