"""R3: lossless clause-aware indexing and multi-resolution retrieval.
Original spans are never rewritten. Experimental ranking, not policy.
"""
import re, hashlib
from dataclasses import dataclass
from engine import Node, Engine, exact_dense
from concept_graph import ConceptGraph
CJK=re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u2e80-\u2fff]")
HEADER=re.compile(r"^#{1,6}\s+(.+)")
ITEM=re.compile(r"^(?:[A-HJ-Z]\s+|[·•●▪]|\(?\d{1,3}[.、)．]\s*|[一二三四五六七八九十]+[、.]|\d{1,2}(?=[\u3400-\u9fff]))")
PAGE=re.compile(r"^\s*\d+\s*Page\s*$",re.I)
def language(s):
    c=len(CJK.findall(s)); a=sum(x.isascii() and x.isalpha() for x in s)
    return "zh" if c else "en" if a else ""
def clause_nodes(raw,source):
    """Separate consecutive clause/language runs, preserve wrapped lines.
    Page headings and blank lines are delimiters. Never hard-split text.
    """
    nodes=[]; start=None; end=None; lang=""; heading=""; cursor=0
    def flush():
        nonlocal start,end,lang
        if start is not None:
            a,b=start,end
            while a<b and raw[a].isspace():a+=1
            while b>a and raw[b-1].isspace():b-=1
            if a<b:
                ident="S"+hashlib.sha256((source+":"+str(a)+":"+str(b)).encode()).hexdigest()[:16]
                nodes.append(Node(ident,raw[a:b],source,a,b,heading,metadata={"segmentation":"clause_run"}))
        start=end=None; lang=""
    for line in raw.splitlines(keepends=True):
        s=line.strip(); h=HEADER.match(s); cur=language(s)
        if h:
            flush();heading=h.group(1)
        elif not s or PAGE.fullmatch(s):
            flush()
        else:
            if start is not None and (ITEM.match(s) or (cur and lang and cur!=lang)):flush()
            if start is None:start=cursor;lang=cur
            end=cursor+len(line)
        cursor+=len(line)
    flush()
    return nodes

def overlap(a,b):
    return a.source==b.source and max(a.start,b.start)<min(a.end,b.end)

class MultiResolution:
    def __init__(self,coarse,fine,*,coarse_dense=None,fine_dense=None):
        self.coarse=ConceptGraph(Engine(coarse,dense=coarse_dense))
        self.fine=ConceptGraph(Engine(fine,dense=fine_dense))
        self.parents={f.id:[c.id for c in coarse if overlap(f,c)] for f in fine}
    def search(self,q,k=None,*,parent_weight=.35):
        f=self.fine.search(q,k=None,coverage_weight=0)
        c=self.coarse.search(q,k=None,coverage_weight=0)
        fm=max(f.scores.values(),default=1) or 1
        cm=max(c.scores.values(),default=1) or 1
        scores={i:s/fm+parent_weight*max((c.scores.get(j,0)/cm for j in self.parents[i]),default=0) for i,s in f.scores.items()}
        return sorted(scores,key=lambda i:(-scores[i],i))[:k]
