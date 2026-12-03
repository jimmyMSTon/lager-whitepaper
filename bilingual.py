"""R5 experiment: structural bilingual links + English character morphology.
All links are retrieval hypotheses; not assertions of translation equivalence.
Original Chinese and English source spans remain separate."""
from collections import Counter,defaultdict
import re,math
from structural import language
from engine import normalize
MARK=re.compile(r"^\s*(\d{1,3})[.、．)]")
BULLET=re.compile(r"^\s*[·•●▪]")
def marker(n):
    m=MARK.match(n.text)
    if m:return ("number",int(m.group(1)))
    if BULLET.match(n.text):return ("bullet",None)
    return ("plain",None)
def groups(nodes):
    blocks=[]
    for n in sorted(nodes,key=lambda n:(n.source,n.start)):
        lang=language(n.text)
        if not lang:continue
        key=(n.source,n.heading,lang)
        if not blocks or blocks[-1][0]!=key:blocks.append((key,[n]))
        else:blocks[-1][1].append(n)
    return blocks
def bilingual_edges(nodes):
    blocks=groups(nodes);links=defaultdict(dict)
    for ((s,h,l),a),((s2,h2,l2),b) in zip(blocks,blocks[1:]):
        if s!=s2 or h!=h2 or l!="zh" or l2!="en":continue
        am=defaultdict(list);bm=defaultdict(list)
        for n in a:
            x=marker(n)
            if x[0]=="number":am[x].append(n)
        for n in b:
            x=marker(n)
            if x[0]=="number":bm[x].append(n)
        for x in am.keys()&bm.keys():
            if len(am[x])==len(bm[x])==1:
                u,v=am[x][0],bm[x][0]
                links[u.id][v.id]="matching_number";links[v.id][u.id]="matching_number"
        # A positional hypothesis only for structurally matching lists/runs.
        if len(a)==len(b) and all(marker(u)==marker(v) for u,v in zip(a,b)):
            for u,v in zip(a,b):
                links[u.id].setdefault(v.id,"parallel_position")
                links[v.id].setdefault(u.id,"parallel_position")
    return dict(links)
def english_features(s):
    out=[]
    for w in re.findall(r"[a-z]+",normalize(s)):
        out.append("w:"+w)
        if len(w)>=3:
            out.extend("g:"+w[i:i+3] for i in range(len(w)-2))
    return out
class EnglishMorph:
    def __init__(self,nodes):
        self.post=defaultdict(dict);self.length={};self.N=len(nodes)
        for n in nodes:
            tf=Counter(english_features(n.text+" "+n.heading));self.length[n.id]=sum(tf.values())
            for x,v in tf.items():self.post[x][n.id]=v
        self.avg=sum(self.length.values())/max(1,len(nodes)) or 1
    def scores(self,q):
        out=defaultdict(float)
        for t in set(english_features(q)):
            p=self.post.get(t,{})
            if not p:continue
            idf=math.log(1+(self.N-len(p)+.5)/(len(p)+.5))
            for i,f in p.items():out[i]+=idf*2.2*f/(f+1.2*(.25+.75*self.length[i]/self.avg))
        scale=max(out.values(),default=1) or 1
        return {i:s/scale for i,s in out.items()}
class Bridge:
    def __init__(self,nodes):
        self.links=bilingual_edges(nodes);self.morph=EnglishMorph(nodes)
    def rank(self,q,prior,*,morph_weight=.8,bridge_weight=.65):
        # Rank prior retained, English morphology and bilingual alignment only add evidence.
        direct={i:1/(1+j/30) for j,i in enumerate(prior)}
        lexical=self.morph.scores(q)
        scores={i:s+morph_weight*lexical.get(i,0) for i,s in direct.items()}
        for i,s in lexical.items():scores.setdefault(i,morph_weight*s)
        for i,s in lexical.items():
            for j,kind in self.links.get(i,{}).items():
                strength=1. if kind=="matching_number" else .75
                scores[j]=scores.get(j,0)+bridge_weight*strength*s
        return sorted(scores,key=lambda i:(-scores[i],i))
