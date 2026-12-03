"""Experimental concept-driven complementary retrieval, independent of Muse's Lemmas.
Concepts are retrieval associations, never policy assertions. No production defaults.
"""
from dataclasses import dataclass
from collections import defaultdict
import math
import re
from engine import normalize, terms

# General domain vocabulary; left = user expressions, right = evidence vocabulary.
# No rule IDs, answers, numeric sanctions or source positions in this lexicon.
TOPICS={
 "device": (("手机","電話","手提電話","智能手表","电子设备","電子產品","电脑","平板","iphone","ipad","smartwatch","mobile phone","phone","electronic device"),("手机","电子产品","电子设备","智能手表","电脑","mobile phone","electronic device","smart watch")),
 "food": (("零食","小食","食物","食品","饮食","飲食","吃的","饼干","餅乾","面包","牛奶","坚果","薯片","糖果","snack","food","biscuit"),("食物","⻝物","食品","⻝品","饮食","飲食","饮⻝","food","biscuit","bread","nuts")),
 "attendance": (("迟到","遲到","旷课","曠課","早退","缺席","请假","請假","病假","不上课","迟来","late","absence","attendance","sick leave"),("迟到","旷课","早退","缺席","请假","考勤","attendance","absence","lateness","sick leave")),
 "uniform": (("校服","便服","私服","衣服","着装","著裝","拖鞋","洞洞鞋","礼服","禮服","uniform","dress code","slippers","crocs"),("校服","着装","穿着","拖鞋","洞洞鞋","礼服","uniform","dresscode","slippers","crocs")),
 "appearance": (("染发","染髮","烫发","燙髮","指甲","首饰","首飾","化妆","化妝","hair","makeup","jewellery"),("仪容","仪表","染发","烫发","指甲","首饰","化妆","hair","makeup","jewellery")),
 "discipline": (("处分","處分","处罚","處罰","违纪","違紀","警告","记过","記過","降级","降級","撤销","撤銷","punishment","sanction","misconduct"),("处分","违规","违纪","纪律","sanction","misconduct","disciplinary","punishment")),
 "points": (("德育","操行","扣分","加分","积分","積分","品行分","moral education","points"),("德育","操行","扣分","加分","积分","moral education","deducted","points")),
 "awards": (("奖学金","獎學金","评优","評優","优秀学生","scholarship","award"),("奖学金","评优","优秀学生","scholarship","award")),
 "academic": (("作弊","抄袭","抄襲","代写","代寫","考试","考試","cheat","plagiarism"),("学术不端","抄袭","作弊","考试","academic misconduct","plagiarism","cheat")),
 "boarding": (("宿舍","住校","寄宿","住宿","晚归","晚歸","dorm","hostel","boarding"),("宿舍","寄宿","住宿","生活老师","dorm","hostel","boarding")),
 "communication": (("联络","聯絡","联系","聯繫","打电话","打電話","找家长","家長","通知","contact","call","notify"),("联络","联系","电话","通知","contact","phone","notify")),
 "parcel": (("快递","快遞","包裹","网购","網購","parcel","delivery"),("快递","包裹","express parcel","delivery")),
 "evening": (("晚自习","晚自習","晚修","evening self study","evening self-study"),("晚自习","evening selfstudy","evening self-study")),
}
# Roles are query facets, not legal predicates or rules.
ROLES={
 "consequence": (("怎么办","怎麼辦","处分","處分","处罚","處罰","后果","後果","扣分","penalty","punishment","consequence"),("处分","纪律","扣分","没收","处理","sanction","disciplinary","confiscat","deduct")),
 "permission": (("能不能","可不可以","能否","可以","允许","允許","准不准","can i","allowed","permission"),("允许","禁止","不得","须","审批","同意","allowed","prohibit","permission")),
 "procedure": (("怎么","怎樣","怎样","如何","申请","申請","交给","交給","领取","領取","拿回","退还","退還","how","application","return"),("申请","上交","交给","领回","审批","通知","application","hand it","return","approval")),
 "timing": (("多久","几天","幾天","几点","幾點","什么时候","甚麼時候","何时","何時","时间","時間","how long","when"),("时间","当天","个月","三天","毕业","第一时间","month","day","graduation","before")),
 "exception": (("特殊","例外","批准","同意","授权","授權","exception","approved"),("特殊","例外","审批","批准","同意","except","special","approval")),
 "responsibility": (("责任","責任","谁负责","誰負責","谁承担","誰承擔","丢失","遺失","损坏","損壞","responsible","lost","damage"),("承担","责任","负责","损坏","遗失","responsib","lost","damaged"))
}
def norm(t):
    return normalize(t).replace("⻝","食").replace("⻓","长").replace("⻬","齐")
def match(t,words):
    return tuple(w for w in words if norm(w) in t)
def match_strength(t,words):
    hits=match(t,words)
    return sum(1+math.log1p(len(w)) for w in hits)

@dataclass
class SearchResult:
    selected:list
    topics:tuple
    roles:tuple
    direct:dict
    graph:dict
    scores:dict

class ConceptGraph:
    def __init__(self,base,topics=TOPICS,roles=ROLES):
        self.base=base; self.topics=topics;self.roles=roles
        self.doc_topics={};self.doc_roles={};self.post=defaultdict(dict)
        for i,d in base.nodes.items():
            t=norm(d.text+" "+d.heading+" "+" ".join(d.aliases))
            self.doc_topics[i]={c:match_strength(t,v[1]) for c,v in topics.items()}
            self.doc_roles[i]={c:match_strength(t,v[1]) for c,v in roles.items()}
            for c,s in self.doc_topics[i].items():
                if s:self.post[c][i]=s
        self.max_strength={c:max(self.post[c].values(),default=1.) for c in topics}
        self.idf={c:math.log(1+(len(base.nodes)-len(self.post[c])+.5)/(len(self.post[c])+.5)) for c in topics}
    def search(self,q,k=None,*,graph_weight=.35,role_weight=.2,coverage_weight=.25,concept_weight=.9):
        t=norm(q)
        qt={c:match_strength(t,v[0]) for c,v in self.topics.items()}
        qt={c:s for c,s in qt.items() if s}
        qr={c:match_strength(t,v[0]) for c,v in self.roles.items()}
        qr={c:s for c,s in qr.items() if s}
        result=self.base.search(q,k=k,coverage_weight=0)
        # Original lexical+semantic scores retained. Concept query variants are
        # separate retrieval channels, not a forced substitution of original text.
        base=dict(result.ranked); scale=max(base.values(),default=1) or 1
        direct={i:s/scale for i,s in base.items()}
        # Generic outcome terms ("discipline", "points") are useful facets but
        # less discriminative than the concrete subject of a multi-topic query.
        # Soft weighting only: all topics and evidence remain available.
        focus={c:s*self.idf[c] for c,s in qt.items()}
        concrete=set(focus)-{"discipline","points","communication"}
        if concrete:
            for c in set(focus)-concrete:focus[c]*=.22
        focus_norm=sum(focus.values()) or 1
        concept={i:sum(w*math.sqrt(self.doc_topics[i][c]/max(1.,self.max_strength[c])) for c,w in focus.items())/focus_norm for i in self.base.nodes}
        # Degree-normalized query-conditioned concept hyperedges. Diffusion
        # uses only anchors with query topic support, not global generic edges.
        graph=defaultdict(float)
        for c,w in focus.items():
            members=self.post[c]
            if not members:continue
            seeds=sum(direct.get(i,0)*s for i,s in members.items())/sum(members.values())
            denom=self.max_strength[c]
            for i,s in members.items():graph[i]+=w/focus_norm*seeds*s/denom
        scores={}
        candidates=set(base)|{i for i,s in concept.items() if s}
        for i in candidates:
            role=sum(qr[c]*min(1,self.doc_roles[i][c]/3) for c in qr)/(sum(qr.values()) or 1)
            scores[i]=direct.get(i,0)+concept_weight*concept[i]+graph_weight*graph[i]+role_weight*role*concept[i]
        # Complementary evidence: reward new query tokens or role coverage,
        # only when the candidate also has topical evidence. Never call this proof.
        if coverage_weight==0:
            selected=sorted(scores,key=lambda i:(-scores[i],i))[:k]
            return SearchResult(selected,tuple(qt),tuple(qr),direct,dict(graph),scores)
        qtokens=set(terms(t,2)+terms(t,3))
        selected=[];covered=set();covered_roles=set();rest=set(scores)
        while rest and (k is None or len(selected)<k):
            def utility(i):
                new=(qtokens & self.base.features[i])-covered
                fresh={r for r in qr if self.doc_roles[i][r]>0}-covered_roles
                return scores[i]+coverage_weight*(len(new)/max(1,len(qtokens))+concept[i]*len(fresh)/max(1,len(qr)))
            i=min(rest,key=lambda i:(-utility(i),i));rest.remove(i);selected.append(i)
            covered.update(qtokens & self.base.features[i])
            if concept[i]>0:covered_roles.update(r for r in qr if self.doc_roles[i][r]>0)
        return SearchResult(selected,tuple(qt),tuple(qr),direct,dict(graph),scores)
