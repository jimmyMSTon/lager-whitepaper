"""Reproducible structural witnesses, not an accuracy benchmark.
All texts, ranks and dependencies are synthetic. No trained model or private data.
Run from repository root: python experiments/theory_witnesses.py
"""
import json, sys, itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import Node, Engine

def n(i,kind="rule",deps=()):
    return Node(i,"Fictional evidence "+i,"synthetic",None,None,
                kind=kind,dependencies=deps)

# Three required independent source units; a two-unit cap cannot return all.
rules=[n("R1"),n("R2"),n("R3")]
legacy=[r.id for r in rules[:2]]
lemma=n("L1","lemma",("R1","R2"))
derived=n("L2","lemma",("L1","R3"))
e=Engine(rules+[lemma,derived],dense=lambda q:[("L2",1.)])
r=e.search("opaquequery",k=1,coverage_weight=0)
assert r.selected==["L2"]
assert set(r.sources["L2"])=={"R1","R2","R3"}
bundle=e.evidence_bundle(r)
assert len(bundle["original_sources"])==3
# Declared dependency closure is structural; it does not prove the fictional lemma.
# Identical scalar scores cannot distinguish useful facets from redundant passages.
nodes=[n("A"),n("B"),n("C")]
f=Engine(nodes,dense=lambda q:[("A",.99),("B",.98),("C",.60)])
plain=f.search("opaquequery",k=2,coverage_weight=0)
diverse=f.search("opaquequery",k=2,coverage_weight=1,facets={"a":["A","B"],"b":["C"]})
assert plain.selected==["A","B"]
assert set(diverse.selected)=={"A","C"}
assert set(diverse.covered_facets)=={"a","b"}
# Score-ordered budget packing (as in the serving adapter) has no constant
# approximation ratio for modular relevance over heterogeneous item lengths.
# The single large item scores 2, and m short items score 1 apiece.
packing=[]
for m in [4,16,64,256]:
    items=[(2,m)]+[(1,1)]*m
    rem=m;greedy=0
    for score,cost in items:
        if cost<=rem:greedy+=score;rem-=cost
    optimum=m
    packing.append({"budget":m,"greedy":greedy,"optimum":optimum,"ratio":greedy/optimum})
out={"kind":"constructed structural witnesses; not empirical retrieval performance",
     "same_source_cap":{"required":3,"cap":2,"legacy_recall":2/3,"legacy_hit_all":False},
     "declared_closure":{"selected":r.selected,"source_ids":sorted(x.id for x in bundle["original_sources"]),"hit_all":True},
     "facet_coverage":{"plain_selected":plain.selected,"plain_coverage":.5,"facet_selected":diverse.selected,"facet_coverage":1.},
     "budget_counterexample":packing}
p=Path(__file__).with_name("theory_witnesses_results.json")
p.write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
