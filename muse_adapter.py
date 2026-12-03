"""Experimental adapter for Muse's proposed JSONL structure, not a production importer."""
from engine import Node, Edge

def from_records(records):
    nodes=[]; edges=[]; unresolved=[]
    rows=list(records)
    ids={r["id"] for r in rows}
    for r in rows:
        kind=r.get("type","").lower()
        # Preserve unknown kind as unknown instead of assuming original authority.
        refs=r.get("source_references") or []
        ref=refs[0] if refs else {}
        aliases=tuple(str(x) for key in ("keywords","semantic_aliases","related_questions") for x in (r.get(key) or []))
        content=r.get("statement") or r.get("original_text") or r.get("text") or ""
        nodes.append(Node(id=r["id"],text=content,source=ref.get("document") or r.get("document") or "",
                          start=ref.get("start_char"),end=ref.get("end_char"),
                          heading=r.get("title") or ref.get("section") or "",
                          kind=kind,dependencies=tuple(r.get("dependencies") or ()),
                          aliases=aliases,metadata=dict(r)))
        # Association is separate from logical dependency.
        for x in r.get("related_cases") or ():
            if isinstance(x,str) and x in ids: edges.append(Edge(r["id"],x,"case_link"))
            else: unresolved.append((r["id"],x))
    return nodes,edges,unresolved
