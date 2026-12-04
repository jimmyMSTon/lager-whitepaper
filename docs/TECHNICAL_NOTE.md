# LAGER technical note

For the latest unified implementation and scaling analysis, see the [R10 whitepaper](UNIFIED_R10.zh-CN.md). Earlier modules described below remain available.

## Motivation

A relevant passage may omit conditions, exceptions or supporting evidence. LAGER studies source-grounded retrieval with explicit provenance and separately measurable ranking signals.

## Indexing

Structural segmentation retains character spans in the canonical source body. Sparse postings use character bigrams, trigrams and Latin words. Normalized document vectors form a matrix A; for normalized query v, exact cosine scores are A v in O(Nd). The snapshot stores nodes and vectors, checks supplied source/model identity and vector digests, and uses atomic replacement.

## Ranking

BM25 scores lexical relevance. RRF combines ranks using reciprocal shifted rank sums, not calibrated probabilities. Coarse retrieval can supply a prior to overlapping fine units. Concept and bilingual relationships add candidate signals without asserting equivalence or entailment.

Evidence selection studies relevance plus marginal uncovered features, facets, distinct sources and optional semantic redundancy. Greedy heuristics do not prove global optimality. Dense ranking outperformed several complex combinations in the historical study.

Given an explicit dependency graph, the original-source closure of a rule is itself; the closure of a derived statement is the union of its direct dependencies' closures. Cycles and missing dependencies are reported. A structurally valid graph is not a verified logical proof.

## Serving

Source anchors map canonical spans to intersecting host chunk IDs. Synthetic fixtures do not establish live database compatibility. Request-local reuse keys include source version, options and identical query; concurrent identical requests can share computation. Failed work is not cached. The earlier serving adapter handles original source units. R10 integrates passages and typed knowledge via KnowledgeService, with explicit dependency closure and shared evidence costs.

## Evaluation and limitations

Historical aggregate metrics are retained in aggregate_benchmark.json. No source corpus, evaluation items or case data are distributed. The comparison uses authored development queries, not independent blind testing, and does not measure answer accuracy or production latency. The synthetic demo and unit tests test functionality only.

## References

- Robertson & Zaragoza (2009), BM25 and Beyond: https://doi.org/10.1561/1500000019
- Cormack, Clarke & Buettcher (2009), Reciprocal Rank Fusion: https://doi.org/10.1145/1571941.1572114
- Carbonell & Goldstein (1998), MMR: https://doi.org/10.1145/290941.291025

LAGER combines established methods with evidence-oriented engineering; it does not claim that these established algorithms are original.
