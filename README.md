<div align="center">

# LAGER
### Logic-Aware Graph Evidence Retrieval

**Unified, closure-aware, source-grounded evidence retrieval**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)
![Status](https://img.shields.io/badge/status-research%20prototype-334155?style=flat-square)

[R11 engineering report](docs/R11_ENGINE.zh-CN.md) · [R11 international comparison](docs/R11_COMPETITIVE_ANALYSIS.zh-CN.md) · [R11 integration & ingestion](docs/INTEGRATION_R11.zh-CN.md) · [R10 whitepaper](docs/UNIFIED_R10.zh-CN.md) · [Technical note](docs/TECHNICAL_NOTE.md) · [Comparative research report (中文 + English abstract)](docs/COMPARATIVE_RESEARCH.zh-CN.md) · [Historical aggregate results](docs/aggregate_benchmark.json)

</div>

## Architecture

LAGER retrieves complementary evidence with explicit provenance rather than only similar passages.

```mermaid
flowchart TB
  A["Canonical documents"] --> B["Structural segmentation"]
  B --> C["Sparse index"]
  B --> D["Dense matrix"]
  B --> E["Typed relationships"]
  B --> F["Versioned snapshot"]
  Q["Query"] --> H["Independent retrieval signals"]
  C --> H
  D --> H
  E --> H
  F --> H
  H --> I["Optional fusion / evidence selection"]
  L["Rules and derived statements"] --> J["Dependency closure and source anchors"]
  I --> J
  J --> K["Evidence bundle"]
```

R10 provides a unified typed-record service with dependency closure, shared evidence cost, query-local propagation and lazy selection. Earlier serving interfaces remain available. Relationship edges and scores do not establish logical entailment.

## Historical development comparison

| Method | Evidence recall | Hit-all | Local P50 |
|---|---:|---:|---:|
| Legacy, hash encoder | 40.77% | 39.29% | 1.63 ms |
| Legacy, same neural encoder | 52.38% | 50.00% | 6.00 ms |
| Legacy, relaxed retrieval | 57.74% | 55.36% | 6.36 ms |
| **LAGER dense** | **93.15%** | **91.07%** | 8.54 ms |
| LAGER hybrid | 89.29% | 89.29% | 9.53 ms |
| LAGER aligned | 93.15% | 91.07% | 9.57 ms |

Anonymized aggregate historical results on a private bilingual policy corpus: 56 authored development queries, common 2,400-character experimental budget. Neural methods share an encoder but differ in segmentation and contextual inputs. No corpus or item-level data is distributed, so these historical numbers cannot be independently reproduced here. Not a blind test, production timing or SOTA claim.

## Comparative research

The [comparative research report](docs/COMPARATIVE_RESEARCH.zh-CN.md) analyzes conditional evidence-coverage guarantees, counterexamples, computational complexity, historical baselines and representative international retrieval research through 2026. It includes [reproducible synthetic structural witnesses](experiments/theory_witnesses.py), not a public benchmark leaderboard.

## R9 scalability research

[Implementation and benchmark report (中文)](docs/SCALABILITY_R9.zh-CN.md). The exact dense serving path now uses adaptive budget-aware selection rather than full Python sorting. On one million synthetic 384-dimensional vectors, median scoring/selection fell from 1,087.80 ms to 53.89 ms with identical selected results. Explicit bounded and ANN modes are available; neither their performance nor recall is universal. Historical real-corpus regression preserved all evidence on 336 calls. See the report for limitations, including the negative high-dimensional HNSW results.

## R10 unified engine and scalability

[Architecture, mathematical analysis and measured scaling](docs/UNIFIED_R10.zh-CN.md).

| Synthetic records | Selective lexical | Broad lexical | Exact mixed |
|---:|---:|---:|---:|
| 10,000 | 0.197 ms | 0.433 ms | 0.764 ms |
| 100,000 | 0.211 ms | 2.545 ms | 6.061 ms |
| 1,000,000 | 0.139 ms | 32.340 ms | 63.897 ms |

The local query touches a fixed relevant region, not the whole corpus. The exact mixed path still scans all vectors. Synthetic local timings exclude model inference, network and generation; selected results match the corresponding full-sort references.

## R11 engineering implementation

[Architecture, mathematics, public benchmark and limitations](docs/R11_ENGINE.zh-CN.md).

R11 adds an independently runnable model-agnostic evidence service, C11 native interval / heap / posting / CSR kernels, projected spatial bounds, feasibility-pruned evidence selection, incremental context, content-addressed persistent vector indexes and embedding reuse. R10 remains the exact objective reference. The implementation is a development candidate, not a claim of world-frontier performance or universal non-regression.

```bash
python native/build_r11.py
python r11_service.py examples/unified_sample.jsonl --weights 0 1 0 0 --view concise --query "weekday equipment return"
```

## Components

| Module | Purpose |
|---|---|
| lager_r11.py, native/r11.c, r11_service.py | Progressive native evidence engine and LLM tools |
| unified.py, unified_service.py | Typed evidence index, shared closure costs, local propagation and JSONL service |
| scalable_dense.py, bounded_index.py, ann_index.py | Adaptive exact ranking, optional bounded search and ANN |
| engine.py | BM25, exact cosine, RRF, evidence coverage, dependency closure |
| concept_graph.py | Concept-based retrieval |
| structural.py | Canonical source spans and multi-resolution retrieval |
| evidence_r4.py | Experimental evidence diversity ranking |
| bilingual.py, alignment_r6.py | Bilingual morphology and candidate alignment |
| index_snapshot.py | Persistent versioned vectors and nodes |
| runtime_adapter.py, serving_r6.py | Source anchors and request-local reuse |
| muse_adapter.py | Structured knowledge record adapter |

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -q
python demo_synthetic.py
python unified_service.py examples/unified_sample.jsonl --weights 0 1 0 0 --view concise --query "weekday equipment return"
```

The demo uses invented generic policy sentences. No real source corpus, cases, queries, organization identifiers, deployment configuration, model weights or credentials are provided.

Runnable research engine, not a deployed production service. No production thresholds, budget limits or release gates are implied by experiments.
