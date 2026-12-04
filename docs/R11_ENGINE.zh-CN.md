# LAGER R11：可证界渐进式证据检索与原生执行器

**LLM-Native Certified Progressive Evidence Retrieval — engineering implementation**

状态：R11 已有独立可运行的引擎及 LLM 接口；此提交是研发候选版本，不宣称已满足所有无退步及世界前沿目标。R10 参考实现和原有调用接口仍保留。

## 1. Architecture

```mermaid
flowchart TD
 A["Typed records / passages / Muse"] --> B["Compact postings and CSR dependency graph"]
 A --> C["Vector matrix / projected partition tree / INT8 intervals"]
 Q["LLM query and caller options"] --> D["Local statistics and workload planning"]
 B --> D
 C --> D
 D --> E["Seed evidence selection"]
 E --> F["Joint block bounds and progressive certificate"]
 F --> G["Batched native interval scan / exact refinement"]
 F --> H["Compatible exact path for uncertain ranks"]
 G --> I["Cost-pruned lazy evidence selection"]
 H --> I
 I --> J["Evidence / missing dependencies / source references"]
 J --> K["LLM tools / incremental context / snapshot"]
```

R11 原生 C11 核心提供 ARM dot-product SIMD、压缩向量区间、原生堆前缀、倒排累加和 CSR 闭包遍历。Python 保留编排、文本分词、索引构建和证据组装。非 ARM 使用可移植计算路径；尚未实测 x86、GPU、多机。小规模和弱剪枝场景允许直接使用精确矩阵路径。索引内部批大小、叶大小及成本模型只影响执行方式，不限制召回数量或改变评分目标。

## 2. 数学机制

保持 R10 非负加权相关性及动态覆盖边际增益，保持声明依赖闭包和共享 JSON 字符成本。对原始向量 x、量化向量 xhat、查询 q、量化查询 qhat，有

$$
|x^Tq-\hat x^T\hat q|\leq ||x-\hat x||\,||q||+||\hat x||\,||q-\hat q||.
$$

量化索引保存向量缩放、残差及量化范数。空间树按低维投影的最大方差方向递归分区，同时维护中心半径、方向球面帽和最大范数；对每个区域使用有效上界的最小值。查询局部词面及覆盖上界向区域汇总，非负加权后得到联合上界。

### 候选证书

设候选子集中的贪心选择序列为 v_1,...,v_k，边际分数最小值为 g。若全部未纳入候选的节点在初始状态的有效联合上界严格小于 g，则每一轮外部节点都不能胜过当前选择。若最终剩余预算低于任意新根节点的最小成本，则穷举参考也无法继续选择。在相同评分、正确闭包、确定同分顺序和精确算术下，归纳得到相同结果。实际执行还必须处理数值竞争不确定性，不能满足证书时使用兼容精确路径。证书证明的是指定贪心目标，不是全局最优证据组合或自然语言答案正确性。

新增可行性剪枝：当根节点尚未被选中且自身序列化成本已超过剩余预算，其完整新增闭包必然不可行。候选前缀扩展时可直接排除这些节点。等成本、无依赖的相关性检索可等价化为由预算和记录成本推导的精确前缀，不存在产品固定 Top-K 限制。

当前浮点保护量基于普通 float32 归约的保守工程分析，尚未进行机器形式化验证。不能宣称对任意 BLAS 或恶意数值输入具有逐位一致保证。测试使用归一化有限向量。

## 3. LLM 工具与存储

- search：原始自然语言查询及声明闭包。
- expand：在同内容快照且调用方明确提供已知证据时，以已知集合初始化覆盖与共享成本，返回新增证据；版本不匹配时返回完整结果。
- search_multi：多查询保持各自排序，合并去重证据；预算为每个查询的预算，而非合并包全局预算。
- resolve / get_record / get_source：按 ID 读取完整依赖、原始记录与来源；关联规则不冒充逻辑蕴含。

R11Service 提供模型无关函数工具 schema、Python 调用、持续 JSONL 和显式启动的 localhost HTTP 服务。可选 SQLite embedding 缓存按模型身份及文本内容复用，支持内容地址化向量/空间索引快照及内存映射，文件校验，原子切换知识快照。插入、修改、删除只重新编码变化文本，但结构索引仍全量重建，不是完整动态倒排/空间增量更新。Token 计数可由调用方提供；当前预算依然是 evidence JSON 字符而非模型 token。

## 4. Measured comparison

所有本机实验在 Apple M1 Max / 64 GB Mac 运行。合成规模实验、公共文本实验、原生 Top-20 实验是不同任务，不混算端到端加速。模型编码、网络和 LLM 生成不含在检索计时内。下列是研发过程中保存的同轮实测；普通规模与公共文本数据采集于最终等成本小查询快速路径加入之前，另有独立小查询修正回归。所有比较均检查了声明的相同输出或近邻集合。

### 4.1 普通规模对照

| N | Task | R10 P50 ms | R11 P50 ms | Output equal |
|---:|---|---:|---:|---|
| 10,000 | local | 0.148 | 0.147 | True |
| 10,000 | broad | 0.499 | 0.626 | True |
| 10,000 | mixed | 0.803 | 0.800 | True |
| 10,000 | joint | 1.983 | 0.901 | True |
| 100,000 | local | 0.173 | 0.183 | True |
| 100,000 | broad | 2.885 | 1.750 | True |
| 100,000 | mixed | 6.618 | 3.551 | True |
| 100,000 | joint | 17.213 | 6.220 | True |
| 1,000,000 | local | 0.166 | 0.175 | True |
| 1,000,000 | broad | 34.065 | 15.445 | True |
| 1,000,000 | mixed | 68.187 | 50.810 | True |
| 1,000,000 | joint | 273.794 | 50.683 | True |
| 1,000,000 | identical_tie | 72.665 | 51.293 | True |

最新小查询等成本回归（31次交错运行）：

| Task | R10 P50 ms | R11 P50 ms |
|---|---:|---:|
| local | 0.1429 | 0.1479 |
| broad | 0.4837 | 0.1897 |

### 4.2 空间剪枝正例与限制

128个合成簇、24个显式词面种子、均匀记录成本；预算由20个等成本记录的实际序列化长度得到。该正例用于证明实现可避免访问全量压缩向量，不是任意数据分布的次线性证明。

| N | R10 ms | R11 ms | Space-pruned | Compressed scanned | Exact vector evaluations |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 7.051 | 5.055 | 25,772 | 74,228 | 48 |
| 1,000,000 | 61.979 | 28.783 | 761,237 | 238,763 | 48 |

另一组非均匀逻辑证据成本簇实验因为种子未填满预算而走精确路径（r11_geometry_results.json）。普通随机向量也可能访问全库。

### 4.3 真实公共 BEIR SciFact

官方测试 split 5183篇文档、300题；源数据：https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip；官方 MD5 5f7d1de60b170fc8027bb7898e2efca1。本机使用同一个 multilingual MiniLM 模型，8000个 evidence JSON 字符作为共同实验预算。900组配对选择顺序一致。不是无预算的官方 nDCG@10 榜单成绩。

| Method | Evidence recall | Hit-all | P50 ms | P95 ms |
|---|---:|---:|---:|---:|
| BM25/R10 | 72.18% | 69.67% | 0.643 | 49.200 |
| BM25/R11 | 72.18% | 69.67% | 0.356 | 0.571 |
| Dense/R10 | 52.83% | 50.67% | 0.647 | 25.229 |
| Dense/R11 | 52.83% | 50.67% | 0.448 | 0.936 |
| Hybrid/R10 | 68.15% | 66.00% | 0.860 | 30.843 |
| Hybrid/R11 | 68.15% | 66.00% | 0.510 | 0.755 |

本语料纯 BM25 高于现有编码器的混合配置。未调参夸大质量，保留全部模式。

### 4.4 公共真实向量的国际内核比较（独立 Top-20 任务）

| Method | P50 ms | P95 ms | NN recall@20 |
|---|---:|---:|---:|
| R10 exact score and prefix | 0.128 | 0.289 | 100.00% |
| R11 adaptive top-k | 0.065 | 0.132 | 100.00% |
| R11 forced interval top-k | 0.228 | 0.398 | 100.00% |
| Faiss FlatIP | 0.187 | 0.380 | 100.00% |
| Faiss HNSW ef=32 | 0.042 | 0.073 | 97.08% |
| Faiss HNSW ef=128 | 0.138 | 0.237 | 99.88% |
| Faiss HNSW ef=512 | 0.541 | 0.758 | 100.00% |

### 4.5 历史原筛法及早期 R11 对照（10万随机384维向量，6查询）

| Method | P50 ms | NN recall@20 |
|---|---:|---:|
| R10 exact vector component | 4.908 | 100.00% |
| R11 native bounded top20 | 1.140 | 100.00% |
| Faiss IndexFlatIP | 3.627 | 100.00% |
| Faiss HNSW ef=128 | 1.159 | 18.33% |
| Faiss HNSW ef=512 | 3.721 | 58.33% |
| Faiss HNSW ef=2048 | 13.828 | 88.33% |
| original Python reconstructed component | 1520.092 | 100.00% |

以上历史原筛法仅复现逐条 Python 点积与全排序，不是原产品端到端计时。早期 R11 为独立向量原型，近邻集合一致不等于完整证据顺序保证。

### 4.6 内存和构建成本

| Method | RSS after GC MB | Peak RSS MB | Build s |
|---|---:|---:|---:|
| r10 | 839.07 | 839.19 | 1.382 |
| r11 | 887.65 | 887.75 | 1.820 |

独立进程十万合成记录，包含解释器和分配器保留页。压缩入库、共享特征、较小构建批量降低了此前额外内存，但测得 R11 RSS 和构建耗时仍更高。持久 mmap 不是自动证明总资源减少，磁盘成本与冷访问需另外测量。

## 5. Complexity and limitations

设 B_q 为实际访问区域数，C_q 为实际量化扫描行数，V_q 为实际精算行数，P_q 为实际 posting 访问量，E_q 为依赖访问量。查询成本含区域上界、C_q d 量化工作、V_q d 精算、P_q、E_q、证据选择及输出成本。不同查询可以退化到 O(Nd) 精确扫描；不承诺普遍次线性。公开 SciFact 只验证了一个小规模公共真实文本任务；未做真实亿级、独立大规模 ANN/BRIGHT-Pro、多并发、实际 LLM 回答准确率和端到端 Token 成本验证。索引构建及内存代价尚未完全消除。实际原系统部署未替换。不可据此宣称世界第一或全部维度不退步。

## 6. Run

```bash
pip install -r requirements.txt
python native/build_r11.py
python -m unittest -q
python r11_service.py examples/unified_sample.jsonl --weights 0 1 0 0 --view concise --query "weekday equipment return"
```

可选神经编码、持久缓存与模型工具服务：

```bash
python r11_service.py examples/unified_sample.jsonl \
  --weights 1 .15 0 0 \
  --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  --cache .r11-cache/embeddings --storage .r11-cache/index
```

JSONL 示例：

```json
{"op":"search","query":"weekday equipment return"}
{"op":"resolve","ids":["L1"]}
{"op":"search_multi","queries":["weekday equipment return","closing time"]}
```

HTTP 模式由调用方显式指定 --http-port，仅监听 localhost，GET /tools，POST /query。生产身份认证、远程部署和主应用集成尚未完成。

实验代码和汇总数据见 experiments/r11_*.py/json。公共数据及模型由使用者从原始来源取得；私有语料、案例、证明文件、凭据均不分发。未新增正式产品规则、隐藏候选上限、召回阈值或固定证据预算。实验参数仅用于复现。

See also: [International comparison](R11_COMPETITIVE_ANALYSIS.zh-CN.md) · [Integration and knowledge ingestion](INTEGRATION_R11.zh-CN.md).
