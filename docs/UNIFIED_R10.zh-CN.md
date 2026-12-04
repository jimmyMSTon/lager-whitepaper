# LAGER R10：统一闭包感知证据检索白皮书

**Unified Closure-Aware Evidence Retrieval — Architecture, Theory and Scalability**

2026-12-04 · R10 技术研究报告

[项目首页](../README.md) · [历史国际方法比较](COMPARATIVE_RESEARCH.zh-CN.md) · [R9 规模实验](SCALABILITY_R9.zh-CN.md)

## 摘要 / Abstract

R10 将普通事实、原文片段、规则、派生命题、解释及案例纳入统一检索。其新增核心机制为查询局部倒排传播、共享依赖成本与基于上界的惰性边际增益选择。选中派生节点时，同时恢复声明的原始和中间依赖，避免重复计费与重复引用。它不依赖生成式摘要来替代原始依据，也不把普通主题关系视为逻辑蕴含。

R10 integrates typed records, source passages, declared dependencies and optional dense scores in a single evidence-selection service. It combines query-local sparse accumulation, reverse dependency propagation, shared closure cost and lazy upper-bound selection. In synthetic scaling tests with one million records, median local retrieval was 0.139 ms for a selective lexical query, 32.340 ms for a broad lexical query and 63.897 ms for exact mixed retrieval. The selected outputs matched the corresponding full-sort references. The dense path still scans the vector matrix; sublinear semantic search is not established. The results do not imply production latency or state-of-the-art performance.

## 1. 统一引擎

```mermaid
flowchart TD
 A["Passages / facts / typed knowledge"] --> B["Canonical records and provenance"]
 B --> C["Inverted postings"]
 B --> D["Optional dense matrix"]
 B --> E["Declared dependency DAG"]
 Q["Query and caller options"] --> C
 Q --> D
 C --> F["Local scores and affected dependency region"]
 D --> F
 E --> F
 F --> G["Upper-bound lazy evidence selection"]
 E --> G
 G --> H["Shared dependency closure and exact serialized cost"]
 H --> I["Evidence bundle + missing dependencies"]
 B --> J["Full original record lookup"]
```

[unified.py](../unified.py) 实现统一索引和筛选；[unified_service.py](../unified_service.py) 提供 Python API、JSONL 文件/目录/ZIP 读取、向量缓存、持续 stdin/stdout JSONL 接口与原始记录查询。原文适配保留来源坐标和引用状态。旧 serving_r6 接口仍可独立使用，R9 的分块与 HNSW 是独立实验路径，尚未接入 R10 的联合评分。未更改旧接口默认行为。

## 2. 数学目标及共享成本

设 v 的声明闭包 C(v) 包含自身及所有可达声明依赖，S 为已经取得的证据集合，c(u) 为每项紧凑 JSON 序列化长度加分隔符成本。新增成本为

$$
\Delta(v\mid S)=\sum_{u\in C(v)\setminus S}c(u).
$$

当两个派生命题共享前提时，共享节点只需要一次传输。非空证据数组的成本为 1 加所有已选证据记录的 c(u) 之和；空数组为两个字符。预算由调用方指定或留空，计量的是 evidence 数组的字符数，不是 token 数，也不包括整个响应对象。

设 s(v) 为非负加权相关性（归一化 BM25 型词面分数和余弦分数的非负部分），Q(v) 与 F(v) 为闭包内可覆盖的查询词和显式方面集合。边际增益包含 s(v)、尚未覆盖的词权重及方面权重。覆盖项按总权重归一化；四项权重由调用方明确给定。

### 上界及正确性范围

闭包中所有词集合的并集权重不超过各节点词权重之和，因此可沿 DAG 传播非负质量之和并截断至总查询质量，形成边际增益上界。显式方面同理。随着已选集合扩大，未覆盖增益不增，旧边际分数可用作新分数上界。

算法合并尚未展开的上界排名前缀与已评估候选堆；必要时扩大前缀或重新评估过期分数。候选闭包与当前集合的并超过预算时，后续集合扩大不能使该并重新可行。在精确算术、有效上界与确定性 ID 同分顺序下，由归纳可知它与每步穷举所有候选的同目标贪心选择一致。浮点实现使用保守余量并进行了实际回归；不是机器形式化认证，也不是全局最优覆盖保证。缺失依赖单独报告，证据召回和证书绑定均不等于逻辑有效性。

## 3. 规模化时间函数

令 N 为知识节点数，d 为向量维度，P(q) 为查询涉及的 posting 总长度，A(q) 为反向依赖传播实际触及的节点区域，E_A 为区域中访问的边数。K 为实际选择的根节点数。定义 T_select 包含前缀扩展、闭包计算、边际评估、堆操作与证据序列化；不能省略输出成本。

| 路径 | 复杂度或增长特征 |
|---|---|
| 历史逐条向量与全排序 | O(Nd + N log N)，不含编码 |
| R10 精确混合 | O(Nd + N + P + E) + T_select 的一般上界表达；启用覆盖传播时需访问相关全数组/DAG |
| R10 局部词面与依赖传播 | O(P log P + E_A + abs(A) log abs(A)) + T_select |
| 无预算全量返回 | 还必须承担实际全量输出成本 |

局部路径不建立全库查询分数数组。若 P、受影响依赖区域、可竞争候选及输出规模保持固定，候选发现和选择的操作量可基本不随 N 增长。新增文档可能改变 IDF、平均长度、排名及候选数量；因此并非所有查询的常数时间保证。实现使用局部/全数组计算量代理选择两种等价算法，不是硬性召回门槛。高频查询可能退化至全数组路径；混合检索至少执行 O(Nd) 全量向量评分，前缀扩展的最坏开销也可能达到全排序量级。

## 4. 实际规模实验

Mac M1 Max / 64 GB；合成类型化记录、24个固定匹配节点及大量无关记录；人工384维向量，实验预算4096个序列化 evidence 字符。所有规模均与同评分、同闭包可行性的全排序参考结果一致。参考返回 ID，R10 还实际组装证据；不能视为完全相同服务的吞吐对照。

| N | 局部词面 P50 | 全数组词面参考 | 广泛词面 P50 | 精确混合 P50 | 混合全排序参考 |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.197 ms | 0.058 ms | 0.433 ms | 0.764 ms | 1.079 ms |
| 100,000 | 0.211 ms | 0.390 ms | 2.545 ms | 6.061 ms | 12.261 ms |
| 1,000,000 | 0.139 ms | 7.241 ms | 32.340 ms | 63.897 ms | 145.928 ms |

百万级选择性查询返回22条证据记录（包含共享依赖），局部路径仅16次候选评估；无向量索引构建14.47秒。局部路径约52倍于全数组词面参考；混合路径相对同目标全排序参考约2.28倍。小规模全数组参考可能更快，不能笼统宣称所有查询加速。三个规模中选择性查询时间约0.14–0.21ms，测量差异不代表规模越大越快。

[可复现实验](../experiments/unified_scale.py) · [实际数据](../experiments/unified_scale_results.json)

### 容量外推（非实测）

固定384维 float32 向量需要 4Nd 字节。按百万级混合检索63.897ms简单线性外推：

| N | 向量矩阵大小（十进制） | 混合耗时 |
|---:|---:|---:|
| 100,000 | 153.6 MB | 6.061 ms 实测 |
| 1,000,000 | 1.536 GB | 63.897 ms 实测 |
| 10,000,000 | 15.36 GB | 0.639 s 外推 |
| 100,000,000 | 153.6 GB | 6.390 s 外推 |
| 1,000,000,000 | 1.536 TB | 63.897 s 外推 |

仅矩阵大小，不含文本、索引、缓存和临时数组。超出内存时线性延迟外推可能严重失真。真实百万文档、并发服务、查询编码、网络及答案生成不在规模实验内。

## 5. 与其他检索路线的增长对比

| 方法 | 典型计算特征 | 与 R10 的关系 |
|---|---|---|
| Flat dense | O(Nd) 分数扫描 | R10 dense 仍采用精确矩阵 |
| BM25 倒排 | 取决于 posting 访问量 | R10 在局部倒排之上增加依赖传播与证据闭包 |
| WAND / Block-Max WAND | 利用有效分数上界跳过 posting 或块 | R10 上界选择面向已组织的联合证据，并非成熟 Block-Max 倒排实现 |
| HNSW | 有利分布下常呈近似对数式增长；最坏可退化 | R9 可选实验，尚未与 R10 完整闭包候选发现统一 |
| IVF | 粗聚类评分加被访问簇的候选计算；平衡簇、固定 probe、适当聚类数时可呈平方根级 | 近似召回与速度折衷，不是普遍 O(sqrt(N)) 保证 |
| ColBERT / SPLADE | 晚交互或学习稀疏表示，效率依赖索引及模型 | 可作为互补的候选信号；当前没有对应训练或同数据对照 |
| RAPTOR / GraphRAG / HippoRAG | 层级、摘要或图检索，复杂度依具体实现 | R10 区分显式逻辑依赖与关联检索，不替代开放式推理搜索 |

机制比较以[既有国际研究综述](COMPARATIVE_RESEARCH.zh-CN.md)及下列文献为依据，而非国际实测排名。倒排与 ANN 的复杂度都依赖数据及召回要求，不应将理想增长函数解释为绝对延迟。

- Broder et al. (2003), Efficient Query Evaluation Using a Two-Level Retrieval Process. https://doi.org/10.1145/956863.956944
- Ding & Suel (2011), Faster Top-k Document Retrieval Using Block-Max Indexes. https://doi.org/10.1145/2009916.2010048
- Malkov & Yashunin, HNSW. https://arxiv.org/abs/1603.09320
- Johnson, Douze & Jégou, Billion-scale similarity search with GPUs. https://arxiv.org/abs/1702.08734

## 6. 历史真实语料回归

同一多语言编码器、既有622个原文单元与56道开发问题，8000个序列化 evidence 字符的共同实验预算。

| 模式 | 标注证据召回 | 全部证据命中 | P50 |
|---|---:|---:|---:|
| dense / detailed | 89.88% | 85.71% | 4.824 ms |
| hybrid / detailed | 92.26% | 89.29% | 4.797 ms |
| hybrid / concise | 93.15% | 91.07% | 4.838 ms |
| coverage / concise | 93.15% | 91.07% | 4.807 ms |

四种配置224次结果与穷举贪心参考完全一致。覆盖配置未进一步改善整体召回；精简引用可提高有效正文容量。旧 R8 对照为2400个原文字符预算，不可直接跨轮计算加速或质量提升。[匿名汇总](../experiments/unified_historical_summary.json)。原始私有语料、记录、问句及验证证明文件不发布，历史结果不是独立盲测或答案正确率。公开合成脚本用于复现实验机制与规模增长。

## 7. 使用方法

```bash
pip install -r requirements.txt
python -m unittest -q
python unified_service.py examples/unified_sample.jsonl --weights 0 1 0 0 --view concise --query "weekday equipment return"
```

示例参数仅用于演示，由调用方选择。可选模型及持久缓存：

```bash
python unified_service.py examples/unified_sample.jsonl --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --cache .unified-cache --weights 1 .15 0 0 --view concise
```

持续服务每行接收一个 JSON 请求，例如：

```json
{"query":"weekday equipment return","budget":4096}
{"op":"record","id":"L1"}
```

concise 视图将派生记录的完全相同来源引用关联至闭包内的原始记录，并保留完整原始记录查询能力。形式化证书摘要与原记录内容绑定检查不是重新执行证明。

## 8. 结论及当前边界

R10 已经将证据结构、共享成本、显式依赖及快速候选选择合并为可运行的本地引擎。选择性查询可以避免全库扫描；高维精确混合检索仍有线性评分成本。现有成果不能证明世界领先：真实超大规模语料、独立国际基准、增量索引、语义候选与闭包联合、生产部署仍未完成。后续可以研究高召回语义索引及联合上界剪枝；这些研究方向不构成新的产品规则或发布门槛。
