# LAGER：证据检索架构的理论分析与国际方法比较

> 本文为历史版本分析。当前统一检索及最新规模实验见 [R10 白皮书](UNIFIED_R10.zh-CN.md)；旧版实现局限不能直接视为 R10 状态。

**Logic-Aware Graph Evidence Retrieval: theoretical capabilities, limitations and comparative study**

2026-12-04 · 技术研究报告 · v1.0 · 公开研究版

[项目首页](../README.md) | [技术概要](TECHNICAL_NOTE.md) | [匿名历史实验](aggregate_benchmark.json) | [可复现结构实验](../experiments/theory_witnesses.py)

> 本报告对公开实现 2baf9f8 的机制进行分析，并对原始检索方案的匿名历史实验进行复核。国际方法的比较来自代表性公开论文，不是统一语料上的实测排行榜。未声称 LAGER 达到 SOTA，也未将潜在能力冒充已完成的生产能力。所有数学模型及后续实验建议不构成产品运行约束。

## 摘要

传统信息检索主要优化单个文档或片段与查询的相关性，而证据驱动问答还要求取得互补条件、例外及可追溯的原始依据。LAGER 将稀疏召回、精确向量打分、原文多尺度结构、概念与双语关联、互补证据选择以及显式逻辑依赖闭包组织为模块化架构。理论上，原始片段数量限制可能使完整证据召回不可达；显式依赖闭包能恢复已声明的完整依据，但不能保证发现所有相关结论或证明自然语言语义正确。报告给出该条件下的可达性分析、覆盖目标的次模性质，以及现有预算贪心方法的反例，并讨论与 BM25、DPR、SPLADE、ColBERTv2/PLAID、HNSW、RAPTOR、GraphRAG、HippoRAG 2、ReasonIR 和 2026 年多方面证据检索研究的关系。在56道历史开发期问题中，使用同一多语言编码器与同一证据字符预算，LAGER dense 的宏平均证据召回率为93.15%，原方案放宽筛选限制后为57.74%；完整证据命中率为91.07%与55.36%。LAGER 本地 P50 为8.54 ms，对照为6.36 ms。复杂混合与对齐分支未在整体实验中超过独立 dense。结论是：LAGER 具有可审计、可组合的领域证据检索潜力，但尚未证明其通用语义能力、规模化效率或推理检索性能优于国际先进方法。

### Abstract

LAGER is a modular, source-grounded retrieval architecture rather than a newly trained embedding model. It combines lexical and exact dense scoring, source-preserving structural segmentation, optional concept and bilingual signals, complementary evidence selection, and explicit dependency closure. We establish conditional structural advantages and identify counterexamples to unconditional ranking and budget-packing guarantees. On 56 previously authored development queries under a common character budget and neural encoder, the dense variant achieved 93.15% macro source-span recall versus 57.74% for a relaxed legacy reconstruction. Complete labelled evidence coverage was 91.07% versus 55.36%; median local retrieval latency was 8.54 versus 6.36 ms. These results concern a private corpus, not a public benchmark, independent test, or end-to-end answer accuracy. We compare architectural capabilities with representative classical, neural, hierarchical, graph-based and reasoning-intensive retrieval systems, including work published in 2026. Explicit provenance and dependency closure are the distinctive engineering focus; global relevance discovery, formal semantic correctness, and frontier-level performance remain unestablished.

## 1. 研究对象与评价维度

将检索问题拆成四个互不等同的对象：

1. **表示能力**：能否把查询和文本映射为有效的相关性信号。
2. **搜索能力**：给定表示，能否高效找到候选。
3. **证据集合能力**：能否同时取得回答所需的不同证据，而不是重复同一事实。
4. **论证能力**：能否说明结论依赖哪些原始依据；给定形式前提与证明，是否可独立检验其有效性。

向量相似度、ANN 近邻精度、标注证据召回率、逻辑有效性和最终回答正确率分别属于不同维度。不能用其中任何一个直接替代其他指标。

令文档集合为 D，结构化检索单元为 V，查询为 q，候选集合为 C(q)，最终选择为 E(q)，人工标注的必要证据为 G(q)。目标不是只最大化某个标量 s(q,v)，而是获得一个可追溯、尽可能覆盖 G(q) 的集合。G(q) 通常未知，且某些问题存在多种等价证据组合。检索模型只能估计相关性；形式推理只有在明确的前提与语义下才成立。

## 2. 原筛法与 LAGER 的数学机制

### 2.1 原方案（匿名历史基线）

原方案使用固定长度片段、SQLite FTS5 字符三元检索、向量逐条余弦打分、词面分数归一化以及线性加权融合。典型分数可写为

$$
s_0(q,v)=a\,s_{dense}(q,v)+b\,\widetilde{s}_{lex}(q,v)+s_{title}(q,v).
$$

这是结构示意，不把实验中的权重、候选数量或阈值作为任何通用搜索定律。原实验配置还限制候选池与同一文档返回数量。旧方法的优势是依赖少、结构简单、适合直接在既有数据库中运行；局限在于短词、跨片段证据以及相关性分数对多方面覆盖的表达。

### 2.2 LAGER 的独立信号

稀疏分支采用二元、三元字符与英文词元倒排表。每个词元 t 的 BM25 贡献为

$$
IDF(t)\frac{f(t,v)(k_1+1)}{f(t,v)+k_1(1-b+b|v|/\overline{|v|})}.
$$

经典 BM25 原理见 [1]；LAGER 的不同之处在于分词与上下文组织，并非发明新的 BM25。

给定归一化文档矩阵 A 和归一化查询向量 u，精确向量打分为

$$s_{dense}=Au.$$

在非零向量、精确算术的条件下，它与逐条余弦计算等价；实现采用 float32，存在舍入误差。近零向量使用数值保护。所谓精确只指相对于既定向量的搜索，不代表找到了所有语义相关的证据。

多路排名可使用 RRF [2]：

$$
s_{RRF}(v)=\sum_{j:v\in C_j}\frac{1}{k_0+r_j(v)}.
$$

RRF 对保持各通道排名的严格单调分数变换不敏感，因此无需直接比较不同量纲的原始分数。但它也会丢失分差大小，不能推导校准置信度，不能保证加入任何额外通道都会改善排序。

### 2.3 原文结构与不同关系类型

细粒度单元保留原文起止坐标；粗细单元之间采用区间重叠关系。可选多尺度分支对细粒度分数加入粗粒度父级信号，而不是将整份文档的摘要视为原文证据。

区别以下关系：

- 原文区间重叠：定位与上下文组织。
- 概念及双语候选关联：提供搜索线索。
- 声明的逻辑依赖：提供原始依据闭包。
- 形式证明（外部可选能力）：核验明确形式系统中的推导。

这些边的语义不相同；将关联边作为蕴含边是逻辑错误。当前公开实现提供前三种原型能力，没有内置通用定理证明器。

## 3. 理论结果：优势的成立条件及反例

以下是针对架构的数学分析，不是对所有自然语言查询的性能证明。

### 命题 1：同源数量限制导致结构性召回上界

设一个查询需要 m 个彼此不同的原始单元，且这些单元均来自同一文档，每个标注证据只能被对应单元完整覆盖。若返回上限为 c，则

$$
Recall(q)\leq\frac{\min(c,m)}{m}.
$$

当 m > c 时，完整证据命中不可能成立。

**证明。** 最多能返回 c 个该文档的单元，因此最多覆盖 min(c,m) 个必要单元。除以 m 即得结论。若必要证据可以被其他片段覆盖，或一个返回片段可覆盖多项证据，则需要重算覆盖关系，不能直接套用此上界。

这说明即使相关性排序完美，某些原始选择约束仍可限制证据召回。去除该限制并不保证达到上界；还受预算、候选发现、分词及排名影响。

### 命题 2：声明依赖的闭包可达性

设逻辑依赖图为有限 DAG；方向 v → u 表示 v 直接依赖 u。原始依据为叶节点 R，定义

$$
Cl(r)=\{r\},\quad r\in R;
\qquad Cl(v)=\bigcup_{u\in Dep(v)}Cl(u).
$$

若所有声明依赖存在且终止于原始依据，则 Cl(v) 等于从 v 可达的全部原始依据集合。

**证明。** 对 DAG 高度归纳。叶节点情形直接成立；非叶节点的任意到叶路径必须从一条直接依赖边开始，而任意直接依赖的可达叶也可通过这条边从 v 到达，因此等式成立。

若选择了支持目标命题的正确派生节点 v，那么系统可恢复其全部已声明的原始依据，即使部分依据的直接语义相似度很低。当前 [engine.py](../engine.py) 确实实现了递归闭包、缓存、缺失依赖记录和循环检测。

**界限：** 该命题没有证明 v 的结论有效、原始依据足够、依赖边完整或 v 一定会被检索到。缓存只保存来源标识集合，不是形式证明项。当前 [serving_r6.py](../serving_r6.py) 的语料节点主要来自原始文本，未把派生节点闭包与最终在线字符预算统一求解。

### 命题 3：互补覆盖目标的次模性

设每个候选 v 对应可覆盖的方面集合 A_v，方面权重 w_a 非负。定义

$$
F(S)=\sum_{a\in\bigcup_{v\in S}A_v} w_a.
$$

对 S ⊆ T 且 x 不在 T，有

$$
F(S\cup\{x\})-F(S)\geq F(T\cup\{x\})-F(T).
$$

**证明。** 新增覆盖方面集合 A_x 去掉 T 已覆盖部分后，是去掉 S 已覆盖部分后的子集；对非负权重求和即得。故 F 单调次模。

若再加入非负、固定的模块化相关性项，得到的目标仍是单调次模函数。在仅有基数 k 约束、固定非负权重并精确选择最大边际增益的理论模型中，贪心法至少达到最优值的 1−(1−1/k)^k ≥ 1−1/e。理由是每一步至少缩小剩余最优差距的 1/k：最优集合的 k 个候选的边际收益之和不小于该差距。

**这一近似保证不适用于整个现有实现。** 原因包括来源新颖性采用候选自身闭包大小作分母、角色权重可能依赖候选、重排序可能产生负分、冗余惩罚会改变边际性质、字符预算并非等成本基数限制。它只适用于满足上述条件的覆盖模型，不能把 LAGER 宣传为具有普遍 1−1/e 保证的检索器。相关性与多样性之间的权衡也与既有 MMR [3] 研究有关。

### 反例 1：单一相关性排名与互补证据并不等价

三个候选 A、B、C，相关性依次为 0.99、0.98、0.60。A、B 支持方面 α，C 支持方面 β。仅选择两个最高分候选时只覆盖一半方面；选择 A、C 可覆盖全部方面。

反过来，若真正相关的证据仅为 A、B，而 C 的方面标签错误，则强行增加覆盖会损害相关性。没有脱离标签质量和任务分布的普遍支配定理。

### 反例 2：完整证据覆盖不是普通次模目标

令完整答案必须同时取得 A 和 B，定义 H(S)=1 当且仅当两者都属于 S，否则为0。A 在空集上的边际收益为0，在已含 B 的集合上边际收益为1。违反边际递减，因此一般的 AND 型证据充分性不是次模函数。

这说明逻辑闭包和完整证据命中有独立价值；单纯使用词元覆盖或多样性，并不能代替联合条件推理。

### 反例 3：现有字符预算贪心没有常数近似保证

预算为 m 个成本单位。一项长证据成本 m、相关性2；另有 m 项短证据，各成本1、相关性1。按绝对相关性由高到低选择、装得下就加入，会先选长证据，收益2；最优集合收益为 m，二者比例2/m 随 m 增大趋于0。

该例针对当前分数顺序装填策略的抽象模型，不意味着实际检索总会遇到此最坏情形。对闭包引入的额外证据成本以及共享原始依据，更需单独建模。若未来研究统一预算优化，可考虑覆盖、背包、闭包约束和共享成本；不在本报告中将其规定为默认产品行为。

### 3.1 可复现的结构实验

运行：

```bash
python experiments/theory_witnesses.py
```

[实验代码](../experiments/theory_witnesses.py) 使用公开 Engine 实际执行两种结构例子，并计算预算反例：

| 构造 | 对照 | 结构结果 |
|---|---|---|
| 三个同源必要单元、原方法选两个 | 2/3 召回，不能完整命中 | 选择正确派生节点后，闭包返回全部三个原始依据 |
| 两个独立方面、两个候选位置 | 纯相关性选择 A、B，覆盖1/2 | 提供正确方面标签后选择 A、C，覆盖2/2 |
| 256单位预算的反例 | 相关性排序装填收益2 | 最优收益256，比例0.0078125 |

完整输出见 [JSON](../experiments/theory_witnesses_results.json)。所有数据均为人工构造，候选分数与依赖关系由实验明确提供，未训练神经模型，未使用私有文档。实验用于验证机制与反例，不构成对其他检索系统的准确率评测。

## 4. 国际检索技术路线比较

文献覆盖经典方法、代表性神经检索、长文档层级检索、图增强和推理检索，更新至 2026 年可检索到的代表性研究。不是穷尽性系统综述，也不按发表年份自动判断强弱。

| 路线及代表方法 | 核心能力 | 相对 LAGER 的强项 | LAGER 的区别与不足 |
|---|---|---|---|
| BM25 [1] | 词项相关性、倒排搜索 | 成熟索引、可优化跳过与分布式检索 | LAGER 已使用 BM25，并增加二/三元信号和证据组织；不是替代所有成熟搜索引擎 |
| DPR / 双编码器 [4] | 学习查询与段落的向量表示 | 训练后的语义泛化、标准数据集验证 | LAGER 使用外部编码器；自身没有新训练目标或更强的语义表征证明 |
| SPLADE v2 [5] | 神经稀疏词项权重与词汇扩展 | 语义扩展与倒排索引结合，可缓解词汇不匹配 | 当前手工词面及概念信号不等同于学习稀疏表示；可作为可替换召回通道 |
| ColBERTv2 / PLAID [6,7] | token 级晚交互及高效搜索 | 查询不同 token 可对齐不同文档位置，细粒度语义匹配与成熟大规模索引 | LAGER 单向量余弦无法复现其完整交互；原文细粒度切分与来源闭包是不同能力 |
| HNSW [8] | 近似最近邻图索引 | 在较大向量集合上通常具有速度与召回折衷优势 | LAGER 全量矩阵评分避免 ANN 近似遗漏，但线性扫描及全排序不具备相同规模优势 |
| Cross-encoder / Qwen3 Embedding & Reranker [9] | 查询文档联合打分、强多语言编码 | 细致相关性建模、模型规模可选 | LAGER 可接入外部重排；重排无法找回候选池之外的证据，且目前不具备训练新模型的证据 |
| RAPTOR [10] | 递归聚类与摘要树 | 跨长文本不同抽象层级的整体信息检索 | LAGER 使用原文重叠父级，不依赖摘要来替代依据；不具备 RAPTOR 的递归语义压缩能力 |
| GraphRAG [11] | 实体关系图、社区摘要及全局问答 | 整体主题、跨文档综合与全局信息发现 | LAGER 着重逐条证据坐标与声明依赖，缺少成熟社区摘要、全局主题综合体系 |
| HippoRAG 2 [12] | 图上个性化 PageRank、段落融合及在线语言模型 | 开放语料关联记忆、潜在多跳线索发现 | LAGER 原型只做一跳普通关联和确定性逻辑依赖闭包，不能等同于开放多跳关联搜索 |
| ReasonIR [13] | 面向推理任务训练的检索器 | 对表面不相似但可用于推理的文档进行学习式检索 | LAGER 可借助预先组织的推论找到依据，但没有证明在未预编译问题上具有相同泛化能力 |
| BRIGHT-Pro / RTriever-4B (2026) [14] | 多方面证据标注、静态与 Agent 检索评价、推理检索训练 | 对互补证据发现与 Agent 检索开展直接标准化评价 | LAGER 的方面覆盖与其研究目标相关，但尚未在该基准上实测，也未训练对应检索器 |
| PAGR (2026 预印本) [15] | 面向证据来源、图及代数结构的证明携带检索理论 | 将检索证据与认证问题纳入更广泛的数学框架 | LAGER 已实现简单依赖闭包，但不实现其完整代数几何理论，也不主张该研究方向由 LAGER 首创 |

注：上表为机制对照，不代表被比较系统不能加装原文定位、依赖或验证模块。BM25、SPLADE、ColBERT、HNSW 属于可组合的不同层次；不能把索引与完整 RAG 系统当作同一模型排名。

### 4.1 与国际研究的实质关系

在传统相关性层面，LAGER 是成熟技术的组合。其二元与三元词面索引、向量评分、RRF 和多样性选择都已有长期研究基础。在结构层面，LAGER 把来源闭包与候选关联分开，适合已有可靠知识组织和引用需求的领域。相比纯向量检索，它能够表达一个节点与其完整声明依据之间的关系；相比一般图搜索，它不会把普通关系路径直接视为证明。

但是，这种区别是**任务目标、数据结构及操作语义上的区别**，并不是已证实的全局理论超越。其他系统可以采用同样的来源图；当高质量知识图不可用时，依赖预编译推论也可能失效。2026 年推理检索综述 [16] 同样将检索与潜在推理联系的建模视为重要研究问题，说明这一方向已经是活跃的国际研究领域。

### 4.2 理论上的组合关系，而非二选一

LAGER 的 dense adapter 可以接收更强的单向量编码器；SPLADE 或 ColBERT 则需要不同索引及打分适配，而非直接更换向量文件。GraphRAG、RAPTOR 等生成或组织的摘要、图节点可作为额外候选，但原文和逻辑依赖仍应有独立语义。形式化验证可检验显式证明，而不能让语言相似度成为推导有效性的替代。

因此，更值得研究的问题不是“LAGER 能否淘汰国际检索模型”，而是“更强候选发现模型与显式证据结构联合时，能否获得优于各自单独使用的可复现收益”。

## 5. 计算复杂度与规模分析

令 N 为文档单元数、d 为向量维度、E 为逻辑依赖边数、R 为原始依据数、M 为候选数、k 为选取数量、P(q) 为查询词项倒排表的总长度。

| 模块 | 当前实现的计算量 / 空间 | 与国际方案的关系 |
|---|---|---|
| 稀疏 BM25 | 访问 O(P(q)) 个 posting；对命中项排序 | 未实现成熟 WAND、Block-Max 等跳过机制 |
| 精确 dense | 编码成本另计；矩阵评分 O(Nd)，全排序 O(N log N)，float32 矩阵 4Nd bytes | HNSW 等 ANN 可减少访问向量数量，但可能丢失近邻；不能宣称 ANN 普遍为严格 O(log N) 最坏复杂度 |
| 贪心证据选择 | k 次全候选扫描，约 O(kM) 次边际收益计算，单次还需集合运算 | k=None 时可达二次扫描；不是大规模优化后的覆盖求解器 |
| 逻辑闭包 | DFS 图访问 O(V+E) 之外，合并集合最坏可达 O((V+E)R)，缓存 O(VR) | 读取已缓存闭包省去重复遍历；不能将集合合并和输出成本省略 |
| 跨语言对齐 | 中文数 Z、英文数 H，矩阵 O(ZHd) 运算，双向排序 O(ZH(log Z+log H))，存储 O(ZH) | 当前只明确处理中英及英文向中文转移；全量矩阵是大规模障碍 |
| 粗细父级建立 | 当前逐对区间相交，O(N_f N_c) | 可以研究区间索引或扫描线优化，尚未实现 |
| 原文引用 | 所选节点逐一与原片段求交；摘要计算等额外成本 | 不是对生产数据库的延迟证明 |
| 请求内复用 | 已完成相同查询、版本、选项的复用；未命中仍完整执行 | 不是跨请求缓存、并发吞吐或服务级 SLA |

以下是仅考虑 float32 dense 矩阵的理论存储量（384维；不含编码器、文本、索引和运行时开销）：

| N | 矩阵元素数 | 矩阵存储 |
|---:|---:|---:|
| 622 | 238,848 | 0.96 MB |
| 10,000 | 3,840,000 | 15.36 MB |
| 100,000 | 38,400,000 | 153.60 MB |
| 1,000,000 | 384,000,000 | 1.536 GB |

这不是硬件性能预测。真实延迟受内存带宽、编码器、CPU/GPU、并发、排序和数据复制影响。当前服务初始化还构造双语对齐矩阵，即便查询只用 dense；在均分两种语言的十万单元示例中，单个 float32 Z×H 矩阵就约10 GB，实际还包括其他分数与排名数组。故小语料毫秒级结果不能外推至互联网规模。这是当前工程最明显的可扩展性限制之一。

## 6. 原方法实测对照与消融

### 6.1 历史对照 A：同片段、同哈希编码

20 道开发问题，81 个相同片段，Recall@5 按片段 ID 计算。该实验仅针对早期 R1 排序内核，不含神经编码或生产服务。

| 方案 | Recall@5 | Hit-All@5 | MRR | 本地 P50 |
|---|---:|---:|---:|---:|
| 原方法，保留限制 | 57.50% | 55.00% | 0.5500 | 1.414 ms |
| 原方法，放宽数量及分数限制 | 77.50% | 75.00% | 0.6833 | 1.426 ms |
| LAGER R1 hybrid | 88.33% | 85.00% | 0.7667 | 0.600 ms |
| LAGER R1 RRF-only | 88.33% | 85.00% | 0.7417 | 0.146 ms |

此表来自内部历史实验聚合结果，底层逐题数据不公开。LAGER hybrid 相对放宽原方法提高10.83个百分点；RRF-only 与 hybrid 召回相同，说明额外互补排序的收益不能由这一召回指标确认。2.36倍速度是旧保留限制内核与早期 hybrid 的中位数之比，不是系统整体加速。

### 6.2 历史对照 B：同语料、同神经模型、同字符预算

56 道人工编写的开发期问题，原架构81个粗片段，新架构622个原文细单元。使用 paraphrase-multilingual-MiniLM-L12-v2（384维），2,400字符实验预算，旧方法用标题、章节和正文编码，新方法用章节与正文编码。旧方法按源码重建，以内存 SQLite 和逐条余弦计算运行；不是在线服务回放。保留限制配置含同源最多2条、实验相似度阈值0.2及有限候选池；放宽版移除数量和分数筛选并扩大候选池。两者按同预算装填。每题每方法顺序执行三次。

令 G_q 为 q 的标注原文区间集合，E_q 为输出证据的原文区间并集。对每个查询计算

$$
Recall(q)=\frac{|\{g\in G_q:g\subseteq E_q\}|}{|G_q|},
$$

允许忽略原文空白差异。宏平均 Recall 是逐题平均；Hit-All 是完全覆盖全部标注区间的查询比例。标签并非穷尽全部正确证据，不能直接视为 Precision 或答案正确率。

| 方法 | Recall | Hit-All | 完整命中 | P50 | P95 | 平均字符 |
|---|---:|---:|---:|---:|---:|---:|
| 原方法 / 哈希 | 40.77% | 39.29% | 22/56 | 1.63 ms | 2.25 ms | 1,239 |
| 原方法 / 同神经模型 | 52.38% | 50.00% | 28/56 | 6.00 ms | 7.06 ms | 2,022 |
| 原方法 / 同模型放宽 | 57.74% | 55.36% | 31/56 | 6.36 ms | 7.53 ms | 2,375 |
| **LAGER dense** | **93.15%** | **91.07%** | **51/56** | **8.54 ms** | **10.87 ms** | 2,399 |
| LAGER hybrid | 89.29% | 89.29% | 50/56 | 9.53 ms | 12.08 ms | 2,399 |
| LAGER aligned | 93.15% | 91.07% | 51/56 | 9.57 ms | 12.62 ms | 2,399 |

```mermaid
xychart-beta
  title "Historical evidence recall (%)"
  x-axis ["Legacy hash","Legacy neural","Legacy relaxed","LAGER dense","LAGER hybrid","LAGER aligned"]
  y-axis "Recall (%)" 0 --> 100
  bar [40.77,52.38,57.74,93.15,89.29,93.15]
```

数据来源：[匿名聚合 JSON](aggregate_benchmark.json)。

分组比较（同模型放宽旧方法 → LAGER dense）：

| 题组 | 原方法 | LAGER | 差值 |
|---|---:|---:|---:|
| 原始20题 | 67.50% | 88.33% | +20.83 pp |
| 改写16题 | 46.875% | 96.875% | +50.00 pp |
| 新增20题 | 56.67% | 95.00% | +38.33 pp |
| 全部56题 | 57.74% | 93.15% | +35.42 pp |

### 6.3 结果解释

- 在同编码器、相近实际证据长度的条件下，新结构总体召回增加35.42个百分点，完整命中增加20题。旧同模型放宽是比默认限制更强的对照。
- P50 增加约2.18 ms、P95 增加约3.34 ms；新方法的本地中位时间约为旧放宽版本的1.34倍。这不是速度全面领先。
- dense 与 aligned 的总体命中指标相同；aligned 更慢。hybrid 总体召回反而低3.87个百分点。当前不能证明每个新增模块具有正向贡献。
- 对比 B 同时改变切分粒度、编码上下文输入、向量计算与排序，无法单独识别其中每一项的因果贡献。早期同片段同哈希实验提供有限结构消融证据，但不能替代完整神经对照。
- 未测实际回答正确率、证据 Precision、nDCG、误拒答率、时间有效性、真实生产并发或跨领域迁移。未采用独立盲测、公开逐题标签或显著性检验，不能给出可信的国际排名。

历史报告不公开原语料、测试问句或逐题来源，以保护数据权利。公开 JSON 可核算指标间的关系，但无法独立重跑历史语料。可复现结构实验与历史准确率实验严格区分。

## 7. 当前代码审计：理论能力与交付现状

| 能力 | 已实现 | 尚未确立 |
|---|---|---|
| 单向量精确评分 | NumPy、预归一化 | 新语义模型训练、ANN 大规模性能 |
| 多粒度结构 | 原文区间、启发式条文切分及父级先验 | 完整版面/表格语义解析、所有分割边界正确 |
| 概念与跨语种关系 | 可配置词汇、软关联、双语候选 | 通用领域知识自动归纳、多语种等价证明 |
| 依赖图 | 显式依赖闭包、缺失节点及循环检测 | 对依赖语义有效性的自动核验、生成新证明 |
| 互补证据 | 词元、方面、来源增益及可选冗余实验 | 联合闭包成本优化、完整证据最优性 |
| 引用与复用 | 原文坐标校验、快照、同回合复用 | 真实线上数据权限、引用 UI 及全服务集成 |
| 概念/多语言泛化 | 特定文本及词汇实验 | 未知领域的实证鲁棒性 |

进一步的实现细节：[concept_graph.py](../concept_graph.py) 内置词汇属于特定领域配置，并非通用知识图自动生成器；[evidence_r4.py](../evidence_r4.py) 的 semantic_weight 参数当前未实际进入效用计算；[alignment_r6.py](../alignment_r6.py) 的桥接是英文到中文的候选传播，不是双向翻译证明。普通图扩展仅一跳，而逻辑闭包可沿显式依赖递归；不能混用两者的能力表述。当前公开实现没有形式证明验证或全链路逻辑推理的集成。这些局限是下一阶段研究线索，不是本报告新增的发布条件。

## 8. 可选国际基准研究设计

以下是研究建议，不是产品或工程门槛。其目的在于区分“检索表征强”“证据结构强”和“速度成本低”三类收益。

**公共语料方面：** BEIR [17] 覆盖多种检索任务，可比较 nDCG@10、Recall@k；MMTEB [18] 可检验多语种与不同任务；BRIGHT [19] 用于推理相关证据发现；BRIGHT-Pro [14] 适合多方面覆盖及 Agent 搜索。各数据集原始指标不能直接与本报告的证据区间 Recall 相比较。

**公平对照方面：** 可以让 BM25、强 dense、SPLADE、ColBERT/PLAID、混合 RRF 和 cross-encoder 使用相同语料划分、预算及标注；图方法按各自原生索引方式另做系统级对照，记录图构建及在线生成成本。先保持候选编码器相同对比结构，再更换编码器比较表征；进一步独立消融切片、概念、双语、互补和闭包。没有自然依赖图的数据集不能靠人为提供黄金依赖来制造优势，依赖构建成本及错误也应计入。

**质量与效率方面：** 除标准排名指标，可记录原文覆盖、全部证据命中、方面覆盖、引用正确性、缺失依据及答案正确率。将索引时间、索引大小、模型常驻内存、冷启动、查询编码、候选打分、重排、引用和生成分别记录，并报告延迟分布及吞吐量。可用配对重采样估计差异不确定性，同时记录未匹配证据、无答案查询及错误归因。

该实验建议针对国际比较的证据缺口，尚未执行。所有实验参数由具体研究方案决定。

## 9. 结论

**LAGER 目前最有根据的优势，不是对所有查询都能给出更强的向量相似度，而是把证据粒度、互补性、原文来源与逻辑依赖置于同一模块化工程框架。** 在已有明确依赖的领域，正确选择派生节点后可精确恢复其声明的原始依据；在同源选择约束过强的系统中，存在可证明的结构性召回障碍。相关数学分析不意味着全面语义优势，更不意味着现有启发式排序是全局最优。

对原方法，已有历史同条件对照支持明显的召回改善。对世界代表性先进方法，当前只能建立机制比较及条件性理论分析，不能给出实测领先排名。对于大规模搜索、开放多跳推理和强学习式表征，国际系统有成熟技术与公开基准证据，LAGER 尚缺相应验证。更有研究价值的方向是将其作为可解释的证据结构层，与先进检索器互补，进而在同一公开评价协议下检验是否真正带来新增收益。

## 参考文献

1. Robertson, S. & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. [DOI](https://doi.org/10.1561/1500000019).
2. Cormack, G. V., Clarke, C. L. A. & Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR. [DOI](https://doi.org/10.1145/1571941.1572114).
3. Goldstein, J. & Carbonell, J. (1998). Summarization: Using MMR for Diversity-Based Reranking and Evaluating Summaries. TIPSTER. [ACL Anthology](https://aclanthology.org/X98-1025/).
4. Karpukhin, V. et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.550/).
5. Formal, T. et al. (2021). SPLADE v2: Sparse Lexical and Expansion Model for Information Retrieval. [arXiv](https://arxiv.org/abs/2109.10086).
6. Santhanam, K. et al. (2022). ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction. [arXiv](https://arxiv.org/abs/2112.01488).
7. Santhanam, K. et al. (2022). PLAID: An Efficient Engine for Late Interaction Retrieval. [arXiv](https://arxiv.org/abs/2205.09707).
8. Malkov, Y. A. & Yashunin, D. A. (2016, revised 2018). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. [arXiv](https://arxiv.org/abs/1603.09320).
9. Zhang, Y. et al. (2025). Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. [arXiv](https://arxiv.org/abs/2506.05176).
10. Sarthi, P. et al. (2024). RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval. [arXiv](https://arxiv.org/abs/2401.18059).
11. Edge, D. et al. (2024, revised 2025). From Local to Global: A Graph RAG Approach to Query-Focused Summarization. [arXiv](https://arxiv.org/abs/2404.16130).
12. Jiménez Gutiérrez, B. et al. (2025). From RAG to Memory: Non-Parametric Continual Learning for Large Language Models. ICML. [arXiv](https://arxiv.org/abs/2502.14802).
13. Shao, R. et al. (2025). ReasonIR: Training Retrievers for Reasoning Tasks. [arXiv](https://arxiv.org/abs/2504.20595).
14. Zhao, Y. et al. (2026). Rethinking Reasoning-Intensive Retrieval: Evaluating and Advancing Retrievers in Agentic Search Systems. [arXiv](https://arxiv.org/abs/2605.04018).
15. PAGR (2026). Proof-Carrying Algebraic-Geometric Retrieval: A Quiver-, Provenance-, and Sheaf-Theoretic Framework for Grounded LLM Retrieval. Preprint. [arXiv](https://arxiv.org/abs/2609.06127).
16. Wei, Y. et al. (2026). A Survey of Reasoning-Intensive Retrieval: Progress and Challenges. [arXiv](https://arxiv.org/abs/2605.00063).
17. Thakur, N. et al. (2021). BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks. [arXiv](https://arxiv.org/abs/2104.08663).
18. Enevoldsen, K. et al. (2025). MMTEB: Massive Multilingual Text Embedding Benchmark. [arXiv](https://arxiv.org/abs/2502.13595).
19. Su, H. et al. (2024). BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval. [arXiv](https://arxiv.org/abs/2407.12883).

文献均用于机制比较；不将其论文实验的指标移植为 LAGER 的成绩。报告中的命题为上述明确假设下的数学论证，未进行 Lean 形式化认证；结构见证由 Python 实际运行。
