# LAGER R11：通用知识入库、持续更新与 LLM 集成指南

日期：2026-12-04。本文说明当前可运行的接口、限制及可选集成方案，不修改评分目标、产品规则、权限政策或发布条件。

## 1. 无显式逻辑关系的数据

普通文档不必经过 Muse、Lemma 或 Lean。没有声明依赖时 Cl(v)={v}，共享闭包选择自然退化为普通记录选择。现有引擎读取 title、statement、original_text、text、section 等字段，可选神经编码器；词面检索支持中英文本。规则、派生命题、解释、案例和普通事实可同时索引。

普通招生介绍、公告、课程、新闻及活动：转换为 passage 或 fact，保留原文及来源。表格：建议按原始行列关系转成带表头、单位、原始单元格来源的事实/文本，不把它称为已实现专用 SQL、数值区间、时间索引。PDF、DOCX、网页、数据库由上层适配器先抽取；当前引擎不是通用文件解析器。原始文件可以由业务层独立存储。

仅 lemma 的 dependencies 是逻辑边，目标节点类型为 rule、lemma、fact。related_rules、related_lemmas、source_rules 不是逻辑蕴含；resolve(include_related=True) 可额外取关联记录，不自动升级为证明。原始记录可经 get_record 读取；get_source 读取已保存的来源字段，不重新访问或验证外部文档。记录 ID 须唯一是现有数据结构要求。不要把缺失依赖或历史证明描述为已验证自然语言真值。

### 最小可用记录（虚构示例）

```json
{"id":"admissions-2027-intro","type":"passage","title":"招生介绍","statement":"申请资料可以通过学校公布的方式提交。","source_references":[{"document":"fictional-intro.txt","revision":"2027-v1","quote":"申请资料可以通过学校公布的方式提交。"}]}
{"id":"event-open-day","type":"fact","statement":"开放日活动地点为主楼。","source_references":[{"document":"fictional-events.txt"}]}
```

保存为 UTF-8 JSONL，一行一条。load_records 支持单个 JSONL、目录顶层 JSONL 文件、ZIP 内各 JSONL。不要把测试记录或历史版本 JSONL 与有效数据混装；读取器会读取所有匹配文件，不提供业务版本筛选。现有 SourceDocument(document_id,path,body,revision,chunks) 配合 source_records(documents) 自动产生带原文坐标的 passage。可直接传 docs 给 R11Service(documents=...)。

## 2. 更新是否依赖某一个人

不依赖。开发人员、资料维护人员、业务后台、自动同步程序都可以通过相同的数据表示向应用层提交记录。LAGER 当前不决定谁具备维护权限；应由已有业务系统确定。本说明不新增审核流程或强制人工介入。

实际 API：
```python
from r11_service import R11Service
from unified_service import load_records
from unified import Weights

service = R11Service(load_records("knowledge.zip"), Weights(0,1,0,0))
service.update(upserts=[
    {"id":"event-open-day","type":"fact",
     "statement":"开放日活动地点为主楼。"}
])
print(service.search("开放日地点"))
# 修改：同一 ID 的完整新记录替换；删除：传入待删 ID。
service.update(deletes=["event-open-day"])
```

update 是 Python 方法，原子切换内存快照，不是当前 HTTP 或 JSONL 的写入操作。变更目前不自动写回原始 JSONL/ZIP；调用方需要保存权威资料并在重启时加载。可选 SQLite 向量缓存只对变化的编码文本调用 encoder；结构倒排、CSR、空间树、量化索引仍整体重建。更新失败时旧快照保留。没有已实现的文件监视、网页爬取、后台管理界面或定时同步。建议在已有管理后台增加导入适配器，或在原数据更新事件上调用 update；具体权限、更新触发及保存机制由应用方决定。

## 3. 已实现的接入方式

| 方式 | 状态 | 适用场景 |
|---|---|---|
| Python SDK | 已实现 | Python 后端进程内调用、更新知识 |
| 持续 JSONL stdin/stdout | 已实现 | 任意语言启动常驻子进程 |
| localhost HTTP JSON | 已实现 | 同机 Web/Node/Python 服务 |
| OpenAI 风格 function tools | 已实现 schema 与 dispatch | 让 LLM 选择工具，由业务后端执行 |
| MCP | 可选适配方案，未实现正式 MCP server | 将六个 read tools 映射成 MCP tools |
| 外部文档上传/网页/数据库同步 | 可选上层适配方案 | 转换为统一记录后导入 |
| C/C++ 完整 SDK、gRPC、远程分布式服务 | 未实现 | 后续工程选择 |

当前原生 C11 是内部计算内核，不是完整公共 C ABI。模型权重不随包提供。调用方可使用任意兼容的 encode(list[str]) -> N×d、encode_query(str) -> d 以及 model_identity；若使用外部编码服务，资料会按该服务的实际处理方式发送，不能默认认为全部本地。纯词面模式不需要模型。

```bash
python -m pip install -r requirements.txt
python native/build_r11.py
python r11_service.py knowledge.zip --weights 0 1 0 0 --view concise --http-port 8765
```

上例端口、权重、视图只是演示，不是产品默认。HTTP 只监听 127.0.0.1，GET /tools 返回 schema，POST /query 接收统一请求。当前没有生产鉴权或 TLS，不直接暴露公网。应用后端可转发经过其既有权限控制的请求。可选 FastEmbed 示例：

```bash
python r11_service.py knowledge.zip --weights 1 .15 0 0 --view concise --model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --cache .r11-cache/embeddings --storage .r11-cache/index
```

### JSON 请求
```json
{"op":"search","query":"开放日地点"}
{"op":"search_multi","queries":["申请方式","开放日地点"]}
{"op":"expand","query":"相关的活动","known_evidence":["event-open-day"],"snapshot":"实际返回的 snapshot"}
{"op":"resolve","ids":["event-open-day"],"include_related":true}
{"op":"get_record","id":"event-open-day"}
{"op":"get_source","id":"event-open-day"}
```

search 可选 budget、facets。budget 是 evidence 紧凑 JSON 数组字符数，不是 token 或固定返回条数；可不传。facets 是名称到已有记录 ID 列表的映射，而不是让引擎自动从自然语言识别方面。search_multi 的预算逐查询计，最终合并包没有独立全局预算。expand 只应传当前上下文实际已有的证据 ID 和真实 snapshot；版本不一致时返回完整搜索结果。token_counter 可额外计数，不改变选择预算。返回 selected、evidence、missing_dependencies、evidence_chars、covered_facets、uncovered_facets、stats、snapshot 等；stats 是执行信息，不是答案正确概率。

## 4. LLM 主体应用的推荐嵌入方式（建议）

```mermaid
flowchart LR
 U["用户"] --> L["现有 LLM / Agent"]
 L <-->|"工具调用 / 结构化证据"| A["业务后端适配器"]
 A <--> R["常驻 R11Service"]
 R <--> K["统一知识快照"]
 D["资料维护 / 文件导入 / 数据同步"] --> I["上层格式适配"]
 I --> K
```

现有 LLM 负责理解、推理、生成，不再新增强制 LLM 环节。后端将 service.tools() 作为模型的函数定义，收到函数名与解析后的 arguments 后调用 service.dispatch({"op":name, **arguments})，把结果作为工具响应交还模型。LLM 可自行选择是否追问或 resolve 原文；无需人为强制调用次数。可先保留原工具名称，用适配器转换字段，降低对原应用修改。建议沿用业务层原有资料访问范围及错误处理；没有新设授权角色或审核 gate。

## 5. 海量知识与当前真实边界

已有普通文本实测：BEIR SciFact 5183 文档、300题，三个模式900组与 R10 的选择顺序一致。百万合成记录的局部词面查询约0.175ms，混合约50.81ms，联合证据约50.68ms；均不含编码、网络、生成。百万有利聚类样本实际跳过761237个向量；其他查询仍可能全量扫描。每个384维 float32 向量1536 bytes，INT8及三个 float32 参数396 bytes，此外还有树、倒排、图、原文和 Python 对象；原始向量仍需要精算。mmap 改善常驻策略，不保证冷查询或总存储更低。

新增大量数据可直接走 passage/fact，不要求先建立关系。但大规模持续写入目前全结构重建，且亿级普通真实语料和并发负载未验证。可选后续设计为不可变索引段、变化段更新、全局 BM25 统计及跨段证据搜索；这些是建议，并非当前已实现协议。不能把当前百万合成测试等同于任意海量文件处理能力。

参见 [R11 技术白皮书](R11_ENGINE.zh-CN.md) 与 [国际比较报告](R11_COMPETITIVE_ANALYSIS.zh-CN.md)。本指南不改变任何生产逻辑。
