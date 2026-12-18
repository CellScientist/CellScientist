# Unified Scientific Knowledge Layer

## 1. 目标

该模块把原先分散的领域先验、canonical 方法、论文和工具使用经验统一到一个知识层。统一指的是：

- 使用同一种 KnowledgeEntry schema；
- 通过同一个 retrieve() 接口检索；
- 每条结果保留 knowledge_type、tier、facets 和 provenance；
- 自动注入和 LLM 主动查询使用同一个后端；
- 旧的 Tier-specific API 保留为兼容入口，但不再维护独立检索逻辑。

知识层只负责描述、检索和组织知识。真正执行 Python、R 或专用模型仍应由后续的 tool adapter 完成。

## 2. 当前数据

| 类型 | knowledge_type | Facets | 数量 | 数据源 |
|---|---|---|---:|---|
| 领域先验 | domain_prior | research | 28 | tier0_priors.jsonl |
| 方法与工具知识 | method_tool | research, engineering | 24 | tier1_methods.jsonl |
| 工程执行经验 | tool_experience | engineering | 20 | tool_experiences.jsonl |
| 本地论文 | literature | research | 需另行提供 | papers_db/papers_raw.json |

本源码包提供 72 条结构化知识。2026 年 9 月的实验环境另有 208 篇论文记录，原始论文库和索引未随包提供。

### 从 topic seed 提炼的方法先验

20 个编号 seed 的 `Execution and Evidence` 和 topic5/6/7 的
`Fixed Data and Compute Budget` 已移除。重复内容提炼为以下可独立检索的
`domain_prior`，存储在 `tier0_priors.jsonl` 中；来源标注为项目方法原则，
不伪装成文献实证。

| ID | 适用问题 |
|---|---|
| prior_017 | 实测数据语义与工具适用性 |
| prior_018 | 方法比较中的评价单位与样本支持 |
| prior_019 | 训练折内拟合、特征选择和调参 |
| prior_020 | 传导式评价与归纳式泛化的边界 |
| prior_021 | 下采样设计、权重与总体估计目标 |
| prior_022 | 效应大小、不确定性和重复性的区别 |
| prior_023 | 重采样精度与计算成本 |
| prior_024 | 根据证据解释发现、阴性和实现失败 |
| prior_025 | 可复算记录、图文证据与产物来源 |
| prior_026 | 稀疏计算、分块读取和 GPU 的适用条件 |
| prior_027 | 变换缓存与验证边界 |
| prior_028 | 根据研究问题与证据设计对照 |

真实数据来源原则已有 `prior_016`，不重复添加。固定细胞数、HVG 上限、
指定工具调用链、Stage 数目和论文页数不属于这些通用方法先验。
研究特有的信息仍在 seed 的数据和研究问题段落中。

这些条目与其他先验一起通过本地 embedding 排序，沿用默认先验配额 5 条，
并非每次全部注入。`trigger_keywords` 是现有数据格式中的语义描述字段，
随正文编码为向量，不作为硬性命中或强制执行条件。新的知识层实例会读取
更新后的 JSONL 并在首次检索时建立内存向量索引，无需重建论文 Chroma 库；
已加载的进程和已冻结的候选知识包不会自动更新。

## 3. 统一 schema

KnowledgeEntry 包含：

- id：统一命名空间 id，例如 domain:prior_001；
- knowledge_type：domain_prior、method_tool、literature 或 tool_experience；
- tier：知识层级；
- title：标题或名称；
- summary：适合注入 prompt 的摘要；
- keywords：检索关键词；
- facets：research、engineering，或二者兼有；
- source：来源文件；
- source_id：原始数据 id；
- metadata：类型特有字段。

查询结果会额外包含：

- score：当前查询的相关性分数；
- retrieval：检索策略、排名和 embedding 模型信息。

原始条目不会被丢弃，可以通过 get_raw_entry() 或兼容 API 获取。

## 4. Research 与 Engineering 两个 facets

### Research

用于研究设计和有效性判断：

- 领域共识和方法论陷阱；
- baseline 和 canonical 方法；
- 论文证据；
- 方法适用边界。

### Engineering

用于把研究设计落实为实验：

- 安装和接口形式；
- 输入与输出约定；
- 资源要求；
- 常见失败模式；
- validation checks；
- 多随机种子等执行经验。

method_tool 同时属于两个 facets，因为方法既是研究 baseline，也是可执行工具知识。tool_experience 只表达工程经验，不与论文或领域先验混为一谈。

## 5. 检索流程

UnifiedKnowledgeLayer 启动时完成：

1. 加载 Tier 0 先验；
2. 加载 Tier 1 方法；
3. 加载工程经验；
4. 加载本地论文元数据；
5. 转换为 KnowledgeEntry；
6. 建立统一内存索引。

retrieve() 使用本地 embedding 相似度，并支持按以下条件过滤：

- knowledge_types；
- facets；
- tiers；
- top_k；
- top_k。

retrieve_bundle() 为每种 knowledge_type 设置独立配额，避免大量论文淹没少量但重要的先验和工程经验。

get_context() 会对 bundle 分组格式化，并执行 max_chars 截断。

知识层会懒加载本地 bge-m3，批量建立条目向量索引，并缓存每个查询的向量。
如果配置了 LLM query expander，则每次 Topic 级 bundle 检索只扩展一次；LLM
不会参与知识条目排序。

## 6. 自动注入

`ai_scientist/perform_ideation_temp_free.py` 的候选阶段会根据 Topic Seed 和预合同
约束，用本地 bge-m3 检索一次统一知识层，默认返回先验、方法、工程经验和本地
论文，并把结果固定为 `domain_knowledge_context`。候选循环中的每次原生
`SearchScientificKnowledge` 调用都返回这个固定 bundle，不再重复查询词扩展、
关键词召回或 LLM 重排。进入 idea evolution 后，若其他阶段需要针对具体草稿
查询，仍可使用同一个统一知识层。

## 7. 主动查询工具

ideation 当前只暴露一个本地知识工具：

SearchScientificKnowledge

参数：

- query：研究问题、方法、风险或执行任务；
- top_k：近似结果数量；
- focus：all、research、engineering、prior、method、literature 或 tool。

示例：

ACTION: SearchScientificKnowledge

ARGUMENTS: {"query": "lupus composition confounding and robust evaluation", "top_k": 10, "focus": "all"}

Semantic Scholar 仍作为在线 novelty search 工具保留。它与本地 literature knowledge 的分工是：

- 本地 literature：稳定、可复现、与其他知识统一检索；
- Semantic Scholar：主动查新和扩大论文覆盖面。

## 8. Python API

推荐新接口：

    from ai_scientist.domain_knowledge import ScientificKnowledgeLayer

    layer = ScientificKnowledgeLayer()
    results = layer.retrieve(
        "batch correction with scVI",
        top_k=10,
        facets=["engineering"],
    )
    context = layer.get_unified_context(
        "lupus disease classification composition",
        include_literature=True,
    )

兼容接口：

    from ai_scientist.domain_knowledge import SingleCellKnowledgeBase

    kb = SingleCellKnowledgeBase()
    priors = kb.get_relevant_priors("disease classification")
    methods = kb.get_relevant_methods("batch correction")
    papers = kb.search_papers("single-cell lupus")

SingleCellKnowledgeBase 继承 ScientificKnowledgeLayer，旧方法内部仍走统一索引。

## 9. 工程经验条目

tool_experiences.jsonl 当前包含：

- Scanpy QC/preprocessing；
- Harmony integration；
- scVI integration；
- scCODA composition analysis；
- Milo differential abundance；
- CellTypist annotation；
- multi-seed statistical evaluation。

每条经验建议包含：

- trigger_keywords；
- related_methods；
- summary；
- interface；
- install；
- validation_checks；
- common_failures；
- resource_requirements。

这些字段描述“如何可靠地使用工具”，不是实际执行代码。

## 10. 扩展指南

### 新增先验

追加到 tier0_priors.jsonl，至少提供 id、category、trigger_keywords、content 和 reference。

### 新增方法

追加到 tier1_methods.jsonl，至少提供 id、name、category、problem_type、summary、when_to_use、when_not_to_use 和 get。

### 新增工程经验

追加到 tool_experiences.jsonl。优先记录真实运行中反复出现的失败模式和验证要求，不要只复制安装说明。

### 新增论文

更新 papers_db/papers_raw.json，并保留 paperId、title、abstract、venue、year、citationCount、authors、fieldsOfStudy 和 tier。

## 11. 文件结构

- ai_scientist/knowledge_layer.py：统一 schema、索引、检索和格式化；
- ai_scientist/domain_knowledge.py：单细胞专用兼容 facade；
- ai_scientist/tools/domain_knowledge_tools.py：统一主动检索工具和旧工具兼容类；
- knowledge_base/tier0_priors.jsonl：领域先验；
- knowledge_base/tier1_methods.jsonl：方法与工具知识；
- knowledge_base/tool_experiences.jsonl：工程经验；
- knowledge_base/papers_db/papers_raw.json：本地论文。

## 12. Topic 检索流程

候选 ideation 使用以下固定流程：

    Topic Seed
      -> LLM query expansion（一次）
      -> 本地 bge-m3 embedding 检索
      -> per-type quota bundle
      -> 冻结并注入全部候选 prompt

LLM 只负责补充同义词、方法名、研究任务和约束词；知识条目的相关性排序完全由
本地 embedding 完成。检索结果按四类知识分别配额，并受 `max_chars` 上限约束。
候选阶段的 `SearchScientificKnowledge` 调用只返回已冻结 bundle，不会再次检索。

## 13. 已知限制

1. 中文查询的语义效果取决于 bge-m3 模型和本地知识条目质量。
2. 论文数量明显多于其他类型，因此必须继续使用 per-type quota。
3. 工程经验目前只有 7 条，需要从真实实验日志持续提炼。
4. 知识层目前只连接 ideation 的搜索/终止工具；Scanpy/scVI 等真正的
   executable adapter 仍需单独注册并设置资源限制。

## 14. 验证

tests/test_knowledge_layer.py 覆盖：

- 四类数据是否进入同一个索引；
- bundle 是否能同时返回四类知识；
- facet 和类型过滤；
- prompt 字符预算；
- 旧 API 兼容；
- SearchScientificKnowledge 输出。

运行：

    python -m unittest tests/test_knowledge_layer.py
