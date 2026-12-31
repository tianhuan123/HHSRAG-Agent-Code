# Agentic HHS-RAG

**Agentic
HHS-RAG：基于层级超图与双曲结构表示的可控智能体检索增强生成框架**

Agentic HHS-RAG
将层级超图、双曲对比学习、双路径检索和子图级决策整合到可控的 Agentic RAG
系统中。系统在保留结构化知识表示与检索能力的基础上，引入查询路由、迭代检索、证据充分性判断、缺口诊断和可解释终止机制，使检索过程能够根据当前证据状态动态调整。

本项目面向静态语料上的查询阶段控制流，采用只读检索工具和显式状态机管理
Agent 行为。系统支持语义检索、结构路径扩展、QSDS
评分、证据账本维护、答案生成及引用校验。

------------------------------------------------------------------------

## 1. 项目概述

传统固定式 RAG
通常按照预设流程执行检索与生成。当问题涉及多个实体、桥接关系或跨主题证据时，单轮语义召回可能无法获得完整证据链；固定执行全部检索分支又可能增加不必要的检索开销。

Agentic HHS-RAG 将检索过程组织为证据状态驱动的闭环：

1.  解析用户查询，识别问题类型、预期答案类型和所需证据角色。
2.  根据查询复杂度选择语义检索或结构检索路径。
3.  将检索结果统一写入会话级 Evidence Ledger。
4.  使用 QSDS 对候选证据子图进行四维结构评分。
5.  根据 QSDS 分项分数和结构缺口确定后续动作。
6.  在证据充分时生成答案并校验引用；在证据不足或达到资源限制时执行补充检索、查询改写或拒答。

系统的核心原则如下：

-   **层级结构表示**：通过微观事实超边和宏观主题超边组织多粒度知识关联。
-   **双曲表示学习**：通过 HHGCL 学习层级结构中的实体与超边表示。
-   **双路径检索**：通过 RouteA 完成语义召回，通过 RouteB
    完成结构路径恢复。
-   **结构证据决策**：通过 QSDS
    评价候选子图的证据覆盖、链路完整性、路径一致性和答案类型一致性。
-   **Agent
    控制**：由状态机根据查询意图、证据状态和资源预算决定工具调用及终止时机。
-   **过程可追踪**：记录工具输入输出、证据来源、检索轮次、评分历史和停止原因。

## 2. 系统架构

``` text
                         用户查询
                            |
                            v
                   Query Understanding
              问题类型 / 答案类型 / 证据角色
                            |
                            v
                       Intent Router
                            |
                +-----------+-----------+
                |                       |
                v                       v
           轻量语义查询              多跳或桥接查询
                |                       |
                v                       v
        semantic_search             anchor_lookup
                |                       |
                |                 structural_expand
                |                       |
                +-----------+-----------+
                            |
                            v
                     Evidence Ledger
                            |
                            v
                        qsds_score
                            |
                            v
                  Sufficiency & Gap Policy
                            |
             +--------------+----------------+
             |              |                |
             v              v                v
         证据充分         证据不完整        证据不可靠
             |              |                |
             v              v                v
        答案生成        缺口驱动检索       查询改写/换锚点
             |              |                |
             v              +-------+--------+
      check_citations               |
             |                      v
       +-----+-----+           Retry / Budget Guard
       |           |                 |
       v           v                 v
     通过        未通过           继续 / 降级 / 拒答
       |           |                 |
       v           v                 v
    最终答案    修复或拒答          终止
```

### 2.1 离线索引构建

离线阶段完成语料处理、层级超图构建、双曲表示学习和检索索引构建。

处理流程：

1.  对输入文档进行清洗、切分和规范化。
2.  构建文档层级树及文本块之间的层级关系。
3.  抽取实体、关系和事实信息，构建微观事实超边。
4.  根据层级主题和父节点关系构建宏观主题超边。
5.  建立微观视图与宏观视图之间的关联关系。
6.  使用 HHGCL 进行双曲层级结构表示学习。
7.  构建文本向量索引、实体索引、超图索引和双曲表示索引。

离线阶段的主要产物包括：

-   文档及文本块元数据；
-   文本向量索引；
-   实体及实体关系索引；
-   微观事实超边和宏观主题超边；
-   节点及超边的双曲表示；
-   层级映射关系和索引版本信息。

### 2.2 在线 Agent 检索

在线阶段加载离线索引，通过 Agent
状态机协调查询理解、工具调用、证据评分、补充检索、答案生成和引用校验。

在线检索工具采用只读访问方式，不在查询过程中修改超图结构、训练表示或写入语料。索引更新由独立的离线构建或维护流程完成。

## 3. 核心技术模块

### 3.1 Query Understanding

Query Understanding
负责将自然语言查询转换为结构化查询计划，为后续路由和证据诊断提供依据。

查询计划包含以下字段：

  -----------------------------------------------------------------------------------------------------------------------
  字段                                含义
  ----------------------------------- -----------------------------------------------------------------------------------
  `query_type`                        问题类型，如
                                      `single_hop`、`multi_hop`、`comparison`、`aggregation`、`long_context`、`unknown`

  `expected_answer_type`              预期答案类型，如人物、地点、组织、日期、数值或文本描述

  `required_roles`                    所需证据角色，如 subject、bridge、support、answer

  `complexity`                        查询复杂度

  `initial_route`                     初始检索策略

  `route_reason`                      路由判断依据

  `constraints`                       查询中的时间、实体、范围及其他限定条件
  -----------------------------------------------------------------------------------------------------------------------

查询理解结果以结构化对象保存，并在后续检索和 QSDS 评分过程中保持一致。

### 3.2 Intent Router

Intent Router 根据查询计划选择初始检索路径，并允许后续 QSDS
结果触发路径升级或切换。

  -----------------------------------------------------------------------------------------
  查询情况                     初始动作                处理方式
  ---------------------------- ----------------------- ------------------------------------
  明确的单跳事实或属性查询     RouteA                  执行语义召回

  多跳、桥接或关系链查询       RouteB，并按需结合      获取锚点并恢复结构路径
                               RouteA                  

  比较或聚合查询               RouteA + RouteB         分别获取对象证据和关系证据

  查询类型不明确               小规模 RouteA           根据证据状态决定是否升级到结构检索

  语义证据命中但链路不完整     RouteB                  从缺失关系或中间锚点继续展开

  结构路径存在但关键事实缺失   RouteA                  补充实体属性或事实片段
  -----------------------------------------------------------------------------------------

Router 负责选择检索动作，不负责判定最终证据是否充分。最终充分性由 QSDS
评分和证据结构约束共同决定。

### 3.3 RouteA：语义鲁棒检索

RouteA
负责根据查询语义召回相关文本片段，为问题提供直接事实、实体属性和候选证据。

Agentic HHS-RAG 中的 RouteA 支持：

-   根据原始查询执行首轮语义检索；
-   根据 QSDS 缺口生成受约束的查询改写；
-   根据缺失实体或事实角色执行补充检索；
-   对多轮召回结果进行去重和来源记录。

查询改写保留原问题中的实体、时间、限定条件和关系方向。系统同时保存原始查询与改写查询，便于分析查询漂移和检索效果。

### 3.4 RouteB：结构路径推理

RouteB 依托层级超图和 HHGCL
双曲表示，完成实体锚点定位及跨层级结构路径展开。

结构路径的基本形式为：

``` text
anchor entity
    -> micro-level fact hyperedge
    -> macro-level topic hyperedge
    -> terminal support chunk
```

RouteB 的主要处理过程：

1.  根据查询和候选实体执行双曲锚点检索。
2.  结合双曲距离、语义相似度及类型相容性筛选锚点。
3.  从锚点出发沿微观事实超边展开。
4.  根据层级关系连接宏观主题超边。
5.  获取终止文本块及对应支持路径。
6.  根据路径质量、结构约束和 hub penalty 对候选路径进行筛选。

Agent 根据当前缺口控制结构检索：

-   桥接实体缺失时，扩展或替换候选锚点。
-   中间节点存在但路径不连通时，从断裂位置继续展开。
-   路径出现主题漂移时，调整锚点或收紧路径约束。
-   支持路径已经覆盖问题所需关系时，停止继续扩展。
-   达到最大 hop、工具调用次数或时间预算时，终止结构检索。

结构展开具有明确的 hop、候选锚点数和路径数量上限。

### 3.5 Evidence Ledger：会话证据账本

Evidence Ledger 用于统一管理 Agent
多轮检索过程中获得的证据，维护证据内容、来源、路径和轮次之间的关联。

单条证据的数据结构示例：

``` json
{
  "evidence_id": "ev_0001",
  "text": "retrieved evidence text",
  "source_id": "doc_001",
  "chunk_id": "chunk_001",
  "route": "RouteA",
  "retrieval_query": "original query",
  "semantic_score": 0.0,
  "structural_path_id": null,
  "anchor_ids": [],
  "round": 1,
  "content_hash": "..."
}
```

Evidence Ledger 具有以下功能：

-   为每条证据分配稳定的 `evidence_id`。
-   保存原始文本、文档 ID、文本块 ID 和来源定位。
-   记录证据由 RouteA 还是 RouteB 获取。
-   保存检索查询、检索轮次和相关评分。
-   通过内容哈希及来源定位进行证据去重。
-   保留同一证据对应的多条结构路径关系。
-   记录每轮 QSDS 评分所使用的证据集合。
-   为答案生成和引用校验提供统一证据入口。

证据账本按会话隔离，不同查询之间不共享临时证据状态。

### 3.6 QSDS：子图评分与证据缺口诊断

QSDS 从四个维度评价查询候选子图的结构质量。

  -----------------------------------------------------------------------------------------------
  评分维度         名称              含义                                                    权重
  ---------------- ----------------- -------------------------------------- ---------------------
  `C_mat`          Link              查询所需证据角色的实例化程度                            0.30
                   Materialization                                          

  `C_int`          Chain Integrity   必要推理节点之间的支持链完整程度                        0.30

  `C_path`         Path Consistency  结构路径可靠性及主题一致性                              0.25

  `C_type`         Answer Type       候选答案类型与问题预期类型的一致程度                    0.15
                   Consistency                                              
  -----------------------------------------------------------------------------------------------

QSDS 加权总分为：

``` text
S(G_q) = 0.30 * C_mat
       + 0.30 * C_int
       + 0.25 * C_path
       + 0.15 * C_type
```

四个分项分数和加权总分共同用于候选子图排序及证据充分性分析。总分不能单独作为充分性判定依据。例如，候选子图可能包含较多相关实体，但实体之间缺少必要的桥接关系，此时
`C_mat` 较高而 `C_int` 较低，仍不能认为证据链完整。

QSDS 输出包含两部分：

**结构评分结果**

-   候选子图 ID；
-   四个分项分数；
-   加权总分；
-   最优候选子图；
-   对应结构路径及证据集合。

**缺口诊断结果**

-   缺失的证据角色；
-   未闭合的关系转移；
-   路径一致性警告；
-   答案类型冲突；
-   当前充分性状态；
-   下一步检索动作。

评分结果示例：

``` json
{
  "best_subgraph_id": "sg_0003",
  "score": {
    "C_mat": 0.75,
    "C_int": 0.50,
    "C_path": 0.82,
    "C_type": 1.00,
    "total": 0.72
  },
  "missing_roles": ["bridge"],
  "broken_transitions": ["subject_to_bridge"],
  "path_warnings": [],
  "sufficiency": "incomplete",
  "recommended_action": "structural_expand",
  "diagnostic_reason": "The required bridge role is incomplete and the support chain is disconnected."
}
```

上述 JSON 用于说明输出字段，不代表固定实验数值。

#### 3.6.1 缺口诊断与动作映射

  ----------------------------------------------------------------------------------------------
  QSDS 状态                      结构含义                       Agent 动作
  ------------------------------ ------------------------------ --------------------------------
  `C_mat`                        关键证据尚未召回               查询改写或 RouteA 补充召回
  较低，关键实体或事实角色缺失                                  

  `C_mat` 达到要求，`C_int` 较低 节点已出现，但支持链未闭合     RouteB 继续结构展开

  `C_path` 较低                  路径存在漂移或结构可靠性不足   更换锚点或调整路径约束

  `C_type` 较低                  答案类型与问题预期不一致       重新检查查询解析及候选答案类型

  四个分项均达到对应阈值         结构证据满足生成条件           进入答案生成

  多轮检索无有效改善或预算耗尽   当前检索状态无法补齐证据       降级回答或拒答
  ----------------------------------------------------------------------------------------------

缺口诊断结合分项分数、缺失角色和路径结构共同完成，不将单一分数与某一种动作进行机械绑定。

#### 3.6.2 证据充分性判定

证据充分性采用硬约束、分项阈值和结构缺口联合判定。

``` python
def decide(score, thresholds, missing_roles, broken_transitions):
    if critical_role_missing(missing_roles):
        return "RETRIEVE_SEMANTIC"

    if score.C_int < thresholds.C_int or broken_transitions:
        return "EXPAND_STRUCTURE"

    if score.C_path < thresholds.C_path:
        return "REANCHOR"

    if score.C_type < thresholds.C_type:
        return "RECHECK_QUERY_OR_ANSWER_TYPE"

    if (
        score.C_mat >= thresholds.C_mat
        and score.C_int >= thresholds.C_int
        and score.C_path >= thresholds.C_path
        and score.C_type >= thresholds.C_type
    ):
        return "SUFFICIENT"

    return "RETRIEVE_OR_ABSTAIN"
```

其中，`critical_role_missing`
根据查询计划中的必需证据角色判断。各分项阈值通过验证集校准，并在测试集评估前固定。QSDS
分数属于结构评价量，不直接解释为证据正确概率。

### 3.7 答案生成与引用校验

证据充分性判定通过后，系统进入答案生成阶段。

生成过程遵循以下约束：

-   以 QSDS 选定的候选子图和 Evidence Ledger 作为主要证据来源。
-   关键事实声明必须关联一个或多个 `evidence_id`。
-   不将模型内部知识作为已检索证据。
-   对证据冲突进行明确标注，不将冲突信息合并为未经支持的确定结论。
-   对无法由现有证据支持的内容进行限制说明或拒答。

`check_citations` 负责检查：

1.  引用 ID 是否存在于当前会话 Evidence Ledger。
2.  引用来源是否与证据记录一致。
3.  引用片段是否支持对应答案声明。
4.  是否存在缺少证据支持的关键事实声明。

引用校验失败时，系统进入受限修复流程。修复操作包括删除无支持声明、调整引用关联或重新检索证据。修复次数达到上限后，系统拒绝输出未经验证的确定性答案。

引用可追溯性和引用支持正确性分别统计，避免将引用 ID
有效等同于引用内容能够支持答案。

## 4. Agent 状态机

### 4.1 状态定义

  状态                  职责
  --------------------- ----------------------------------
  `UNDERSTAND`          解析问题、答案类型和所需证据角色
  `ROUTE`               选择初始检索路径
  `RETRIEVE_SEMANTIC`   执行 RouteA 语义检索
  `LOOKUP_ANCHOR`       获取结构检索锚点
  `EXPAND_STRUCTURE`    执行 RouteB 结构路径展开
  `SCORE_EVIDENCE`      执行 QSDS 评分
  `DIAGNOSE_GAP`        根据 QSDS 结果识别证据缺口
  `GENERATE`            基于充分证据生成答案
  `VERIFY_CITATIONS`    校验答案引用
  `REWRITE`             生成受约束的检索查询或替代锚点
  `ABSTAIN`             输出拒答及缺口说明
  `END`                 返回最终答案和过程记录

### 4.2 状态迁移

``` text
UNDERSTAND
    |
    v
  ROUTE
    |
    +------> RETRIEVE_SEMANTIC
    |
    +------> LOOKUP_ANCHOR -> EXPAND_STRUCTURE
                                  |
                                  v
                            SCORE_EVIDENCE
                                  |
                                  v
                             DIAGNOSE_GAP
                                  |
              +-----------------+------------------+
              |                 |                  |
              v                 v                  v
          SUFFICIENT       INCOMPLETE          UNRELIABLE
              |                 |                  |
              v                 v                  v
           GENERATE       RETRIEVE / EXPAND       REWRITE
              |                 |                  |
              v                 +--------+---------+
       VERIFY_CITATIONS                   |
              |                          v
        +-----+-----+                 ROUTE / RETRY
        |           |
        v           v
       END        REPAIR
                    |
                    v
             VERIFY_CITATIONS
```

### 4.3 主控制循环

``` python
def run_agent(query, config):
    state = initialize_state(query, config)

    state.query_plan = understand_query(query)
    state.next_action = route_query(state.query_plan)

    while not state.finished:
        enforce_budget(state)

        if state.next_action == "semantic_search":
            results = semantic_search(...)
            state.ledger.add(results)

        elif state.next_action == "anchor_lookup":
            state.anchors = anchor_lookup(...)

        elif state.next_action == "structural_expand":
            results = structural_expand(...)
            state.ledger.add(results)

        state.qsds = qsds_score(
            query_plan=state.query_plan,
            evidence=state.ledger
        )

        decision = sufficiency_policy(state.qsds, state)

        if decision == "SUFFICIENT":
            answer = generate_answer(state)
            citation_result = check_citations(answer, state.ledger)

            if citation_result.valid:
                return finalize(answer, state)

            if state.repair_count < config.max_repairs:
                state.repair_count += 1
                state.next_action = "repair"
            else:
                return abstain(
                    state,
                    reason="citation_validation_failed"
                )

        elif decision == "RETRIEVE_SEMANTIC":
            state.next_action = "semantic_search"

        elif decision == "EXPAND_STRUCTURE":
            state.next_action = "structural_expand"

        elif decision == "REANCHOR":
            state.next_action = "anchor_lookup"

        elif decision == "RECHECK_QUERY_OR_ANSWER_TYPE":
            state.next_action = "rewrite"

        else:
            return abstain(
                state,
                reason="insufficient_evidence"
            )

        update_retry_and_progress(state)

    return abstain(state, reason="budget_exhausted")
```

该流程描述 Agent
的状态控制逻辑。实际实现中，所有状态迁移均经过统一预算检查，并对相同证据集合的重复评分进行缓存或去重。

### 4.4 停止与熔断机制

系统设置以下资源限制：

  参数                      含义
  ------------------------- ------------------------------
  `max_tool_calls`          单次查询最大工具调用次数
  `max_retries`             最大补充检索轮数
  `max_structural_hops`     结构展开最大 hop
  `max_anchors_per_round`   每轮最大锚点数量
  `max_evidence_items`      Evidence Ledger 最大证据条数
  `max_elapsed_seconds`     单次查询最大执行时间
  `max_generation_tokens`   答案生成 Token 上限
  `max_repairs`             引用修复最大次数
  `no_progress_patience`    连续无有效进展的最大轮数

无进展熔断根据新增关键证据角色、路径连通性变化和 QSDS
关键分项改善情况判断。当连续多轮未获得有效证据增量时，停止重复检索。

拒答原因采用结构化标识：

-   `missing_evidence`：关键证据角色缺失；
-   `broken_support_chain`：证据存在但支持链不连通；
-   `path_unreliable`：结构路径质量不足；
-   `answer_type_mismatch`：答案类型不一致；
-   `budget_exhausted`：检索预算耗尽；
-   `citation_validation_failed`：引用校验未通过。

## 5. 工具接口

系统提供五个核心只读工具。

  工具                  对应模块         功能
  --------------------- ---------------- ----------------------------------
  `semantic_search`     RouteA           语义检索并返回文本片段及来源
  `anchor_lookup`       HHGCL 双曲索引   获取候选锚点及其距离、相容性信息
  `structural_expand`   RouteB           执行有界结构路径展开
  `qsds_score`          QSDS             返回候选子图四维评分和缺口诊断
  `check_citations`     引用校验         检查引用有效性及证据支持关系

### 5.1 工具通用约束

-   所有工具输入均采用显式 Schema。
-   对未知字段、非法 ID 和越界参数进行校验。
-   `top_k`、`hop_limit`、`beam_width` 等参数设置服务端上限。
-   工具仅访问已构建的索引，不提供索引写入接口。
-   工具返回稳定的证据 ID 和来源定位信息。
-   工具调用记录输入摘要、输出数量、执行耗时和错误状态。
-   相同参数的重复调用支持缓存或去重。
-   Agent 不直接执行数据库语句或访问底层索引文件。

### 5.2 MCP 服务

MCP Server
将上述工具封装为标准化工具接口，负责参数校验、只读访问控制、异常处理和调用日志。

MCP 服务不承担 Agent 状态管理和检索策略决策。Agent
状态机负责选择工具及组织调用顺序，MCP Server
负责执行工具请求并返回结构化结果。

## 6. 评测方案

评测覆盖最终答案质量、结构证据质量、Agent 决策质量和执行成本。

### 6.1 任务与结构指标

  指标            评测目标
  --------------- ----------------------------------------------
  Accuracy        答案正确率
  EM              精确匹配表现
  F1              答案词项重合表现
  Recall@5        支持证据召回能力
  PCS             桥接、支持信息、主体和答案等结构要素覆盖情况
  AER             答案实体召回情况
  QSDS 分项分数   候选子图的结构证据质量

### 6.2 Agent 过程指标

  指标               定义
  ------------------ ----------------------------------------------------
  平均工具调用次数   每个问题触发的工具调用总数均值
  平均检索轮数       每个问题首轮检索之后的补充检索轮数均值
  平均端到端延迟     从接收查询到返回结果的总耗时
  平均 Token 消耗    路由、查询改写、答案生成及总 Token 消耗
  路由准确率         初始路由与人工标注的必要检索策略一致的比例
  检索必要性准确率   对不需要结构检索的问题，正确跳过 RouteB 的比例
  逐步证据命中率     每轮新增证据对该轮目标证据角色或结构缺口的覆盖比例
  缺口诊断准确率     QSDS 诊断的缺失角色和断裂关系与人工标注的一致程度
  无效调用率         重复、参数非法或对当前缺口无有效贡献的工具调用比例
  拒答准确率         应拒答样本中正确拒答的比例
  可回答问题误拒率   具有充分证据的问题被错误拒答的比例
  引用可追溯率       答案引用能够定位到有效证据记录的比例
  引用支持正确率     被引用证据实际支持对应答案声明的比例

拒答准确率与可回答问题误拒率同时报告，避免通过扩大拒答范围获得不具代表性的结果。逐步证据命中率以人工标注的目标证据角色或支持链为依据。

### 6.3 对照实验

实验设置以下系统：

  系统                            方法
  ------------------------------- -----------------------------------------------
  Vanilla RAG                     语义检索与答案生成
  Static HHS-RAG                  固定 RouteA、RouteB 和 QSDS 检索决策
  HHS-RAG + Router                增加初始查询路由，不进行迭代补检索
  HHS-RAG + Iterative Retrieval   支持多轮检索，但不使用 QSDS 缺口反馈
  Agentic HHS-RAG                 完整状态机、QSDS 缺口诊断、预算控制和引用校验

所有系统使用一致的语料、文本切分、索引、生成模型和答案 Token
预算。检索预算按照实验协议统一设置，并同时报告不同预算下的答案质量和资源消耗。

### 6.4 消融实验

  ------------------------------------------------------------------------------------------
  实验变体                移除模块                验证内容
  ----------------------- ----------------------- ------------------------------------------
  w/o Intent Router       查询意图路由            路由机制对检索效率的影响

  w/o QSDS Feedback       QSDS 缺口反馈           结构评分反馈对迭代检索的影响

  w/o Evidence Ledger     统一证据账本            多轮证据管理对检索稳定性的影响

  w/o Retry Guard         无进展熔断              重试控制对冗余调用的影响

  w/o Citation Check      引用校验                引用验证对答案可追溯性和支持正确率的影响

  Static HHS-RAG          Agent 控制流            Agent 控制策略带来的增量效果
  ------------------------------------------------------------------------------------------

### 6.5 阈值与预算敏感性实验

在验证集上调整 QSDS
分项阈值、最大重试次数和检索预算，分析答案质量与执行成本之间的关系。

实验记录包括：

-   F1、EM、PCS 和 AER；
-   平均工具调用次数；
-   平均检索轮数；
-   平均 Token 消耗；
-   平均端到端延迟；
-   拒答率和误拒率。

阈值及预算参数在验证集上确定后固定，并用于测试集评估。

### 6.6 数据集

系统面向单跳事实检索、多跳问答和长文本理解任务。实验数据集包括：

-   HotpotQA；
-   MuSiQue；
-   2WikiMultiHopQA；
-   PopQA；
-   QuALITY。

HotpotQA、MuSiQue 和 2WikiMultiHopQA
用于分析多跳检索及结构补链能力；PopQA
用于评估单跳事实查询的轻量路由表现；QuALITY
用于评估长文本理解场景下的检索与证据组织能力。

## 7. 实验轨迹与可复现性

每个问题保存完整的 Agent
执行轨迹，包括查询计划、工具调用、证据变化、QSDS
历史评分、最终决策和资源消耗。

轨迹记录示例：

``` json
{
  "query_id": "q_0001",
  "query": "...",
  "query_plan": {},
  "actions": [
    {
      "step": 1,
      "tool": "semantic_search",
      "input": {},
      "new_evidence_ids": ["ev_0001"],
      "latency_ms": 120
    }
  ],
  "qsds_history": [],
  "final_decision": "answer",
  "stop_reason": "sufficient_evidence",
  "answer": "...",
  "citations": [],
  "usage": {
    "tool_calls": 2,
    "retrieval_rounds": 1,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "latency_ms": 0
  }
}
```

实验配置记录以下信息：

-   代码版本及提交标识；
-   数据集名称和版本；
-   语料版本及索引版本；
-   随机种子；
-   HHGCL 模型及训练配置；
-   生成模型名称和参数；
-   Agent 路由及停止策略配置；
-   QSDS 权重和阈值；
-   检索预算及工具参数；
-   评测脚本版本。

对于 LLM
参与的查询理解、路由、改写和答案生成，记录模型版本、提示词、温度及原始输出，以支持过程复核。

## 8. 项目目录结构

``` text
Agentic-HHS-RAG/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml
│   ├── retrieval.yaml
│   ├── agent.yaml
│   └── evaluation.yaml
├── data/
│   ├── corpus/
│   └── datasets/
├── indexes/
│   └── hhsrag/
│       ├── vector_index/
│       ├── entity_index/
│       ├── hypergraph/
│       ├── hyperbolic_embeddings/
│       └── metadata/
├── src/
│   ├── agent/
│   │   ├── graph.py
│   │   ├── state.py
│   │   ├── router.py
│   │   ├── policy.py
│   │   ├── ledger.py
│   │   └── nodes/
│   │       ├── understand.py
│   │       ├── retrieve.py
│   │       ├── score.py
│   │       ├── diagnose.py
│   │       ├── generate.py
│   │       └── verify.py
│   ├── tools/
│   │   ├── semantic_search.py
│   │   ├── anchor_lookup.py
│   │   ├── structural_expand.py
│   │   ├── qsds_score.py
│   │   └── check_citations.py
│   ├── hhsrag/
│   │   ├── hypergraph.py
│   │   ├── hhgcl.py
│   │   ├── route_a.py
│   │   ├── route_b.py
│   │   └── qsds.py
│   ├── schemas/
│   │   ├── tool_schemas.py
│   │   └── state_schemas.py
│   └── utils/
│       ├── logging.py
│       ├── token_counter.py
│       └── cache.py
├── mcp_server/
│   ├── server.py
│   └── read_only_guard.py
├── eval/
│   ├── run_eval.py
│   ├── metrics_task.py
│   ├── metrics_agent.py
│   ├── trajectory_analysis.py
│   └── ablation.py
├── scripts/
│   ├── build_index.py
│   ├── train_hhgcl.py
│   ├── run_agent.py
│   └── export_traces.py
├── tests/
│   ├── test_tools.py
│   ├── test_qsds_policy.py
│   ├── test_ledger.py
│   └── test_agent_loop.py
└── outputs/
    ├── predictions/
    ├── trajectories/
    └── reports/
```

目录说明：

  目录             功能
  ---------------- --------------------------------------------------
  `config/`        模型、检索、Agent 和评测配置
  `data/`          输入语料及评测数据集
  `indexes/`       离线构建的向量、实体、超图和双曲表示索引
  `src/agent/`     Agent 状态机、路由、证据状态和控制策略
  `src/tools/`     检索、结构扩展、QSDS 评分和引用校验工具
  `src/hhsrag/`    层级超图、HHGCL、RouteA、RouteB 和 QSDS 核心实现
  `src/schemas/`   工具参数和状态对象 Schema
  `mcp_server/`    只读 MCP 工具服务
  `eval/`          任务指标、Agent 指标、轨迹分析和消融评测
  `scripts/`       索引构建、模型训练、Agent 执行和轨迹导出脚本
  `tests/`         工具、策略、证据账本和状态机测试
  `outputs/`       预测结果、执行轨迹和评测报告

## 9. 环境配置与运行

### 9.1 环境准备

``` bash
python -m venv .venv
```

Linux / macOS：

``` bash
source .venv/bin/activate
```

Windows PowerShell：

``` powershell
.venv\Scripts\Activate.ps1
```

安装依赖：

``` bash
pip install -r requirements.txt
```

### 9.2 构建索引

``` bash
python scripts/build_index.py \
  --corpus data/corpus \
  --output indexes/hhsrag
```

索引构建完成后，系统生成文本向量索引、实体索引、层级超图、双曲表示及相关元数据。

### 9.3 启动只读工具服务

``` bash
python -m mcp_server.server \
  --read-only \
  --index indexes/hhsrag
```

### 9.4 执行 Agent 查询

``` bash
python scripts/run_agent.py \
  --query "..." \
  --config config/default.yaml \
  --max-retries 2
```

### 9.5 执行评测

``` bash
python eval/run_eval.py \
  --config config/evaluation.yaml
```

以上命令对应项目目标接口。实际运行参数以代码实现及配置文件中的参数定义为准。

## 10. 配置文件

Agent、检索和 QSDS 参数分别配置。

Agent 配置示例：

``` yaml
agent:
  max_retries: 2
  max_tool_calls: 8
  max_repairs: 1
  max_elapsed_seconds: 60
  max_evidence_items: 30
  no_progress_patience: 2
```

路由配置示例：

``` yaml
router:
  semantic_top_k: 5
  anchor_top_k: 5
  default_route: dual_path
```

结构检索配置示例：

``` yaml
retrieval:
  max_structural_hops: 3
  max_anchors_per_round: 5
  structural_top_k: 5
```

QSDS 配置示例：

``` yaml
qsds:
  weights:
    C_mat: 0.30
    C_int: 0.30
    C_path: 0.25
    C_type: 0.15
  thresholds:
    C_mat: null
    C_int: null
    C_path: null
    C_type: null
```

其中，QSDS
权重对应四维加权评分配置。各分项阈值由验证集校准后写入配置文件。示例中的
`null` 表示阈值尚未配置，不代表运行时可直接用于充分性判定。

## 11. 开发与验证阶段

### Phase 1：核心模块接口化

-   固定层级超图、HHGCL、RouteA、RouteB 和 QSDS 的输入输出。
-   将语义检索、锚点检索、结构扩展和子图评分封装为独立函数。
-   统一证据对象和来源定位格式。
-   建立模块级测试，检查接口化前后的静态检索结果一致性。

### Phase 2：只读工具与证据账本

-   实现五个核心工具及参数 Schema。
-   实现证据 ID、去重、来源追踪和会话隔离。
-   增加工具调用日志、异常处理、超时和缓存。
-   建立索引只读访问控制。

### Phase 3：Agent 状态机

-   实现 Query Understanding 和 Intent Router。
-   实现 QSDS 分项评分到结构缺口的诊断逻辑。
-   实现语义补充检索、结构扩展、锚点切换和查询改写。
-   实现重试上限、无进展熔断和拒答状态。

### Phase 4：答案生成与引用校验

-   将选定子图和 Evidence Ledger 传入生成模块。
-   建立答案声明与证据 ID 的关联。
-   实现引用可追溯性及证据支持检查。
-   实现受限修复和最终拒答机制。

### Phase 5：实验评估

-   在多跳问答数据集上评估结构补链能力。
-   在单跳事实数据集上评估轻量路由效率。
-   对比固定检索、仅路由、迭代检索和完整 Agent。
-   开展阈值敏感性、预算敏感性及模块消融实验。
-   输出答案质量、结构质量、过程效率和拒答表现的综合报告。

## 12. 系统边界与异常处理

### 12.1 QSDS 分数解释

QSDS
四个分项是结构评价量，不直接表示证据正确概率。充分性判断需要结合查询所需证据角色、路径连接关系和验证集阈值。

### 12.2 阈值适用范围

单跳事实、多跳桥接和长文本理解任务的证据需求存在差异。系统记录任务类型和对应阈值配置，并通过验证集评估阈值的适用性。

### 12.3 路由错误处理

初始路由可能无法准确识别问题复杂度。QSDS
在首轮检索后重新评估证据状态，并允许从语义检索升级到结构检索，或从结构检索切换到语义补充。

### 12.4 证据膨胀控制

多轮检索可能引入重复文本和无关路径。Evidence Ledger
通过内容去重、证据数量上限、路径筛选和无进展熔断控制证据规模。

### 12.5 引用校验边界

引用 ID
有效仅说明证据来源可追溯，不代表引用内容必然支持答案声明。系统分别评估引用有效性和引用支持正确性。

### 12.6 动态知识更新边界

当前系统聚焦静态语料上的 Agent
查询控制流。动态文档更新、增量超图维护、双曲表示更新和结构一致性验证由独立的数据维护流程处理，不纳入当前查询状态机。

## 13. 方法组成与研究内容

Agentic HHS-RAG 的整体方法由以下部分组成：

1.  **层级超图建模**：通过微观事实超边与宏观主题超边组织多粒度知识结构。
2.  **双曲层级表示学习**：通过 HHGCL 学习实体及超边的层级结构表示。
3.  **双路径检索**：通过 RouteA 获取语义相关证据，通过 RouteB
    恢复跨层级结构路径。
4.  **QSDS 结构决策**：通过四维评分衡量候选子图质量，并输出证据缺口。
5.  **证据状态驱动的 Agent 控制**：根据查询意图、QSDS 结果和 Evidence
    Ledger 决定检索动作。
6.  **预算约束与可解释终止**：通过重试限制、无进展熔断和拒答策略控制检索过程。
7.  **过程级评测**：联合评价答案质量、结构证据质量、工具调用必要性和执行成本。

系统研究的核心问题是：在保留层级超图与双曲结构表示能力的前提下，利用
QSDS 结构反馈控制语义检索与结构检索的执行过程，使 Agent
能够根据证据缺口动态调整检索行为，并在答案质量、检索效率和拒答可靠性之间取得平衡。

------------------------------------------------------------------------

**项目状态：设计与实现阶段。**
本文档定义系统架构、模块职责、工具接口、状态控制、评测方案和目标运行方式。具体功能状态以代码实现和测试结果为准。
