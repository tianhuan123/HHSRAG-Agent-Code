# Agentic HHS-RAG

> **Agentic
> HHS-RAG：基于层级超图与双曲结构表示的可控智能体检索增强生成框架**
>
> 本项目旨在将论文 *HHS-RAG: Hierarchical Hypergraph Retrieval-Augmented
> Generation with Hyperbolic Contrastive Learning and Subgraph-Level
> Decision*
> 的静态查询流水线，扩展为具备查询路由、迭代检索、证据充分性判断和可解释终止能力的
> Agentic RAG 系统。

## 1. 项目定位

原始 HHS-RAG 通过层级超图、双曲对比学习、双路径检索和 QSDS
子图级决策，解决复杂多跳问答中的层级信息丢失、桥接证据缺失和局部候选排序不可靠等问题。

Agentic HHS-RAG
不重新设计上述核心结构，而是在查询阶段增加一个**受结构证据约束的 Agent
控制层**。Agent
根据当前证据状态决定调用何种检索工具、是否继续扩展、是否更换锚点，以及何时生成答案或拒答。

核心原则：

-   **结构层保持稳定**：层级超图构建、HHGCL 训练目标和双曲表示空间沿用原
    HHS-RAG。
-   **检索能力工具化**：RouteA、RouteB 及 QSDS 通过有明确输入输出 Schema
    的只读工具暴露。
-   **控制流由状态驱动**：Agent
    不按固定顺序执行所有检索分支，而是根据问题类型和 QSDS
    缺口诊断选择下一步动作。
-   **充分性判断可审计**：是否充分主要由 QSDS
    分项分数、结构约束和验证集校准的阈值决定，不以 LLM
    自报的置信度作为唯一依据。
-   **过程可追踪、可复现**：记录每轮动作、工具参数、证据来源、QSDS
    结果、停止原因和资源消耗。

本项目首先聚焦**静态语料上的查询阶段 Agent 化**。动态知识更新和 D-HHSRAG
的增量维护暂不纳入第一阶段核心范围。

## 2. 从 HHS-RAG 到 Agentic HHS-RAG

  -------------------------------------------------------------------------------------------------------------
  维度                    原始 HHS-RAG                     Agentic HHS-RAG
  ----------------------- -------------------------------- ----------------------------------------------------
  查询控制                RouteA 与 RouteB 按既定流程执行  Agent 根据意图和当前证据状态选择工具

  语义检索                RouteA 一次性召回                可按缺口重写查询并再次召回

  结构检索                RouteB 按固定配置展开            根据桥接缺失、链路断裂或路径质量调整锚点与扩展范围

  证据决策                QSDS                             QSDS 同时提供排序、充分性评估和结构缺口信号
                          对候选子图评分并选择最高分子图   

  停止机制                检索流程结束后生成               证据充分、预算耗尽、无有效进展或触发拒答条件时终止

  工具接口                内部模块调用                     Schema 校验的只读工具

  状态管理                以单次查询候选集为主             每个会话维护 Evidence Ledger 与 Agent State

  评测重点                Accuracy、Recall@5、PCS、AER 等  保留原指标，增加过程质量、调用效率和拒答表现
  -------------------------------------------------------------------------------------------------------------

**研究边界：** Agentic
化改变的是查询阶段的控制策略，不应把原论文的静态检索结果直接描述成 Agent
的实验结果。原始 HHS-RAG 应作为静态基线或结构能力参照，Agentic HHS-RAG
的收益需要通过同语料、同模型、同检索预算下的对照实验单独验证。

## 3. 总体架构

``` text
                         User Query
                              |
                              v
                    Query Understanding
                 (意图识别 / 复杂度 / 答案类型)
                              |
                              v
                       Intent Router
                              |
              +---------------+----------------+
              |                                |
        轻量语义查询                       多跳 / 桥接查询
              |                                |
              v                                v
      semantic_search                    anchor_lookup
              |                                |
              |                         structural_expand
              |                                |
              +---------------+----------------+
                              |
                              v
                     Evidence Ledger
                 (证据、来源、路径、去重与版本)
                              |
                              v
                         qsds_score
                              |
                              v
                 Sufficiency & Gap Policy
                              |
          +-------------------+--------------------+
          |                   |                    |
          v                   v                    v
       SUFFICIENT          INCOMPLETE           UNRELIABLE
          |                   |                    |
          v                   v                    v
    Answer Generation    Gap-directed Action   Rewrite / Abstain
          |              (补检索 / 换锚点)           |
          v                   |                    |
   check_citations            +---------+----------+
          |                             |
     +----+----+                        |
     |         |                        |
   PASS      FAIL                       |
     |         |                        |
     v         v                        |
  Final     Repair once                  |
  Answer       |                         |
               +---- re-check -----------+
                              |
                     Retry / Budget Guard
                              |
                  Stop / Degrade / Abstain
```

### 3.1 离线阶段

离线阶段尽量复用原始 HHS-RAG：

1.  文档切分与层级树构建。
2.  实体识别、规范化及微观事实超边构建。
3.  根据层级父节点构建宏观主题超边。
4.  构建微观视图与宏观视图的关联矩阵。
5.  使用 HHGCL 进行双曲层级结构表示学习。
6.  保存文本向量索引、实体索引、超图结构、节点双曲表示及必要的映射关系。

HHGCL 的跨视图对比目标仍使用 Poincaré
球上的双曲测地距离相似度；层级径向约束继续保留。Agent
不参与离线表示学习。

### 3.2 在线阶段

在线阶段新增 Agent
状态机，调用只读检索与评分工具。所有工具只读取已构建的索引，不允许在查询过程中直接修改超图、训练表示或写入语料。

## 4. 核心模块设计

### 4.1 Query Understanding 与 Intent Router

Router 输出结构化查询计划，而不是直接生成答案。

建议识别以下信息：

-   `query_type`：`single_hop`、`multi_hop`、`comparison`、`aggregation`、`long_context`、`unknown`。
-   `expected_answer_type`：人物、地点、组织、日期、数值、时长、实体或文本描述等。
-   `required_roles`：subject、bridge、support、answer
    等待覆盖的证据角色。
-   `complexity`：查询复杂度及判断依据。
-   `initial_route`：`semantic_only`、`structural_first` 或
    `dual_path`。
-   `route_reason`：路由原因，便于审计和评测。

路由建议：

  -------------------------------------------------------------------------------------------------------
  查询情况                           初始动作                说明
  ---------------------------------- ----------------------- --------------------------------------------
  明确单跳属性或事实查询             RouteA                  优先低成本语义召回，仍需检查证据与答案类型

  明确多跳、桥接、比较或关系链查询   RouteB + 必要的 RouteA  优先建立结构锚点并恢复支持路径

  查询类型不明确                     RouteA 小规模召回       根据首轮证据和 QSDS
                                                             结果再决定是否进入结构检索

  语义召回命中但证据链不完整         RouteB                  不重复扩大相似片段召回，转向结构补链

  结构路径存在但关键实体或事实缺失   RouteA / 查询重写       补充语义线索或更换锚点
  -------------------------------------------------------------------------------------------------------

Router 的预测不作为最终充分性结论。即使 Router 将问题判定为单跳，若 QSDS
显示关键证据缺失，也允许升级到结构检索。

### 4.2 工具集

工具采用只读、有限预算和显式 Schema 的设计。每个工具都应返回可追踪的
`evidence_id`、来源定位信息和执行统计。

  --------------------------------------------------------------------------------------------------------------------------
  工具                  对应机制          主要输入                                  主要输出
  --------------------- ----------------- ----------------------------------------- ----------------------------------------
  `semantic_search`     RouteA            query、top_k、过滤条件                    文本片段、语义分数、来源、实体线索

  `anchor_lookup`       RouteB 锚点选择   query、候选实体、top_k                    锚点、双曲距离、语义/词面/类型相容分

  `structural_expand`   RouteB 路径展开   anchor_ids、hop_limit、beam/top_k、阈值   路径、超边、终止片段、路径分及 hub
                                                                                    惩罚信息

  `qsds_score`          QSDS              query plan、Evidence Ledger、候选子图     四维分项分数、总分、最优子图、缺口诊断

  `check_citations`     证据可追溯性      answer、citation 列表、evidence ledger    引用有效性、支持片段、未支持声明
  --------------------------------------------------------------------------------------------------------------------------

#### 工具约束

-   `top_k`、`hop_limit`、`beam_width`、候选锚点数等参数均设置服务端上限。
-   工具拒绝未知字段、越界参数和非法
    ID；不得让模型直接拼接数据库查询语句。
-   `structural_expand` 仅允许访问已建立的节点、超边和索引。
-   工具返回原始分数和必要的归一化分数，避免只返回自然语言解释。
-   每次调用写入审计日志，包含耗时、输入摘要、输出数量和错误码。
-   同一轮中相同参数的重复调用应支持缓存或去重。
-   Agent 不得通过工具接口执行索引写入、文件删除或模型训练。

### 4.3 RouteA：语义鲁棒检索

RouteA 继续承担高置信度语义召回任务。Agent 化后主要增加两种能力：

1.  根据原始问题进行首轮检索。
2.  当 QSDS
    显示关键角色未实例化时，根据缺口生成受约束的查询改写，再次检索。

查询改写应保留原问题中的实体、时间、限定条件和关系方向。应记录原始 query
与改写 query，避免改写导致问题语义漂移。

### 4.4 RouteB：结构路径推理

RouteB 沿用原论文的结构模式：

``` text
anchor entity → micro-level fact hyperedge
             → macro-level topic hyperedge
             → terminal support chunk
```

原论文采用有界结构展开、Top-K 邻居保留和 hub penalty 控制路径噪声。Agent
化后不取消这些约束，而是允许 Agent 根据缺口调整调用参数：

-   桥接实体缺失：更换或扩展 anchor 候选。
-   桥接实体已找到但链路不连通：从中间锚点继续展开。
-   路径主题漂移明显：提高路径质量约束或更换锚点。
-   路径已经覆盖问题焦点：不再无意义增加 hop。
-   达到 hop、调用次数或时间预算：停止结构扩展。

建议保留原始默认 `hmax = 3` 作为初始配置；Agent
的动态调整范围必须受服务端硬上限约束，不能将"自适应"解释为无限扩展。

### 4.5 Evidence Ledger：会话证据账本

Evidence Ledger 是 Agent
与检索工具之间的共享证据状态，避免多轮检索中证据丢失、重复或来源混淆。

建议每条证据至少包含：

``` json
{
  "evidence_id": "ev_0001",
  "text": "retrieved evidence text",
  "source_id": "doc_001",
  "chunk_id": "chunk_001",
  "route": "RouteA",
  "retrieval_query": "original or rewritten query",
  "semantic_score": 0.0,
  "structural_path_id": null,
  "anchor_ids": [],
  "round": 1,
  "content_hash": "..."
}
```

实现要求：

-   证据以稳定 ID 标识，按内容哈希和来源定位去重。
-   保留 RouteA / RouteB 来源及检索轮次。
-   同一文本从不同路径召回时，可合并文本记录但保留多条路径关系。
-   不覆盖原始证据文本；必要的规范化文本单独存储。
-   生成答案只能引用 Ledger 中存在的证据 ID。
-   每轮 QSDS 评分应记录所使用的 Ledger
    版本或证据集合摘要，确保结果可复现。

### 4.6 QSDS：从子图排序扩展为充分性与缺口诊断

这是整个改造最重要的部分。

原论文 QSDS 对候选子图 (G_q) 从四个方面评分：

  ----------------------------------------------------------------------------------------------------
  分项                  含义                                                            原论文默认权重
  --------------------- ------------------------------------------------- ----------------------------
  (C\_{mat})            Link                                                                      0.30
                        Materialization：查询所需证据角色是否被实例化     

  (C\_{int})            Chain                                                                     0.30
                        Integrity：必要推理节点之间是否形成连通支持链     

  (C\_{path})           Path Consistency：路径结构可靠性及主题漂移控制                            0.25

  (C\_{type})           Answer Type                                                               0.15
                        Consistency：候选答案类型与问题预期类型是否一致   
  ----------------------------------------------------------------------------------------------------

总分沿用原定义：

\[ S(G_q)=0.30C\_{mat}+0.30C\_{int} +0.25C\_{path}+0.15C\_{type} \]

以上权重是原论文默认设置。Agentic
版本初期应保持该设置以便比较，后续若需调整，应仅在验证集上完成并报告调整依据。

**关键区别：总分高不等于证据充分。**
例如，一个子图可能包含大量相关实体，使 (C\_{mat})
较高，但桥接关系并未连通，因而 (C\_{int})
仍然较低。因此不能只用总分阈值决定生成。

建议将 QSDS 输出拆成两层：

1.  **结构评分层**：原有四个分项、加权总分、最优候选子图及其路径。
2.  **缺口诊断层**：根据分项分数和具体缺失角色，输出下一步可执行的结构化建议。

建议输出：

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
  "diagnostic_reason": "Required bridge role is present only partially and the support chain is disconnected."
}
```

以上数值仅为接口示例，不代表实验结果或已经确定的阈值。

#### 缺口到动作的映射

  --------------------------------------------------------------------------------------------------
  QSDS 状态                  结构含义                     推荐动作
  -------------------------- ---------------------------- ------------------------------------------
  (C\_{mat})                 关键角色尚未被召回           查询重写或 RouteA 补充召回
  低，subject/answer                                      
  线索缺失                                                

  (C\_{mat})                 节点已出现，但支持链未闭合   RouteB 从断裂边界继续展开
  尚可，(C\_{int}) 低                                     

  (C\_{path}) 低             路径不可靠、存在主题漂移或   更换锚点、收紧路径约束
                             hub 干扰                     

  (C\_{type}) 低             答案类型与问题预期不一致     检查问题解析、候选答案和证据；必要时重写

  四项均达到验证集校准要求   结构证据满足生成条件         进入答案生成与引用校验

  多轮无有效改善或预算耗尽   当前索引下无法可靠补齐证据   降级回答或拒答
  --------------------------------------------------------------------------------------------------

注意：上表是控制策略的初始设计，不是原论文已经验证的 QSDS 定理。尤其是
(C\_{type})
低并不必然意味着继续扩展结构路径；应先判断问题类型解析是否错误、答案候选是否缺失。

#### 充分性判定

建议采用**硬约束 + 分项阈值 +
总分参考**的联合规则，而不是简单地将四项分数相加后与单一阈值比较。

一个可实现的初始策略是：

``` python
def decide(s, thresholds, missing_roles, broken_transitions):
    if critical_role_missing(missing_roles):
        return "RETRIEVE_SEMANTIC"

    if s.C_int < thresholds.C_int or broken_transitions:
        return "EXPAND_STRUCTURE"

    if s.C_path < thresholds.C_path:
        return "REANCHOR"

    if s.C_type < thresholds.C_type:
        return "RECHECK_QUERY_OR_ANSWER_TYPE"

    if (
        s.C_mat >= thresholds.C_mat
        and s.C_int >= thresholds.C_int
        and s.C_path >= thresholds.C_path
        and s.C_type >= thresholds.C_type
    ):
        return "SUFFICIENT"

    return "RETRIEVE_OR_ABSTAIN"
```

该代码仅表达策略结构，`critical_role_missing`
和各阈值需要结合数据集标注与验证集实现。特别是 (C\_{mat})
低时，应区分缺失的是 subject、bridge、support 还是 answer
角色，不宜将所有情况都统一映射为语义检索。

### 4.7 答案生成与引用校验

只有通过充分性判定后才进入正式答案生成。

生成阶段应遵守：

-   仅使用选定子图和 Ledger 中的证据。
-   重要事实声明必须关联一个或多个 `evidence_id`。
-   不得把模型内部知识当作检索证据。
-   对证据冲突应明确指出冲突，不得自行拼接为确定结论。
-   对证据不足的问题，按系统策略拒答或给出有限回答。

`check_citations` 至少检查：

1.  引用 ID 是否存在于当前会话 Ledger。
2.  引用来源是否与记录一致。
3.  被引用片段是否能够支持对应声明。
4.  是否存在没有证据支持的关键事实声明。

引用校验失败时允许一次受限修复：删除无支持声明、补充已有证据引用，或回到检索阶段。若仍失败，则拒答或返回带有明确限制的答案。引用存在不等于引用真正支持声明，因此应区分"引用可追溯率"和"引用支持正确率"。

## 5. Agent 状态机与停止策略

### 5.1 状态定义

建议采用显式状态机实现，不把所有流程写进一个自由循环的 Agent Prompt。

  状态                  职责
  --------------------- ----------------------------------
  `UNDERSTAND`          解析问题、答案类型和所需证据角色
  `ROUTE`               决定初始检索分支
  `RETRIEVE_SEMANTIC`   调用 RouteA
  `LOOKUP_ANCHOR`       获取结构检索锚点
  `EXPAND_STRUCTURE`    调用 RouteB
  `SCORE_EVIDENCE`      调用 QSDS
  `DIAGNOSE_GAP`        将 QSDS 缺口映射为下一步动作
  `GENERATE`            基于充分证据生成答案
  `VERIFY_CITATIONS`    检查引用与证据支持关系
  `REWRITE`             生成受约束的新检索查询或替代锚点
  `ABSTAIN`             输出拒答及缺口说明
  `END`                 返回最终结果与过程记录

### 5.2 主控制循环

``` python
def run_agent(query, config):
    state = initialize_state(query, config)

    state.query_plan = understand_query(query)
    state.next_action = route_query(state.query_plan)

    while not state.finished:
        enforce_budget(state)

        if state.next_action == "semantic_search":
            add_to_ledger(semantic_search(...))
        elif state.next_action == "anchor_lookup":
            state.anchors = anchor_lookup(...)
        elif state.next_action == "structural_expand":
            add_to_ledger(structural_expand(...))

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
                return abstain(state, reason="citation_validation_failed")

        elif decision == "RETRIEVE_SEMANTIC":
            state.next_action = "semantic_search"
        elif decision in ("EXPAND_STRUCTURE", "REANCHOR"):
            state.next_action = "anchor_lookup" if decision == "REANCHOR" else "structural_expand"
        elif decision == "RECHECK_QUERY_OR_ANSWER_TYPE":
            state.next_action = "rewrite"
        else:
            return abstain(state, reason="insufficient_evidence")

        update_retry_and_progress(state)

    return abstain(state, reason="budget_exhausted")
```

此处为控制逻辑示意，实际实现需保证每次状态迁移都经过统一预算检查，并避免每轮无条件重复调用
`qsds_score` 或对相同证据重复评分。

### 5.3 停止与熔断条件

至少实现以下硬限制：

-   `max_tool_calls`：单次查询最大工具调用次数。
-   `max_retries`：最大补检索轮数。
-   `max_structural_hops`：结构展开最大 hop。
-   `max_anchors_per_round`：每轮锚点数上限。
-   `max_evidence_items`：Ledger 最大证据条数。
-   `max_elapsed_seconds`：单次查询时间预算。
-   `max_generation_tokens`：生成 token 预算。
-   `max_repairs`：引用修复次数。

同时加入**无进展熔断**：如果连续若干轮没有增加新的关键证据角色、没有修复断裂链路，或
QSDS 关键分项没有达到预设的最小改善幅度，则停止重复检索。

拒答原因应区分：

-   `missing_evidence`：关键证据角色缺失。
-   `broken_support_chain`：证据存在但推理链不连通。
-   `path_unreliable`：结构路径质量不足。
-   `answer_type_mismatch`：答案类型不一致。
-   `budget_exhausted`：检索预算耗尽。
-   `citation_validation_failed`：引用校验未通过。

## 6. 评测方案

Agentic HHS-RAG 应保留原论文任务指标，并新增过程指标。所有 Agent
指标都应明确分母、标注方式和统计口径。

### 6.1 任务与结构指标

  指标                 目的
  -------------------- -----------------------------------------
  Accuracy / EM / F1   衡量最终答案质量
  Recall@5             衡量检索证据召回能力
  PCS                  衡量桥接、支持标题/事实、主体和答案覆盖
  AER                  衡量答案实体召回
  QSDS 四项分数        分析结构证据质量和缺口来源

原论文使用 PopQA、HotpotQA、MuSiQue、2WikiMultiHopQA 和
QuALITY。建议第一阶段优先使用 HotpotQA、MuSiQue、2WikiMultiHopQA 验证
Agent 的多跳补链能力，再使用 PopQA
检查轻量查询是否被过度路由到结构检索。

### 6.2 Agent 过程指标

  指标               建议定义
  ------------------ --------------------------------------------------
  平均工具调用次数   每个问题的工具调用总数均值
  平均检索轮数       首轮检索之后发生的补检索轮数均值
  平均端到端延迟     从接收查询到最终返回的总耗时
  平均 Token 消耗    分别统计路由、检索决策、生成及总 Token
  路由准确率         Agent 初始路由与人工标注的必要检索策略一致的比例
  检索必要性准确率   对确实不需要结构检索的问题，是否正确跳过 RouteB
  逐步证据命中率     每轮新增证据是否覆盖该轮目标缺口
  缺口诊断准确率     QSDS 诊断出的缺失角色/断裂边与人工标注的一致程度
  无效调用率         重复、参数非法或对当前缺口无帮助的工具调用比例
  拒答准确率         应拒答样本中正确拒答的比例
  可回答问题误拒率   有充分证据的问题被错误拒答的比例
  引用支持正确率     被引用证据实际支持对应声明的比例

"拒答准确率"不能单独报告，必须同时报告可回答问题误拒率或覆盖率，避免通过大量拒答获得虚高的拒答表现。

逐步证据命中率需要预先标注每个问题的目标证据角色或支持链；不能仅以"本轮召回了相关文本"作为命中标准。

### 6.3 对照实验

建议至少设置以下系统：

1.  **Vanilla RAG**：普通语义检索 + 生成。
2.  **Static HHS-RAG**：原论文固定 RouteA + RouteB + QSDS。
3.  **HHS-RAG + Router**：只增加初始路由，不进行迭代补检索。
4.  **HHS-RAG + Iterative Retrieval**：允许多轮检索，但不使用 QSDS
    缺口驱动。
5.  **Agentic HHS-RAG**：完整状态机、QSDS 缺口诊断、预算控制和引用校验。

对比时统一语料、切分、索引、生成模型、提示词、答案 token
预算及尽可能一致的检索预算。应同时报告质量---成本曲线，而不是只比较单一配置下的最终
F1。

### 6.4 消融实验

  ---------------------------------------------------------------------------------
  变体                    移除内容                   验证问题
  ----------------------- -------------------------- ------------------------------
  w/o Intent Router       所有查询执行统一检索策略   Router
                                                     是否降低不必要的结构检索

  w/o QSDS Feedback       QSDS 只排序，不反馈缺口    结构诊断是否真正改善迭代检索

  w/o Evidence Ledger     不维护统一证据状态         多轮证据管理是否影响稳定性

  w/o Retry Guard         不使用无进展熔断           重试控制是否降低冗余调用

  w/o Citation Check      不执行引用校验             引用验证是否改善可追溯性

  Static HHS-RAG          退回固定双路径流程         Agent 控制流带来的增量收益
  ---------------------------------------------------------------------------------

建议增加阈值敏感性实验：在验证集上改变分项阈值与最大重试次数，绘制
F1/PCS
与平均工具调用、延迟之间的权衡曲线。阈值选择完成后，在测试集上固定，不再调参。

## 7. 数据记录与可复现性

每个问题建议保存一条完整轨迹，至少包括：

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

实验记录应包含代码版本、配置文件、数据集版本、随机种子、索引版本、模型名称和模型参数。对于
LLM
参与的路由、改写和生成，尽可能固定模型版本、温度和提示词，并记录原始输出。

## 8. 推荐项目结构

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

说明：

-   `hhsrag/` 尽可能复用原项目实现，避免为了 Agent
    化重写已经验证过的模块。
-   `agent/` 只负责状态管理、路由、动作选择和停止策略。
-   `tools/` 提供稳定的函数接口；若采用 MCP，则由 `mcp_server/`
    对外暴露。
-   `eval/` 同时评测答案质量与 Agent 过程质量。
-   `indexes/` 保存离线产物，查询阶段只读加载。

## 9. 快速开始（目标接口）

以下命令描述预期使用方式。实际执行前，需要根据原 HHS-RAG
代码整理依赖、配置字段和索引导出接口；在接口实现完成前，不应将其视为已经可直接运行的安装说明。

``` bash
# 1. 创建环境
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

# 2. 安装依赖
pip install -r requirements.txt

# 3. 构建或导入 HHS-RAG 离线索引
python scripts/build_index.py \
  --corpus data/corpus \
  --output indexes/hhsrag

# 4. 启动只读工具服务（若采用 MCP 部署）
python -m mcp_server.server \
  --read-only \
  --index indexes/hhsrag

# 5. 运行 Agent
python scripts/run_agent.py \
  --query "..." \
  --config config/default.yaml \
  --max-retries 2

# 6. 运行评测
python eval/run_eval.py \
  --config config/evaluation.yaml
```

Windows 环境下可使用 PowerShell
对应的续行符，或将命令写为单行。项目最终应以配置文件管理模型、索引路径、检索预算和阈值，避免将实验参数散落在代码中。

## 10. 配置建议

建议将模型参数、结构检索参数和 Agent 预算分开管理。

``` yaml
agent:
  max_retries: 2
  max_tool_calls: 8
  max_repairs: 1
  max_elapsed_seconds: 60
  max_evidence_items: 30
  no_progress_patience: 2

router:
  semantic_top_k: 5
  anchor_top_k: 5
  default_route: dual_path

retrieval:
  max_structural_hops: 3
  max_anchors_per_round: 5
  structural_top_k: 5

qsds:
  weights:
    C_mat: 0.30
    C_int: 0.30
    C_path: 0.25
    C_type: 0.15
  thresholds:
    # 需要在验证集上校准，不应直接视为最终阈值
    C_mat: null
    C_int: null
    C_path: null
    C_type: null
```

配置中的 `top_k` 和预算值是工程起点，不是论文已验证的最优 Agent
参数。QSDS 阈值必须通过验证集确定，并在测试集评估前冻结。

## 11. 分阶段实施计划

### Phase 1：原始 HHS-RAG 模块解耦

-   梳理并固定层级超图、HHGCL、RouteA、RouteB、QSDS 的现有输入输出。
-   将检索和评分模块封装为独立函数。
-   建立统一证据对象与来源定位规范。
-   编写工具单元测试，确认封装前后静态结果一致。

**验收标准：** 固定输入下，封装后的 Static HHS-RAG
能复现原流程的候选证据、QSDS 分项分数和最终选择。

### Phase 2：只读工具与 Evidence Ledger

-   实现五个核心工具及参数 Schema。
-   实现证据 ID、去重、来源追踪和会话隔离。
-   为工具调用增加日志、超时和缓存。
-   若采用 MCP，增加只读权限保护和服务端参数限制。

**验收标准：**
工具不能修改索引；相同输入可以复现相同检索结果；证据来源可追溯。

### Phase 3：Agent 状态机与 QSDS 反馈

-   实现 Query Understanding 和 Intent Router。
-   实现 QSDS 分项分数到缺口诊断的映射。
-   实现补充检索、换锚点、查询重写和停止策略。
-   增加重试上限、无进展熔断和拒答机制。

**验收标准：** 对预设的缺口场景，Agent 能触发预期动作并在预算内终止。

### Phase 4：答案生成与引用验证

-   将选定子图和证据 Ledger 传入生成器。
-   输出证据 ID 与答案声明之间的映射。
-   实现引用可追溯性和支持正确性检查。
-   实现一次修复及最终拒答。

**验收标准：**
不允许引用不存在的证据；引用校验失败时不会直接返回未经验证的答案。

### Phase 5：实验与消融

-   先在 HotpotQA、MuSiQue、2WikiMultiHopQA 上开展多跳实验。
-   再使用 PopQA 检验轻量查询路由效率。
-   比较 Static HHS-RAG、Router-only、Iterative Retrieval 和完整 Agent。
-   校准阈值、重试次数和预算，完成消融与轨迹分析。

**验收标准：**
同时报告答案质量、结构质量、过程效率和拒答表现，并公开关键配置与评测口径。

## 12. 已知风险与设计边界

1.  **QSDS 分数不天然等价于概率。**
    四个分项是结构评价量，不能未经校准就解释为"证据正确概率"。
2.  **充分性阈值依赖任务。**
    单跳事实、多跳桥接和长文档理解的证据需求不同，应验证统一阈值是否合理，必要时按任务类型分层校准。
3.  **缺口诊断不能只看总分。**
    必须结合缺失角色、断裂转移和具体路径，避免把所有低分情况都映射为同一种检索动作。
4.  **Agent 可能引入额外开销。** 路由、改写、评分和引用校验会增加延迟与
    Token 消耗，需报告质量---成本权衡。
5.  **迭代检索可能产生证据膨胀。**
    必须使用去重、证据上限、路径剪枝和无进展熔断。
6.  **路由错误可能漏掉结构证据。** 初始 Router 只能决定首轮策略，QSDS
    应保留将轻量查询升级为结构检索的能力。
7.  **引用检查不等于事实验证。**
    引用存在、来源正确和证据真正蕴含声明是不同层次，应分别评估。
8.  **动态更新不属于当前版本。** D-HHSRAG
    的增量更新、超边维护和动态一致性验证可在后续版本作为独立工具接入，不应与当前静态查询
    Agent 的贡献混在一起。

## 13. 与原论文的关系及预期贡献

Agentic HHS-RAG 以原论文为结构基础，保持以下内容不变：

-   层级超图 (H=(V,`\epsilon`{=tex}\_m,`\epsilon`{=tex}\_M))
    的组织方式；
-   微观事实超边与宏观主题超边的构建原则；
-   HHGCL 的双视图双曲对比学习与层级径向约束；
-   RouteA 的语义鲁棒召回能力；
-   RouteB 的锚点选择、有界结构展开、路径评分与 hub penalty；
-   QSDS 的四维结构评分定义及其可解释性。

新增研究内容集中在：

1.  **Query-adaptive
    Routing**：根据问题复杂度和证据状态动态选择检索分支。
2.  **QSDS-guided Iterative
    Retrieval**：利用结构评分缺口驱动下一轮检索，而不是盲目重复召回。
3.  **Evidence-state-based Agent
    Control**：通过证据账本和显式状态机实现可审计的工具调用。
4.  **Budget-aware Stopping and
    Abstention**：在结构证据充分、无进展或预算耗尽时做出可解释终止决策。
5.  **Process-level
    Evaluation**：从只评估最终答案，扩展到评估检索动作必要性、证据补全过程和工具使用效率。

最终需要回答的核心研究问题是：

> 在保留层级超图与双曲结构表示能力的前提下，能否利用 QSDS 的结构反馈，使
> Agent
> 按需执行语义检索与结构检索，在维持或提升多跳问答质量的同时，减少不必要的检索调用，并提高证据不足场景下的拒答可靠性？

这也是 Agentic HHS-RAG 相较于"普通 Agent + RAG 工具调用"的主要研究定位。

## 14. 当前版本开发优先级

建议按以下顺序推进，避免一开始就引入过多 Agent 框架和复杂组件：

1.  **先解耦，不重写：** 让原 RouteA、RouteB、QSDS 能够独立调用。
2.  **先做本地函数工具：** 先验证输入输出与状态机，再决定是否通过 MCP
    暴露。
3.  **先做确定性策略：** QSDS
    缺口到动作的映射先采用可解释规则，后续再研究学习式策略。
4.  **先做最小闭环：** Router → 检索 → QSDS → 补检索/生成/拒答。
5.  **先验证过程正确性：**
    用小规模人工构造案例测试桥接缺失、链路断裂、路径漂移和答案类型不匹配。
6.  **最后开展完整实验：**
    在固定测试集上评估准确率、PCS、AER、调用成本、延迟和拒答表现。

------------------------------------------------------------------------

**项目状态：设计阶段。** 本 README
描述目标架构、接口约定与实施路线；除非相应模块已经实现并通过测试，不应将示例命令、阈值或配置值视为当前仓库已具备的功能或已验证的实验结论。
