# HHS-RAG → Agentic HHS-RAG

将论文 *HHS-RAG: Hierarchical Hypergraph Retrieval-Augmented Generation with Hyperbolic Contrastive Learning and Subgraph-Level Decision* 的静态流水线改造为可控 Agentic RAG 系统。

## 1. 核心改造

原流程：Query → RouteA ∪ RouteB → QSDS 选最高分子图 → 生成。

改造后：保留层级超图、HHGCL 双曲表示与 QSDS 四维评分，将 RouteA / RouteB / QSDS 暴露为只读工具，由 Agent 状态机决定“走哪条路径、是否继续检索、何时停止或拒答”。QSDS 从最终排序器升级为**证据充分性判断器 + 缺口诊断器**。

## 2. 改造前后对照

| 维度 | 原 HHS-RAG | Agentic HHS-RAG |
|---|---|---|
| 检索触发 | 固定执行 RouteA + RouteB | Intent Router 判断轻量语义或完整结构检索 |
| 路径展开 | 固定 hop 后一次性返回 | 根据 QSDS 缺口诊断决定扩大 hop 或换锚点 |
| 证据决策 | QSDS 选最高分子图即生成 | 分项分数驱动充分 / 补充 / 重写 / 拒答 |
| 终止条件 | 流程走完 | 充分性判断 + 重试熔断 + 可解释拒答 |
| 工具边界 | 内部函数调用 | schema 校验的只读工具 + per-session evidence ledger |
| 评测 | 答案质量 + 结构指标 | 增加步骤效率、检索必要性、拒答正确率 |

## 3. 架构

```text
用户查询
   │
   ▼
Intent Router ──轻量单跳──▶ semantic_search ──▶ generate
   │
   └──多跳/桥接──▶ anchor_lookup (HHGCL 双曲索引)
                        │
                        ▼
              structural_expand (RouteB)
                        │
                        ▼
                  qsds_score
                        │
                 ┌──────┴──────┐
                 ▼             ▼
          sufficiency_judge   evidence_gaps
                 │             │
        ┌────────┼─────────────┤
        ▼        ▼             ▼
     generate  re-expand    rewrite/abstain
                 │             │
                 └── retry < limit ──┘
                        │
                        ▼
                 degrade / 拒答
  4. 工具集
  工具	                  作用	         对应论文机制	             关键约束
  semantic_search	RouteA 语义召回	       语义检索分支	            top_k 上限，返回片段与分数
  anchor_lookup	         双曲空间锚点检索  HHGCL 表示 + 锚点评分	    返回双曲距离与类型相容分
  structural_expand	     有界结构路径展开  RouteB 的 a→e^m→e^M→c	  hop 上限、度惩罚、路径分阈值
  qsds_score	           四维子图评分	   C_mat / C_int / C_path / C_type	返回分项分 + 缺口诊断
  check_citations	引用校验	证据可追溯性	检查引用是否落在被引证据中
  5. 充分性判断规则
  C_int ≥ θ_int 且 C_path ≥ θ_path 且 C_type ≥ θ_type → 充分，进入生成。
  C_mat ≥ θ_mat 但 C_int < θ_int → 链未闭合，触发 structural_expand。
  C_mat < θ_mat → 关键角色缺失，触发查询重写或回到 semantic_search。
  retry_count ≥ limit → 降级 / 拒答，输出缺口说明。
  6. 评测指标
原有指标：Answer F1、PCS、AER、QSDS 各分项。

新增 Agent 指标：

步骤效率：平均检索步数、Token 消耗、端到端延迟。

逐步检索准确率：每步检索是否命中该步所需证据。

检索必要性准确率：轻量查询是否正确跳过完整结构检索。

拒答正确率：证据不足时正确拒答比例。

工具调用正确率：参数合法性、必要性与冗余调用。

7. 与论文的关系
不修改 HHGCL 表示学习目标、层级超图构建和 QSDS 定义；变化仅发生在查询阶段控制流。论文静态实验作为结构能力上界参照，Agentic 改造的增量通过步骤效率与过程指标度量。
8. 快速开始
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/build_index.py --corpus data/corpus --output indexes/hhsrag
python -m mcp_server --read-only --index indexes/hhsrag
python -m agent.graph --query "..." --max_retries 2
9. 目录结构
agent/
  graph.py
  nodes/
  tools/
  schemas.py
index/
eval/
  metrics.py
  run_eval.py
mcp_server/
data/
10. 已知边界
QSDS 分项分到“缺口诊断”的映射需在真实数据上校准。

充分性阈值与重试上限需通过验证集上的步骤效率—F1 曲线选取。

当前改造覆盖查询阶段控制流；D-HHSRAG 的动态更新可作为后续工具接入。
