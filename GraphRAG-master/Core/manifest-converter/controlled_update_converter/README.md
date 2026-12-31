# 三类受控知识更新自动转换器

Python 3.10+，仅标准库。复用用户已有构造器的加载、规范化、来源匹配逻辑。原证据到达转换器保存在 source_adapter.py，未修改其功能。

## 定义

- 属性更新：多跳链末端关系的对象改变，其余关系不变。
- 桥接替换：多跳链中间关系对象改变，连同必要下游证据形成新链，最终答案改变。
- 主题扩展：原始问题的全部标注支持文档及同标题/同正文等价文档从初始库暂扣，更新时加入，事实和答案不改。它是操作性知识覆盖扩展，不能证明真正新增语义主题，也不能保证不存在替代证据。

前两类为基于原始数据构造的反事实知识快照，不代表真实世界事实变化。历史出生地、亲属等不可变事实也只能按反事实快照解释。comparison、yes/no、无法恢复明确链的问题会拒绝；不会强行凑够配额。

## 输入

分别提供原始 question 与 corpus 文件，支持 JSON/JSONL。用户的“数据集样例.txt”混有标题与多段格式说明，仅用于设计，不能作为直接输入。

HotpotQA：question/supporting_facts；corpus title/context。支持句下标保留，但自动构造以原文精确引用为锚点。
MuSiQue：question/question_decomposition；独立语料必须保留 corresponding_question_md5 和 idx。脚本用原始 question UTF-8 的 MD5 关联段落，不能仅按全局 idx 对齐；哈希不匹配会拒绝，需要使用原转换器的证据恢复流程或提供 questions 中的 paragraphs。
2Wiki：优先使用 support_doc_ids、context；模型同时收到 evidences 三元组。缺失或歧义文档不自动猜测。

## 操作

打开 run_with_config.py，修改顶部 dataset_dir、dataset_name、CONFIG 中的数据路径与模型设置。无需配置命令行参数，也无需 config.json。

在 IDE 运行配置中设置 UPDATE_API_KEY 环境变量。依次修改 CONFIG['mode']：

1. prepare：直接点击运行，生成 prepared.json。
2. generate：直接点击运行，生成并核验候选，支持断点续跑。
3. export：检查 candidates.json 中的候选后直接点击运行，生成 experiment 目录。

checker_model=None 表示另一次调用同一模型，不代表人工核验。接口需支持 /chat/completions 与 JSON response_format。

generate 自动逐条保存 candidates.json，成功候选断点续跑，失败项下次重试。会将源问题、答案和支持段落发给配置的模型服务，仅用于构造标注，不传给待评测问答引擎。密钥不写入配置文件或输出文件。每个类型最多处理 max_candidates 个源问题；按可用样例量增加上限。

核验候选的 source quotes、链、关系、答案和修改范围后，将对应 human_approved 改为 true，然后将 CONFIG['mode'] 改为 export 并点击运行。

流程调试可将 allow_auto_verified 改为 true，导出会明确标记 automatic_verified。不得将其写成人工核验数据。默认三类各10题、30个固定旧问题；先用 per_type=1 检查完整流程。

## 导出

manifest.json：初始文档、更新文档、固定旧题、事实修改题更新前标注、三类更新后标注、配额和核验状态。
corpus.json：文档ID到原文映射，供统一支持段落 Recall 评分。
audit.json：生成/核验模型、引用、新旧链、修改记录及审核结果，仅供离线分析。

可设置 initial_docs 固定初始篇数，0表示使用全部剩余语料。必需支持超过预算、语料不足、配额不足都会报错，不静默改变实验规模。文档按来源匹配生成规范ID，原ID映射由适配器处理。

## 接入评测器

这是新的 schema controlled_update.v1，不能无修改直接交给旧评测器：
1. 每个方法/重复使用干净初始索引，加载 initial_docs。
2. 评测 old_questions 和 changed_questions_before；后者使用旧答案。
3. 插入 update_docs；所有方法接收同样文本，明确局部关系替换范围。
4. 评测 old_questions 和 updated_questions；后者使用新答案。
5. 按 update_type 分组报告 EM/F1/Recall，再计算三类宏平均；旧题单独统计变化量。
主题扩展不做更新前 noanswer 评分。标准答案、金支持链、审核标签、audit.json 不进入问答引擎。

## 边界与质量检查

结构检查包括：源引用精确匹配、链连续、答案对应端点、属性仅末端修改、桥接非末端替换、来源映射、同题去重、支持等价组隔离、案例实体交集排除、旧题实体字符串筛查、导出后支持文档存在、三类精确配额。

字符串筛查不是语义无干扰证明，别名和隐式依赖可能漏检；自动核验也不证明事实真实性。正式实验需检查旁路证据、修改范围、旧题不受影响以及自然表达。桥接句是否包含最终答案由模型核验而非完备算法保证。导出将每条改变的关系变为一个独立更新文档，不把旧段落中的全部事实一起失效。

本版不包括 GUI、完整模型实验或五次重复调度；提供配置启动器和可接入的 manifest。未调用真实API进行生成验证，因为未配置模型与凭据。

## 离线检查

```bash
python -m unittest discover -v
```

测试覆盖完整 prepare/export、三类配额、新旧支持隔离、错误源引用拒绝、配额不足拒绝。模型生成质量仍需实际运行核查。
