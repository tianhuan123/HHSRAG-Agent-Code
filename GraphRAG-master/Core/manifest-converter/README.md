# 自动LLM语义核验入口

新增llm_evidence_verifier.py；run_with_config.py支持mode=llm_verify。
保持此前指定的dataset_dir路径形式，仅修改dataset_name切换数据目录。
默认配置针对已完成prepare的第三份数据，读取现有evidence_review.json。

## 不用命令行的使用步骤

1. 替换完整包内代码，保留你本地数据，不删除已有dynamic_output。
2. run_with_config.py顶部设置dataset_name='2WikiMultiHopQA'，核对dataset_dir及三条路径。
3. mode='llm_verify'，填写llm.base_url和llm.model。
   base_url包含/v1等API前缀、不包含/chat/completions；模块会添加后者。
   服务必须兼容messages输入及choices[0].message.content字符串输出。
4. 在PyCharm Run/Edit Configurations的Environment variables中设置LLM_API_KEY=你的密钥；
   VS Code通过其运行环境配置设置同名变量。不需要终端命令。
   密钥只从环境变量读取，不会写入配置快照和核验日志。
5. 点击运行。每次最多核验max_questions条pending，默认100，可先设30测试。
6. 默认auto_convert_after_llm=True，核验结束后自动从原标注/人工/LLM通过的问题中生成manifest。
   若合格数不足或证据无法划分，manifest转换会提示失败，已完成的LLM结果仍已保存。
7. 再次运行llm_verify继续处理剩余pending，已有同模型/同策略有效结果不重复调用。

## 新参数

- use_llm_verified=True：convert阶段使用evidence_llm_review.json；False使用原evidence_review.json。
- auto_convert_after_llm=True：核验结束自动转换；False只保存核验结果。
- llm.enabled=True：允许API调用。
- llm.model：提议模型；checker_model=None时独立调用同模型复核，也可指定另一兼容模型。
- api_key_env：读取密钥的环境变量名称。
- max_questions：单次处理pending问题上限。每题正常最多2次API调用，重试会增加次数和成本。
- candidate_limit：每题发送多少份候选，默认8。
- document_char_limit：每份原文的字符预算，默认12000；超长文档采用首尾窗口，可能遗漏中间证据。
- confidence_threshold：模型自报评分阈值，默认0.9；不是校准概率，不代表90%准确率。
- review_seed：pending处理次序随机种子。
- json_mode=False：兼容多数服务；服务支持JSON输出模式时可设True。
- timeout_sec/retries：API超时与临时错误重试次数；401等非临时错误不循环重试。

核验过程中，问题、gold答案和候选原文会发送至你配置的模型服务。
服务端温度/Token字段若不兼容，请按提供方协议调整ChatClient.call；本版未对真实服务联调。

## 核验规则与输出

提议模型需要逐文档给出实际原文引用、不同推理作用、完整答案支持及多文档必要性。
复核模型再次检查答案、链路、题目中的来源/时间限制，拒绝多篇文章仅重复同一答案。
支持桥接、比较或确需多来源的交集问题；两篇相关文章并不自动算多跳证据。
程序再核对所选ID、引用出处和覆盖范围，捏造引用不能通过。

- evidence_llm_review.json：独立保存的自动核验结果，不覆盖原始清单。
- llm_verification_log.jsonl：逐题模型响应、复核结果和API usage（如服务返回）。
- llm_verification_summary.json：通过/拒绝/pending数量、模型及规则指纹。
- questions_verified.json、manifest.json：使用明确允许的LLM映射生成。

自动通过使用status=llm_approved、provenance=llm_generated_evidence，区别于人工approved及original_annotation。
拒绝为llm_rejected；API/解析错误仍为pending，可再次运行。
原标注和人工核验记录保留。prepare重跑会受到覆盖保护，不要为了续跑LLM重新prepare。
34组测试通过（包含4组mock模型测试）。真实模型请求、成本及核验质量尚未验证。

这些是LLM生成的自动标注，不能描述为数据集官方gold。
正式论文应记录模型/提示词、筛选数量、自动标注来源及人工抽查误差；不同方法共享同一份标注。
不能将此核验模型的自报置信度当作论文中的问答LLM正确率。

---

# 最新重复问题处理

prepare不会再因为单组重复问题冲突停止整个数据集。
先解析实际支持文档：问题、答案及支持文档一致时合并，即使分解问题措辞或干扰段落不同。
实际证据或答案不一致时，排除该问题整组记录，不随意保留第一条，不拼接不同链路。
run_with_config.py输出duplicate_report.json，记录合并数、排除问题组数、排除记录数及相关原ID/答案/证据。
不同有效链路也可能被本策略排除，这是保守筛选；正式实验需报告排除数量，必要时人工恢复。
30组测试通过。先前文档提到“遇到证据冲突停止”只适用于直接调用assign_ids的严格接口；prepare现采用整组排除。

---

# 本次修复：重复问题与MuSiQue拆分格式

同一规范化问题、同答案、同证据的重复记录自动合并；不同答案/证据仍提示冲突。
evidence_catalog.json中deduplication记录合并数量和来源，musique_association记录段落关联情况。
MuSiQue先按UTF-8问题文本MD5匹配corresponding_question_md5，再将段落组还原为paragraphs，按idx定位支持证据。
不使用全局corpus id代替paragraph_support_idx。原answerable=false的记录会排除并统计。
27组测试通过，包括打乱的MuSiQue拆分段落、重复合并、答案冲突与JSON/JSONL读取。

修改dataset=MuSiQue、corpus/question/output路径，保持mode=prepare后直接运行run_with_config.py。
若已有准备文件，请使用新output_dir，避免覆盖核验结果。
若MuSiQue关联失败，请查看evidence_catalog.json中的musique_association和recovery_errors；
可能是本地MD5规则不同、缺少idx或支持段落不完整，不能按行号强行匹配。

---

# 推荐入口：直接在代码中配置并运行

运行 `run_with_config.py`，不使用命令行或窗口。
在文件顶部CONFIG中填写dataset、corpus_path、questions_path、output_dir和样本数，然后在IDE点击运行。
第一次mode=prepare：恢复原证据/检索候选；全部证据来自原标注时自动生成manifest。
有待核验记录时停止并保存evidence_review.json；核验后将mode改为convert，再运行同一文件。
默认防止prepare覆盖已有核验文件；重新准备请使用新的output_dir。
保留本入口、build_dynamic_manifest.py和evidence_tools.py在同一目录。无需运行start_tool.py。
MuSiQue拆分MD5样式现已支持：以问题文本的UTF-8 MD5关联段落组，再按组内idx匹配证据。

---

# 无需命令行的入口

运行同目录下的 `start_tool.py`：可以在PyCharm/VS Code点击运行；Windows若已关联Python，可直接双击。
若双击无反应，请在IDE中运行此文件以查看错误。需要带tkinter的Python 3.9及以上安装。
保留start_tool.py、build_dynamic_manifest.py、evidence_tools.py在同一个目录。

窗口使用步骤：
1. 选择数据集标签、Corpus文件、Question文件和输出父目录。已有原证据映射时，可选填该文件。
2. 设定旧问题数、更新问题数和随机种子，建议先各10个。
3. 点击“开始自动处理”。工具自动创建独立输出目录，恢复原证据并生成候选。
4. 若证据全部来自原标注，会直接生成manifest；若存在待核验记录，则暂停。
5. 点击“打开本次输出目录”，按下面说明编辑evidence_review.json。原文见evidence_catalog.json。
6. 保存核验文件后点击“核验完成，继续转换”。未核验记录不进入正式样本。
7. 最终manifest.json、conversion_report.json和完整中间记录位于本次输出目录。

这是一键调用的数据准备窗口，尚未自动启动HHS-RAG完整实验或LLM核验。
MuSiQue原生paragraphs与corresponding_question_md5拆分格式均已支持。
候选检索仍需实际核验；操作窗口不会替你把候选证据批准为正式标注。

---

# 新增：无证据问答格式的三步处理

本更新保留原转换流程，新增 `evidence_tools.py`，用于question仅含question/answer/label的第三种格式。
17组测试通过：原转换8组，稳定ID、原证据恢复、候选隔离、核验合并等9组。
没有完整数据文件，当前交付的是处理工具，不是已完成核验的真实证据集。

## 第一步与第二步：稳定ID + 原证据恢复 / 候选检索

```bash
python evidence_tools.py prepare --questions Question_standard.json --corpus Corpus_standard.json --dataset 2WikiMultiHopQA --out evidence_work --top-k 20
```

输出：
- `questions_with_ids.json`：根据NFKC规范化、空白归一后的问题文本计算完整SHA256 ID；保留原ID为original_id。
- `evidence_review.json`：原证据映射，或待核验的BM25候选清单。
- `evidence_catalog.json`：全文目录、稳定文档ID、corpus指纹及原证据恢复失败原因。

顺序变化不会改变ID。改变问题文本会改变ID；同一规范化问题重复时停止，避免不同样本静默合并。
本版使用问题文本检索，不用gold答案扩展检索，不把“答案字符串出现”当成证据。
BM25候选是词汇检索结果，不保证包含完整链路；漏检时需另行检索或人工补充。
候选只在candidates字段中；support_doc_ids初始为空，status=pending。

若有原始支持文档映射：

```bash
python evidence_tools.py prepare --questions Question_standard.json --corpus Corpus_standard.json --dataset 2WikiMultiHopQA --original-evidence original_evidence.json --out evidence_work
```

original_evidence.json为数组，每项使用question原文，或question_id（哈希ID/原问题ID）：

```json
[{"question":"原问题文本","support_doc_ids":[125,806]}]
```

原question中的support_doc_ids、supporting_facts等字段也会优先恢复。
这里的original_evidence必须来自已有的原标注，不能把未经核验的检索结果放进去冒充原标注。
能唯一定位且至少两份支持文档时，标记original_annotation，可直接合并；无法恢复时输出pending候选。
prepare已增加MuSiQue问题MD5关联段落组适配，顺序打乱不影响关联。

## 第二步后半：核验原文和多跳链路

编辑 `evidence_review.json` 中需要核验的记录：
- 将status改为approved。
- support_doc_ids填实际核验选中的文档ID，优先用catalog/candidates中的稳定doc-… ID。
- reviewer记录核验者。
- supports_answer=true：所选原文共同支持gold答案。
- multi_hop_verified=true：确实需要跨文档链路，而非某篇文档已单独直接给出全部答案。
- evidence_reason写清链路，例如“人物→就读学院→学院所在城市”。
- evidence_steps给每份选中文档填写doc_id、quote（正文中的实际引用片段）、role（该文档承担的推理环节）。

结构示例（其中ID和quote必须替换成真实原文内容）：

```json
{
  "status":"approved",
  "support_doc_ids":["doc-原文档ID1","doc-原文档ID2"],
  "reviewer":"核验者",
  "supports_answer":true,
  "multi_hop_verified":true,
  "evidence_reason":"人物就读学院；学院位于目标城市",
  "evidence_steps":[
    {"doc_id":"doc-原文档ID1","quote":"人物就读该学院的原文句子","role":"人物到学院"},
    {"doc_id":"doc-原文档ID2","quote":"学院所在城市的原文句子","role":"学院到城市"}
  ]
}
```

保留同条记录原有question_id、question、answers、corpus_sha256、answers_sha256字段。
代码检查引用是否来自所选原文、是否覆盖所有支持文档，以及核验字段是否完整；
代码不能仅凭这些字段自动证明语义正确，最终语义核验仍由核验者承担。
不能把所有pending批量改成approved后直接填实验表。

## 第三步：合并后生成manifest

先导出已核验问题：

```bash
python evidence_tools.py merge --questions evidence_work/questions_with_ids.json --corpus Corpus_standard.json --mapping evidence_work/evidence_review.json --out evidence_work/questions_verified.json
python build_dynamic_manifest.py --dataset 2wikimultihopqa --questions evidence_work/questions_verified.json --corpus Corpus_standard.json --out manifests/third_dataset --old-count 100 --new-count 100
```

也可由转换器直接读取映射，省去中间手动合并：

```bash
python build_dynamic_manifest.py --dataset 2wikimultihopqa --questions evidence_work/questions_with_ids.json --corpus Corpus_standard.json --evidence-map evidence_work/evidence_review.json --out manifests/third_dataset --old-count 100 --new-count 100
```

pending/rejected记录不进入正式manifest。merge默认允许部分问题已核验，输出audit；
加 `--require-all` 可要求所有问题都有合格证据。
答案、别名或corpus变化后，旧映射指纹不匹配会停止；需要重新准备/核验。
重复映射、未知问题、无效文档、缺引用或缺链路确认均会停止，避免静默产生错误标注。

第三种数据究竟属于哪个数据集，仍以你的源数据为准；--dataset只是输出标签，不会认证数据来源。
正式实验应保持核验规则一致，并报告核验前后的样本数量及筛选原因。

---

# 原始多跳数据集 → 动态manifest自动转换

本工具读取真实原数据，不调用LLM，不生成或改写事实和标准答案。
支持HotpotQA、MuSiQue、2WikiMultiHopQA的原始标注格式，以及带支持文档ID的标准corpus/question文件。
生成的manifest可以交给之前的 `run_chapter4_paper.py`。

## 评测范围

本版是 **evidence_arrival：真实证据分批到达**，属于基于原始数据的受控动态扩展。
它不是三个数据集自带的官方动态测试集，也不使用真实时间戳。

自动流程：
1. 读取文档和原始问答、支持证据，给文档生成稳定ID并去重。
2. 按固定随机种子选取旧问题，保留它们的全部标注支持文档。
3. 对更新问题留出至少一份标注支持文档，等到更新阶段再插入。
4. 从初始语料中排除留出的文档及其同正文/同标题变体，减少明显泄漏。
5. 保留原问题、标准答案、别名和原证据标注，不给语料添加答案提示。
6. 输出转换报告及最终manifest。

旧问题和更新问题分属两个集合；默认holdout=one保留部分多跳链路，更新时补齐缺失证据。
缺失标注证据不等于模型一定无法作答：其它文档可能含替代证据，模型也可能已有参数知识。
本工具保证的是标注证据的划分，不保证语义层面的完全不可回答或完全无干扰。

答案在此协议中不改变；不能将结果描述为“识别并替换过时答案”的实验。
事实修订、桥接替换、时序冲突需另行准备经过核验的更新文档和当前答案。
这类样本不建议靠字符串替换答案直接自动生成。

## 使用方法

只需Python 3.9及以上，无第三方依赖。原始QA文件含完整context/paragraphs时，无需另外给corpus。

```bash
python build_dynamic_manifest.py --dataset hotpotqa --questions hotpot_dev_distractor_v1.json --out manifests/hotpotqa --old-count 100 --new-count 100 --seed 42
python build_dynamic_manifest.py --dataset musique --questions musique_ans_v1.0_dev.jsonl --out manifests/musique --old-count 100 --new-count 100 --seed 42
python build_dynamic_manifest.py --dataset 2wikimultihopqa --questions dev.json --out manifests/2wiki --old-count 100 --new-count 100 --seed 42
```

推荐有答案和证据标注的验证集。无答案/证据的测试集会被拒绝，不会编造gold。
MuSiQue-Full中answerable=false的样本跳过；建议使用MuSiQue-Ans。

已有标准化文件：

```bash
python build_dynamic_manifest.py --dataset hotpotqa --corpus Corpus_standard.json --questions Question_standard.json --out manifests/hotpotqa --old-count 100 --new-count 100 --strict-counts
```

提供corpus时它是权威索引语料；不会悄悄将QA context里缺少的文档补入corpus。
若只给QA，会把QA里的所有context合并为语料，此时是样本上下文汇总语料，不是全维基百科检索规模。
三个方法比较要使用完全相同的输出，不要为每个模型重新随机划分。
默认将读入的全部corpus纳入初始/更新划分，不只使用所选问题的支持文档。

参数：
- `--old-count` / `--new-count`：目标旧问题/更新问题数，默认各100。
- `--seed`：随机种子，默认42。
- `--holdout one`：每个更新问题选择一份可留出的支持文档，默认。
- `--holdout all`：留出更新问题全部支持文档，更偏向整体新增知识。
- `--min-support 2`：至少两份支持文档，默认；普通单文档问题可显式设1。
- `--strict-counts`：达不到目标数量时停止，否则生成实际数量并给出警告。

大量问题共享支持文档时，可能无法同时形成足够旧问题和更新问题；降低数量或调整随机种子。
种子、划分方式、样本数需在实验中固定，不要按模型结果挑选。

## 支持的数据字段

原始HotpotQA / 2Wiki：
- question、answer、_id/id。
- context：`[[title, [sentence, ...]], ...]`。
- supporting_facts：`[[title, sentence_index], ...]`。
- 也支持Hugging Face风格的context及supporting_facts列式字典。

MuSiQue：
- question、answer、answer_aliases、answerable、id。
- paragraphs：idx、title、paragraph_text、is_supporting。
- question_decomposition：paragraph_support_idx。

标准化corpus：JSON数组/JSONL；每条含可选id/doc_id、title，及content/text/context/paragraph_text/sentences。
也接受文档字符串列表或id→文档映射，但无标题/无ID时支持证据可能无法匹配。

标准化question示例：

```json
{"id":"q1","question":"真实原问题","answers":["标准答案","合法别名"],"support_doc_ids":["原corpus文档ID1","原corpus文档ID2"]}
```

没有support_doc_ids时，也可使用原始context+supporting_facts进行精确正文匹配。
只剩question+answer、没有支持证据，无法可靠自动构造本协议，需要回到原始标注文件恢复证据。
不支持把relation三元组evidences直接猜成对应段落。
遇到同ID对应多个文档、同标题对应多段不同正文，不能唯一定位时会拒绝，不随意取第一段。

## 输出

- `manifest.json`：含initial_docs、update_docs、old_questions、updated_questions；直接接入之前评测包。
- `document_catalog.json`：稳定文档ID、原标题、正文、实际索引文本，便于核查与检索结果对齐。
- `conversion_report.json`：数量、未达标情况、跳过样本及原因。

问题保留support_doc_ids、supporting_sentences和MuSiQue分解信息。
它们是评测标注，不是传给模型的额外输入。
Recall@5/10还需将检索返回的chunk ID映射至本catalog中的文档ID；本转换器不自动实现各模型的映射。

兼容旧评测入口的两个布尔字段：
- fresh_engine_confirmed=true：运行时必须使用fresh factory或确实隔离的工作目录；转换器本身不检查索引目录。
- old_questions_unaffected=true：仅表示旧问题的标注证据未被移走、答案未改变；不是人工语义核验结论。
  protocol另有semantic_noninterference_manually_verified=false明确记录这一点。

## 接入评测

在完整工程中：

```bash
python run_chapter4_paper.py --factory chapter4_factory:create --manifest manifests/hotpotqa/manifest.json --method D-HHSRAG --out Results/paper/hotpotqa
```

另两个数据集使用各自manifest。
Token成本仍需按评测包说明接入真实LLM usage；转换器不负责计量。

## 验证与限制

运行 `python test_converter.py`。8组测试覆盖原始三种格式、标准语料ID、重复正文泄漏隔离、缺失标注拒绝、权威corpus缺失文档、可复现性及数量检查。
测试使用格式模拟样本，不是正式真实数据集的转换结果。
当前会把数据读入内存，适合QA上下文汇总语料和中等规模corpus，不适合直接加载完整维基百科。
没有附上你的真实三数据集manifest，因为此次提供的附件是方法源码与论文，没有原始corpus/question文件。

官方格式参考：
- https://github.com/hotpotqa/hotpot
- https://github.com/StonyBrookNLP/musique
- https://github.com/Alab-NII/2wikimultihop


## 新版候选检索与语义核验

替换 `evidence_tools.py`、`llm_evidence_verifier.py`、`run_with_config.py`，并将新增的 `evidence_retrieval.py` 放在同一目录。
保留已有 dynamic_output 文件，不必重新 prepare。继续设置 mode='llm_verify' 并在IDE运行。
请将自己的 base_url、model 和 api_key_env 设置复制到新版配置；api_key_env 是环境变量名称，不是密钥本身。
路径仍使用 dataset_dir + rf'\{dataset_name}\Corpus.json' 等形式，只需替换 dataset_name。

新版会针对问题重新检索完整语料：全问题、问题分句、双引号短语，以及问题中指定来源的候选分散检索。来源文本提及仅用于候选召回，不作为已核实的出版来源；日期仍由核验模型依据正文归属检查。
长文提供问题相关正文窗口，同时保留首尾段落；所有引用还必须存在于原始全文。
默认 candidate_limit=16、document_char_limit=8000、total_document_char_limit=96000、retrieval_pool_size=60、source_candidate_limit=4。
总字符预算只约束候选正文，不含标题、问题和提示词，也不是精确Token预算；较大的候选集会增加API成本。

否定答案需明确反证或可证明穷尽的比较。找不到某来源、缺少关键词或未检索到相关段落不能证明答案为no。
若单篇文章已足以回答或反驳，则仍不满足多文档必要性，不会强行补出多跳链。
拒绝时控制台、evidence_llm_review.json 和 llm_verification_log.jsonl 会保留模型原始理由及各检查值；检索诊断包含候选ID、来源/日期提示和截断文档ID。
核验策略变动后旧LLM结论会重新审核，包括旧的拒绝记录；同一策略下重复运行继续处理剩余pending，不重复调用已完成项。原始/人工标注不受影响。

建议先将 max_questions=3，确认日志中的理由合理，再恢复为30或更大。本工具的本地测试使用模拟API，未承诺真实模型的通过率；真实语料缺少支持证据时仍会拒绝。


## 截断重试与断点续跑修正

默认DeepSeek配置仍为用户指定的deepseek-flash、8候选、每篇12000字符、8192初始输出预算、180秒超时、JSON模式。
新增 max_output_tokens_cap=32768。finish_reason=length时在retries总重试限额内提高预算重试；完整但无效的JSON不会因此自动重试。
每次已付费响应和usage均保留于日志attempts。增加预算可能增加Token费用；若实际是上下文超限，应降低候选正文预算。
max_output_tokens不再绑定证据判定缓存；旧版本summary.policy与新策略除该字段外相同，才迁移旧缓存。保留llm_verification_summary.json及evidence_llm_review.json。
修改模型、提示词、检索配置或阈值仍会重新核验。默认auto_convert_after_llm=False，继续核验后再手动选择convert。
保存遇到PermissionError会短暂重试，持续失败保留最新.json.tmp并提示路径；不会绕过权限或直接覆盖原文件。解决占用后可备份正式文件，将完整有效的.tmp替换为正式文件，再运行。
此次42项测试使用模拟API，本工具未调用用户的真实API。
