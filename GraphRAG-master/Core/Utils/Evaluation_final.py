import re
import string
from collections import Counter

import mauve
import nltk
import numpy as np
import pandas as pd
from nltk import sent_tokenize
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer, scoring

from Core.Provider.LLMProviderRegister import create_llm_instance
from Option.Config2 import default_config

#
nltk_path = r"D:\Program Files (x86)\ntlk_cache"
# nltk_path = "/root/autodl-tmp/nltk_data"
# 将 nltk_path 添加到 nltk.data.path 中
nltk.data.path.append(nltk_path)

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    print("Downloading punkt")
    nltk.download("punkt", download_dir=nltk_path)
    nltk.download("wordnet", download_dir=nltk_path)


def bleu_1(p, g):
    """
    计算 BLEU-1 分数。
    :param p: 预测文本
    :param g: 参考文本（列表形式）
    :return: BLEU-1 分数
    """
    return sentence_bleu(g, p, weights=(1, 0, 0, 0))


def bleu_4(p, g):
    """
    计算 BLEU-4 分数。
    :param p: 预测文本
    :param g: 参考文本（列表形式）
    :return: BLEU-4 分数
    """
    return sentence_bleu(g, p, weights=(0, 0, 0, 1))


def bleu_4_modify(p, g):
    """
    计算修改后的 BLEU-4 分数（权重均匀分布）。
    :param p: 预测文本
    :param g: 参考文本（列表形式）
    :return: 修改后的 BLEU-4 分数
    """
    return sentence_bleu(g, p, weights=(0.25, 0.25, 0.25, 0.25))


def bleu_1_smooth(p, g):
    """
    计算平滑后的 BLEU-1 分数。
    :param p: 预测文本
    :param g: 参考文本（列表形式）
    :return: 平滑后的 BLEU-1 分数
    """
    return sentence_bleu(
        g, p, weights=(1, 0, 0, 0), smoothing_function=SmoothingFunction().method1
    )


def bleu_4_smooth(p, g):
    """
    计算平滑后的 BLEU-4 分数。
    :param p: 预测文本
    :param g: 参考文本（列表形式）
    :return: 平滑后的 BLEU-4 分数
    """
    return sentence_bleu(
        g, p, weights=(0, 0, 0, 1), smoothing_function=SmoothingFunction().method1
    )


def bleu_4_modify_smooth(p, g):
    """
    计算修改且平滑后的 BLEU-4 分数。
    :param p: 预测文本
    :param g: 参考文本（列表形式）
    :return: 修改且平滑后的 BLEU-4 分数
    """
    return sentence_bleu(
        g,
        p,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=SmoothingFunction().method1,
    )


def meteor(p, g):
    """
    计算 METEOR 分数。
    :param p: 预测文本
    :param g: 参考文本（列表形式，每个元素为分词后的文本）
    :return: METEOR 分数
    """
    return meteor_score([x.split() for x in g], p.split())


# 创建 RougeScorer 实例，设置 ROUGE-L 指标
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


# 计算 ROUGE-L 分数
def rouge_l(p, g):
    """
    计算 ROUGE-L 分数。
    :param p: 预测文本
    :param g: 参考文本（如果是列表，取第一个元素）
    :return: ROUGE-L 分数（字典形式，包含 fmeasure、precision、recall）
    """
    if isinstance(g, list):
        g = g[0]

    return scorer.score(g, p)  # g: ground truth, p: prediction


def metric_max_over_ground_truths(metric_fn, prediction, ground_truths, tokenize=False):
    """
    计算预测文本相对于多个参考文本的指标最大值。
    :param metric_fn: 指标计算函数，如 bleu_1、rouge_l 等
    :param prediction: 预测文本
    :param ground_truths: 参考文本列表
    :param tokenize: 是否对文本进行分词，默认为 False
    :return: 指标的最大值（对于 ROUGE-L 指标，返回包含 f1、precision、recall 的字典；对于其他指标，返回数值）
    """
    score=0
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        if tokenize:
            score = metric_fn(word_tokenize(prediction), [word_tokenize(ground_truth)])
        else:
            score = metric_fn(prediction, [ground_truth])
        scores_for_ground_truths.append(score)

    if isinstance(score, dict) and "rougeL" in score:
        rouge_l_score = {"rouge_l f1": 0, "rouge_l precision": 0, "rouge_l recall": 0}
        rouge_l_score["rouge_l f1"] = max(
            [score["rougeL"].fmeasure for score in scores_for_ground_truths]
        )
        rouge_l_score["rouge_l precision"] = max(
            [score["rougeL"].precision for score in scores_for_ground_truths]
        )
        rouge_l_score["rouge_l recall"] = max(
            [score["rougeL"].recall for score in scores_for_ground_truths]
        )

        return rouge_l_score
    else:
        return round(max(scores_for_ground_truths), 2)


def get_metric_score(prediction, ground_truths):
    """
    计算多种指标的分数，包括 BLEU、METEOR、ROUGE-L 等。
    :param prediction: 预测文本
    :param ground_truths: 参考文本列表
    :return: 包含各种指标分数的字典
    """
    bleu_1_score = metric_max_over_ground_truths(
        bleu_1, prediction, ground_truths, tokenize=True
    )
    bleu_4_score = metric_max_over_ground_truths(
        bleu_4, prediction, ground_truths, tokenize=True
    )
    modify_bleu_4_score = metric_max_over_ground_truths(
        bleu_4_modify, prediction, ground_truths, tokenize=True
    )
    bleu_1_smooth_score = metric_max_over_ground_truths(
        bleu_1_smooth, prediction, ground_truths, tokenize=True
    )
    bleu_4_smooth_score = metric_max_over_ground_truths(
        bleu_4_smooth, prediction, ground_truths, tokenize=True
    )
    modify_bleu_4_smooth_score = metric_max_over_ground_truths(
        bleu_4_modify_smooth, prediction, ground_truths, tokenize=True
    )
    meteor_score = metric_max_over_ground_truths(
        meteor, prediction, ground_truths, tokenize=False
    )
    rouge_l_score = metric_max_over_ground_truths(
        rouge_l, prediction, ground_truths, tokenize=False
    )

    return {
        "bleu_1": bleu_1_score,
        "bleu_4": bleu_4_score,
        "modify_bleu_4": modify_bleu_4_score,
        "bleu_1_smooth": bleu_1_smooth_score,
        "bleu_4_smooth": bleu_4_smooth_score,
        "modify_bleu_4_smooth": modify_bleu_4_smooth_score,
        "meteor": meteor_score,
        "rouge_l f1": rouge_l_score["rouge_l f1"],
        "rouge_l precision": rouge_l_score["rouge_l precision"],
        "rouge_l recall": rouge_l_score["rouge_l recall"],
    }


class Evaluator:
    def __init__(self, eval_path: str, dataset_name: str):
        """
        初始化 Evaluator 类的实例。
        :param eval_path: 评估数据文件路径
        :param dataset_name: 数据集名称
        """
        self.occupation_keywords = None
        self.path = eval_path
        self.config = default_config
        self.llm = create_llm_instance(self.config.llm)
        self.dataset_name = dataset_name
        self.short_eval_metrics = ["accuracy_hit", "accuracy_canonical", "precision", "recall", "f1", "em"]
        self.close_eval_metrics = ["accuracy"]
        self.long_narrative_metrics = [
            "bleu_1",
            "bleu_4",
            "modify_bleu_4",
            "bleu_1_smooth",
            "bleu_4_smooth",
            "modify_bleu_4_smooth",
            "meteor",
            "rouge_l f1",
            "rouge_l precision",
            "rouge_l recall",
        ]
        self.long_asqa_metrics = ["str_em", "str_hit", "rougeLsum", "mauve"]

        self.dataset_mode_map = {
            "hotpotqa": "short-form",
            "multihop-rag": "short-form",
            "PopQa": "short-form",
            "ALCE": "long-asqa",
            "quality": "close-set",
        }
        if "narrative" in dataset_name:
            self.mode = "long-narrative"
        else:
            self.mode = self.dataset_mode_map.get(dataset_name, "short-form")

    def _append_path_metrics(self, df: pd.DataFrame, res_dict: dict):
        if df is None or len(df) == 0:
            return res_dict

        def _to_num(col):
            return pd.to_numeric(df[col], errors="coerce") if col in df.columns else None

        ptr = _to_num("path_triple_recall")
        aer = _to_num("answer_entity_recall")
        pcs = _to_num("path_completeness_score")
        applicable = None
        if "path_metric_applicable" in df.columns:
            applicable = df["path_metric_applicable"].fillna(False).astype(bool)
        elif ptr is not None or aer is not None or pcs is not None:
            masks = []
            for s in (ptr, aer, pcs):
                if s is not None:
                    masks.append(s.notna())
            applicable = masks[0]
            for m in masks[1:]:
                applicable = applicable | m

        if applicable is not None:
            case_count = int(applicable.sum())
        else:
            case_count = 0

        if ptr is not None:
            vals = ptr[applicable] if applicable is not None else ptr.dropna()
            res_dict["path_triple_recall"] = float(vals.mean() * 100.0) if len(vals.dropna()) else None
        if aer is not None:
            vals = aer[applicable] if applicable is not None else aer.dropna()
            res_dict["answer_entity_recall"] = float(vals.mean() * 100.0) if len(vals.dropna()) else None
        if pcs is not None:
            vals = pcs[applicable] if applicable is not None else pcs.dropna()
            res_dict["path_completeness_score"] = float(vals.mean() * 100.0) if len(vals.dropna()) else None

        res_dict["path_metric_case_count"] = case_count
        res_dict["path_metric_cases"] = case_count

        component_map = {
            "path_bridge_component_hit": "path_bridge_component_hit_rate",
            "path_title_component_hit": "path_title_component_hit_rate",
            "path_subject_component_hit": "path_subject_component_hit_rate",
            "path_answer_component_hit": "path_answer_component_hit_rate",
        }
        for col, out_key in component_map.items():
            if col in df.columns:
                vals = df[col].fillna(False).astype(bool)
                vals = vals[applicable] if applicable is not None else vals
                res_dict[out_key] = float(vals.mean() * 100.0) if len(vals) else None

        if "path_component_hit_count" in df.columns:
            vals = pd.to_numeric(df["path_component_hit_count"], errors="coerce")
            vals = vals[applicable] if applicable is not None else vals
            res_dict["path_component_hit_count_avg"] = float(vals.mean()) if len(vals.dropna()) else None

        return res_dict


    async def evaluate(self):
        """
        执行评估操作。
        根据数据集模式选择相应的评估方法，并将结果保存到文件中。
        :return: 包含评估指标结果的字典
        """
        df = pd.read_json(self.path)
        #print(f"Loaded {len(df)} records from {self.path}")
        print(f"Evaluating {self.mode} mode.")

        if self.mode == "short-form":
            self.print_eval_matrics(self.short_eval_metrics)
            res_dict, df = self.short_eval(df)

        elif self.mode == "long-narrative":
            self.print_eval_matrics(self.long_narrative_metrics)
            res_dict, df = self.long_narrative_eval(df)

        elif self.mode == "long-asqa":
            self.print_eval_matrics(self.long_asqa_metrics)
            res_dict, df = self.long_asqa_eval(df)

        elif self.mode == "close-set":
            self.print_eval_matrics(self.close_eval_metrics)
            res_dict, df = await self.close_eval(df)

        else:
            raise ValueError("Invalid evaluation mode.")

        # 在保存路径中添加.score，在.json 之前
        res_dict = self._append_path_metrics(df, res_dict)
        save_path = self.path.replace(".json", ".score.json")
        df.to_json(save_path, orient="records")
        return res_dict

    def print_eval_matrics(self, eval_matrics):
        """
        打印本次评估使用的指标。
        :param eval_matrics: 评估指标列表
        """
        print("In this evaluation, the following metrics are used:")
        for metric in eval_matrics:
            print(metric, end=" ")
        print("\n")

    def get_label_pred_list(self, df, pred_col, label_col):
        """
        从数据框中获取标签列表和预测列表。
        :param df: 数据框
        :param pred_col: 预测列名
        :param label_col: 标签列名
        :return: 标签列表和预测列表
        """
        label_list = df[label_col].tolist()
        pred_list = df[pred_col].tolist()
        return label_list, pred_list

    def extract_answer(self, text: str):
        """
        升级版：从模型输出中提取“职业/标签”集合（set-level），用于 PopQA/short-form 评估。

        设计目标：
        1) 尽量从“Final/Answer/答案”段落抽取，减少把上下文 chunk 当成答案的误命中
        2) 支持多答案（逗号/and/or/|/换行/;）
        3) 支持否定/无法回答拦截（unknown / none / cannot determine / not a ...)
        4) 输出：List[str]（去重、归一化）
        """
        if not text:
            return []

        # 你可以把这个词表逐步扩大；PopQA occupation 用这套够跑
        self.occupation_keywords = [
            "politician", "political leader", "political figure", "polit", "pol",
            "manager", "artist", "leader", "figure", "entrepreneur",
            "journalist", "musician", "actor", "director", "producer",
            "designer", "engineer", "scientist", "teacher", "doctor", "lawyer",
            "writer", "author", "businessman", "businesswoman", "composer",
            "singer", "footballer", "cricketer", "athlete", "coach",
        ]

        raw = str(text).strip()
        raw = re.sub(r"\s+", " ", raw)

        # -------------------------
        # 1) 先截取“最终答案段”，避免上下文污染
        # -------------------------
        # 优先匹配 Answer/Final/答案 等后缀段落
        m = re.search(r"(?:^|\n|\r)(?:final\s*answer|final|answer|答案)\s*[:：]\s*(.+)$", raw, re.IGNORECASE)
        if m:
            cand = m.group(1).strip()
        else:
            # 否则取末尾一段（最后 1~2 句），减少 chunk 原文影响
            # 先按句号/换行切，再取后两段拼起来
            parts = re.split(r"[\n\r]+|(?<=[\.\?\!。！？])\s+", raw)
            parts = [p.strip() for p in parts if p and p.strip()]
            cand = " ".join(parts[-2:]) if parts else raw

        cand = cand.strip()
        if not cand:
            return []

        low = cand.lower()

        # -------------------------
        # 2) 否定/无法回答拦截（避免“不是 politician”也被算对）
        # -------------------------
        refusal_patterns = [
            r"\b(i\s+don'?t\s+know)\b",
            r"\bunknown\b",
            r"\bnot\s+sure\b",
            r"\bcannot\s+(?:determine|tell|infer|answer)\b",
            r"\binsufficient\b",
            r"\bno\s+information\b",
            r"\bnone\s+of\s+the\s+above\b",
            r"\bnot\s+given\b",
            r"\bnot\s+provided\b",
        ]
        if any(re.search(p, low) for p in refusal_patterns):
            return []

        # 明确否定：not a/an <occ> / isn't <occ>
        for occ in self.occupation_keywords:
            occ_re = re.escape(occ)
            if re.search(rf"\b(?:not\s+(?:a|an)\s+{occ_re}|isn'?t\s+{occ_re}|not\s+{occ_re})\b", low):
                return []

        # -------------------------
        # 3) 基于句式抽取：occupation is/was/are/includes ...
        # -------------------------
        patterns = [
            r"occupation\s+(?:is|are|was|were|includes|include)\s+(.+)$",
            r"[A-Za-z]+(?:\s+[A-Za-z]+)*'?s\s+occupation\s+(?:is|are|was|were|includes|include)\s+(.+)$",
            r"the\s+occupation\s+of\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:is|are|was|were|includes|include)\s+(.+)$",
        ]
        extracted = None
        for p in patterns:
            mm = re.search(p, cand, re.IGNORECASE)
            if mm:
                extracted = mm.group(1).strip()
                break
        if extracted is None:
            extracted = cand

        # -------------------------
        # 4) 规范化分隔符并切分多答案
        # -------------------------
        # 把 and/or 作为分隔符；把中文顿号/分号等统一
        extracted = extracted.replace("；", ";").replace("、", ",").replace("，", ",")
        extracted = re.sub(r"\b(and|or)\b", "|", extracted, flags=re.IGNORECASE)
        extracted = extracted.replace(";", "|").replace(",", "|").replace("\n", "|").replace("/", "|")
        extracted = extracted.replace("||", "|")

        # 去掉多余标点
        extracted = extracted.strip().strip(string.punctuation).strip()

        # 切分
        chunks = [c.strip() for c in extracted.split("|") if c and c.strip()]
        if not chunks:
            return []

        # -------------------------
        # 5) 只保留“像职业”的东西：优先命中关键词；否则取短 token（防止整段话）
        # -------------------------
        out = []
        kw_set = set([k.lower() for k in self.occupation_keywords])

        for c in chunks:
            c_low = c.lower()
            c_low = re.sub(r"[^\w\s\-\.]", " ", c_low)
            c_low = re.sub(r"\s+", " ", c_low).strip()
            if not c_low:
                continue

            # 如果含关键词，尽量抽取关键词（可能一个 chunk 里包含多个关键词）
            hits = re.findall(r"\b(" + "|".join([re.escape(k) for k in kw_set]) + r")\b", c_low, re.IGNORECASE)
            if hits:
                for h in hits:
                    h = h.strip().lower()
                    if h:
                        out.append(h)
                continue

            # 否则：如果很短（1~3 词）也收下；太长的不收（避免把整句当答案）
            if len(c_low.split()) <= 3 and len(c_low) <= 40:
                out.append(c_low)

        # 去重保持顺序
        seen = set()
        uniq = []
        for x in out:
            x = self.normalize_answer(x)
            if not x:
                continue
            if x not in seen:
                seen.add(x)
                uniq.append(x)
        return uniq

    def short_eval_singlehop_set(self, df):
        """
        升级版 short_eval：
        - 预测：extract_answer -> pred_set（list[str]）
        - gold：支持 answer(list/str)、answers(list)、label(str) 多字段
        - 指标：
            1) accuracy_hit：pred_set 与 gold_set 有交集
            2) accuracy_canonical：命中 canonical（优先 label 第一个/answers[0]/answer 第一个）
            3) precision/recall/f1：基于“答案项集合”的集合级
            4) jaccard：集合级
            5) em：集合严格相等（可选，默认也算出来）
        """
        accuracy_hit_list = []
        accuracy_canonical_list = []
        f1_list = []
        precision_list = []
        recall_list = []
        js_list = []
        em_list = []

        # 取列
        pred_list = df["output"].tolist()
        # gold 字段兼容：优先 answers/label/answer
        # 注意：你的 df 里不一定都有这些列
        has_answers = "answers" in df.columns
        has_label = "label" in df.columns
        has_answer = "answer" in df.columns
        if not has_answer:
            raise ValueError("short_eval expects column 'answer' in dataframe.")

        def _gold_candidates(row) -> list:
            # 1) answers: list
            if has_answers:
                a = row.get("answers", None)
                if isinstance(a, list) and a:
                    return [str(x) for x in a if x is not None and str(x).strip()]

            # 2) label: "a|b|c"
            if has_label:
                lab = row.get("label", None)
                if isinstance(lab, str) and lab.strip():
                    return [x.strip() for x in lab.split("|") if x.strip()]

            # 3) answer: list or "a|b|c" or "[a,b]"
            ans = row.get("answer", None)
            if isinstance(ans, list) and ans:
                return [str(x) for x in ans if x is not None and str(x).strip()]
            if isinstance(ans, str) and ans.strip():
                # "a|b|c"
                if "|" in ans and not (ans.startswith("[") and ans.endswith("]")):
                    return [x.strip() for x in ans.split("|") if x.strip()]
                # "[a,b,c]" 这种上游 dataset 已经尽量修复过；这里兜底
                if ans.startswith("[") and ans.endswith("]"):
                    inner = ans[1:-1]
                    parts = [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
                    return parts if parts else [ans]
                return [ans.strip()]
            return []

        def _canonical_from_candidates(cands: list) -> str:
            return self.normalize_answer(cands[0]) if cands else ""

        def _norm_set(xs: list) -> list:
            # normalize + 去空 + 去重
            out = []
            seen = set()
            for x in xs:
                nx = self.normalize_answer(x)
                if not nx:
                    continue
                if nx not in seen:
                    seen.add(nx)
                    out.append(nx)
            return out

        for pred_text, (_, row) in zip(pred_list, df.iterrows()):
            # pred_set
            pred_set = self.extract_answer(pred_text)  # list[str]
            pred_set = _norm_set(pred_set)

            # gold_set
            gold_cands = _gold_candidates(row)
            gold_set = _norm_set(gold_cands)
            canonical = _canonical_from_candidates(gold_cands)

            # --- 命中类指标 ---
            hit = 1 if (pred_set and gold_set and (set(pred_set) & set(gold_set))) else 0
            accuracy_hit_list.append(hit)

            hit_canon = 1 if (canonical and (canonical in set(pred_set))) else 0
            accuracy_canonical_list.append(hit_canon)

            # --- 集合级 P/R/F1/Jaccard/EM ---
            p_set = set(pred_set)
            g_set = set(gold_set)

            if not p_set and not g_set:
                prec = rec = f1 = js = 1.0
                em = 1
            elif not p_set or not g_set:
                prec = rec = f1 = js = 0.0
                em = 0
            else:
                inter = p_set & g_set
                prec = len(inter) / max(len(p_set), 1)
                rec = len(inter) / max(len(g_set), 1)
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                js = len(inter) / len(p_set | g_set)
                em = 1 if p_set == g_set else 0

            precision_list.append(float(prec))
            recall_list.append(float(rec))
            f1_list.append(float(f1))
            js_list.append(float(js))
            em_list.append(int(em))

        avg = lambda l: (sum(l) * 100.0 / len(l)) if l else 0.0

        res_dict = {
            "accuracy_hit": avg(accuracy_hit_list),
            "accuracy_canonical": avg(accuracy_canonical_list),
            "precision": avg(precision_list),
            "recall": avg(recall_list),
            "f1": avg(f1_list),
            "jaccard": avg(js_list),
            "em": avg(em_list),
        }

        # 写回 df（保留你原列名风格，也新增更可读的 hit/canonical）
        df["accuracy_hit"] = accuracy_hit_list
        df["accuracy_canonical"] = accuracy_canonical_list
        df["precision"] = precision_list
        df["recall"] = recall_list
        df["f1"] = f1_list
        df["jaccard"] = js_list
        df["em"] = em_list

        print("\n===== Evaluation Summary (short-form) =====")
        for k, v in res_dict.items():
            print(f"{k:18s}: {v:.4f}")
        print("==========================================\n")

        return res_dict, df

    

    def short_eval_multihop_token(self, df):
        """
        MuSiQue / HotpotQA 风格 short-form 评估：
        - 预测：优先从 output 中抽答案；抽不到时回退到原始 output
        - gold：支持 answer(list/str)、answers(list)、label(str)
        - 指标：
            1) accuracy_hit：是否与任一 gold 精确匹配（归一化后）
            2) accuracy_canonical：是否与 canonical gold 精确匹配（归一化后）
            3) precision / recall / f1：token-level，与最优 gold 对齐
            4) jaccard：token-level，与最优 gold 对齐
            5) em：token-level exact match（归一化后完全一致）
        """
        accuracy_hit_list = []
        accuracy_canonical_list = []
        f1_list = []
        precision_list = []
        recall_list = []
        js_list = []
        em_list = []

        pred_list = df["output"].tolist()
        has_answers = "answers" in df.columns
        has_label = "label" in df.columns
        has_answer = "answer" in df.columns
        if not has_answer:
            raise ValueError("short_eval expects column 'answer' in dataframe.")

        def _gold_candidates(row) -> list:
            if has_answers:
                a = row.get("answers", None)
                if isinstance(a, list) and a:
                    return [str(x) for x in a if x is not None and str(x).strip()]

            if has_label:
                lab = row.get("label", None)
                if isinstance(lab, str) and lab.strip():
                    return [x.strip() for x in lab.split("|") if x.strip()]

            ans = row.get("answer", None)
            if isinstance(ans, list) and ans:
                return [str(x) for x in ans if x is not None and str(x).strip()]
            if isinstance(ans, str) and ans.strip():
                if "|" in ans and not (ans.startswith("[") and ans.endswith("]")):
                    return [x.strip() for x in ans.split("|") if x.strip()]
                if ans.startswith("[") and ans.endswith("]"):
                    inner = ans[1:-1]
                    parts = [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
                    return parts if parts else [ans]
                return [ans.strip()]
            return []

        def _canonical_from_candidates(cands: list) -> str:
            return str(cands[0]).strip() if cands else ""

        def _normalize_qa_text(text: str) -> str:
            return self.normalize_answer(text)

        def _qa_tokens(text: str) -> list:
            norm = _normalize_qa_text(text)
            return norm.split() if norm else []

        def _prediction_text(pred_text: str) -> str:
            extracted = self.extract_answer(pred_text)
            if isinstance(extracted, list) and extracted:
                return str(extracted[0]).strip()
            return str(pred_text).strip() if pred_text is not None else ""

        def _token_metrics(pred_text: str, gold_text: str):
            p_tokens = _qa_tokens(pred_text)
            g_tokens = _qa_tokens(gold_text)

            if not p_tokens and not g_tokens:
                return 1.0, 1.0, 1.0, 1.0, 1
            if not p_tokens or not g_tokens:
                return 0.0, 0.0, 0.0, 0.0, 0

            common = Counter(p_tokens) & Counter(g_tokens)
            num_same = sum(common.values())
            precision = num_same / len(p_tokens) if p_tokens else 0.0
            recall = num_same / len(g_tokens) if g_tokens else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            p_set = set(p_tokens)
            g_set = set(g_tokens)
            jaccard = len(p_set & g_set) / len(p_set | g_set) if (p_set or g_set) else 1.0
            em = 1 if _normalize_qa_text(pred_text) == _normalize_qa_text(gold_text) else 0
            return precision, recall, f1, jaccard, em

        for pred_text, (_, row) in zip(pred_list, df.iterrows()):
            pred_ans = _prediction_text(pred_text)
            pred_norm = _normalize_qa_text(pred_ans)
            gold_cands = _gold_candidates(row)
            canonical = _canonical_from_candidates(gold_cands)
            canonical_norm = _normalize_qa_text(canonical)
            gold_norms = [_normalize_qa_text(x) for x in gold_cands if _normalize_qa_text(x)]

            hit = 1 if (pred_norm and any(pred_norm == g for g in gold_norms)) else 0
            accuracy_hit_list.append(hit)
            hit_canon = 1 if (pred_norm and canonical_norm and pred_norm == canonical_norm) else 0
            accuracy_canonical_list.append(hit_canon)

            if not gold_cands:
                prec = rec = f1 = js = 0.0
                em = 0
            else:
                best = None
                best_key = (-1.0, -1, -1.0, -1.0, -1.0)
                for gold_text in gold_cands:
                    cur = _token_metrics(pred_ans, gold_text)
                    key = (cur[2], cur[4], cur[1], cur[0], cur[3])
                    if key > best_key:
                        best_key = key
                        best = cur
                prec, rec, f1, js, em = best

            precision_list.append(float(prec))
            recall_list.append(float(rec))
            f1_list.append(float(f1))
            js_list.append(float(js))
            em_list.append(int(em))

        avg = lambda l: (sum(l) * 100.0 / len(l)) if l else 0.0

        res_dict = {
            "accuracy_hit": avg(accuracy_hit_list),
            "accuracy_canonical": avg(accuracy_canonical_list),
            "precision": avg(precision_list),
            "recall": avg(recall_list),
            "f1": avg(f1_list),
            "jaccard": avg(js_list),
            "em": avg(em_list),
        }

        df["accuracy_hit"] = accuracy_hit_list
        df["accuracy_canonical"] = accuracy_canonical_list
        df["precision"] = precision_list
        df["recall"] = recall_list
        df["f1"] = f1_list
        df["jaccard"] = js_list
        df["em"] = em_list

        print("\n===== Evaluation Summary (short-form) =====")
        for k, v in res_dict.items():
            print(f"{k:18s}: {v:.4f}")
        print("==========================================\n")
        return res_dict, df

    

    def _infer_short_eval_style(self, df: pd.DataFrame) -> str:
        """
        分流规则：
        - single-hop / factoid：保留旧 set-level 逻辑
        - multi-hop / free-form：使用 token-level 逻辑
        - long-doc / MCQ 不走 short_eval
        """
        name = str(self.dataset_name or "").strip().lower()
        if any(k in name for k in ["popqa", "pop qa","quality"]):
            return "singlehop_set"
        if any(k in name for k in ["musique", "hotpotqa", "multihop-rag", "multihop-rag", "2wikimultihop", "multi_hop"]):
            return "multihop_token"

        if "eval_profile" in df.columns:
            vals = [str(x).strip().lower() for x in df["eval_profile"].dropna().tolist()]
            if any(("multi_hop" in v) or ("rag_multi_hop" in v) for v in vals):
                return "multihop_token"
            if any(("short_factoid" in v) or ("single_hop" in v) for v in vals):
                return "singlehop_set"

        return "singlehop_set"

    def short_eval(self, df):
        style = self._infer_short_eval_style(df)
        print(f"Short-form evaluation style: {style}")
        if style == "multihop_token":
            return self.short_eval_multihop_token(df)
        return self.short_eval_singlehop_set(df)

    def long_narrative_eval(self, df: pd.DataFrame):
        """
        执行长叙事数据的评估。
        计算 BLEU、METEOR、ROUGE-L 等指标。
        :param df: 包含预测和标签的数据框
        :return: 包含评估结果的字典和更新后的数据框
        """
        label_list, pred_list = self.get_label_pred_list(df, "output", "answer")
        # 加载结果
        # Load results
        bleu_1_list = []
        bleu_4_list = []
        modify_bleu_4_list = []
        bleu_1_smooth_list = []
        bleu_4_smooth_list = []
        modify_bleu_4_smooth_list = []
        meteor_list = []
        rouge_l_f1_list = []
        rouge_l_precision_list = []
        rouge_l_recall_list = []

        for prediction, answer in zip(pred_list, label_list):
            prediction = prediction.replace("|", "\n")
            prediction = prediction.split("\n")
            prediction_str = " ".join(prediction)

            metrics_res = get_metric_score(prediction_str, answer)
            bleu_1_list.append(metrics_res["bleu_1"])
            bleu_4_list.append(metrics_res["bleu_4"])
            modify_bleu_4_list.append(metrics_res["modify_bleu_4"])
            bleu_1_smooth_list.append(metrics_res["bleu_1_smooth"])
            bleu_4_smooth_list.append(metrics_res["bleu_4_smooth"])
            modify_bleu_4_smooth_list.append(metrics_res["modify_bleu_4_smooth"])
            meteor_list.append(metrics_res["meteor"])
            rouge_l_f1_list.append(metrics_res["rouge_l f1"])
            rouge_l_precision_list.append(metrics_res["rouge_l precision"])
            rouge_l_recall_list.append(metrics_res["rouge_l recall"])

        bleu_1 = sum(bleu_1_list) * 100 / len(bleu_1_list)
        bleu_4 = sum(bleu_4_list) * 100 / len(bleu_4_list)
        modify_bleu_4 = sum(modify_bleu_4_list) * 100 / len(modify_bleu_4_list)
        bleu_1_smooth = sum(bleu_1_smooth_list) * 100 / len(bleu_1_smooth_list)
        bleu_4_smooth = sum(bleu_4_smooth_list) * 100 / len(bleu_4_smooth_list)
        modify_bleu_4_smooth = (
                sum(modify_bleu_4_smooth_list) * 100 / len(modify_bleu_4_smooth_list)
        )
        meteor = sum(meteor_list) * 100 / len(meteor_list)
        rouge_l_f1 = sum(rouge_l_f1_list) * 100 / len(rouge_l_f1_list)
        rouge_l_precision = (
                sum(rouge_l_precision_list) * 100 / len(rouge_l_precision_list)
        )
        rouge_l_recall = sum(rouge_l_recall_list) * 100 / len(rouge_l_recall_list)

        df["bleu_1"] = bleu_1_list
        df["bleu_4"] = bleu_4_list
        df["modify_bleu_4"] = modify_bleu_4_list
        df["bleu_1_smooth"] = bleu_1_smooth_list
        df["bleu_4_smooth"] = bleu_4_smooth_list
        df["modify_bleu_4_smooth"] = modify_bleu_4_smooth_list
        df["meteor"] = meteor_list
        df["rouge_l_f1"] = rouge_l_f1_list
        df["rouge_l_precision"] = rouge_l_precision_list
        df["rouge_l_recall"] = rouge_l_recall_list

        print(f"Bleu-1: {bleu_1:.4f}")
        print(f"Bleu-4: {bleu_4:.4f}")
        print(f"Modify Bleu-4: {modify_bleu_4:.4f}")
        print(f"Bleu-1 Smooth: {bleu_1_smooth:.4f}")
        print(f"Bleu-4 Smooth: {bleu_4_smooth:.4f}")
        print(f"Modify Bleu-4 Smooth: {modify_bleu_4_smooth:.4f}")
        print(f"Meteor: {meteor:.4f}")
        print(f"Rouge-l F1: {rouge_l_f1:.4f}")
        print(f"Rouge-l Precision: {rouge_l_precision:.4f}")
        print(f"Rouge-l Recall: {rouge_l_recall:.4f}")

        res_dict = {
            "bleu_1": bleu_1,
            "bleu_4": bleu_4,
            "modify_bleu_4": modify_bleu_4,
            "bleu_1_smooth": bleu_1_smooth,
            "bleu_4_smooth": bleu_4_smooth,
            "modify_bleu_4_smooth": modify_bleu_4_smooth,
            "meteor": meteor,
            "rouge_l f1": rouge_l_f1,
            "rouge_l precision": rouge_l_precision,
            "rouge_l recall": rouge_l_recall,
        }

        return res_dict, df

    def long_asqa_eval(self, df: pd.DataFrame):
        # Long ASQA code is referenced from official ALCE repository:
        # links: https://github.com/princeton-nlp/ALCE

        str_em_list = []
        str_hit_list = []

        for index, row in df.iterrows():
            prediction = row["output"]
            answer = row["answer"]
            answer_pairs = row["qa_pairs"]
            annotations = row["annotations"]

            prediction = prediction.replace("|", "\n")
            prediction = prediction.split("\n")
            prediction_str = " ".join(prediction)
            prediction_str = self.normalize_answer(prediction_str)

            str_em, str_hit = self.eval_str_em(prediction_str, answer_pairs)
            str_em_list.append(str_em)
            str_hit_list.append(str_hit)

        mauve_score = self.compute_mauve(df)
        rougeLsum = self.compute_rouge(df)

        str_em = sum(str_em_list) * 100 / len(str_em_list)
        str_hit = sum(str_hit_list) * 100 / len(str_hit_list)
        # rougeLsum = sum(rougeLsum_list) / len(rougeLsum_list)

        df["str_em"] = str_em_list
        df["str_hit"] = str_hit_list
        df["rougeLsum"] = [rougeLsum] * len(df)  # 将 rougeLsum 应用到每一行

        res_dict = {
            "str_em": str_em,
            "str_hit": str_hit,
            "mauve": mauve_score,
            "rougeLsum": rougeLsum,
        }

        print(f"str_em: {str_em:.4f}")
        print(f"str_hit: {str_hit:.4f}")
        print(f"mauve: {mauve_score:.4f}")
        print(f"rougeLsum: {rougeLsum:.4f}")

        return res_dict, df

    async def close_eval(self, df: pd.DataFrame):
        # Close set evaluation first use LLM to extract the option from the model output
        # Then, evaluate the extracted option with the answer index

        for index, row in df.iterrows():
            prompt = CLOSE_EXTRACT_OPTION_PORMPT.format(
                question=row["question"], model_output=row["output"]
            )
            response = await self.llm.aask(msg=prompt, format="json")
            try:
                df.loc[index, "extract_output"] = response["predict"]
            except Exception as e:
                df.loc[index, "extract_output"] = "-1"
        print("LLM extract option completed.")

        accuracy_list = []
        label_list, pred_list = self.get_label_pred_list(
            df, "extract_output", "answer_idx"
        )

        for prediction, answer in zip(pred_list, label_list):
            prediction = prediction.strip()
            answer = answer.strip()
            accuracy = self.exact_match_score(prediction, answer)
            accuracy_list.append(accuracy)

        accuracy = sum(accuracy_list) * 100 / len(accuracy_list)
        df["accuracy"] = accuracy_list
        res_dict = {"accuracy": accuracy}
        print(f"accuracy: {accuracy:.4f}")
        return res_dict, df

    def exact_presence(self, short_answers, context):
        """
        验证是否有任何一个答案存在于给定的上下文中。
        Args:
            short_answers: 要在上下文中查找的短答案列表
            context: 用于搜索短答案的段落
        Returns:
            如果有任何一个短答案存在于上下文中，则返回 True
        """

        n_short_answers = [self.normalize_answer(sa) for sa in short_answers]
        n_context = self.normalize_answer(context)

        for ans in n_short_answers:
            if ans in n_context:
                return True

        return False

    def eval_str_em(self, prediction, qa_pairs: list):
        if len(qa_pairs) == 0:
            return 0, 0

        loc_acc = []
        for qa_pair in qa_pairs:
            loc_acc.append(self.exact_presence(qa_pair["short_answers"], prediction))

        acc = np.mean(loc_acc)
        hit = int(acc == 1)

        return acc, hit

    def compute_mauve(self, df):
        human_data = []
        model_data = []
        for idx, row in df.iterrows():
            # 移除结尾标点符号
            # 移除任何换行符
            # 截断为 100 个单词
            human_data.append(
                " ".join(
                    (row["question"] + " " + row["answer"].strip()).split()[:100]
                ).rstrip(string.punctuation)
            )
            model_data.append(
                " ".join(
                    (row["question"] + " " + row["output"].strip()).split()[:100]
                ).rstrip(string.punctuation)
            )

        out = mauve.compute_mauve(
            p_text=human_data,
            q_text=model_data,
            device_id=0,
            max_text_length=512,
            verbose=True,
            batch_size=8,
            featurize_model_name="gpt2-large",
        )
        return out.mauve * 100

    def compute_rouge(self, df):
        def _rouge_calculation(
                hypotheses, references1, references2=[], metrics=["rougeLsum"]
        ):

            if references2 == []:
                references2 = references1

            scorer = rouge_scorer.RougeScorer(metrics, use_stemmer=True)
            aggregator = scoring.BootstrapAggregator()

            for i in range(len(hypotheses)):
                scores1 = scorer.score(references1[i], hypotheses[i])
                scores2 = scorer.score(references2[i], hypotheses[i])
                if scores1["rougeLsum"].fmeasure > scores2["rougeLsum"].fmeasure:
                    aggregator.add_scores(scores1)
                else:
                    aggregator.add_scores(scores2)

            scores = {m: [] for m in metrics}

            for m in metrics:
                fmeasure = aggregator.aggregate()[m].mid.fmeasure
                scores[m].append(fmeasure)

            for m in scores:
                scores[m] = 100 * sum(scores[m]) / len(scores[m])

            return scores

        hypotheses = {}
        references1 = {}
        references2 = {}

        for idx, item in df.iterrows():
            hypotheses[idx] = item["output"]
            if "annotations" in item and item["annotations"] is not None:  # For ASQA
                references1[idx] = item["annotations"][0]["long_answer"]
                references2[idx] = item["annotations"][1]["long_answer"]
            else:
                references1[idx] = item["answer"]
                references2[idx] = item["answer"]

        h, r1, r2 = [], [], []

        for key in references1:
            h.append(hypotheses[key])
            r1.append(references1[key])

            if references2 is not None:
                r2.append(references2[key])

        h = ["\n".join(sent_tokenize(text.lower())) for text in h]
        r1 = ["\n".join(sent_tokenize(text.lower())) for text in r1]
        r2 = ["\n".join(sent_tokenize(text.lower())) for text in r2]
        scores = _rouge_calculation(h, r1, r2)

        return scores["rougeLsum"]

    # 归一化处理，消除大小写、标点符号等差异。
    def normalize_answer(self, s):
        """归一化文本，去除冠词、标点、大小写、空格"""
        if isinstance(s, list):
            s = " ".join(s)
        if not isinstance(s, str):
            s = str(s)

        def remove_articles(text):
            return re.sub(r"\b(a|an|the)\b", " ", text)

        def white_space_fix(text):
            return " ".join(text.split())

        def remove_punc(text):
            exclude = set(string.punctuation)
            return "".join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))


    def f1_score(self, prediction, ground_truth):
        """支持 str 或 list 输入的 F1/Precision/Recall 计算"""
        # 统一为 token 列表
        if isinstance(prediction, list):
            prediction_tokens = [self.normalize_answer(p) for p in prediction]
        else:
            prediction_tokens = [self.normalize_answer(prediction)]  # 不拆分
            #prediction_tokens = self.normalize_answer(prediction).split()

        if isinstance(ground_truth, list):
            ground_truth_tokens = [self.normalize_answer(g) for g in ground_truth]
        else:
            ground_truth_tokens = self.normalize_answer(ground_truth).split()
        print("prediction_tokens:", prediction_tokens)
        print("ground_truth_tokens:", ground_truth_tokens)
        if not prediction_tokens and not ground_truth_tokens:
            return 1.0, 1.0, 1.0
        if not prediction_tokens or not ground_truth_tokens:
            return 0.0, 0.0, 0.0

        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0, 0.0, 0.0
        print("num_same:", num_same)
        precision = num_same / len(prediction_tokens)
        print("precision:", precision)
        recall = num_same / len(ground_truth_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        return f1, precision, recall


    #EM（exact match）是严格匹配的，所以只要不完全一样，EM就0
    def exact_match_score(self, prediction, ground_truth):
        """严格匹配（EM）：归一化后完全相同为 1，否则 0"""
        return self.normalize_answer(prediction) == self.normalize_answer(ground_truth)
    #准确率通常是预测和真实完全匹配或者符合某种松散标准。预测在答案里，就算成功
    def eval_accuracy(self, prediction, ground_truth):
        """准确率：预测在答案中即视为正确"""
        s1 = self.normalize_answer(prediction)
        s2 = self.normalize_answer(ground_truth)
        return 1 if s1 in s2 or s2 in s1 else 0

    def jaccard_similarity(self, prediction, ground_truth):
        """Jaccard 相似度：基于词集合"""
        if isinstance(prediction, list):
            pred_set = set([self.normalize_answer(p) for p in prediction])
        else:
            pred_set = set(self.normalize_answer(prediction).split())

        if isinstance(ground_truth, list):
            truth_set = set([self.normalize_answer(g) for g in ground_truth])
        else:
            truth_set = set(self.normalize_answer(ground_truth).split())

        if not pred_set and not truth_set:
            return 1.0
        if not truth_set or not pred_set:
            return 0.0

        intersection = pred_set & truth_set
        union = pred_set | truth_set
        return len(intersection) / len(union)

    def _to_gold_set(self, answer):
        """
        gold answer -> set[str]
        支持：
          - list[str]
          - "a|b|c"
          - 单字符串
        """
        if answer is None:
            return set()

        if isinstance(answer, list):
            items = answer
        else:
            s = str(answer).strip()
            if "|" in s:
                items = [t.strip() for t in s.split("|") if t.strip()]
            else:
                items = [s]

        out = set()
        for it in items:
            norm = self.normalize_answer(it)
            if norm:
                out.add(norm)
        return out

    def _set_f1(self, pred_set, gold_set):
        """
        集合版 precision/recall/f1（按“答案项”而不是按词）
        """
        if not pred_set and not gold_set:
            return 1.0, 1.0, 1.0
        if not pred_set or not gold_set:
            return 0.0, 0.0, 0.0
        inter = pred_set & gold_set
        p = len(inter) / max(len(pred_set), 1)
        r = len(inter) / max(len(gold_set), 1)
        if p + r == 0:
            return 0.0, 0.0, 0.0
        f1 = 2 * p * r / (p + r)
        return f1, p, r

    def _set_jaccard(self, pred_set, gold_set):
        if not pred_set and not gold_set:
            return 1.0
        if not pred_set or not gold_set:
            return 0.0
        return len(pred_set & gold_set) / len(pred_set | gold_set)

    def to_answer_set(self, x):
        if x is None:
            return set()
        # list
        if isinstance(x, list):
            items = x
        else:
            s = str(x).strip()
            # split by |
            if "|" in s:
                items = [t.strip() for t in s.split("|")]
            # split by comma
            elif "," in s:
                items = [t.strip() for t in s.split(",")]
            else:
                # keyword match fallback
                occ = re.findall(r'\b(' + '|'.join(self.occupation_keywords) + r')\b', s, re.I)
                items = occ if occ else [s]

        normed = set()
        for it in items:
            itn = self.normalize_answer(it)
            if itn:
                normed.add(itn)
        return normed



CLOSE_EXTRACT_OPTION_PORMPT = """
You are given a model output which is a string. The model output is a list of options. You have to extract the option letter from the model output.

# GOAL

Your goal is to extract the option letter directly from the model output. You should not rely on any external knowledge or context to answer. Simply extract the option letter as stated in the model output.

# FORMAT

Please provide your answer in the following JSON format:

- ANSWER_OPTION: the option letter extracted from the model output.

    {{
        "model_output": <answer_option>
    }}

### Example 1
-----------
# INPUT:

Question:
How much time has passed between Blake's night with Eldoria and his search for Sabrina York in his mind-world?
A: 7 years
B: 10 hours
C: 12 years
D: 1 hour

# Model Output: 
I think the answer is 7 years.

OUTPUT:
    {{
        "predict": "A"
    }}

### Example 2
-----------
# INPUT:

Question:
How much time has passed between Blake's night with Eldoria and his search for Sabrina York in his mind-world?
A: 7 years
B: 10 hours
C: 12 years
D: 1 hour

# Model Output: 
The correct answer is C.

OUTPUT:
    {{
        "predict": "C"
    }}

### EXAMPLE 3
-----------

# INPUT:

Question:
Donald Trump is the president of:
A: China
B: Canada
C: France
D: Spain

# Model Output: 
The correct answer is: None of the above.

OUTPUT:
    {{
        "predict": "-1"
    }}

Now please the output based on the given question and model output.

### Real Data
# INPUT:

Question:
{question}

# Model Output:
{model_output}

OUTPUT:"""
