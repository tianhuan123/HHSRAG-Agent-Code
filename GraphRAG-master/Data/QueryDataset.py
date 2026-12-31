import ast
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd
from torch.utils.data import Dataset


def _stable_hash_text(text: str) -> str:
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    """
    同时支持：
      - 标准 JSON 数组: [{...}, {...}]
      - JSONL: 每行一个 JSON 对象
      - 包装字典: {"data":[...]}, {"documents":[...]}, {"corpus":[...]} 等
    返回：list[dict]
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    if not raw:
        return []

    # 先尝试完整 JSON
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for key in ["data", "documents", "docs", "corpus", "items", "examples", "qas", "questions"]:
                if key in obj and isinstance(obj[key], list):
                    return [x for x in obj[key] if isinstance(x, dict)]
            # 单条 dict 也允许
            return [obj]
    except json.JSONDecodeError:
        pass

    # 再尝试 JSONL
    out: List[Dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            x = json.loads(line)
            if isinstance(x, dict):
                out.append(x)
        except json.JSONDecodeError:
            continue
    return out


def _first_nonempty_value(d: Dict[str, Any], keys: List[str], default: Any = "") -> Any:
    for k in keys:
        if k in d:
            v = d.get(k)
            if v is None:
                continue
            if isinstance(v, str):
                if v.strip():
                    return v
            elif isinstance(v, (dict, list)):
                if len(v) > 0:
                    return v
            else:
                return v
    return default


def _to_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (dict, list)):
        try:
            return json.dumps(v, ensure_ascii=False)
        except Exception:
            return str(v)
    return str(v)


def _clean_nan(v: Any) -> Any:
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    return v


def _normalize_answers(item: Dict[str, Any]) -> List[str]:
    """
    兼容答案字段：
      - answers: list[str]
      - answer: list[str] / str
      - answer: "a|b|c"
      - answer: "[a, b, c]" (字符串列表)
      - label / gold_answers
      - 多选数据中的 answer_idx / gold_label 不在这里转 option 文本，只保留原字段给上层
    输出：list[str]（去空、去重、保序）
    """
    answers: List[str] = []

    if "answers" in item and isinstance(item["answers"], list):
        answers = [str(x).strip() for x in item["answers"] if str(x).strip()]
    else:
        a = item.get("answer", None)
        if a in [None, ""] and isinstance(item.get("gold_answers"), list):
            a = item.get("gold_answers")
        if a in [None, ""] and "label" in item:
            a = item.get("label", None)

        if isinstance(a, list):
            answers = [str(x).strip() for x in a if str(x).strip()]
        elif isinstance(a, str):
            s = a.strip()
            if not s:
                answers = []
            elif "|" in s and not (s.startswith("[") and s.endswith("]")):
                answers = [x.strip() for x in s.split("|") if x.strip()]
            elif s.startswith("[") and s.endswith("]"):
                try:
                    parsed = ast.literal_eval(s)
                    if isinstance(parsed, list):
                        answers = [str(x).strip() for x in parsed if str(x).strip()]
                    else:
                        answers = [s]
                except Exception:
                    answers = [s]
            else:
                answers = [s]

    seen = set()
    uniq: List[str] = []
    for x in answers:
        xl = x.lower()
        if xl in seen:
            continue
        seen.add(xl)
        uniq.append(x)
    return uniq


class RAGQueryDataset(Dataset):
    """
    适配当前项目（GraphRAG/HHS/HHGCL/MVCL）的通用数据集加载器。

    约定文件名（默认）：
      - corpus: Corpus_standard.json  (或 Corpus.json)
      - qa:     Question_standard.json (或 Question.json)

    corpus 每条尽量兼容字段：
      - title / name / headline / subject
      - context / content / text / body / article / document / doc / passage
      - id / doc_id / _id / uid / uuid / passage_id / chunk_id
      - 允许没有 id，会自动稳定补齐

    QA 每条支持字段：
      - question / query / input / prompt
      - answers(list) 或 answer(str/list/pipe/strlist)
      - id(可选)
      - 其他评测字段会原样保留
    """

    def __init__(
            self,
            data_dir: str,
            corpus_filename: Optional[str] = None,
            qa_filename: Optional[str] = None,
    ):
        super().__init__()

        corpus_candidates = [corpus_filename] if corpus_filename else [
            "Corpus_standard.json", "Corpus.json"
        ]
        qa_candidates = [qa_filename] if qa_filename else [
            "Question_standard.json", "Question.json"
        ]

        self.corpus_path = self._pick_existing_file(data_dir, corpus_candidates)
        self.qa_path = self._pick_existing_file(data_dir, qa_candidates)

        self._corpus_raw = self._load_corpus_raw()
        self._qa_raw = self._load_qa_raw()

        self.corpus = self._normalize_corpus(self._corpus_raw)
        self.dataset = self._normalize_qa(self._qa_raw)

        self.docid2corpus = {str(d["doc_id"]): d for d in self.corpus}

    @staticmethod
    def _pick_existing_file(data_dir: str, candidates: List[Optional[str]]) -> str:
        for name in candidates:
            if not name:
                continue
            path = os.path.join(data_dir, name)
            if os.path.exists(path):
                return path
        return os.path.join(data_dir, candidates[0] or "data.json")

    def _load_corpus_raw(self) -> List[Dict[str, Any]]:
        try:
            return _read_json_or_jsonl(self.corpus_path)
        except FileNotFoundError:
            print(f"❌ 未找到语料文件：{self.corpus_path}")
            return []
        except Exception as e:
            print(f"❌ 加载语料失败：{self.corpus_path} -> {e}")
            return []

    def _load_qa_raw(self) -> List[Dict[str, Any]]:
        try:
            return _read_json_or_jsonl(self.qa_path)
        except FileNotFoundError:
            print(f"❌ 未找到问答文件：{self.qa_path}")
            return []
        except Exception as e:
            print(f"❌ 加载问答失败：{self.qa_path} -> {e}")
            return []

    @staticmethod
    def _normalize_corpus(raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        输出统一结构：
          {"title": str, "content": str, "doc_id": str}
        重点兼容：
          - 没有 id/doc_id 的语料
          - text/body/article/doc 这类字段
          - content 为 dict/list 的情况
        """
        out: List[Dict[str, Any]] = []
        seen_doc_ids = set()

        for i, r in enumerate(raw):
            if not isinstance(r, dict):
                continue

            title = _to_text(_first_nonempty_value(
                r,
                ["title", "name", "headline", "subject", "topic", "doc_title"],
                default=""
            )).strip()

            content = _first_nonempty_value(
                r,
                ["content", "context", "text", "body", "article", "document", "doc", "passage", "contents"],
                default=""
            )
            content = _to_text(content).strip()

            if not title and content:
                title = content[:120].replace("\n", " ").strip()
            elif not title:
                title = f"doc_{i}"

            doc_id = _first_nonempty_value(
                r,
                ["doc_id", "id", "_id", "uid", "uuid", "passage_id", "chunk_id"],
                default=None
            )

            if doc_id in [None, ""]:
                # 优先用题目/对应问题 md5/标题+内容 稳定补齐
                anchor = _first_nonempty_value(
                    r,
                    ["corresponding_question_md5", "question_md5", "source_id"],
                    default=""
                )
                base = f"{anchor}|{title}|{content[:512]}"
                doc_id = f"auto_{_stable_hash_text(base)}"

            doc_id = str(doc_id)

            # 防止重复 doc_id
            if doc_id in seen_doc_ids:
                suffix = 1
                new_doc_id = f"{doc_id}_{suffix}"
                while new_doc_id in seen_doc_ids:
                    suffix += 1
                    new_doc_id = f"{doc_id}_{suffix}"
                doc_id = new_doc_id
            seen_doc_ids.add(doc_id)

            out.append({
                "title": title,
                "content": content,
                "doc_id": doc_id,
            })
        return out

    @staticmethod
    def _normalize_qa(raw: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        输出至少包含：
          - question: str
          - answers: list[str]
          - answer: 原字段（保留，调试用）
          - id: 原id或行号

        额外补充兼容字段：
          - dataset_type: auto / hotpotqa / musique / multihop_rag / quality / generic
          - question_decomposition: MuSiQue 风格分解
          - supporting_facts: HotpotQA supporting_facts
          - options / answer_idx / gold_label: QuALITY 多选
          - expects_abstain: MultiHop-RAG / open-domain unknown 型
          - question_type / level / metadata: 原样归一
        """

        def _infer_dataset_type(row: Dict[str, Any]) -> str:
            if "supporting_facts" in row or row.get("type") in {"bridge", "comparison"}:
                return "hotpotqa"
            if "question_decomposition" in row or "decomposition" in row:
                return "musique"
            if "options" in row or "answer_idx" in row or "gold_label" in row:
                return "quality"
            if any(k in row for k in ["evidence", "documents", "contexts", "context_list"]):
                return "multihop_rag"
            return "generic"

        def _normalize_supporting_facts(v: Any) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            if v is None:
                return out
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        title = _to_text(
                            _first_nonempty_value(item, ["title", "doc_title", "page_title"], default="")).strip()
                        sent_id = item.get("sent_id", item.get("sentence_id", item.get("index", None)))
                        if title or sent_id is not None:
                            out.append({"title": title, "sent_id": sent_id})
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        out.append({"title": _to_text(item[0]).strip(), "sent_id": item[1]})
                    elif isinstance(item, str) and item.strip():
                        out.append({"title": item.strip(), "sent_id": None})
            return out

        def _normalize_decomposition(v: Any) -> List[str]:
            out: List[str] = []
            if v is None:
                return out
            if isinstance(v, list):
                for x in v:
                    if isinstance(x, dict):
                        q = _to_text(
                            _first_nonempty_value(x, ["question", "sub_question", "query"], default="")).strip()
                        if q:
                            out.append(q)
                    else:
                        s = _to_text(x).strip()
                        if s:
                            out.append(s)
            elif isinstance(v, str) and v.strip():
                out = [v.strip()]
            return out

        def _normalize_options(v: Any) -> List[str]:
            if v is None:
                return []
            if isinstance(v, list):
                return [_to_text(x).strip() for x in v if _to_text(x).strip()]
            if isinstance(v, dict):
                # {"A":"...", "B":"..."}
                items = []
                for k, val in v.items():
                    s = _to_text(val).strip()
                    if s:
                        items.append(s)
                return items
            if isinstance(v, str) and v.strip():
                return [v.strip()]
            return []

        def _infer_expects_abstain(row: Dict[str, Any], answers: List[str]) -> bool:
            flags = [
                row.get("expects_abstain", False),
                row.get("is_unanswerable", False),
                row.get("unanswerable", False),
                row.get("answerable", True) is False,
            ]
            if any(bool(x) for x in flags):
                return True
            abstain_aliases = {
                "insufficient information",
                "insufficient",
                "unknown",
                "not enough information",
                "cannot be determined",
                "cannot determine",
                "no answer",
                "unanswerable",
            }
            for a in answers:
                if a.strip().lower() in abstain_aliases:
                    return True
            return False

        norm_rows: List[Dict[str, Any]] = []
        for i, r in enumerate(raw):
            if not isinstance(r, dict):
                continue

            q = _to_text(_first_nonempty_value(
                r,
                ["question", "query", "input", "prompt", "question_text"],
                default=""
            )).strip()

            answers = _normalize_answers(r)

            options = _normalize_options(_first_nonempty_value(
                r,
                ["options", "choices", "candidates"],
                default=[]
            ))
            answer_idx = _first_nonempty_value(r, ["answer_idx", "gold_label", "label_idx", "correct_option"],
                                               default=None)
            if isinstance(answer_idx, str) and answer_idx.strip().isdigit():
                answer_idx = int(answer_idx.strip())

            supporting_facts = _normalize_supporting_facts(_first_nonempty_value(
                r,
                ["supporting_facts", "supporting_sentences", "gold_supporting_facts"],
                default=[]
            ))

            decomposition = _normalize_decomposition(_first_nonempty_value(
                r,
                ["question_decomposition", "decomposition", "sub_questions"],
                default=[]
            ))

            row = dict(r)
            row["question"] = q
            row["answers"] = answers
            if "answer" not in row:
                row["answer"] = row.get("label", "")
            if "id" not in row or row.get("id") in [None, ""]:
                row["id"] = r.get("qid", r.get("_id", i))

            row["dataset_type"] = _infer_dataset_type(row)
            row["supporting_facts"] = supporting_facts
            row["question_decomposition"] = decomposition
            row["options"] = options
            row["answer_idx"] = answer_idx
            row["expects_abstain"] = _infer_expects_abstain(row, answers)

            # 统一保留常用字段，供 adapter / parser / head 使用
            row["question_type"] = _to_text(_first_nonempty_value(
                r,
                ["type", "question_type", "qtype"],
                default=""
            )).strip()
            row["level"] = _to_text(_first_nonempty_value(
                r,
                ["level", "difficulty"],
                default=""
            )).strip()

            norm_rows.append(row)

        return pd.DataFrame(norm_rows)

    def get_corpus(self) -> List[Dict[str, Any]]:
        return self.corpus

    def __len__(self) -> int:
        return len(self.dataset) if not self.dataset.empty else 0

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.dataset.empty:
            raise IndexError("问答数据集为空，无法获取数据")
        if idx < 0 or idx >= len(self.dataset):
            raise IndexError(f"索引 {idx} 超出范围（总条数：{len(self.dataset)}）")

        row = {k: _clean_nan(v) for k, v in self.dataset.iloc[idx].to_dict().items()}

        item = {
            "id": row.get("id", idx),
            "question": row.get("question", ""),
            "answers": row.get("answers", []),
            "answer": row.get("answer", ""),
            "dataset_type": row.get("dataset_type", "generic"),
            "supporting_facts": row.get("supporting_facts", []),
            "question_decomposition": row.get("question_decomposition", []),
            "options": row.get("options", []),
            "answer_idx": row.get("answer_idx", None),
            "expects_abstain": row.get("expects_abstain", False),
            "question_type": row.get("question_type", ""),
            "level": row.get("level", ""),
        }

        for k, v in row.items():
            if k in item:
                continue
            item[k] = v

        return item


class BaseGraphRAGQueryDataset(Dataset):
    """
    保留旧接口，但底层兼容逻辑与 RAGQueryDataset 对齐。
    """

    def __init__(self, data_dir):
        super().__init__()
        self.corpus_path = os.path.join(data_dir, "Corpus.json")
        self.qa_path = os.path.join(data_dir, "Question.json")
        self.dataset = self._load_qa_data()

    def _load_qa_data(self):
        try:
            raw = _read_json_or_jsonl(self.qa_path)
            return RAGQueryDataset._normalize_qa(raw)
        except FileNotFoundError:
            print(f"错误：未找到问答对文件 {self.qa_path}。")
            return pd.DataFrame()
        except Exception as e:
            print(f"错误：问答对文件 {self.qa_path} 加载失败：{e}")
            return pd.DataFrame()

    def get_corpus(self):
        try:
            raw = _read_json_or_jsonl(self.corpus_path)
            return RAGQueryDataset._normalize_corpus(raw)
        except FileNotFoundError:
            print(f"错误：未找到语料库文件 {self.corpus_path}。")
            return []
        except Exception as e:
            print(f"错误：语料库文件 {self.corpus_path} 加载失败：{e}")
            return []

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.dataset):
            raise IndexError(f"索引 {idx} 超出数据集范围。")
        row = {k: _clean_nan(v) for k, v in self.dataset.iloc[idx].to_dict().items()}
        item = {
            "id": row.get("id", idx),
            "question": row.get("question", ""),
            "answers": row.get("answers", []),
            "answer": row.get("answer", ""),
            "dataset_type": row.get("dataset_type", "generic"),
            "supporting_facts": row.get("supporting_facts", []),
            "question_decomposition": row.get("question_decomposition", []),
            "options": row.get("options", []),
            "answer_idx": row.get("answer_idx", None),
            "expects_abstain": row.get("expects_abstain", False),
            "question_type": row.get("question_type", ""),
            "level": row.get("level", ""),
        }
        for k, v in row.items():
            if k in item:
                continue
            item[k] = v
        return item
