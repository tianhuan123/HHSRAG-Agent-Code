import ast
import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd
from torch.utils.data import Dataset


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    """
    同时支持：
      - 标准 JSON 数组: [{...}, {...}]
      - JSONL: 每行一个 JSON 对象
    返回：list[dict]
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    if not raw:
        return []

    # 先尝试 JSON 数组
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            # 偶尔有人把数据包成 {"data":[...]}
            if "data" in obj and isinstance(obj["data"], list):
                return [x for x in obj["data"] if isinstance(x, dict)]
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
            # 允许跳过坏行，但建议你在上层打印日志
            continue
    return out


def _normalize_answers(item: Dict[str, Any]) -> List[str]:
    """
    兼容答案字段：
      - answers: list[str]
      - answer: list[str] / str
      - answer: "a|b|c"
      - answer: "[a, b, c]" (字符串列表)
    输出：list[str]（去空、去重、保序）
    """
    answers: List[str] = []

    if "answers" in item and isinstance(item["answers"], list):
        answers = [str(x).strip() for x in item["answers"] if str(x).strip()]
    else:
        a = item.get("answer", None)
        if isinstance(a, list):
            answers = [str(x).strip() for x in a if str(x).strip()]
        elif isinstance(a, str):
            s = a.strip()
            if not s:
                answers = []
            elif "|" in s and not (s.startswith("[") and s.endswith("]")):
                answers = [x.strip() for x in s.split("|") if x.strip()]
            elif s.startswith("[") and s.endswith("]"):
                # 尝试把 "[a, b]" / "['a','b']" 解析为 list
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

    # 去重保序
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

    corpus 每条支持字段：
      - title
      - context / content
      - id / doc_id

    QA 每条支持字段：
      - question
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

        # --- 选择文件名：优先 standard，否则回退旧名 ---
        corpus_candidates = [corpus_filename] if corpus_filename else [
            "Corpus_standard.json", "Corpus.json"
        ]
        qa_candidates = [qa_filename] if qa_filename else [
            "Question_standard.json", "Question.json"
        ]

        self.corpus_path = self._pick_existing_file(data_dir, corpus_candidates)
        self.qa_path = self._pick_existing_file(data_dir, qa_candidates)

        # --- 加载 ---
        self._corpus_raw = self._load_corpus_raw()
        self._qa_raw = self._load_qa_raw()

        # 标准化后的可用对象
        self.corpus = self._normalize_corpus(self._corpus_raw)
        self.dataset = self._normalize_qa(self._qa_raw)

        # 建立 doc_id->corpus 索引（可选，未来做检索评测用）
        self.docid2corpus = {str(d["doc_id"]): d for d in self.corpus}

    @staticmethod
    def _pick_existing_file(data_dir: str, candidates: List[Optional[str]]) -> str:
        for name in candidates:
            if not name:
                continue
            path = os.path.join(data_dir, name)
            if os.path.exists(path):
                return path
        # 都不存在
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
        """
        out: List[Dict[str, Any]] = []
        for i, r in enumerate(raw):
            title = str(r.get("title", "") or "")

            # 兼容 context/content
            content = r.get("content", None)
            if content is None:
                content = r.get("context", "")
            if isinstance(content, dict):
                content = json.dumps(content, ensure_ascii=False)
            else:
                content = str(content or "")

            # 兼容 id/doc_id；保留原值，不要用 idx 覆盖
            doc_id = r.get("doc_id", None)
            if doc_id is None:
                doc_id = r.get("id", None)
            if doc_id is None:
                doc_id = i
            doc_id = str(doc_id)

            out.append({"title": title, "content": content, "doc_id": doc_id})
        return out

    @staticmethod
    def _normalize_qa(raw: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        输出至少包含：
          - question: str
          - answers: list[str]
          - answer: 原字段（保留，调试用）
          - id: 原id或行号
        其余字段原样保留。
        """
        norm_rows: List[Dict[str, Any]] = []
        for i, r in enumerate(raw):
            if not isinstance(r, dict):
                continue
            q = str(r.get("question", "") or "")

            # answers 标准化
            answers = _normalize_answers(r)

            row = dict(r)  # 保留原字段
            row["question"] = q
            row["answers"] = answers
            # 保留原 answer（可能是 str/list）
            if "answer" not in row:
                row["answer"] = row.get("label", "")  # 如果有 label 但没 answer
            # id
            if "id" not in row:
                row["id"] = r.get("qid", i) if "qid" in r else i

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

        row = self.dataset.iloc[idx].to_dict()

        # 强制保证关键字段存在
        item = {
            "id": row.get("id", idx),
            "question": row.get("question", ""),
            "answers": row.get("answers", []),
            "answer": row.get("answer", ""),
        }

        # 其余字段透传（方便评测/调试）
        for k, v in row.items():
            if k in item:
                continue
            item[k] = v

        return item


class BaseGraphRAGQueryDataset(Dataset):
    def __init__(self, data_dir):
        super().__init__()
        self.corpus_path = os.path.join(data_dir, "Corpus.json")
        self.qa_path = os.path.join(data_dir, "Question.json")
        self.dataset = self._load_qa_data()

    def _load_qa_data(self):
        try:
            dataset = pd.read_json(self.qa_path, orient="records", encoding='utf-8')

            def fix_answer(answer):
                if isinstance(answer, str) and answer.startswith("[") and answer.endswith("]"):
                    # 分割字符串并给每个元素加上引号
                    elements = answer[1:-1].split(", ")
                    new_elements = [f'"{element.strip()}"' for element in elements]
                    new_answer = f"[{', '.join(new_elements)}]"
                    try:
                        return ast.literal_eval(new_answer)
                    except SyntaxError:
                        return answer
                return answer

            dataset['answer'] = dataset['answer'].apply(fix_answer)
            return dataset
        except FileNotFoundError:
            print(f"错误：未找到问答对文件 {self.qa_path}。")
            return pd.DataFrame()
        except ValueError:
            print(f"错误：问答对文件 {self.qa_path} 格式不正确。请检查文件内容是否为有效的 JSON 格式。")
            return pd.DataFrame()
        except SyntaxError:
            print(f"错误：问答对文件 {self.qa_path} 中 answer 字段的字符串列表格式不正确。")
            return pd.DataFrame()

    def get_corpus(self):
        try:
            with open(self.corpus_path, 'r', encoding='utf-8') as f:
                content = f.read()
            try:
                # 尝试将整个文件内容作为一个 JSON 数组解析
                data_list = json.loads(content)
            except json.JSONDecodeError:
                # 如果失败，再按每行一个 JSON 对象解析
                lines = content.splitlines()
                data_list = []
                error_count = 0
                error_lines = []
                for idx, line in enumerate(lines):
                    try:
                        data = json.loads(line)
                        data_list.append(data)
                    except json.JSONDecodeError as e:
                        error_count += 1
                        error_lines.append(idx + 1)
                        self._handle_json_decode_error(idx, line, e)
                if error_count > 0:
                    print(f"语料库文件 {self.corpus_path} 共有 {error_count} 行存在格式错误，错误行号：{error_lines}")
            return self._process_corpus_data(data_list)
        except FileNotFoundError:
            print(f"错误：未找到语料库文件 {self.corpus_path}。")
            return []

    def _handle_json_decode_error(self, idx, line, e):
        print(
            f"错误：语料库文件 {self.corpus_path} 第 {idx + 1} 行格式不正确，具体内容为：{line.strip()}，错误信息：{e}")
        print(f"文件前 5 行内容:")
        with open(self.corpus_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for i in range(min(5, len(lines))):
                print(lines[i].strip())
        # 尝试自动修复一些简单的格式错误，例如检查 JSON 对象是否正确闭合
        if line.strip().count("{") != line.strip().count("}"):
            print(f"尝试修复第 {idx + 1} 行：检查 JSON 对象是否正确闭合...")
            # 这里可以添加更复杂的修复逻辑，例如补齐缺失的括号
        elif line.strip().count("[") != line.strip().count("]"):
            print(f"尝试修复第 {idx + 1} 行：检查 JSON 数组是否正确闭合...")

    def _process_corpus_data(self, data_list):
        corpus_list = []
        for idx, data in enumerate(data_list):
            title = data.get("title", "N/A")
            content = data.get("content", {})
            if isinstance(content, dict):
                content_str = json.dumps(content, ensure_ascii=False)
            else:
                content_str = str(content)
            doc_id = data.get("doc_id", idx)
            try:
                doc_id = int(doc_id)  # 尝试将 doc_id 转换为整数
            except (ValueError, TypeError):
                pass  # 如果转换失败，保持原有的 doc_id
            corpus_list.append({
                "title": title,
                "content": content_str,
                "doc_id": doc_id
            })
        return corpus_list

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.dataset):
            raise IndexError(f"索引 {idx} 超出数据集范围。")
        question = self.dataset.iloc[idx]["question"]
        answer = self.dataset.iloc[idx]["answer"]
        other_attrs = self.dataset.iloc[idx].drop(["answer", "question"])
        return {"id": idx, "question": question, "answer": answer, **other_attrs}
